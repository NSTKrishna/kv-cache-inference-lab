# Open-weight LLM inference lab

Real model: HuggingFaceTB/SmolLM2-135M (Llama architecture, Apache-2.0). Weights are unchanged. The custom paged decode uses every pretrained layer's Q/K/V/O projections, RoPE, residuals, norms, MLP and LM head. Native HF prefill computes K/V and copies them into a shared paged pool. The decode path then reads noncontiguous blocks directly and uses online global softmax. This is a reference PyTorch implementation, not vLLM or a fused FlashAttention kernel.

## Run
Python 3.10–3.12 recommended. Install the correct PyTorch build for your OS/GPU (https://pytorch.org/get-started/locally/), then:

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python test_paged.py
python benchmark.py --device cpu --prompt-tokens 16 64 --new-tokens 8 --block-sizes 4 16 --trials 2
```

Use `--device cuda` on Linux NVIDIA GPU or `--device mps` on Apple Silicon. For a fuller run use `--prompt-tokens 128 512 1024 --new-tokens 64 --trials 5`. Reference decode may be very slow at long contexts; start small. `--modes no_cache dynamic static sdpa` skips the reference runtime. For explicit FlashAttention-2, install a compatible flash-attn package on supported CUDA hardware and add `flash` to `--modes`; SDPA alone does not prove a FlashAttention kernel executed. Model download requires internet. Results: raw.csv, environment.json, correctness.json. Measured results are in [REPORT.md](REPORT.md).

The timed region includes prefill, generation, and (for reference paging) pool allocation and copying. This is deliberate end-to-end comparison but not an isolated kernel comparison. Both generation loops suppress EOS until the fixed token budget. Floating-point differences or other generation processors can still cause token mismatches. Teacher-forced logit validation is the primary correctness check. FP16 and FP32 tolerances are explicit in code; investigate any failure, don't silently relax them. Static cache disables auto-compile; add a separate compiled variant later. Peak CUDA allocated tensor bytes excludes reserved allocator memory and non-PyTorch allocations. Paged assigned bytes are logical occupied-block capacity, not total pool memory. No measured memory claims on CPU/MPS.

## Production comparison on separate Linux GPU environment
Install vLLM in its own environment using official installation instructions. Verify flags with `vllm serve --help` and `vllm bench serve --help` (CLI changes across versions). Example recent CLI:

```sh
vllm serve HuggingFaceTB/SmolLM2-135M --dtype float16 --max-model-len 2048 --block-size 16 --disable-prefix-caching
```

In a second terminal:

```sh
vllm bench serve --backend vllm --model HuggingFaceTB/SmolLM2-135M --dataset-name random --random-input-len 512 --random-output-len 128 --num-prompts 64 --max-concurrency 8 --request-rate inf --ignore-eos --save-result --result-filename paged_c8.json
```

Sweep concurrency 1/4/8/16, block size as supported, and prefix caching on/off using identical shared-prefix workload (`--random-prefix-len` where supported). Restart server or explicitly clear prefix cache between cold trials; report warm separately. Compare TTFT, TPOT, output tokens/sec, request throughput and p95 latency. vLLM vs HF is an engine-level comparison, not an isolated paging ablation. Separate prefill and decode, and record actual attention backend selected in startup logs. Use same model revision, dtype, hardware and prompt/token budget.

`run_vllm_bench.sh` automates the server start, health wait, benchmark and result validation on Linux NVIDIA or Apple Silicon (`vllm-metal`). On an 8 GB Mac the default KV cache sizing does not fit; the run in REPORT.md used:

```sh
VLLM_METAL_KV_COMMIT_PROBE=0 KV_CACHE_BYTES=134217728 bash run_vllm_bench.sh
```

## Next implementation milestone
Replace Python block loop and GQA repeat with fused Triton or CUDA block-table-aware attention; test against reference logits and attention tensors. Implement batched multi-request decode, release, prefix sharing and cache metrics. Profile with PyTorch profiler / Nsight Systems. Measure allocation capacity vs a matched contiguous allocator using same workload; test throughput under fixed memory budget. Do not assume a speedup: Python blockwise code likely slower than optimized native attention. Optimize after profiling.

References: https://huggingface.co/docs/transformers/en/kv_cache ; https://arxiv.org/abs/2309.06180 ; https://arxiv.org/abs/2205.14135 ; https://docs.vllm.ai/en/stable/benchmarking/cli/
