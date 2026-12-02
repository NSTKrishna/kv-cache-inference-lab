# Inference-time optimization of SmolLM2 with a paged KV cache and block-aware attention

## Abstract

This lab asks two questions about `HuggingFaceTB/SmolLM2-135M`. First, can a hand-written paged KV cache, which stores keys and values in fixed-size blocks scattered through a shared pool, reproduce the model's outputs exactly? Second, how does it compare in speed with Hugging Face's built-in caches and with vLLM, a production engine built around the same idea (PagedAttention)?

The paged decode reproduced the baseline's greedy output in every timed run, and its logits matched the native model to within 2.3 × 10⁻⁵. It was slower than the native caches, as expected for a Python loop over blocks: 6.0 s against 1.9 s for the dynamic cache at 512 prompt tokens with 32-token blocks. vLLM, serving eight requests at once with native paged-attention kernels, generated 797 output tokens per second. All measurements are from one 8 GB Apple M3 laptop; no NVIDIA GPU run was made.

## 1. Model and hardware

| Item | Value |
|---|---|
| Model | `HuggingFaceTB/SmolLM2-135M`, revision `93efa2f0`, weights unmodified |
| Architecture | 30 decoder layers, 9 query heads, 3 KV heads (grouped-query attention), head size 64 |
| Machine | MacBook Pro, Apple M3 (8 CPU cores, 10 GPU cores), 8 GB memory, macOS 27.2 |
| Sections 3–4 | PyTorch 2.15.0 on the Apple GPU (MPS), float32, transformers 4.56.2 |
| Section 5 | vLLM 0.34.0 (`vllm-metal` Homebrew build, MLX backend), float16 |

## 2. Method

**Baselines.** Hugging Face `generate` with no cache, the dynamic cache, the static cache, and the dynamic cache with the SDPA attention implementation. All use greedy decoding with a fixed output length; EOS is suppressed so every run generates the same number of tokens.

**Paged reference runtime** (`paged_runtime.py`). Prefill runs through the native model, and the resulting per-layer keys and values are copied into a shared pool of fixed-size blocks. Each request has a block table mapping logical positions to physical blocks; blocks are handed out in a deliberately non-contiguous order so the indirection is exercised. Each decode step runs all 30 pretrained layers and attends over the request's blocks one at a time, combining them with an online (running-maximum) softmax so the result equals one softmax over the whole context. Grouped-query attention is handled by repeating each KV head across its three query heads.

**Timing.** Each timed region covers prefill plus generation, and for the paged runtime also pool allocation and copying. Every configuration is warmed up once, and trial order alternates direction between trials. The prompt is a repeated English sentence truncated to the target token count.

**Serving benchmark.** `vllm serve` followed by `vllm bench serve`, driven by `run_vllm_bench.sh`. This is an engine-level comparison: vLLM differs from the reference runtime in precision, batching, kernels and scheduling, so differences cannot be attributed to paging alone.

## 3. Correctness

- **Synthetic test** (`test_paged.py`): the allocator and the grouped-query online attention match dense attention.
- **Teacher-forced logits.** The paged path and the native model are fed the same tokens for four decode steps. This check comes from a shorter run (prompts of 16 and 64 tokens, block sizes 4 and 16):

| Prompt tokens | Block size | Max absolute logit error | Top-1 agreement |
|---:|---:|---:|---:|
| 16 | 4 | 2.3 × 10⁻⁵ | 4 / 4 |
| 16 | 16 | 1.5 × 10⁻⁵ | 4 / 4 |
| 64 | 4 | 2.0 × 10⁻⁵ | 4 / 4 |
| 64 | 16 | 1.9 × 10⁻⁵ | 4 / 4 |

- **Generated tokens.** In all 76 timed runs of Section 4, every mode produced exactly the same 64 tokens as the dynamic-cache baseline.

## 4. Results: single-request latency

64 new tokens per run. Times are medians over 5 trials, with the range in brackets. Speed is 64 divided by the median time.

**128 prompt tokens**

| Mode | Block size | Median time (range) | Output tokens/s |
|---|---:|---|---:|
| No cache | – | 2.89 s (2.81–2.99) | 22.1 |
| Dynamic cache | – | 1.46 s (1.36–1.95) | 43.9 |
| Static cache | – | 1.26 s (1.13–1.46) | 50.7 |
| Dynamic cache + SDPA | – | 0.93 s (0.87–0.96) | 68.9 |
| Paged reference | 4 | 10.16 s (9.88–13.39) | 6.3 |
| Paged reference | 8 | 7.16 s (5.68–8.32) | 8.9 |
| Paged reference | 16 | 3.64 s (3.44–4.82) | 17.6 |
| Paged reference | 32 | 2.47 s (2.22–2.95) | 25.9 |

**512 prompt tokens** (paged rows have 4 trials; the run was stopped during the fifth)

| Mode | Block size | Median time (range) | Output tokens/s |
|---|---:|---|---:|
| No cache | – | 12.96 s (8.40–19.13) | 4.9 |
| Dynamic cache | – | 1.87 s (1.65–4.30) | 34.2 |
| Static cache | – | 1.52 s (1.43–2.48) | 42.2 |
| Dynamic cache + SDPA | – | 1.08 s (0.97–1.78) | 59.3 |
| Paged reference | 4 | 32.87 s (29.49–41.69) | 1.9 |
| Paged reference | 8 | 18.37 s (15.65–25.80) | 3.5 |
| Paged reference | 16 | 9.50 s (8.60–13.28) | 6.7 |
| Paged reference | 32 | 6.02 s (5.03–7.03) | 10.6 |

What the numbers show:

- **Caching matters more as the context grows.** Without a cache, going from 128 to 512 prompt tokens costs 4.5× more time; with the dynamic cache it costs 1.3× more. The dynamic cache is 2.0× faster than no cache at 128 tokens and 6.9× faster at 512.
- **The paged reference is slower than the native caches, and its cost tracks the number of blocks.** Halving the block size roughly doubles the time, because each block is a separate Python iteration with its own GPU calls. At block size 32 it beats the no-cache baseline at both lengths; at block size 4 it is the slowest mode.
- **Memory.** The paged pool holds 46,080 bytes per token in float32 (2 × 30 layers × 3 KV heads × 64 × 4 bytes): 8.8 MB for 192 tokens and 26.5 MB for 576 tokens. The pool was sized exactly to each request, so assigned bytes equal pool bytes. Device peak memory is only measured on CUDA and is not reported here.

Raw data: `results/raw.csv`, `results/environment.json`, `results/correctness.json`.

## 5. Serving benchmark: vLLM PagedAttention

Server and workload:

```sh
vllm serve HuggingFaceTB/SmolLM2-135M --dtype float16 --max-model-len 2048 \
  --block-size 16 --disable-prefix-caching --kv-cache-memory-bytes 134217728
```

64 requests of 512 random input tokens and 128 output tokens each, at most 8 in flight, sent as fast as possible, EOS ignored, after 8 warm-up requests. All 64 completed with no failures in 10.3 s.

| Engine / config | Concurrency | TTFT p50 / p95 | TPOT mean / p95 | Output tok/s | Requests/s | End-to-end p50 / p95 | KV cache use |
|---|---:|---|---|---:|---:|---|---:|
| vLLM paged, block 16, prefix caching off | 8 | 372 / 420 ms | 7.32 / 8.74 ms | 797 | 6.23 | 1,272 / 1,407 ms | 83.5 % |

TTFT is time to first token; TPOT is time per output token after the first.

- **Backend.** The server log reports "Native paged-attention Metal kernels loaded" and a shared cache of 364 blocks of 16 tokens (5,824 tokens, 0.12 GiB). Eight requests of 640 tokens need 5,120 tokens, which matches the logged 83.5 % usage with 8 running and none waiting.
- **Against the single-request numbers.** One vLLM request took 1.27 s for 512 input and 128 output tokens while sharing the GPU with seven others. The fastest Hugging Face mode took 1.08 s for 512 input and 64 output tokens alone. Per output token, vLLM spends 7.3 ms with eight streams running, against about 16.9 ms for SDPA and 148 ms for the paged reference at block size 16 (both including prefill). The workloads differ in precision, output length, prompt content and batching, so read this as an engine-level comparison only.
- **How it was run.** `VLLM_METAL_KV_COMMIT_PROBE=0 KV_CACHE_BYTES=134217728 bash run_vllm_bench.sh`. The explicit 128 MB cache and the skipped startup memory check were needed because the default sizing does not fit on an 8 GB machine with other applications open.

Raw data: `results/vllm_metal/paged_c8.json` (per-request latencies), `paged_c8.txt`, `server.log`.

Not yet run: prefix caching on, other concurrency levels, and the Linux NVIDIA build of vLLM.

## 6. Original optimization and ablation

Not implemented yet. The hypothesis is that a fused block-aware grouped-query decode, which reads the block table inside one kernel, would remove the per-block Python and launch overhead that dominates Section 4. The block-size trend there supports this: time scales with the number of blocks, not with the amount of data.

## 7. Limitations

- **Hardware.** Everything ran on one 8 GB Apple M3 laptop under memory pressure. The vLLM numbers come from the Apple Silicon build, not the Linux NVIDIA engine.
- **Incomplete sweep.** The planned 1,024-token prompt length was not run, and the 512-token paged rows have 4 trials instead of 5.
- **Noise.** Some ranges are wide (no cache at 512 tokens spans 8.4–19.1 s). The vLLM result is a single run.
- **Correctness coverage.** The teacher-forced logit check covers prompts of 16 and 64 tokens only; longer prompts are covered by exact token match alone.
- **Reference runtime.** It is not fused, handles one request at a time, copies a contiguous native cache during prefill, and preallocates its pool. Block attention computes in float32.
- **Precision mismatch.** The single-request runs are float32 and the vLLM run is float16.
- **No FlashAttention run.** It needs CUDA hardware.

## 8. References

- Hugging Face model: https://huggingface.co/HuggingFaceTB/SmolLM2-135M
- KV cache strategies: https://huggingface.co/docs/transformers/en/kv_cache
- Kwon et al., PagedAttention: https://arxiv.org/abs/2309.06180
- Dao et al., FlashAttention: https://arxiv.org/abs/2205.14135
- vLLM benchmarking: https://docs.vllm.ai/en/stable/benchmarking/cli/
