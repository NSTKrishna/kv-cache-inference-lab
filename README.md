# KV Cache Inference Lab

How much faster does a language model generate text when it reuses its KV cache? This notebook measures it. It runs the same greedy generation with the cache on and with it off, and compares the two.

**Visual report:** https://nstkrishna.github.io/kv-cache-inference-lab/

## Results

Model `HuggingFaceTB/SmolLM2-135M`, Apple GPU (MPS), float32, 3 trials per setting. Times are medians and include prefill and generation.

| Prompt tokens | New tokens | No cache | KV cache | Speedup |
|---:|---:|---:|---:|---:|
| 16 | 32 | 1.05 s | 0.52 s | 2.01× |
| 32 | 16 | 0.57 s | 0.35 s | 1.63× |
| 32 | 32 | 0.81 s | 0.51 s | 1.57× |
| 32 | 64 | 1.67 s | 0.96 s | 1.75× |
| 64 | 32 | 0.84 s | 0.48 s | 1.76× |
| 128 | 32 | 1.10 s | 0.51 s | 2.15× |

- The median speedup is **1.75×** (range 1.57–2.15×).
- All 18 cached/uncached pairs produced **identical** greedy output.
- The cache grows by **46,080 bytes per token**. That is 2 (K and V) × 30 layers × 3 KV heads × 64 head dim × 4 bytes, and the measured growth matches the formula exactly.

| Latency vs output length | Latency vs prompt length |
|---|---|
| ![Latency vs new tokens](kv_cache_results/output_length.png) | ![Latency vs prompt tokens](kv_cache_results/prompt_length.png) |

### Why the speedup is modest

SmolLM2-135M is tiny, and at these lengths the GPU handles many tokens about as fast as one. Each step's fixed overhead (kernel launches, Python) dominates, and both modes pay it equally. Larger models and longer sequences make the recomputation cost dominant, and the cache matters far more. Try `HuggingFaceTB/SmolLM2-1.7B` on a large GPU for that.

### Caveats

- The `prompt=16, new=32` uncached run (1.05 s) was slower than `prompt=32` (0.81 s). It was the first condition after warm-up, so the GPU was likely still warming up. Use 5+ trials for a final report.
- Peak memory is only measured on CUDA, so there is no memory chart for this MPS run.

## Repository contents

| Path | What it is |
|---|---|
| `kv_cache_experiment.ipynb` | The experiment, with outputs from this run |
| `kv_cache_results/` | `raw_results.csv` (all 36 runs), `summary.csv`, `speedup.csv`, `environment.json`, charts |
| `docs/index.html` | The visual report (served by GitHub Pages) |
| `open_llm_inference_lab/` | Follow-up lab: a hand-written paged KV cache and a vLLM PagedAttention serving benchmark. Results are in [REPORT.md](open_llm_inference_lab/REPORT.md) |

## Run it yourself

```bash
python -m venv .venv && source .venv/bin/activate
pip install "transformers==4.56.2" torch pandas matplotlib jupyter
jupyter nbconvert --to notebook --execute --inplace kv_cache_experiment.ipynb
```

You can also open the notebook in [Colab](https://colab.research.google.com/) and run the cells in order.

References: [Hugging Face cache explanation](https://huggingface.co/docs/transformers/main/cache_explanation) · [KV cache strategies](https://huggingface.co/docs/transformers/en/kv_cache) · [SmolLM2 model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M)
