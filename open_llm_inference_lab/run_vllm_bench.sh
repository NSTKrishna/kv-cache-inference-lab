#!/usr/bin/env bash
# Cross-platform vLLM PagedAttention serving benchmark.
# Supports Linux/NVIDIA and macOS/Apple Silicon.
#
# Usage:
#   bash run_vllm_bench.sh
#   CONCURRENCY="1 4 8 16" bash run_vllm_bench.sh

set -euo pipefail

MODEL=${MODEL:-HuggingFaceTB/SmolLM2-135M}
PORT=${PORT:-8000}
CONCURRENCY=${CONCURRENCY:-8}
NUM_PROMPTS=${NUM_PROMPTS:-64}
NUM_WARMUPS=${NUM_WARMUPS:-8}
STARTUP_TIMEOUT=${STARTUP_TIMEOUT:-600}

# --------------------------------------------------
# Hardware detection
# --------------------------------------------------

OS=$(uname -s)
ARCH=$(uname -m)

if [[ "$OS" == "Darwin" && "$ARCH" == "arm64" ]]; then
    PLATFORM="metal"
    OUT=${OUT:-results/vllm_metal}
elif command -v nvidia-smi >/dev/null 2>&1; then
    PLATFORM="cuda"
    OUT=${OUT:-results/vllm}
else
    echo "Unsupported hardware platform: $OS $ARCH"
    exit 1
fi

mkdir -p "$OUT"

echo "Platform:    $PLATFORM"
echo "Model:       $MODEL"
echo "Concurrency: $CONCURRENCY"
echo "Results:     $OUT"

# --------------------------------------------------
# Environment and hardware logging
# --------------------------------------------------

if ! command -v vllm >/dev/null 2>&1; then
    echo "Error: vLLM is not installed or not in PATH."
    exit 1
fi

if [[ "$PLATFORM" == "cuda" ]]; then
    nvidia-smi \
        --query-gpu=name,memory.total,driver_version \
        --format=csv > "$OUT/gpu.csv"
else
    # Drop serial number and hardware UUIDs so results are safe to publish.
    system_profiler SPHardwareDataType SPDisplaysDataType \
        | grep -viE "serial|uuid|udid" > "$OUT/hardware.txt"

    sysctl hw.memsize > "$OUT/memory.txt"
    sw_vers > "$OUT/macos_version.txt"
fi

vllm --version > "$OUT/vllm_version.txt" 2>&1

# --------------------------------------------------
# Server configuration
# --------------------------------------------------

SERVER_ARGS=(
    "$MODEL"
    --dtype float16
    --max-model-len 2048
    --block-size 16
    --disable-prefix-caching
    --gpu-memory-utilization "${GPU_MEM_UTIL:-0.5}"
    --host 127.0.0.1
    --port "$PORT"
)

# Optional explicit KV cache budget.
if [[ -n "${KV_CACHE_BYTES:-}" ]]; then
    SERVER_ARGS+=(
        --kv-cache-memory-bytes "$KV_CACHE_BYTES"
    )
fi

# Prevent accidentally benchmarking an existing server.
if curl -sf --max-time 2 \
    "http://127.0.0.1:$PORT/health" >/dev/null; then
    echo "Error: A server is already running on port $PORT."
    exit 1
fi

# --------------------------------------------------
# Start vLLM server
# --------------------------------------------------

echo "Starting vLLM on $PLATFORM..."

vllm serve "${SERVER_ARGS[@]}" \
    > "$OUT/server.log" 2>&1 &

SERVER=$!

cleanup() {
    echo "Stopping vLLM server..."
    kill "$SERVER" 2>/dev/null || true
    wait "$SERVER" 2>/dev/null || true
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# --------------------------------------------------
# Wait for server initialization
# --------------------------------------------------

echo "Waiting for server..."
echo "Server log: $OUT/server.log"

START=$SECONDS

until curl -sf --max-time 3 \
    "http://127.0.0.1:$PORT/health" >/dev/null; do

    if ! kill -0 "$SERVER" 2>/dev/null; then
        echo "Server failed to start:"
        tail -60 "$OUT/server.log"
        exit 1
    fi

    if (( SECONDS - START >= STARTUP_TIMEOUT )); then
        echo "Server startup timed out."
        tail -60 "$OUT/server.log"
        exit 1
    fi

    sleep 3
done

echo "Server is ready."

# --------------------------------------------------
# Run serving benchmarks
# --------------------------------------------------

for c in $CONCURRENCY; do
    echo "========================================"
    echo "Benchmarking concurrency=$c"
    echo "========================================"

    # Avoid accidentally validating an old result.
    rm -f "$OUT/paged_c$c.json"

    vllm bench serve \
        --backend vllm \
        --model "$MODEL" \
        --base-url "http://127.0.0.1:$PORT" \
        --dataset-name random \
        --random-input-len 512 \
        --random-output-len 128 \
        --num-prompts "$NUM_PROMPTS" \
        --max-concurrency "$c" \
        --request-rate inf \
        --ignore-eos \
        --num-warmups "$NUM_WARMUPS" \
        --percentile-metrics ttft,tpot,itl,e2el \
        --metric-percentiles 50,95,99 \
        --save-result \
        --result-dir "$OUT" \
        --result-filename "paged_c$c.json" \
        | tee "$OUT/paged_c$c.txt"
done

# --------------------------------------------------
# Validate and summarize benchmark results
# --------------------------------------------------

python3 - "$OUT" "$NUM_PROMPTS" "$CONCURRENCY" <<'EOF'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
expected = int(sys.argv[2])
concurrencies = sys.argv[3].split()

print("\n========== BENCHMARK SUMMARY ==========\n")

for c in concurrencies:
    f = out / f"paged_c{c}.json"

    if not f.exists():
        raise RuntimeError(f"Missing result: {f}")

    with f.open() as fp:
        r = json.load(fp)

    completed = r["completed"]
    failed = r.get("failed", expected - completed)

    print(f"Concurrency:       {c}")
    print(f"Completed:         {completed}/{expected}")
    print(f"Failed:            {failed}")
    print(f"Output throughput: {r['output_throughput']:.2f} tok/s")
    print(f"Request throughput:{r['request_throughput']:.2f} req/s")
    print(f"Median TTFT:       {r['median_ttft_ms']:.2f} ms")
    print(f"Mean TPOT:         {r['mean_tpot_ms']:.2f} ms")
    print()

    if completed != expected or failed != 0:
        raise RuntimeError(f"{f}: not all requests completed")

    if r["output_throughput"] <= 0:
        raise RuntimeError(f"{f}: invalid throughput")

print("All benchmarks completed successfully.")
EOF

# --------------------------------------------------
# Identify attention backend
# --------------------------------------------------

echo "========== ATTENTION BACKEND =========="

grep -iE \
    "attention backend|Using .* backend|metal|paged|KV cache" \
    "$OUT/server.log" | tail -30 || true

echo "Results saved to: $OUT"