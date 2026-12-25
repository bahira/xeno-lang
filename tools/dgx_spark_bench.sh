#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# nvcc lives in /usr/local/cuda/bin, which is often not on the login PATH on DGX Spark.
if ! command -v nvcc >/dev/null 2>&1; then
    for d in /usr/local/cuda/bin /usr/local/cuda-13/bin /usr/local/cuda-13.0/bin; do
        if [ -x "$d/nvcc" ]; then
            export PATH="$d:$PATH"
            break
        fi
    done
fi

echo "=== DGX Spark CUDA Bench: xeno-lang (XL v1.6.0) ==="
echo "Host: $(uname -m) | $(uname -sr)"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader
fi
nvcc --version | head -n4

echo "[1/3] xlc_gpu.py verify (--arch native)..."
python3 notebooks/t4_gpu_verify.py --arch native --out /tmp/xl_dgx_out

echo "[2/3] tools/reduce2pass.cu..."
nvcc -O3 -std=c++17 -arch=native tools/reduce2pass.cu -o /tmp/xl_reduce2pass
/tmp/xl_reduce2pass

echo "[3/3] Blood-inspired verify_suite + @pure/@soa tests..."
mkdir -p /tmp/xl_dgx_out
python3 tools/verify_suite.py --emit-receipt /tmp/xl_dgx_out/blood_synergies_dgx_receipt.json
python3 tests/test_blood_synergies.py
