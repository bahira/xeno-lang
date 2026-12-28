#!/usr/bin/env bash
# Universal DGX Spark (GB10 aarch64 / sm_121) & Google Colab T4 (x86_64 / sm_75)
# verification suite for:
#   1. bahira/xeno-lang (main): verify_suite.py, test_blood_synergies.py, CUDA codegen & reduce2pass
#   2. bahira/xeno-osfs (main): test_xvm_v6_hardening.c (--wrap=malloc), xvm_v6_dgx_spark.cu
#   3. bahira/xeno-video (main): test_lazarus_hardening.c (--wrap=malloc), test_lazarus.c
#   4. bahira/TensorFold (main, override with --tf-branch): zig fmt, test-model-check-host, test-prop-host
#      (+ optional -Dgpu=spark server build on sm_121 DGX Spark only)
set -euo pipefail

WORKDIR="/tmp/xeno_hw_verify"
LOCAL_ROOT=""
CPU_ONLY=0
SKIP_ZIG=0
BUILD_SPARK_SERVER=0
TF_BRANCH="main"
RECEIPT_PATH="/tmp/xeno_hw_verify_receipt.json"

while [ $# -gt 0 ]; do
    case "$1" in
        --workdir) WORKDIR="$2"; shift 2 ;;
        --local-root) LOCAL_ROOT="$2"; shift 2 ;;
        --cpu-only) CPU_ONLY=1; shift ;;
        --skip-zig) SKIP_ZIG=1; shift ;;
        --build-spark-server) BUILD_SPARK_SERVER=1; shift ;;
        --tf-branch) TF_BRANCH="$2"; shift 2 ;;
        --receipt) RECEIPT_PATH="$2"; shift 2 ;;
        -h|--help)
            sed -n '2,9p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 2
            ;;
    esac
done

# Ensure CUDA toolchain is discoverable on DGX Spark login shells.
if ! command -v nvcc >/dev/null 2>&1; then
    for d in /usr/local/cuda/bin /usr/local/cuda-13/bin /usr/local/cuda-13.0/bin /usr/local/cuda-12/bin; do
        if [ -x "$d/nvcc" ]; then
            export PATH="$d:$PATH"
            break
        fi
    done
fi

HOST_ARCH="$(uname -m)"
HOST_OS="$(uname -sr)"
GPU_NAME="none"
GPU_CC=""
CUDA_VER="none"

if [ "$CPU_ONLY" -eq 0 ] && command -v nvidia-smi >/dev/null 2>&1; then
    GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 || echo none)"
    GPU_CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '. ' || echo "")"
fi
if [ "$CPU_ONLY" -eq 0 ] && command -v nvcc >/dev/null 2>&1; then
    CUDA_VER="$(nvcc --version | sed -n 's/.*release \([0-9.]*\).*/\1/p' | head -n1 || echo unknown)"
fi

if [ "$CPU_ONLY" -eq 0 ] && { [ -z "$GPU_CC" ] || ! command -v nvcc >/dev/null 2>&1; }; then
    echo "NOTE: No GPU or nvcc detected; falling back to --cpu-only mode."
    CPU_ONLY=1
fi

echo "=== XENO + TensorFold Hardware Verification Suite ==="
echo "Host: $HOST_ARCH | $HOST_OS | GPU: $GPU_NAME (cc=${GPU_CC:-none}) | CUDA: $CUDA_VER | cpu_only=$CPU_ONLY"

mkdir -p "$WORKDIR"
if [ -n "$LOCAL_ROOT" ]; then
    XL_DIR="$LOCAL_ROOT/xeno-lang"
    OSFS_DIR="$LOCAL_ROOT/xeno-osfs"
    VID_DIR="$LOCAL_ROOT/xeno-video"
    TF_DIR="$LOCAL_ROOT/TensorFold"
else
    clone_repo() {
        local repo="$1" branch="$2" dest="$3"
        if [ ! -d "$dest/.git" ]; then
            git clone --depth 1 --branch "$branch" "https://github.com/$repo.git" "$dest"
        fi
    }
    clone_repo "bahira/xeno-lang" "main" "$WORKDIR/xeno-lang"
    clone_repo "bahira/xeno-osfs" "main" "$WORKDIR/xeno-osfs"
    clone_repo "bahira/xeno-video" "main" "$WORKDIR/xeno-video"
    if [ "$SKIP_ZIG" -eq 0 ]; then
        clone_repo "bahira/TensorFold" "$TF_BRANCH" "$WORKDIR/TensorFold"
    fi
    XL_DIR="$WORKDIR/xeno-lang"
    OSFS_DIR="$WORKDIR/xeno-osfs"
    VID_DIR="$WORKDIR/xeno-video"
    TF_DIR="$WORKDIR/TensorFold"
fi

XL_SHA="$(git -C "$XL_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)"
OSFS_SHA="$(git -C "$OSFS_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)"
VID_SHA="$(git -C "$VID_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)"
TF_SHA="skipped"
if [ "$SKIP_ZIG" -eq 0 ] && [ -d "$TF_DIR/.git" ]; then
    TF_SHA="$(git -C "$TF_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)"
fi

XL_HOST_STATUS="FAIL"
XL_CUDA_STATUS="SKIPPED"
OSFS_HOST_STATUS="FAIL"
OSFS_CUDA_STATUS="SKIPPED"
VID_HOST_STATUS="FAIL"
TF_ZIG_STATUS="SKIPPED"
TF_SPARK_BUILD_STATUS="SKIPPED"

echo "--- [1/4] bahira/xeno-lang ($XL_SHA) ---"
(
    cd "$XL_DIR"
    mkdir -p /tmp/xl_hw_out
    python3 tools/verify_suite.py --emit-receipt /tmp/xl_hw_out/blood_synergies_receipt.json >/dev/null
    python3 tests/test_blood_synergies.py
)
XL_HOST_STATUS="PASS"

if [ "$CPU_ONLY" -eq 0 ]; then
    XL_ARCH="native"
    if [ "$GPU_CC" = "75" ]; then
        XL_ARCH="sm_75"
    elif [ "$GPU_CC" = "121" ]; then
        XL_ARCH="native"
    fi
    echo "  -> running xeno-lang CUDA verify (--arch $XL_ARCH)"
    (
        cd "$XL_DIR"
        python3 notebooks/t4_gpu_verify.py --arch "$XL_ARCH" --out /tmp/xl_hw_out
        if [ "$XL_ARCH" = "native" ]; then
            nvcc -O3 -std=c++17 -arch=native tools/reduce2pass.cu -o /tmp/xl_reduce2pass
        else
            nvcc -O3 -std=c++17 -arch="$XL_ARCH" tools/reduce2pass.cu -o /tmp/xl_reduce2pass
        fi
        /tmp/xl_reduce2pass
    )
    XL_CUDA_STATUS="PASS"
fi

echo "--- [2/4] bahira/xeno-osfs ($OSFS_SHA) ---"
TD_OSFS="$(mktemp -d)"
gcc -std=c99 -O3 -Wall -Wextra -Werror -DXVM_TEST_WRAP_ALLOC \
    -Wl,--wrap=malloc -Wl,--wrap=calloc -Wl,--wrap=realloc \
    -I "$OSFS_DIR/osfs/vm" "$OSFS_DIR/tests/test_xvm_v6_hardening.c" \
    -o "$TD_OSFS/test_xvm_v6_hardening" -lm
(cd "$TD_OSFS" && "$TD_OSFS/test_xvm_v6_hardening" --receipt /tmp/xvm_v6_hardening_hw_receipt.json)
rm -rf "$TD_OSFS"
OSFS_HOST_STATUS="PASS"

if [ "$CPU_ONLY" -eq 0 ]; then
    echo "  -> running xeno-osfs CUDA suite (cc=$GPU_CC)"
    BIN_OSFS="/tmp/xvm_v6_cuda_hw"
    if [ "$GPU_CC" = "75" ]; then
        nvcc -O3 -std=c++17 -arch=sm_75 -Xcompiler -Wall,-Wextra \
            "$OSFS_DIR/cuda/xvm_v6_dgx_spark.cu" -o "$BIN_OSFS"
    elif nvcc -O3 -std=c++17 -arch=native -Xcompiler -Wall,-Wextra \
            "$OSFS_DIR/cuda/xvm_v6_dgx_spark.cu" -o "$BIN_OSFS" 2>/dev/null; then
        true
    elif [ -n "$GPU_CC" ]; then
        nvcc -O3 -std=c++17 -arch="sm_${GPU_CC}" -Xcompiler -Wall,-Wextra \
            "$OSFS_DIR/cuda/xvm_v6_dgx_spark.cu" -o "$BIN_OSFS"
    fi
    "$BIN_OSFS"
    OSFS_CUDA_STATUS="PASS"
fi

echo "--- [3/4] bahira/xeno-video ($VID_SHA) ---"
TD_VID="$(mktemp -d)"
gcc -std=c99 -O3 -Wall -Wextra -Werror -DXVL_TEST_WRAP_ALLOC \
    -Wl,--wrap=malloc -Wl,--wrap=calloc -Wl,--wrap=realloc \
    "$VID_DIR/video/test_lazarus_hardening.c" -o "$TD_VID/test_lazarus_hardening"
"$TD_VID/test_lazarus_hardening" --receipt /tmp/lazarus_hardening_hw_receipt.json
gcc -std=c99 -O3 -Wall -Wextra -Werror "$VID_DIR/video/test_lazarus.c" -o "$TD_VID/test_lazarus"
"$TD_VID/test_lazarus"
rm -rf "$TD_VID"
VID_HOST_STATUS="PASS"

echo "--- [4/4] bahira/TensorFold ($TF_SHA) ---"
if [ "$SKIP_ZIG" -eq 0 ] && [ -d "$TF_DIR" ]; then
    ZIG_BIN=""
    if command -v zig >/dev/null 2>&1 && [ "$(zig version)" = "0.17.0" ]; then
        ZIG_BIN="$(command -v zig)"
    elif [ -x /tmp/zig-0.17.0/zig ] && [ "$(/tmp/zig-0.17.0/zig version)" = "0.17.0" ]; then
        ZIG_BIN="/tmp/zig-0.17.0/zig"
    else
        case "$HOST_ARCH" in
            x86_64)
                ZIG_URL="https://ziglang.org/download/0.17.0/zig-x86_64-linux-0.17.0.tar.xz"
                ZIG_SHA="1cbe9df9f27e6b78d14ccbca43b6703a404ef79ef1c463de901d7f088d4e2026"
                ;;
            aarch64|arm64)
                ZIG_URL="https://ziglang.org/download/0.17.0/zig-aarch64-linux-0.17.0.tar.xz"
                ZIG_SHA="9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8"
                ;;
            *)
                echo "Unsupported host arch for Zig 0.17.0 auto-install: $HOST_ARCH" >&2
                exit 1
                ;;
        esac
        echo "  -> downloading Zig 0.17.0 ($HOST_ARCH) with SHA-256 verification"
        curl -fsSL "$ZIG_URL" -o /tmp/zig-0.17.0.tar.xz
        echo "$ZIG_SHA  /tmp/zig-0.17.0.tar.xz" | sha256sum -c -
        rm -rf /tmp/zig-0.17.0 && mkdir -p /tmp/zig-0.17.0
        tar -xJf /tmp/zig-0.17.0.tar.xz -C /tmp/zig-0.17.0 --strip-components=1
        rm -f /tmp/zig-0.17.0.tar.xz
        ZIG_BIN="/tmp/zig-0.17.0/zig"
    fi
    (
        cd "$TF_DIR"
        "$ZIG_BIN" fmt --check build.zig zig
        "$ZIG_BIN" build test-model-check-host
        "$ZIG_BIN" build test-prop-host
    )
    TF_ZIG_STATUS="PASS"

    if [ "$BUILD_SPARK_SERVER" -eq 1 ]; then
        if [ "$CPU_ONLY" -eq 0 ] && [ "$GPU_CC" = "121" ]; then
            (
                cd "$TF_DIR"
                "$ZIG_BIN" build -Dgpu=spark -Dnvcc="$(command -v nvcc)"
            )
            TF_SPARK_BUILD_STATUS="PASS"
        else
            echo "  -> skipping -Dgpu=spark build (requires sm_121 DGX Spark; got cc=${GPU_CC:-none})"
            TF_SPARK_BUILD_STATUS="SKIPPED_NOT_SM121"
        fi
    fi
fi

mkdir -p "$(dirname "$RECEIPT_PATH")"
python3 - <<PY
import datetime, hashlib, json
receipt = {
    "suite": "xeno-tensorfold-spark-t4-hardware-verify",
    "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "host": {
        "arch": "$HOST_ARCH",
        "os": "$HOST_OS",
        "gpu": "$GPU_NAME",
        "compute_cap": "$GPU_CC",
        "cuda_version": "$CUDA_VER",
        "cpu_only": bool($CPU_ONLY),
    },
    "commits": {
        "xeno-lang": "$XL_SHA",
        "xeno-osfs": "$OSFS_SHA",
        "xeno-video": "$VID_SHA",
        "TensorFold": "$TF_SHA",
    },
    "results": {
        "xeno_lang_host": "$XL_HOST_STATUS",
        "xeno_lang_cuda": "$XL_CUDA_STATUS",
        "xeno_osfs_host": "$OSFS_HOST_STATUS",
        "xeno_osfs_cuda": "$OSFS_CUDA_STATUS",
        "xeno_video_host": "$VID_HOST_STATUS",
        "tensorfold_zig_host": "$TF_ZIG_STATUS",
        "tensorfold_spark_server_build": "$TF_SPARK_BUILD_STATUS",
    },
}
canonical = json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode("utf-8")
receipt["receipt_sha256"] = hashlib.sha256(canonical).hexdigest()
with open("$RECEIPT_PATH", "w", encoding="utf-8") as fh:
    json.dump(receipt, fh, indent=2)
    fh.write("\n")
print(json.dumps(receipt, indent=2))
PY
