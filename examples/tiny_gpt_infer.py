#!/usr/bin/env python3
"""Compile the XL tiny GPT and run greedy autoregressive inference with a KV cache."""
from __future__ import annotations

import argparse
import ctypes
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import xlc  # noqa: E402

SEQ, D, FF, VOCAB, LAYERS = 8, 32, 64, 32, 2
EMB = VOCAB * D
POS = EMB
BASE = POS + SEQ * D
LAYER_W = D + 4 * D * D + D + 2 * D * FF + FF * D
NORM = BASE + LAYERS * LAYER_W
LM = NORM + D
WT = LM + VOCAB * D
FLOAT_P = ctypes.POINTER(ctypes.c_float)


def default_weights() -> np.ndarray:
    i = np.arange(WT, dtype=np.float32)
    return np.ascontiguousarray(np.sin(i * np.float32(0.017)) * np.float32(0.3))


def load_weights(path: str | None) -> np.ndarray:
    if path is None:
        return default_weights()
    weights = np.asarray(np.load(path), dtype=np.float32).reshape(-1)
    if weights.size != WT:
        raise SystemExit(f"expected {WT} float32 weights, got {weights.size}")
    return np.ascontiguousarray(weights)


def build_decoder(tmp: str):
    source = os.path.join(ROOT, "examples", "tiny_gpt.xl")
    with open(source, encoding="utf-8") as fh:
        generated, manifest = xlc.compile_source(fh.read())
    if [fn["name"] for fn in manifest] != ["forward", "decode"]:
        raise RuntimeError("unexpected XL export manifest")
    c_path = os.path.join(tmp, "tiny_gpt.c")
    lib_path = os.path.join(tmp, "tiny_gpt.dll" if os.name == "nt" else "libtiny_gpt.so")
    with open(c_path, "w", encoding="utf-8") as fh:
        fh.write(generated)
    c_flags = xlc.default_c_flags(fast_math=False)
    command = ["gcc", *c_flags, "-std=c11", "-shared", "-I",
               os.path.join(ROOT, "runtime"), c_path, "-lm", "-o", lib_path]
    if os.name != "nt":
        command.insert(command.index("-shared"), "-fPIC")
    built = subprocess.run(command, capture_output=True, text=True)
    if built.returncode:
        raise RuntimeError(built.stderr)
    library = ctypes.CDLL(lib_path)
    forward = library.xl_forward
    forward.argtypes = [FLOAT_P, ctypes.POINTER(ctypes.c_size_t), ctypes.c_size_t,
                        FLOAT_P, FLOAT_P, FLOAT_P]
    forward.restype = None
    decode = library.xl_decode
    decode.argtypes = [FLOAT_P, ctypes.c_size_t, ctypes.c_size_t,
                       FLOAT_P, FLOAT_P, FLOAT_P]
    decode.restype = None
    return library, forward, decode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", default="1,3,7",
                        help="comma-separated token IDs (each 0..31)")
    parser.add_argument("--steps", type=int, default=5,
                        help="number of greedy tokens to generate")
    parser.add_argument("--weights", help="optional .npy float32 weight vector")
    parser.add_argument("--show-layout", action="store_true",
                        help="print the expected weight-vector layout and exit")
    args = parser.parse_args()

    if args.show_layout:
        print(f"weight_count={WT}")
        print(f"token_embedding=[0:{EMB}]")
        print(f"position_embedding=[{POS}:{BASE}]")
        print(f"transformer_layers=[{BASE}:{NORM}]")
        print(f"final_rms_gamma=[{NORM}:{LM}]")
        print(f"lm_head=[{LM}:{WT}]")
        return 0

    try:
        prompt = [int(part.strip()) for part in args.prompt.split(",") if part.strip()]
    except ValueError as exc:
        raise SystemExit(f"invalid --prompt: {exc}")
    if not prompt or any(token < 0 or token >= VOCAB for token in prompt):
        raise SystemExit(f"prompt must contain token IDs in 0..{VOCAB - 1}")
    if args.steps < 0:
        raise SystemExit("--steps must be non-negative")
    if len(prompt) > SEQ:
        raise SystemExit(f"prompt exceeds the {SEQ}-token context")

    weights = load_weights(args.weights)
    tokens = np.zeros(SEQ, dtype=np.uintp)
    tokens[:len(prompt)] = prompt
    k_cache = np.zeros((LAYERS, SEQ, D), dtype=np.float32)
    v_cache = np.zeros_like(k_cache)
    logits = np.zeros(VOCAB, dtype=np.float32)

    with tempfile.TemporaryDirectory(prefix="xl-tiny-gpt-", ignore_cleanup_errors=True) as tmp:
        _library, forward, decode = build_decoder(tmp)
        forward(logits.ctypes.data_as(FLOAT_P), tokens.ctypes.data_as(ctypes.POINTER(ctypes.c_size_t)),
                len(prompt), weights.ctypes.data_as(FLOAT_P),
                k_cache.ctypes.data_as(FLOAT_P), v_cache.ctypes.data_as(FLOAT_P))

        generated = []
        for _ in range(min(args.steps, SEQ - len(prompt))):
            token = int(np.argmax(logits))
            generated.append(token)
            pos = len(prompt) + len(generated) - 1
            decode(logits.ctypes.data_as(FLOAT_P), token, pos,
                   weights.ctypes.data_as(FLOAT_P),
                   k_cache.ctypes.data_as(FLOAT_P),
                   v_cache.ctypes.data_as(FLOAT_P))

    print("XL tiny GPT — greedy decode with per-layer KV cache")
    print("model: 2 layers | d_model=32 | 2 heads | context=8 | vocab=32")
    print("weights: " + ("synthetic deterministic smoke weights" if args.weights is None else args.weights))
    print("prompt:   " + " ".join(map(str, prompt)))
    print("generated:" + (" " + " ".join(map(str, generated)) if generated else " (none)"))
    print("note: this is an inference/ABI correctness demo, not a pretrained text model.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
