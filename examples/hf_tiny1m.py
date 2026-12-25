#!/usr/bin/env python3
"""Import and run shibatch/tiny1m through XL; compare every output logit to PyTorch."""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import xlc  # noqa: E402

REPO_ID = "shibatch/tiny1m"
REVISION = "fdacad8ff9dc27bd72c77d3684075a494be1ba11"
SEQ, D, HEADS, HD, FF, VOCAB, LAYERS = 256, 128, 2, 64, 352, 512, 4
EMB = VOCAB * D
BASE = EMB
LAYER_W = 2 * D + 4 * D * D + 2 * FF * D + D * FF
NORM = BASE + LAYERS * LAYER_W
LM = NORM + D
WT = LM + VOCAB * D
FLOAT_P = ctypes.POINTER(ctypes.c_float)


def download_checkpoint(cache_dir: Path) -> tuple[Path, Path, Path]:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise SystemExit("Install optional dependencies: pip install 'xl-lang[huggingface]'") from exc
    config_path = Path(hf_hub_download(REPO_ID, "hf/config.json", revision=REVISION, cache_dir=cache_dir))
    weights_path = Path(hf_hub_download(REPO_ID, "hf/model.safetensors", revision=REVISION, cache_dir=cache_dir))
    tokenizer_path = Path(hf_hub_download(REPO_ID, "hf/tokenizer.model", revision=REVISION, cache_dir=cache_dir))
    return config_path, weights_path, tokenizer_path


def import_weights(weights_path: Path) -> np.ndarray:
    """Map the checkpoint's canonical Llama state-dict names to XL's flat row-major ABI."""
    try:
        from safetensors.numpy import load_file
    except ImportError as exc:
        raise SystemExit("Install optional dependencies: pip install 'xl-lang[huggingface]'") from exc
    state = load_file(str(weights_path))
    expected = {"model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"}
    for i in range(LAYERS):
        p = f"model.layers.{i}."
        expected.update({
            p + "input_layernorm.weight",
            p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight",
            p + "self_attn.v_proj.weight", p + "self_attn.o_proj.weight",
            p + "post_attention_layernorm.weight",
            p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight",
            p + "mlp.down_proj.weight",
        })
    missing = sorted(expected - set(state))
    unexpected = sorted(set(state) - expected)
    if missing or unexpected:
        raise ValueError(f"checkpoint tensor keys mismatch; missing={missing}, unexpected={unexpected}")

    pieces: list[np.ndarray] = []
    def add(name: str, shape: tuple[int, ...]) -> None:
        arr = np.asarray(state[name], dtype=np.float32)
        if arr.shape != shape:
            raise ValueError(f"{name}: expected shape {shape}, got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError(f"{name}: non-finite checkpoint values")
        pieces.append(np.ascontiguousarray(arr).reshape(-1))

    add("model.embed_tokens.weight", (VOCAB, D))
    for i in range(LAYERS):
        p = f"model.layers.{i}."
        add(p + "input_layernorm.weight", (D,))
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            add(p + f"self_attn.{name}.weight", (D, D))
        add(p + "post_attention_layernorm.weight", (D,))
        add(p + "mlp.gate_proj.weight", (FF, D))
        add(p + "mlp.up_proj.weight", (FF, D))
        add(p + "mlp.down_proj.weight", (D, FF))
    add("model.norm.weight", (D,))
    add("lm_head.weight", (VOCAB, D))
    flat = np.ascontiguousarray(np.concatenate(pieces), dtype=np.float32)
    if flat.size != WT:
        raise AssertionError(f"internal layout mismatch: {flat.size} != {WT}")
    return flat


class SentencePieceTokenizer:
    """The checkpoint's native 512-token SentencePiece model, including Llama BOS semantics."""
    def __init__(self, model_file: Path):
        try:
            import sentencepiece as spm
        except ImportError as exc:
            raise SystemExit("Install optional dependencies: pip install 'xl-lang[huggingface]'") from exc
        self.processor = spm.SentencePieceProcessor(model_file=str(model_file))

    def encode(self, text: str) -> list[int]:
        return list(self.processor.encode(text, out_type=int, add_bos=True, add_eos=False))

    def decode(self, ids: list[int]) -> str:
        return self.processor.decode(ids)


def build_decoder(tmp: str):
    source = ROOT / "examples" / "llama_tiny1m.xl"
    generated, manifest = xlc.compile_source(source.read_text(encoding="utf-8"))
    if [fn["name"] for fn in manifest] != ["forward"]:
        raise RuntimeError(f"unexpected XL export manifest: {manifest}")
    c_path = os.path.join(tmp, "llama_tiny1m.c")
    lib_path = os.path.join(tmp, "llama_tiny1m.dll" if os.name == "nt" else "libllama_tiny1m.so")
    Path(c_path).write_text(generated, encoding="utf-8")
    command = ["gcc", *xlc.default_c_flags(fast_math=False), "-std=c11", "-shared", "-fPIC", "-I",
               str(ROOT / "runtime"), c_path, "-lm", "-o", lib_path]
    built = subprocess.run(command, capture_output=True, text=True)
    if built.returncode:
        raise RuntimeError(built.stderr)
    library = ctypes.CDLL(lib_path)
    forward = library.xl_forward
    forward.argtypes = [FLOAT_P, ctypes.POINTER(ctypes.c_size_t), ctypes.c_size_t, FLOAT_P]
    forward.restype = None
    return library, forward


def xl_logits(forward, weights: np.ndarray, token_ids: list[int]) -> np.ndarray:
    if not token_ids or len(token_ids) > SEQ:
        raise ValueError(f"prompt length must be in 1..{SEQ}")
    tokens = np.zeros(SEQ, dtype=np.uintp)
    tokens[:len(token_ids)] = token_ids
    logits = np.zeros(VOCAB, dtype=np.float32)
    forward(logits.ctypes.data_as(FLOAT_P),
            tokens.ctypes.data_as(ctypes.POINTER(ctypes.c_size_t)),
            len(token_ids), weights.ctypes.data_as(FLOAT_P))
    return logits


def torch_reference(token_ids: list[int], revision: str):
    import torch
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        REPO_ID, subfolder="hf", revision=revision, torch_dtype=torch.float32,
    )
    model.eval()
    ids = torch.tensor([token_ids], dtype=torch.long)
    with torch.inference_mode():
        logits = model(input_ids=ids, use_cache=False).logits[0, -1].cpu().numpy()
    return logits


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", default="Tom and Jerry are ", help="text prompt (SentencePiece + BOS)")
    parser.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache" / "xeno-hf")
    parser.add_argument("--save-weights", type=Path, help="also save imported flat float32 weights as .npy")
    parser.add_argument("--no-torch", action="store_true", help="run XL only; skip PyTorch parity")
    parser.add_argument("--atol", type=float, default=3e-3)
    parser.add_argument("--rtol", type=float, default=3e-3)
    args = parser.parse_args()

    config_path, checkpoint_path, tokenizer_path = download_checkpoint(args.cache_dir)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    expected_config = {
        "model_type": "llama", "hidden_size": D, "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS, "num_key_value_heads": HEADS,
        "head_dim": HD, "intermediate_size": FF, "vocab_size": VOCAB,
        "max_position_embeddings": SEQ, "rms_norm_eps": 1e-6,
    }
    for key, expected in expected_config.items():
        if config.get(key) != expected:
            raise ValueError(f"unsupported checkpoint config {key}: {config.get(key)!r} != {expected!r}")
    weights = import_weights(checkpoint_path)
    if args.save_weights:
        args.save_weights.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.save_weights, weights)
    tokenizer = SentencePieceTokenizer(tokenizer_path)
    ids = tokenizer.encode(args.prompt)
    if len(ids) > SEQ:
        raise SystemExit(f"tokenized prompt has {len(ids)} tokens; model context is {SEQ}")
    print(f"checkpoint={REPO_ID}@{REVISION}")
    print(f"tensor_count={weights.size} | prompt_tokens={ids}")
    print(f"decoded_prompt={tokenizer.decode(ids)!r}")

    with tempfile.TemporaryDirectory(prefix="xl-hf-tiny1m-") as tmp:
        _library, forward = build_decoder(tmp)
        actual = xl_logits(forward, weights, ids)
    print(f"XL logits: shape={actual.shape}, finite={bool(np.isfinite(actual).all())}, argmax={int(actual.argmax())}")
    if not np.isfinite(actual).all():
        raise RuntimeError("XL produced non-finite logits")
    if not args.no_torch:
        expected = torch_reference(ids, REVISION)
        delta = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
        max_abs = float(delta.max())
        max_rel = float((delta / np.maximum(np.abs(expected), 1e-8)).max())
        cosine = float(np.dot(actual, expected) / (np.linalg.norm(actual) * np.linalg.norm(expected) + 1e-30))
        print(f"PyTorch parity: max_abs={max_abs:.6g}, max_rel={max_rel:.6g}, cosine={cosine:.9f}")
        print(f"argmax: XL={int(actual.argmax())}, PyTorch={int(expected.argmax())}")
        np.testing.assert_allclose(actual, expected, atol=args.atol, rtol=args.rtol)
        if int(actual.argmax()) != int(expected.argmax()):
            raise AssertionError("XL and PyTorch next-token IDs differ")
        print("PARITY PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
