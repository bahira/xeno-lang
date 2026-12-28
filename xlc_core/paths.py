"""Runtime/library path discovery and host SIMD flag detection for XL."""
from __future__ import annotations

import os
import platform
import subprocess
import sys
import sysconfig
from pathlib import Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def find_runtime_dir() -> Path:
    """Locate the directory containing xl_runtime.h (checkout or installed wheel)."""
    candidates: list[Path] = [
        _repo_root() / "runtime",
        Path(sysconfig.get_path("data")) / "share" / "xl" / "runtime",
        Path(sys.prefix) / "share" / "xl" / "runtime",
        Path(__file__).resolve().parent / "data" / "runtime",
    ]
    user_data = sysconfig.get_path("data", scheme="posix_user") if os.name != "nt" else None
    if user_data:
        candidates.append(Path(user_data) / "share" / "xl" / "runtime")
    for cand in candidates:
        if (cand / "xl_runtime.h").is_file():
            return cand
    return _repo_root() / "runtime"


def find_lib_dir() -> Path:
    """Locate the directory containing stdlib .xl modules (checkout or installed wheel)."""
    candidates: list[Path] = [
        _repo_root() / "lib",
        Path(sysconfig.get_path("data")) / "share" / "xl" / "lib",
        Path(sys.prefix) / "share" / "xl" / "lib",
        Path(__file__).resolve().parent / "data" / "lib",
    ]
    user_data = sysconfig.get_path("data", scheme="posix_user") if os.name != "nt" else None
    if user_data:
        candidates.append(Path(user_data) / "share" / "xl" / "lib")
    for cand in candidates:
        if cand.is_dir() and any(cand.glob("*.xl")):
            return cand
    return _repo_root() / "lib"


def default_simd_flags() -> list[str]:
    """Return compiler SIMD flags supported by the current host CPU.

    Avoids hardcoding x86 flags on ARM64 or older x86_64 hosts; callers can
    override with `XL_AVX2=1`, `XL_AVX2=0`, or `XL_AVX512=0`.
    """
    env = os.environ.get("XL_AVX2")
    if env == "0":
        return []
    if platform.machine().lower() not in ("x86_64", "amd64", "x64"):
        return []
    if env == "1":
        return ["-mavx2", "-mfma"]
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    if line.startswith("flags"):
                        toks = set(line.split(":", 1)[1].split())
                        out = []
                        if "avx2" in toks:
                            out.append("-mavx2")
                        if "fma" in toks:
                            out.append("-mfma")
                        if os.environ.get("XL_AVX512") != "0" and "avx512f" in toks:
                            out.append("-mavx512f")
                            for ext in ("avx512dq", "avx512vl", "avx512bw"):
                                if ext in toks:
                                    out.append(f"-m{ext}")
                        return out
        except OSError:
            return []
        return []
    if sys.platform == "darwin":
        try:
            r = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.leaf7_features"],
                capture_output=True, text=True, timeout=2,
            )
            toks = set(r.stdout.upper().split())
            return ["-mavx2", "-mfma"] if "AVX2" in toks else []
        except (OSError, subprocess.SubprocessError):
            return []
    if os.name == "nt":
        try:
            import ctypes
            # PF_AVX2_INSTRUCTIONS_AVAILABLE == 40
            if ctypes.windll.kernel32.IsProcessorFeaturePresent(40):
                return ["-mavx2", "-mfma"]
        except (AttributeError, OSError):
            pass
    return []


def default_avx512_flags() -> list[str]:
    """Return SIMD flags including `-mavx512f` when supported by the host CPU."""
    flags = default_simd_flags()
    if "-mavx512f" in flags or os.environ.get("XL_AVX512") == "0":
        return flags
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    if line.startswith("flags"):
                        toks = set(line.split(":", 1)[1].split())
                        if "avx512f" in toks:
                            return [*flags, "-mavx512f"]
                        break
        except OSError:
            pass
    return flags


def default_c_flags(*, fast_math: bool = False, openmp: bool = False) -> list[str]:
    """Return recommended C optimization flags for the current host CPU."""
    flags = ["-O3", *default_simd_flags(), "-fno-math-errno", "-fopenmp-simd"]
    if fast_math:
        flags.extend(["-ffast-math", "-fno-finite-math-only"])
    if openmp:
        flags.append("-fopenmp")
    return flags
