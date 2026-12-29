#!/usr/bin/env python3
"""
VoiceGuard environment verification.

Checks:
  1. Python version (>= 3.10)
  2. PyTorch + CUDA availability and GPU VRAM
  3. ffmpeg / sox on PATH
  4. mlflow import

Run with the ML venv:
    Windows:  .\\.venv_ml\\Scripts\\python.exe verify_env.py
    Linux:    .venv_ml/bin/python verify_env.py

Exit code 0 = all critical checks passed, 1 = something is missing.
"""

import shutil
import subprocess
import sys

MIN_PYTHON = (3, 10)
results: list[tuple[str, bool]] = []


def record(name: str, ok: bool) -> None:
    results.append((name, ok))


def check_python() -> None:
    ok = sys.version_info >= MIN_PYTHON
    ver = ".".join(map(str, sys.version_info[:3]))
    print(f"Python {ver} (need >= {MIN_PYTHON[0]}.{MIN_PYTHON[1]}) "
          f"-> {'OK' if ok else 'FAIL'}")
    print(f"  Interpreter: {sys.executable}")
    record("Python version", ok)


def check_torch() -> None:
    try:
        import torch
    except ImportError:
        print("PyTorch -> NOT INSTALLED (install requirements-ml.txt into .venv_ml)")
        record("PyTorch", False)
        return
    print(f"PyTorch {torch.__version__} -> OK")
    record("PyTorch", True)

    if torch.cuda.is_available():
        print(f"  CUDA {torch.version.cuda} available: yes")
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            print(f"  GPU {i}: {p.name} - {p.total_memory / 1e9:.1f} GB VRAM")
    else:
        print("  CUDA available: no (CPU-only torch - fine for dev, slow for training)")


def check_tool(name: str) -> None:
    path = shutil.which(name)
    if not path:
        print(f"{name} -> NOT FOUND on PATH")
        record(name, False)
        return
    print(f"{name} -> OK ({path})")
    try:
        out = subprocess.run([name, "-version"], capture_output=True, text=True, timeout=10)
        lines = (out.stdout or "").splitlines()
        if lines:
            print(f"  {lines[0]}")
    except Exception:
        pass
    record(name, True)


def check_mlflow() -> None:
    try:
        import mlflow
    except ImportError:
        print("mlflow -> NOT INSTALLED (install requirements-ml.txt into .venv_ml)")
        record("mlflow", False)
        return
    print(f"mlflow {mlflow.__version__} -> OK")
    record("mlflow", True)


def main() -> int:
    print("=" * 60)
    print("VoiceGuard environment check")
    print("=" * 60)
    check_python()
    check_torch()
    check_tool("ffmpeg")
    check_tool("sox")
    check_mlflow()
    print("-" * 60)
    failed = [name for name, ok in results if not ok]
    if failed:
        print(f"FAILED: {', '.join(failed)}")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
