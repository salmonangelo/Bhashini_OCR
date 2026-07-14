"""
GPU Environment Verification Script
====================================
Checks whether the environment is GPU-ready for CRNN training.

Run from the project root:
    python -m handwriting_ocr.gpu_check

What this script does:
    1. Reports PyTorch + CUDA environment details
    2. If CUDA is NOT available, explains why and how to fix it
    3. If CUDA IS available, configures cuDNN + mixed precision
    4. Runs a small CRNN forward pass on the GPU to confirm correctness
    5. Prints a final READY / NOT READY verdict
"""

import sys
import os

# ── Make sure the package root is importable ─────────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn
from torch.cuda.amp import autocast

# ── Internal imports ──────────────────────────────────────────────────────────
from handwriting_ocr import config
from handwriting_ocr.model import CRNN
from handwriting_ocr.vocab import Vocabulary

# ─────────────────────────────────────────────────────────────────────────────
SEP  = "=" * 62
SEP2 = "-" * 62


def _section(title: str) -> None:
    print(f"\n{SEP}")
    print(f"  {title}")
    print(SEP)


def _ok(msg: str)   -> None: print(f"  [OK]   {msg}")
def _warn(msg: str) -> None: print(f"  [WARN] {msg}")
def _fail(msg: str) -> None: print(f"  [FAIL] {msg}")
def _info(msg: str) -> None: print(f"         {msg}")


# ─────────────────────────────────────────────────────────────────────────────
def check_pytorch_install() -> None:
    """Section 1 — PyTorch + CUDA installation details."""
    _section("1. PyTorch & CUDA Installation")

    print(f"  PyTorch version   : {torch.__version__}")
    print(f"  Python version    : {sys.version.split()[0]}")
    print(f"  CUDA available    : {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"  CUDA version      : {torch.version.cuda}")
        print(f"  cuDNN version     : {torch.backends.cudnn.version()}")
        n = torch.cuda.device_count()
        print(f"  Number of GPUs    : {n}")
        for i in range(n):
            props = torch.cuda.get_device_properties(i)
            total_mb = props.total_memory / (1024 ** 2)
            print(f"\n  GPU {i}: {props.name}")
            print(f"    Compute capability : {props.major}.{props.minor}")
            print(f"    Total VRAM         : {total_mb:.0f} MiB  ({total_mb/1024:.2f} GiB)")
            print(f"    Multiprocessors    : {props.multi_processor_count}")
    else:
        _warn("torch.cuda.is_available() returned False")


# ─────────────────────────────────────────────────────────────────────────────
def diagnose_no_cuda() -> None:
    """Section 2 — Diagnosis and fix guide when CUDA is not available."""
    _section("2. Why CUDA Is Not Available — Diagnosis & Fix")

    # Check if CUDA runtime is detectable at all
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    nvcc_path = None
    for candidate in [
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin\nvcc.exe",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1\bin\nvcc.exe",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin\nvcc.exe",
    ]:
        if os.path.exists(candidate):
            nvcc_path = candidate
            break

    print(f"  CUDA_HOME env var  : {cuda_home or 'not set'}")
    print(f"  nvcc found         : {nvcc_path or 'not found'}")
    print(f"  PyTorch CUDA build : {torch.version.cuda or 'CPU-only build'}")

    print(f"\n  Possible causes:")
    print(f"    1. PyTorch installed WITHOUT CUDA support (CPU-only wheel).")
    print(f"       Fix: Re-install with CUDA:")
    print(f"         pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121")
    print(f"")
    print(f"    2. CUDA Toolkit not installed or wrong version.")
    print(f"       Fix: Download from https://developer.nvidia.com/cuda-downloads")
    print(f"         Match the CUDA version to your PyTorch wheel.")
    print(f"")
    print(f"    3. GPU driver too old.")
    print(f"       Fix: Update from https://www.nvidia.com/drivers")
    print(f"         CUDA 12.x requires driver >= 527.41 on Windows.")
    print(f"")
    print(f"    4. Running inside a CPU-only container / virtual machine.")
    print(f"       Fix: Use a GPU-enabled Docker image or bare-metal host.")
    print(f"")
    print(f"  Current DEVICE config : {config.DEVICE!r}")
    print(f"  Training will run on  : CPU (much slower — not recommended for")
    print(f"                          103 K samples over 100 epochs)")


# ─────────────────────────────────────────────────────────────────────────────
def configure_gpu() -> None:
    """Section 3 — Apply GPU settings and show final config."""
    _section("3. GPU Configuration")

    # cuDNN settings are already applied by config.py at import time.
    # We print confirmation here.
    _ok(f"torch.backends.cudnn.enabled   = {torch.backends.cudnn.enabled}")
    _ok(f"torch.backends.cudnn.benchmark = {torch.backends.cudnn.benchmark}")
    _ok(f"USE_AMP (mixed precision)       = {config.USE_AMP}")
    _ok(f"DEVICE                          = {config.DEVICE!r}")

    # Log current GPU memory state
    device_id = torch.cuda.current_device()
    allocated  = torch.cuda.memory_allocated(device_id)  / (1024 ** 2)
    reserved   = torch.cuda.memory_reserved(device_id)   / (1024 ** 2)
    total      = torch.cuda.get_device_properties(device_id).total_memory / (1024 ** 2)
    free       = total - reserved

    print(f"\n  GPU Memory at startup:")
    print(f"    Total     : {total:.0f} MiB")
    print(f"    Allocated : {allocated:.1f} MiB")
    print(f"    Reserved  : {reserved:.1f} MiB")
    print(f"    Free      : {free:.1f} MiB")


# ─────────────────────────────────────────────────────────────────────────────
def run_forward_pass() -> bool:
    """
    Section 4 — Load the CRNN model on GPU and run a small forward pass.

    Uses a synthetic batch of 4 images (1 × 32 × 256) to avoid the full
    dataset being needed. Validates:
        - Model can be moved to GPU without error
        - Forward pass produces the expected output shape
        - Mixed-precision (autocast) works correctly
        - Output is finite (no NaN/Inf)

    Returns True if the forward pass succeeded, False otherwise.
    """
    _section("4. CRNN Forward Pass on GPU")

    device = torch.device(config.DEVICE)

    # ── Build model ──────────────────────────────────────────────────────────
    try:
        vocab = Vocabulary.load(config.VOCAB_SAVE_PATH)
        num_classes = len(vocab) + 1   # +1 for CTC blank
        model = CRNN(
            vocab_size=num_classes,
            in_channels=config.CNN_IN_CHANNELS,
            hidden_size=config.RNN_HIDDEN_SIZE,
            dropout=config.RNN_DROPOUT,
        ).to(device)
        num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        _ok(f"CRNN loaded on {device} — {num_params:,} trainable parameters")
    except Exception as exc:
        _fail(f"Model creation failed: {exc}")
        return False

    # ── Synthetic batch ───────────────────────────────────────────────────────
    BATCH    = 4
    HEIGHT   = 32
    WIDTH    = 256
    x = torch.rand(BATCH, config.CNN_IN_CHANNELS, HEIGHT, WIDTH, device=device)
    _ok(f"Input tensor: {tuple(x.shape)}  dtype={x.dtype}  device={x.device}")

    # ── Forward pass (with optional AMP) ─────────────────────────────────────
    model.eval()
    try:
        with torch.no_grad():
            if config.USE_AMP:
                with autocast():
                    out = model(x)
            else:
                out = model(x)

        # Expected: (T, N, C) where T = seq_len, N = batch, C = num_classes
        T, N, C = out.shape
        _ok(f"Output tensor shape: (T={T}, N={N}, C={C})")
        _ok(f"Output dtype        : {out.dtype}")

        # Validate expected dimensions
        assert N == BATCH,       f"Batch dim mismatch: expected {BATCH}, got {N}"
        assert C == num_classes, f"Class dim mismatch: expected {num_classes}, got {C}"
        _ok(f"Shape validation passed: N={N}==BATCH, C={C}==num_classes")

        # Check for NaN / Inf
        if torch.isfinite(out).all():
            _ok("All output values are finite (no NaN / Inf)")
        else:
            nan_count = (~torch.isfinite(out)).sum().item()
            _warn(f"{nan_count} non-finite values in output (NaN/Inf)")

        # ── Log memory after forward pass ────────────────────────────────────
        if device.type == "cuda":
            alloc_after = torch.cuda.memory_allocated(device.index or 0) / (1024 ** 2)
            _ok(f"GPU memory after forward pass : {alloc_after:.1f} MiB allocated")

        return True

    except Exception as exc:
        _fail(f"Forward pass failed: {exc}")
        import traceback; traceback.print_exc()
        return False

    finally:
        # Always clean up
        del model, x
        if device.type == "cuda":
            torch.cuda.empty_cache()


# ─────────────────────────────────────────────────────────────────────────────
def print_verdict(cuda_ok: bool, forward_ok: bool) -> None:
    """Section 5 — Final pass/fail verdict."""
    _section("5. Final Verdict")

    if cuda_ok and forward_ok:
        print()
        print("  +" + "=" * 58 + "+")
        print("  |   GPU TRAINING ENVIRONMENT : READY                      |")
        print("  |                                                          |")
        print(f"  |   Device  : {config.DEVICE:<45}|")
        print("  |   cuDNN   : enabled + benchmark                          |")
        amp_str = "enabled (float16 + float32 mixed)" if config.USE_AMP else "disabled"
        print(f"  |   AMP     : {amp_str:<45}|")
        print("  |   Model   : CRNN forward pass OK                         |")
        print("  |                                                          |")
        print("  |   You can now start training:                            |")
        print("  |     python -m handwriting_ocr.train                      |")
        print("  +" + "=" * 58 + "+")
        print()
    elif not cuda_ok:
        print()
        print("  +" + "=" * 58 + "+")
        print("  |   GPU TRAINING ENVIRONMENT : NOT READY  (No CUDA)       |")
        print("  |                                                          |")
        print("  |   PyTorch was installed WITHOUT CUDA support.            |")
        print("  |   Fix: reinstall the CUDA-enabled wheel (see Section 2). |")
        print("  |                                                          |")
        print("  |   Command to fix:                                        |")
        print("  |   pip install torch torchvision                          |")
        print("  |       --index-url https://download.pytorch.org/whl/cu121 |")
        print("  +" + "=" * 58 + "+")
        print()
    else:
        print()
        print("  +" + "=" * 58 + "+")
        print("  |   GPU TRAINING ENVIRONMENT : PARTIAL                    |")
        print("  |   CUDA ok but CRNN forward pass failed.                  |")
        print("  |   Check model.py and vocab.json for issues.              |")
        print("  +" + "=" * 58 + "+")
        print()


# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    print(f"\n{SEP}")
    print(f"  BHASHINI OCR — GPU Environment Verification")
    print(SEP)

    # Step 1: Always print install info
    check_pytorch_install()

    cuda_ok    = torch.cuda.is_available()
    forward_ok = False

    if not cuda_ok:
        # Step 2: No CUDA — diagnose and guide
        diagnose_no_cuda()
    else:
        # Step 3: Configure GPU (cuDNN already applied by config.py)
        configure_gpu()

        # Step 4: Run forward pass on GPU
        forward_ok = run_forward_pass()

    # Step 5: Final verdict
    print_verdict(cuda_ok, forward_ok)


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
