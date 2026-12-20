# SPDX-License-Identifier: AGPL-3.0-only
"""Phase 0 smoke test: verifies CUDA, VRAM and that YOLO runs on the GPU."""
import sys
import time

import torch


def main() -> int:
    print(f"Python        : {sys.version.split()[0]}")
    print(f"PyTorch       : {torch.__version__}")
    print(f"CUDA built    : {torch.version.cuda}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        print("\nFAIL: PyTorch cannot see the GPU. Most likely a CPU-only wheel "
              "was installed. Reinstall using the pytorch.org command.")
        return 1

    props = torch.cuda.get_device_properties(0)
    print(f"GPU           : {props.name}")
    print(f"VRAM          : {props.total_memory / 1024**3:.1f} GB")

    # Tiny matmul on the GPU to prove compute works
    x = torch.randn(4096, 4096, device="cuda")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        _ = x @ x
    torch.cuda.synchronize()
    print(f"10x 4096 matmul: {time.perf_counter() - t0:.3f}s")

    # YOLO smoke test (downloads a small pretrained model on first run)
    from ultralytics import YOLO

    model = YOLO("yolo11n.pt")
    results = model.predict(
        "https://ultralytics.com/images/bus.jpg", device=0, verbose=False
    )
    print(f"YOLO detections on sample image: {len(results[0].boxes)}")
    print("\nOK: environment is ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())