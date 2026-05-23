from __future__ import annotations

import sys

import torch


def main() -> int:
    print(f"torch={torch.__version__}")
    print(f"cuda_available={torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        print("CUDA is not available. Check the NVIDIA driver and the PyTorch CUDA wheel index.", file=sys.stderr)
        return 2

    print(f"cuda_runtime={torch.version.cuda}")
    print(f"device_count={torch.cuda.device_count()}")
    for index in range(torch.cuda.device_count()):
        print(f"device[{index}]={torch.cuda.get_device_name(index)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

