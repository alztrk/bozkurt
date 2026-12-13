"""Ortam kontrolu: venv, torch, CUDA ve tek bir GPU islemi dogrular."""

import sys

import numpy as np
import torch


def main() -> int:
    print(f"python : {sys.version.split()[0]} ({sys.executable})")
    print(f"numpy  : {np.__version__}")
    print(f"torch  : {torch.__version__}")
    print(f"cuda   : {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        print("UYARI: CUDA yok — CPU-only torch kurulu olabilir "
              "(Windows'ta PyTorch indeksinden cu128 kurulumu gerekir).")
        return 2
    props = torch.cuda.get_device_properties(0)
    print(f"gpu    : {props.name} | SM {props.major}.{props.minor} | "
          f"{props.total_memory / 1024**3:.1f} GiB")
    x = torch.randn(1024, 1024, device="cuda")
    y = (x @ x).sum().item()
    print(f"gpu matmul kontrol: {y:.3f} (sonlu={y == y and abs(y) != float('inf')})")
    print("OK: ortam saglam.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
