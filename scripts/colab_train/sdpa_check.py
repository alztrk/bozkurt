"""A100'de SDPA attention backend'ini raporlar (hangi kernel gercekten kosuyor).

Kullanim: PYTHONPATH=/content/bozkurt/src python sdpa_check.py <checkpoint>
"""
import json
import sys

import torch

sys.path.insert(0, "/content/bozkurt/src")
from bozkurt.evaluate import load_model  # noqa: E402


def main() -> int:
    checkpoint = sys.argv[1] if len(sys.argv) > 1 else "/content/work/50m_pretrain.pt"
    device = torch.device("cuda")
    model, _ = load_model(checkpoint, device)
    ids = torch.randint(0, 1000, (8, 512), device=device)
    with torch.no_grad():
        for _ in range(3):
            model(ids)
        with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            model(ids)
    names = sorted({e.key for e in prof.key_averages()
                    if any(k in e.key.lower()
                           for k in ("attention", "flash", "fmha", "softmax"))})
    print(json.dumps({
        "kernel_adlari": names[:10],
        "flash_sdp_enabled": torch.backends.cuda.flash_sdp_enabled(),
        "mem_efficient_sdp_enabled": torch.backends.cuda.mem_efficient_sdp_enabled(),
        "math_sdp_enabled": torch.backends.cuda.math_sdp_enabled(),
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
