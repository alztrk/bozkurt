"""Uzak HF checkpoint'ini indirip checksum ve yuklenebilirlik dogrular.

v2 reposundaki bir mirror checkpoint'i indirir, yanindaki .sha256 ile
karsilastirir ve torch.load ile eksiksiz yuklenebildigini kontrol eder.
"""
import hashlib
import json
import sys
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

REPO = "alztrk/bozkurt-50m-pretrain-v2"
NAME = sys.argv[1] if len(sys.argv) > 1 else "50m_pretrain-step015000.pt"
CACHE = Path(r"C:\Users\agnes\AppData\Local\Temp\opencode\remote_ckpt")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    CACHE.mkdir(parents=True, exist_ok=True)
    sidecar = hf_hub_download(REPO, f"mirror/{NAME}.sha256", repo_type="dataset",
                             local_dir=str(CACHE))
    expected = Path(sidecar).read_text(encoding="utf-8").split()[0]
    print(f"beklenen sha256: {expected[:16]}...", flush=True)

    path = Path(hf_hub_download(REPO, f"mirror/{NAME}", repo_type="dataset",
                               local_dir=str(CACHE)))
    actual = sha256(path)
    print(f"indirilen sha256: {actual[:16]}... -> {'ESIT' if actual == expected else 'FARKLI'}",
          flush=True)
    if actual != expected:
        return 1

    payload = torch.load(path, map_location="cpu", weights_only=True)
    checks = {
        "model": "model" in payload,
        "optimizer": bool((payload.get("optimizer") or {}).get("state")),
        "rng_torch": payload.get("rng_torch") is not None,
        "rng_cuda": payload.get("rng_cuda") is not None,
        "batcher_rng": payload.get("batcher_rng_state") is not None,
        "step": payload.get("step"),
        "tokens": payload.get("tokens_processed"),
    }
    print("yukleme:", json.dumps(checks, default=lambda o: "tensor" if torch.is_tensor(o) else str(o))[:400],
          flush=True)
    ok = all([checks["model"], checks["optimizer"], checks["rng_torch"],
              checks["rng_cuda"], checks["batcher_rng"]]) and checks["step"] == 15000
    print("SONUC:", "GECTI" if ok else "KALDI", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
