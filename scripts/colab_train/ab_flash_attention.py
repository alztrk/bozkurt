"""SDPA attention backend A/B: flash (FA2) vs mem-efficient vs varsayilan.

Tam model uzerinde kisa bir egitim dongusu (fwd+bwd+step) kosar; seq 512 ve
2048'de tok/s olcer. Flash yalnizca Linux/CUDA'da (A100 VM ya da WSL) anlamlidir.

Kullanim:
    python scripts/colab_train/ab_flash_attention.py [--seq 512 2048] [--steps 30]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from bozkurt.config import get_model_config  # noqa: E402
from bozkurt.model.transformer import CausalTransformer  # noqa: E402


def bench(seq: int, steps: int, backend: str | None, batch: int,
          gqa: bool = False) -> dict:
    device = torch.device("cuda")
    config = get_model_config("50m")
    from dataclasses import replace
    overrides = {"max_seq_len": seq}
    if gqa:
        overrides["n_kv_heads"] = max(1, config.n_heads // 2)
    config = replace(config, **overrides)
    torch.manual_seed(0)
    model = CausalTransformer(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    ids = torch.randint(0, config.vocab_size, (batch, seq), device=device)
    targets = torch.randint(0, config.vocab_size, (batch, seq), device=device)

    from contextlib import nullcontext
    context = (torch.nn.attention.sdpa_kernel(getattr(torch.nn.attention.SDPBackend, backend))
               if backend else nullcontext())

    # Egitimle ayni hassasiyet: bf16 autocast (flash kernel fp32'de yok).
    with context, torch.autocast("cuda", dtype=torch.bfloat16):
        def step() -> torch.Tensor:
            logits = model(ids)
            loss = torch.nn.functional.cross_entropy(
                logits.view(-1, logits.shape[-1]).float(), targets.view(-1))
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            return loss

        for _ in range(3):  # isinma
            loss = step()
        torch.cuda.synchronize()
        start = time.time()
        for _ in range(steps):
            loss = step()
        torch.cuda.synchronize()
        elapsed = time.time() - start
    tokens = steps * batch * seq
    return {"seq": seq, "backend": backend or "varsayilan", "gqa": gqa,
            "tok_s": round(tokens / elapsed, 1), "loss": round(float(loss), 4)}


def main() -> int:
    parser = argparse.ArgumentParser(description="SDPA backend A/B.")
    parser.add_argument("--seq", type=int, nargs="+", default=[512, 2048])
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--gqa", action="store_true",
                        help="GQA varyantini da olc (n_kv = n_heads/2)")
    parser.add_argument("--out", type=Path, default=Path("data/notes/ab_flash.json"))
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("CUDA yok")
        return 1
    backends = ["FLASH_ATTENTION", "EFFICIENT_ATTENTION"]
    if hasattr(torch.nn.attention.SDPBackend, "CUDNN_ATTENTION"):
        backends.append("CUDNN_ATTENTION")
    backends.append(None)
    rows = []
    for seq in args.seq:
        for gqa in ([False, True] if args.gqa else [False]):
            for backend in backends:
                try:
                    row = bench(seq, args.steps, backend, args.batch, gqa)
                except Exception as exc:  # noqa: BLE001
                    row = {"seq": seq, "backend": backend or "varsayilan",
                           "gqa": gqa, "error": f"{type(exc).__name__}: {exc}"[:160]}
                rows.append(row)
                print(json.dumps(row, ensure_ascii=False), flush=True)
    try:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    except OSError:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
