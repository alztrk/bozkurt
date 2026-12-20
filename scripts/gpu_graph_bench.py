"""CUDA Graphs ust siniri: gercek egitim adimi (fwd+bwd+AdamW) graf vs eager.

Grafik yakalama, ayni statik girdi tamponu uzerinde yapilir; gercek egitimde
her adimda yeni batch bu tampona kopyalanir. Burada yalniz GPU tarafinin
kazancini olcmek icin kopyalama maliyeti disarida birakilir.

Kullanim: python scripts/gpu_graph_bench.py [--batch 8] [--seq 512] [--model 50m]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bozkurt.config import get_model_config  # noqa: E402
from bozkurt.model.transformer import CausalTransformer  # noqa: E402


def step(model, optimizer, x, autocast):
    optimizer.zero_grad(set_to_none=True)
    with autocast:
        logits = model(x)
        loss = logits.float().pow(2).mean()
    loss.backward()
    optimizer.step()
    return loss


def timed(fn, n: int) -> float:
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--model", default="50m")
    ap.add_argument("--iters", type=int, default=50)
    args = ap.parse_args()

    torch.manual_seed(0)
    cfg = get_model_config(args.model)
    model = CausalTransformer(cfg).cuda().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, capturable=True)
    x = torch.randint(0, cfg.vocab_size, (args.batch, args.seq), device="cuda")
    autocast = torch.autocast("cuda", dtype=torch.bfloat16)
    tokens = args.batch * args.seq

    for _ in range(5):
        step(model, optimizer, x, autocast)
    eager = timed(lambda: step(model, optimizer, x, autocast), args.iters)
    print(f"eager : {eager * 1000:.2f} ms/adim | {tokens / eager:,.0f} tok/s")

    # Isinma (yan akista) + yakalama.
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            step(model, optimizer, x, autocast)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        loss = step(model, optimizer, x, autocast)
    graph.replay()
    torch.cuda.synchronize()
    graphed = timed(lambda: graph.replay(), args.iters)
    print(f"graph : {graphed * 1000:.2f} ms/adim | {tokens / graphed:,.0f} tok/s "
          f"| hizlanma {eager / graphed:.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
