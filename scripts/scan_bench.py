"""RG-LRU tarama varyantlarinin CPU sure karsilastirmasi (GPU kullanmaz).

``sequential_scan`` (duz dongu), ``parallel_scan`` (tam vektorize associative
tarama) ve ``chunked_scan`` (parcali, egitim yolu) ayni girdi boyutlarinda
kosulur; medyan sure ve referansa gore maksimum hata raporlanir.

    python scripts/scan_bench.py
    python scripts/scan_bench.py --seqs 128 1024 4096 --chunk 64 --reps 7

NOT: Bunlar CPU olcumleridir. CPU'da darbogaz Python dongusu ve bellek
bant genisligidir; sonuclar GPU (CUDA) beklentisi degildir. GPU tasarimi icin
docs/rglru-scan.md.
"""

import argparse
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bozkurt.model.scan import (  # noqa: E402
    chunked_scan,
    parallel_scan,
    sequential_scan,
)


def time_median(fn, warmup: int, reps: int) -> float:
    """Saniye cinsinden medyan sure (isinma turlari haric)."""
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(reps):
        started = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - started)
    return statistics.median(samples)


def max_error(got: torch.Tensor, want: torch.Tensor) -> float:
    return (got - want).abs().max().item()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RG-LRU scan CPU benchmark")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--head-dim", type=int, default=32)
    parser.add_argument("--seqs", type=int, nargs="+",
                        default=[128, 256, 512, 1024, 2048, 4096])
    parser.add_argument("--chunk", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    torch.set_num_threads(max(1, args.threads))
    torch.manual_seed(args.seed)
    B, H, D = args.batch, args.heads, args.head_dim

    print(
        f"RG-LRU scan CPU karsilastirmasi: B={B} H={H} D={D} "
        f"chunk={args.chunk} iplik={args.threads} (GPU kullanilmaz)"
    )
    print()
    print("| T | sequential (ms) | parallel (ms) | chunked (ms) | hiz chunked/seq | max hata |")
    print("|---:|---:|---:|---:|---:|---:|")
    for seq_len in args.seqs:
        a = torch.sigmoid(torch.randn(B, seq_len, H, D))
        b = torch.randn(B, seq_len, H, D)
        h0 = torch.zeros(B, H, D)
        y_ref, _ = sequential_scan(a, b, h0)
        y_par, _ = parallel_scan(a, b, h0)
        y_chunk, _ = chunked_scan(a, b, h0, chunk_size=args.chunk)
        error = max(max_error(y_par, y_ref), max_error(y_chunk, y_ref))

        t_seq = time_median(lambda: sequential_scan(a, b, h0), args.warmup, args.reps)
        t_par = time_median(lambda: parallel_scan(a, b, h0), args.warmup, args.reps)
        t_chunk = time_median(
            lambda: chunked_scan(a, b, h0, chunk_size=args.chunk),
            args.warmup,
            args.reps,
        )
        speedup = t_seq / t_chunk if t_chunk > 0 else float("inf")
        print(
            f"| {seq_len} | {t_seq * 1e3:.2f} | {t_par * 1e3:.2f} | "
            f"{t_chunk * 1e3:.2f} | {speedup:.2f}x | {error:.1e} |",
            flush=True,
        )

    print()
    print(
        "Not: CPU sureleri Python dongusu + bellek erisimiyle sinirlidir; "
        "GPU beklentisi olarak okunmamalidir."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
