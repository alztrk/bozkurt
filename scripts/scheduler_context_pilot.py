"""Scheduler + progressive context pilotu (CPU).

Ayni model ve ayni toplam token butcesiyle:
  sabit 512, sabit 1024, sabit 2048, progressive (512 -> 1024 -> 2048)
karsilastirilir. Validasyon HER kosta ayni 512/1024/2048 uzunluklarinda ayri
ayri raporlanir; TR ve EN BPB'si holdout shard'larindan ayrica hesaplanir.

Ornek:
  python scripts/scheduler_context_pilot.py --token-budget 1048576
  python scripts/scheduler_context_pilot.py --arms progressive --seeds 17,23,29

CPU pilotudur: GPU kullanmaz, torch thread sayisi varsayilan 3'tur.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

from bozkurt.config import ModelConfig
from bozkurt.dataset import TokenBatcher, Vocab, load_shard
from bozkurt.model.transformer import CausalTransformer
from bozkurt.train import (
    TrainSettings,
    chunked_cross_entropy_from_hidden,
    parse_seq_schedule,
    train,
)

CONTEXT_ARMS = ("512", "1024", "2048", "progressive")


# --------------------------------------------------------------------------- #
# Bellek olcumu (per-arm tepe RSS): kucuk ornekleyici thread
# --------------------------------------------------------------------------- #
def _rss_mb() -> float:
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        process = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(process, ctypes.byref(counters), counters.cb):
            return counters.WorkingSetSize / 1024**2
        return 0.0
    try:
        with open("/proc/self/status", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return 0.0


class _MemorySampler:
    def __init__(self, interval_s: float = 0.1) -> None:
        self.interval_s = interval_s
        self.peak_mb = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            self.peak_mb = max(self.peak_mb, _rss_mb())

    def __enter__(self) -> "_MemorySampler":
        self.peak_mb = _rss_mb()
        self._thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        self._stop.set()
        self._thread.join(timeout=5)
        self.peak_mb = max(self.peak_mb, _rss_mb())


# --------------------------------------------------------------------------- #
# Veri hazirligi
# --------------------------------------------------------------------------- #
def _link_or_copy(source: Path, target: Path) -> None:
    if target.exists():
        return
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def materialize_train_shards(data_dir: Path, per_lang: int, target_dir: Path) -> Path:
    """en/tr general shard'larindan kucuk, sabit bir egitim dizini hazirlar.

    Shard'lar en/tr sasirali yazilir; boylece train()'in shard-bazli
    train/validation ayrimi iki dili de kapsayabilir.
    """
    target_dir.mkdir(parents=True, exist_ok=True)
    for stale in target_dir.glob("*.btok"):
        stale.unlink()
    selected: dict[str, list[Path]] = {}
    for language in ("en", "tr"):
        shards = sorted((data_dir / language / "general").glob("*.btok"))
        if not shards:
            raise SystemExit(f"shard bulunamadi: {data_dir / language / 'general'}")
        selected[language] = shards[:per_lang]
    index = 0
    for offset in range(per_lang):
        for language in ("en", "tr"):
            if offset < len(selected[language]):
                path = selected[language][offset]
                _link_or_copy(path, target_dir / f"{index:05d}_{language}_{path.name}")
                index += 1
    return target_dir


def load_valid_shards(valid_dir: Path, max_tokens: int) -> dict[str, object]:
    shards = {}
    for language in ("en", "tr"):
        paths = sorted((valid_dir / language / "general").glob("*.btok"))
        if not paths:
            raise SystemExit(f"holdout shard bulunamadi: {valid_dir / language / 'general'}")
        shard = load_shard(paths[0])
        shard.tokens = np.array(shard.tokens[:max_tokens])
        shards[language] = shard
    return shards


def byte_lengths(vocab: Vocab) -> np.ndarray:
    lengths = np.zeros(vocab.total_size, dtype=np.int64)
    for token in range(vocab.total_size):
        lengths[token] = len(vocab.decode_bytes([token]))
    return lengths


# --------------------------------------------------------------------------- #
# Egitim / degerlendirme
# --------------------------------------------------------------------------- #
def _weighted_tokens_per_second(records: list[dict]) -> float:
    previous = 0
    numerator = 0.0
    denominator = 0
    for record in records:
        if record.get("event") != "train":
            continue
        weight = int(record.get("tokens_processed", 0)) - previous
        previous = int(record.get("tokens_processed", 0))
        if weight <= 0:
            continue
        numerator += float(record["tokens_per_second"]) * weight
        denominator += weight
    return numerator / denominator if denominator else 0.0


def _final_validation_by_length(records: list[dict]) -> dict[int, float]:
    final: dict[int, float] = {}
    for record in records:
        if record.get("event") == "validation":
            final[int(record["validation_length"])] = float(record["validation_loss"])
    return final


def evaluate_checkpoint(
    checkpoint: Path,
    valid_shards: dict[str, object],
    vocab: Vocab,
    token_bytes: np.ndarray,
    lengths: tuple[int, ...],
    base_batch: int,
    reference_seq: int,
    batches: int,
    seed: int,
) -> dict[str, dict[int, dict[str, float]]]:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = ModelConfig(**payload["config"])
    model = CausalTransformer(config)
    model.load_state_dict(payload["model"])
    model.eval()
    results: dict[str, dict[int, dict[str, float]]] = {}
    for language, shard in valid_shards.items():
        results[language] = {}
        for length in lengths:
            batch = max(1, int(round(base_batch * reference_seq / length)))
            batcher = TokenBatcher([shard], length, batch, mode="stream", seed=seed + length)
            batcher.reset(seed + length)
            loss_sum = 0.0
            tokens = 0
            byte_sum = 0
            with torch.no_grad():
                for _ in range(batches):
                    inputs, targets = batcher.next_batch()
                    hidden = model.hidden_states(inputs)
                    mean_loss = chunked_cross_entropy_from_hidden(
                        hidden, model.token_embedding.weight, targets,
                        chunk_tokens=512,
                    )
                    count = targets.numel()
                    loss_sum += float(mean_loss) * count
                    tokens += count
                    byte_sum += int(token_bytes[targets.numpy()].sum())
            mean = loss_sum / tokens
            bpb = mean / math.log(2) * tokens / max(1, byte_sum)
            results[language][length] = {
                "loss": mean,
                "bpb": bpb,
                "tokens": tokens,
                "bytes": byte_sum,
            }
    return results


def _arm_steps(token_budget: int, batch: int, seq: int, grad: int) -> int:
    step_tokens = batch * seq * grad
    steps = token_budget // step_tokens
    if steps < 2:
        raise SystemExit(
            f"token butcesi cok kucuk: {token_budget} / {step_tokens} = {steps} adim")
    if token_budget % step_tokens:
        print(f"UYARI: token butcesi {step_tokens}'e tam bolunmuyor; "
              f"{steps} adim = {steps * step_tokens} token kullanilir.", flush=True)
    return steps


def run_one(
    args,
    arm: str,
    seed: int,
    train_dir: Path,
    valid_shards: dict[str, object],
    vocab: Vocab,
    token_bytes: np.ndarray,
    config: ModelConfig,
    output_dir: Path,
) -> dict:
    if arm == "progressive":
        seq_schedule = args.seq_schedule
        reference_seq = parse_seq_schedule(seq_schedule)[0][0]
        sequence_length = reference_seq
    else:
        seq_schedule = None
        reference_seq = int(arm)
        sequence_length = reference_seq
    steps = _arm_steps(args.token_budget, args.batch_size, reference_seq,
                       args.gradient_accumulation)
    warmup = max(1, int(round(0.02 * steps)))
    eval_interval = max(1, min(
        int(round(args.eval_tokens
                  / (args.batch_size * reference_seq * args.gradient_accumulation))),
        max(1, steps // 4),
    ))
    name = f"{arm}_seed{seed}"
    output = output_dir / f"{name}.pt"
    metrics_path = output_dir / f"{name}.metrics.jsonl"
    if metrics_path.exists():
        metrics_path.unlink()
    settings = TrainSettings(
        data_dir=train_dir,
        output=output,
        steps=steps,
        model_config_override=config,
        sequence_length=sequence_length,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        warmup_steps=warmup,
        gradient_accumulation=args.gradient_accumulation,
        eval_interval=eval_interval,
        eval_batches=args.eval_batches,
        checkpoint_interval=0,
        log_interval=max(1, steps // 8),
        seed=seed,
        device="cpu",
        precision="fp32",
        lr_schedule=args.lr_schedule,
        lr_min_ratio=args.lr_min_ratio,
        seq_schedule=seq_schedule,
        seq_batch_mode=args.seq_batch_mode,
        seq_eval_lengths=tuple(args.contexts),
        metrics_path=metrics_path,
    )
    print(f"[pilot] {name}: steps={steps} ref_seq={reference_seq} "
          f"seq_schedule={seq_schedule or '-'} lr={args.lr_schedule}", flush=True)
    with _MemorySampler() as memory:
        wall_start = time.perf_counter()
        train(settings)
        wall_s = time.perf_counter() - wall_start
    records = [json.loads(line) for line in metrics_path.read_text().splitlines()]
    final_val = _final_validation_by_length(records)
    final_eval = evaluate_checkpoint(
        output, valid_shards, vocab, token_bytes,
        lengths=tuple(args.contexts), base_batch=args.batch_size,
        reference_seq=512, batches=args.final_eval_batches, seed=seed,
    )
    return {
        "arm": arm,
        "seed": seed,
        "steps": steps,
        "reference_seq": reference_seq,
        "seq_schedule": seq_schedule,
        "lr_schedule": args.lr_schedule,
        "params": config.parameter_count,
        "wall_s": wall_s,
        "tokens_per_second": _weighted_tokens_per_second(records),
        "peak_rss_mb": memory.peak_mb,
        "final_val_loss_by_length": final_val,
        "final_val_loss_mean": (
            statistics.fmean(final_val.values()) if final_val else float("nan")),
        "final_eval": final_eval,
        "checkpoint": str(output),
        "metrics": str(metrics_path),
    }


# --------------------------------------------------------------------------- #
# Rapor
# --------------------------------------------------------------------------- #
def _mean_bpb(result: dict, language: str) -> float:
    values = [cell["bpb"] for cell in result["final_eval"][language].values()]
    return statistics.fmean(values) if values else float("nan")


def _holdout_loss(result: dict, length: int) -> float:
    values = [
        result["final_eval"][language][length]["loss"]
        for language in ("tr", "en")
        if length in result["final_eval"].get(language, {})
    ]
    return statistics.fmean(values) if values else float("nan")


def _annotate_targets(results: list[dict], target_loss: float | None) -> float:
    if target_loss is None:
        finals = [r["final_val_loss_mean"] for r in results
                  if math.isfinite(r["final_val_loss_mean"])]
        target_loss = min(finals) * 1.02 if finals else float("nan")
    for result in results:
        tokens = None
        path = Path(result["metrics"])
        if path.exists():
            for record in (json.loads(line) for line in path.read_text().splitlines()):
                if (record.get("event") == "validation_mean"
                        and record.get("validation_loss", math.inf) <= target_loss):
                    tokens = int(record.get("tokens_processed", 0))
                    break
        result["tokens_to_target"] = tokens
        result["target_loss"] = target_loss
    return target_loss


def render_markdown(results: list[dict], target_loss: float) -> str:
    lengths = sorted({length for r in results
                      for lang in r["final_eval"].values() for length in lang})
    header = ["Arm", "Seed", "Steps", *[f"Holdout {l}" for l in lengths],
              "TR BPB", "EN BPB", "tok/s", "Hedef token", "RSS MB", "Sure s"]
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"]
    for result in results:
        row = [
            result["arm"], str(result["seed"]), str(result["steps"]),
            *[f"{_holdout_loss(result, l):.4f}" for l in lengths],
            f"{_mean_bpb(result, 'tr'):.4f}", f"{_mean_bpb(result, 'en'):.4f}",
            f"{result['tokens_per_second']:.0f}",
            "-" if result["tokens_to_target"] is None else str(result["tokens_to_target"]),
            f"{result['peak_rss_mb']:.0f}", f"{result['wall_s']:.1f}",
        ]
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    lines.append(f"Hedef loss: {target_loss:.4f} (validation_mean, 512/1024/2048 ortalamasi).")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Scheduler + progressive context pilotu (CPU).")
    parser.add_argument("--data-dir", type=Path, default=Path("data/tokenized_v7"))
    parser.add_argument("--valid-dir", type=Path, default=Path("data/subsets_v7/holdout"))
    parser.add_argument("--vocab", type=Path,
                        default=Path("data/v6_tokenizer/final_bpe_16k.vocab"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("checkpoints/pilot_scheduler_context"))
    parser.add_argument("--token-budget", type=int, default=1_048_576,
                        help="Kol basina toplam egitim tokeni")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--lr-schedule", choices=("cosine", "linear", "wsd"), default="cosine")
    parser.add_argument("--lr-min-ratio", type=float, default=0.1)
    parser.add_argument("--seq-schedule", default="512:0.6,1024:0.25,2048:0.15")
    parser.add_argument("--seq-batch-mode", choices=("constant-tokens", "constant-batch"),
                        default="constant-tokens")
    parser.add_argument("--arms", default=",".join(CONTEXT_ARMS),
                        help="Virgulle ayrilmis: 512,1024,2048,progressive")
    parser.add_argument("--contexts", default="512,1024,2048",
                        help="Ortak validasyon uzunluklari")
    parser.add_argument("--seeds", default="17",
                        help="Tek seed ilk eleme; finalistler icin orn. 17,23,29")
    parser.add_argument("--eval-tokens", type=int, default=131072,
                        help="Egitim ici validasyon araligi (token)")
    parser.add_argument("--eval-batches", type=int, default=2)
    parser.add_argument("--final-eval-batches", type=int, default=4)
    parser.add_argument("--train-shards-per-lang", type=int, default=10)
    parser.add_argument("--valid-tokens", type=int, default=262144)
    parser.add_argument("--target-loss", type=float, default=None,
                        help="Hedef validasyon loss'u (yoksa en iyi final x1.02)")
    parser.add_argument("--threads", type=int, default=3, help="torch CPU thread (<=3)")
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--ffn-dim", type=int, default=384)
    # Ic kullanim: her arm ayri surecte kosar (bellek olcumu izole).
    parser.add_argument("--single-arm", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--result-json", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--prepared-train-dir", type=Path, default=None,
                        help=argparse.SUPPRESS)
    args = parser.parse_args()

    torch.set_num_threads(max(1, min(args.threads, 3)))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.contexts = tuple(int(part) for part in args.contexts.split(",") if part.strip())
    arms = [part.strip() for part in args.arms.split(",") if part.strip()]
    for arm in arms:
        if arm not in CONTEXT_ARMS:
            parser.error(f"bilinmeyen arm: {arm}")
    seeds = [int(part) for part in args.seeds.split(",") if part.strip()]

    vocab = Vocab.load(args.vocab)
    config = ModelConfig(
        d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads,
        ffn_dim=args.ffn_dim, vocab_size=vocab.total_size,
        max_seq_len=max(args.contexts),
    )

    if args.single_arm is not None:
        # Alt surec: tek arm, izole bellek olcumu.
        if args.result_json is None or args.prepared_train_dir is None:
            parser.error("--single-arm ic icin --result-json ve --prepared-train-dir gerekir")
        valid_shards = load_valid_shards(args.valid_dir, args.valid_tokens)
        try:
            result = run_one(
                args, args.single_arm, seeds[0], args.prepared_train_dir,
                valid_shards, vocab, byte_lengths(vocab), config, args.output_dir)
        finally:
            for shard in valid_shards.values():
                shard.close()
        args.result_json.write_text(
            json.dumps(result, ensure_ascii=False), encoding="utf-8")
        return

    train_dir = materialize_train_shards(
        args.data_dir, args.train_shards_per_lang, args.output_dir / "train_shards")
    print(f"[pilot] model {config.d_model}d x {config.n_layers}L "
          f"({config.parameter_count} parametre), vocab {vocab.total_size}, "
          f"train shards {len(list(train_dir.glob('*.btok')))}, "
          f"token butcesi {args.token_budget}", flush=True)

    results: list[dict] = []
    for seed in seeds:
        for arm in arms:
            result_path = args.output_dir / f".result_{arm}_seed{seed}.json"
            command = [
                sys.executable, str(Path(__file__).resolve()), *sys.argv[1:],
                "--single-arm", arm, "--seeds", str(seed),
                "--result-json", str(result_path),
                "--prepared-train-dir", str(train_dir),
            ]
            print(f"[pilot] alt surec: {arm} seed={seed}", flush=True)
            subprocess.run(command, check=True)
            result = json.loads(result_path.read_text(encoding="utf-8"))
            # JSON anahtarlari str'e cevirir; uzunluk anahtarlarini int'e geri al.
            result["final_eval"] = {
                language: {int(length): cell for length, cell in cells.items()}
                for language, cells in result["final_eval"].items()
            }
            result["final_val_loss_by_length"] = {
                int(length): loss
                for length, loss in result["final_val_loss_by_length"].items()
            }
            results.append(result)
            result_path.unlink(missing_ok=True)

    target_loss = _annotate_targets(results, args.target_loss)
    table = render_markdown(results, target_loss)
    (args.output_dir / "results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.output_dir / "summary.md").write_text(table + "\n", encoding="utf-8")
    print(table, flush=True)
    print(f"[pilot] sonuclar: {args.output_dir / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
