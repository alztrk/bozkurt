"""GPU benchmark protokolu: esit butce, adim basina token muhasebesi, faz bazli olcum.

Amac: Progressive Context'in sabit seq512'ye gore bildirilen %41,6 hiz
farkini denetlenebilir bicimde olcmek. Tum kollar:

- AYNI toplam gercek token butcesini,
- AYNI optimizer-adim sayisini (adim basina ayni token),
- AYNI effective batch'i (mikro-batch x gradient birikimi)

kullanir. Padding tokenlari throughput'a sayilmaz. Sureler ayri ayri
(warmup, validasyon, batcher yeniden kurulum, checkpoint) ve faz bazinda
raporlanir; toplam throughput = gercek islenen token / toplam sure.

Kollar (yuzde = token butcesi payi):
  A 512            B 1024             C 2048
  D 512:0.60 1024:0.25 2048:0.15
  E 256:0.20 512:0.40 1024:0.25 2048:0.15
  F 512:0.80 2048:0.20

Ornek (CPU duman testi):
  .venv\\Scripts\\python.exe scripts/gpu_bench_protocol.py --device cpu \\
    --token-budget 4096 --batch-tokens 2048 --grad-accum 2 --arms A,D \\
    --d-model 32 --n-layers 2 --n-heads 4 --ffn-dim 64 \\
    --seq-eval-lengths 512 --eval-batches 1 --output-dir checkpoints/bench_smoke

Ornek (GPU, tek kol):
  python scripts/gpu_bench_protocol.py --device cuda --precision bf16 \\
    --model-size 50m --dev-validation --arms D --seeds 17 \\
    --token-budget 20000000 --batch-tokens 4096 --grad-accum 2 \\
    --seq-eval-lengths 512,1024,2048 --eval-every 500 --eval-batches 20 \\
    --output-dir checkpoints/bench_protocol/50m_D

GPU kullanmadan da calisir (CPU duman testi); GPU kosusu yalnizca
--device cuda ile baslar. Optimizer secenegi bu harness'ta YALNIZ etikettir:
gercek optimizer karsilastirmasi GPU kosusunda yapilir.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

# scheduler_context_pilot ile ayni dizinden import (script olarak calisirken
# sys.path[0] zaten scripts/; testlerde scripts/ yolu eklenir).
_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from scheduler_context_pilot import (  # noqa: E402  (yol kurulumundan sonra)
    _MemorySampler,
    _weighted_tokens_per_second,
)

from bozkurt.config import MODEL_SIZES, ModelConfig, get_model_config  # noqa: E402
from bozkurt.dataset import (  # noqa: E402
    TokenBatcher,
    Vocab,
    fingerprint_of_vocab,
    load_shard,
)
from bozkurt.model.transformer import CausalTransformer  # noqa: E402
from bozkurt.optimizer import ScheduleFreePlus  # noqa: E402
from bozkurt.train import (  # noqa: E402
    _lr_at,  # uretim LR formulu ile birebir ayni kalsin diye ozel fonksiyon
    chunked_cross_entropy,
    parse_seq_schedule,
)

PROTOCOL_VERSION = 1

ARM_SCHEDULES: dict[str, str] = {
    "A": "512:1.0",
    "B": "1024:1.0",
    "C": "2048:1.0",
    "D": "512:0.6,1024:0.25,2048:0.15",
    "E": "256:0.2,512:0.4,1024:0.25,2048:0.15",
    "F": "512:0.8,2048:0.2",
}

OPTIMIZER_LABELS = ("adamw_wsd", "schedule_free", "schedule_free_plus", "scale")
BATCH_TOKEN_CANDIDATES = (2048, 4096, 8192, 16384)
DEFAULT_VALIDATION_LENGTHS = (512, 1024, 2048)


# --------------------------------------------------------------------------- #
# Planlama: tum kollarda esit token / esit optimizer-adim / esit effective batch
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class PhasePlan:
    """Bir seq fazi: adim araligi ve mikro-batch/birikim bicimi."""

    index: int
    seq_len: int
    token_fraction: float
    steps: int
    start_step: int
    end_step: int
    micro_batch: int
    grad_accum: int

    @property
    def tokens_per_step(self) -> int:
        return self.micro_batch * self.seq_len * self.grad_accum

    @property
    def tokens(self) -> int:
        return self.steps * self.tokens_per_step


def plan_steps(token_budget: int, batch_tokens: int) -> tuple[int, int, int]:
    """(adim, planlanan token, artan token). Butce batch'e tam bolunmezse kirpilir."""
    if token_budget < 1 or batch_tokens < 1:
        raise ValueError("token butcesi ve batch token pozitif olmali")
    steps = token_budget // batch_tokens
    if steps < 1:
        raise ValueError(
            f"token butcesi cok kucuk: {token_budget} < batch token {batch_tokens}")
    planned = steps * batch_tokens
    return steps, planned, token_budget - planned


def allocate_steps(total_steps: int, fractions: list[float]) -> list[int]:
    """En buyuk-kalan yontemi; mumkunse her faza en az bir adim.

    Toplam her zaman total_steps'tir; boylece faz tokenlari toplami butceyi
    birebir tutar.
    """
    count = len(fractions)
    if count == 0:
        raise ValueError("faz listesi bos")
    if total_steps < 1:
        raise ValueError("adim sayisi pozitif olmali")
    if abs(sum(fractions) - 1.0) > 1e-6:
        raise ValueError(f"faz oranlari 1.0'a toplanmali (toplam {sum(fractions)})")
    if total_steps < count:
        # Adim yetmiyor: en buyuk oranli fazlar birer adim alir.
        chosen = sorted(range(count), key=lambda i: (-fractions[i], i))[:total_steps]
        return [1 if index in chosen else 0 for index in range(count)]
    raw = [total_steps * fraction for fraction in fractions]
    counts = [int(math.floor(value)) for value in raw]
    for index in range(count):
        if counts[index] == 0:
            donor = max(range(count), key=lambda k: counts[k])
            counts[donor] -= 1
            counts[index] = 1
    remaining = total_steps - sum(counts)
    order = sorted(range(count), key=lambda i: (-(raw[i] - counts[i]), i))
    for offset in range(remaining):
        counts[order[offset % count]] += 1
    return counts


def micro_shape(seq_len: int, batch_tokens: int, grad_accum: int) -> tuple[int, int]:
    """(efektif birikim, mikro-batch). mikro x seq x birikim == batch_tokens.

    Istenen birikim, seq uzunlugu yuzunden uygulanamiyorsa kucultulur; token
    butcesi yine tam tutar (mikro-batch buyur). Ornek: batch 2048, seq 2048,
    istenen birikim 2 -> birikim 1, mikro-batch 1.
    """
    if seq_len < 1 or batch_tokens < 1 or grad_accum < 1:
        raise ValueError("seq_len, batch_tokens ve grad_accum pozitif olmali")
    if batch_tokens % seq_len:
        raise ValueError(
            f"batch token {batch_tokens} seq {seq_len}'e tam bolunmeli "
            "(esit effective batch garantisi)")
    for grad in range(grad_accum, 0, -1):
        if batch_tokens % (grad * seq_len) == 0:
            return grad, batch_tokens // (grad * seq_len)
    raise ValueError("uygun birikim bulunamadi")  # pratikte ulasilmaz


def plan_arm(
    arm: str, total_steps: int, batch_tokens: int, grad_accum: int
) -> list[PhasePlan]:
    """Kolu faz planina cevir; token toplami total_steps x batch_tokens."""
    if arm not in ARM_SCHEDULES:
        raise ValueError(f"bilinmeyen kol: {arm}")
    schedule = parse_seq_schedule(ARM_SCHEDULES[arm])
    counts = allocate_steps(total_steps, [fraction for _, fraction in schedule])
    phases: list[PhasePlan] = []
    start = 1
    for (seq_len, fraction), steps in zip(schedule, counts):
        if steps == 0:
            continue
        grad, micro = micro_shape(seq_len, batch_tokens, grad_accum)
        phase = PhasePlan(
            index=len(phases), seq_len=seq_len, token_fraction=fraction,
            steps=steps, start_step=start, end_step=start + steps - 1,
            micro_batch=micro, grad_accum=grad,
        )
        if phase.tokens_per_step != batch_tokens:
            raise AssertionError("faz token/adim butcesi tutmadi")
        phases.append(phase)
        start += steps
    if start != total_steps + 1:
        raise AssertionError("faz adimlari toplami planlanan adima esit degil")
    return phases


def phase_for_step(phases: list[PhasePlan], step: int) -> PhasePlan:
    for phase in phases:
        if phase.start_step <= step <= phase.end_step:
            return phase
    raise ValueError(f"adim {step} hicbir faza ait degil")


def phase_seed(seed: int, phase_index: int, seq_len: int) -> int:
    """train.py `_phase_seed` ile ayni deterministik akis."""
    return seed + 1009 * phase_index + seq_len


def resolve_warmup_steps(value: int | None, steps: int) -> int:
    if value is None:
        return min(steps, max(1, steps // 50))
    return max(0, min(int(value), steps))


# --------------------------------------------------------------------------- #
# Token muhasebesi: gercek token (padding haric), batch hash'leri, tekrar testi
# --------------------------------------------------------------------------- #
def count_real_tokens(inputs: torch.Tensor, pad_token_id: int | None = None) -> int:
    """Padding tokenlari haric gercek token sayisi."""
    total = int(inputs.numel())
    if pad_token_id is None:
        return total
    return total - int((inputs == int(pad_token_id)).sum())


def batch_digest(inputs: torch.Tensor, targets: torch.Tensor | None = None) -> int:
    """Batch iceriginin 64-bit parmak izi (tekrar/atlama denetimi icin)."""
    hasher = hashlib.blake2b(digest_size=8)
    for tensor in (inputs, targets):
        if tensor is None:
            continue
        array = np.ascontiguousarray(tensor.detach().to(torch.int64).cpu().numpy())
        hasher.update(array.tobytes())
    return int.from_bytes(hasher.digest(), "little")


@dataclass(slots=True)
class PhaseAccounting:
    index: int
    seq_len: int
    planned_tokens: int
    steps: int
    micro_batches: int = 0
    real_tokens: int = 0
    padding_tokens: int = 0
    first_batch: dict | None = None
    last_batch: dict | None = None
    _seen: set[int] = field(default_factory=set, repr=False)

    @property
    def unique_batches(self) -> int:
        return len(self._seen)

    @property
    def duplicate_batches(self) -> int:
        return self.micro_batches - len(self._seen)


class TokenAccounting:
    """Her mikro-batch'i kaydeder; faz ve toplam token butcesini dogrular."""

    def __init__(self, phases: list[PhasePlan]) -> None:
        self._phases = [
            PhaseAccounting(
                index=phase.index, seq_len=phase.seq_len,
                planned_tokens=phase.tokens, steps=phase.steps,
            )
            for phase in phases
        ]
        self._seen: set[int] = set()
        self.duplicate_batches = 0

    @property
    def phases(self) -> list[PhaseAccounting]:
        return self._phases

    @property
    def total_real_tokens(self) -> int:
        return sum(phase.real_tokens for phase in self._phases)

    @property
    def total_padding_tokens(self) -> int:
        return sum(phase.padding_tokens for phase in self._phases)

    def record(
        self,
        phase_index: int,
        step: int,
        micro_index: int,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        pad_token_id: int | None = None,
    ) -> dict:
        phase = self._phases[phase_index]
        real = count_real_tokens(inputs, pad_token_id)
        padding = int(inputs.numel()) - real
        digest = batch_digest(inputs, targets)
        if digest in self._seen:
            self.duplicate_batches += 1
        self._seen.add(digest)
        phase._seen.add(digest)
        phase.micro_batches += 1
        phase.real_tokens += real
        phase.padding_tokens += padding
        summary = {
            "step": step,
            "micro": micro_index,
            "hash": f"{digest:016x}",
            "first_token": int(inputs[0, 0]),
            "last_target": int(targets[-1, -1]),
            "tokens": real,
        }
        if phase.first_batch is None:
            phase.first_batch = summary
        phase.last_batch = summary
        return summary

    def summary(self) -> dict:
        phases = [
            {
                "index": phase.index,
                "seq_len": phase.seq_len,
                "steps": phase.steps,
                "planned_tokens": phase.planned_tokens,
                "processed_tokens": phase.real_tokens,
                "padding_tokens": phase.padding_tokens,
                "match": phase.real_tokens == phase.planned_tokens,
                "micro_batches": phase.micro_batches,
                "unique_batches": phase.unique_batches,
                "duplicate_batches": phase.duplicate_batches,
                "first_batch": phase.first_batch,
                "last_batch": phase.last_batch,
            }
            for phase in self._phases
        ]
        planned = sum(phase.planned_tokens for phase in self._phases)
        processed = self.total_real_tokens
        return {
            "planned_tokens": planned,
            "processed_tokens": processed,
            "padding_tokens": self.total_padding_tokens,
            "match": processed == planned,
            "phase_match": all(cell["match"] for cell in phases),
            "duplicate_batches": self.duplicate_batches,
            "unique_batches": len(self._seen),
            "micro_batches": sum(phase.micro_batches for phase in self._phases),
            "phases": phases,
        }


# --------------------------------------------------------------------------- #
# Sure muhasebesi
# --------------------------------------------------------------------------- #
@dataclass(slots=True)
class Timing:
    setup_s: float = 0.0          # model + optimizer kurulumu
    step_s: float = 0.0           # adim dongusu (veri bekleme dahil)
    forward_s: float = 0.0
    backward_s: float = 0.0
    optimizer_s: float = 0.0
    data_wait_s: float = 0.0
    step_other_s: float = 0.0
    validation_s: float = 0.0
    rebuild_s: float = 0.0        # batcher yeniden kurulumu (ilk kurulum dahil)
    checkpoint_s: float = 0.0
    warmup_s: float = 0.0         # step_s'in alt kumesi

    def breakdown(self, total_s: float) -> list[dict]:
        accounted = (
            self.setup_s + self.step_s + self.validation_s
            + self.rebuild_s + self.checkpoint_s
        )
        rows = [
            ("Kurulum (model+optimizer)", self.setup_s, False),
            ("Adim dongusu", self.step_s, False),
            ("  warmup (alt kume)", self.warmup_s, True),
            ("  veri bekleme (alt kume)", self.data_wait_s, True),
            ("  forward", self.forward_s, True),
            ("  backward", self.backward_s, True),
            ("  optimizer + clip", self.optimizer_s, True),
            ("  diger adim", self.step_other_s, True),
            ("Validasyon (dev)", self.validation_s, False),
            ("Batcher yeniden kurulum", self.rebuild_s, False),
            ("Checkpoint", self.checkpoint_s, False),
            ("Hesaba katilmayan", total_s - accounted, False),
            ("TOPLAM", total_s, False),
        ]
        return [
            {"label": label, "seconds": seconds, "subset": subset}
            for label, seconds, subset in rows
        ]


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def autocast_context(device: torch.device, precision: str):
    enabled = precision == "bf16"
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=enabled)


def estimate_flops_per_token(config: ModelConfig, seq_len: int) -> float:
    """Kaba fwd+bwd FLOP tahmini: 6N + 12*L*d*seq (nedensel dikkat terimi).

    MFU icin yaklasiktir; embedding disi terimler ve dikkat tam hesabi
    basitlestirilmistir. Karsilastirma ayni formulle yapildigi icin yon bilgisi
    guvenilir, mutlak MFU yaklasiktir.
    """
    return 6.0 * config.parameter_count + 12.0 * config.effective_n_layers * config.d_model * seq_len


# --------------------------------------------------------------------------- #
# Veri secimi: egitim ve DEVELOPMENT dogrulama (nihai holdout'a asla dokunma)
# --------------------------------------------------------------------------- #
def select_train_dev_paths(
    data_dir: Path,
    shard_glob: str,
    train_per_language: int,
    dev_per_language: int,
) -> tuple[list[Path], dict[str, list[Path]]]:
    """Egitim ve dev yollarini ayirir; ikisi de ayni data_dir agacindandir.

    Her dil grubunda ilk `train_per_language` shard egitim, sonraki
    `dev_per_language` shard development dogrulama icindir. Boylece dev
    dilimi egitimden ayridir ve nihai holdout (orn. data/subsets_v7/holdout)
    hicbir zaman okunmaz.
    """
    data_dir = Path(data_dir)
    if train_per_language < 1:
        raise ValueError("egitim shard sayisi pozitif olmali")
    if dev_per_language < 0:
        raise ValueError("dev shard sayisi negatif olamaz")
    paths = sorted(data_dir.glob(shard_glob))
    if not paths:
        raise ValueError(f"{data_dir} altinda shard bulunamadi: {shard_glob}")
    # Nihai holdout protokole giremez: yanlislikla ayni agacta bulunursa dur.
    for path in paths:
        if "holdout" in path.relative_to(data_dir).parts:
            raise ValueError(
                f"nihai holdout protokole dahil edilemez: {path} "
                "(development dilimi data-dir icinden secilir)")
    groups: dict[str, list[Path]] = {}
    for path in paths:
        relative = path.relative_to(data_dir)
        language = relative.parts[0] if len(relative.parts) > 1 else "all"
        groups.setdefault(language, []).append(path)
    train: list[Path] = []
    dev: dict[str, list[Path]] = {}
    for language in sorted(groups):
        group = groups[language]
        needed = train_per_language + dev_per_language
        if len(group) < needed:
            raise ValueError(
                f"{language}: {needed} shard gerekli, {len(group)} var")
        train.extend(group[:train_per_language])
        if dev_per_language:
            dev[language] = group[train_per_language:train_per_language + dev_per_language]
    return train, dev


def token_byte_lengths(vocab: Vocab) -> np.ndarray:
    lengths = np.zeros(vocab.total_size, dtype=np.int64)
    for token in range(vocab.total_size):
        lengths[token] = len(vocab.decode_bytes([token]))
    return lengths


# --------------------------------------------------------------------------- #
# Development validasyonu
# --------------------------------------------------------------------------- #
def evaluate_development(
    model: CausalTransformer,
    dev_shards_by_language: dict[str, list],
    lengths: tuple[int, ...],
    batch_tokens: int,
    batches: int,
    seed: int,
    device: torch.device,
    precision: str,
    token_bytes: np.ndarray | None = None,
    ce_chunk: int = 4096,
) -> dict[str, dict[int, dict[str, float]]]:
    """Sabit pencere tohumuyla, her uzunlukta esit token olcekli dev degerlendirmesi.

    Batch uzunlukla olceklenir (token/batch sabit) ve batcher her olcumde ayni
    sabit tohumla reset edilir; boylece farkli kollar birebir ayni pencereleri
    gorur.
    """
    results: dict[str, dict[int, dict[str, float]]] = {}
    model.eval()
    try:
        with torch.no_grad():
            for language in sorted(dev_shards_by_language):
                shards = dev_shards_by_language[language]
                results[language] = {}
                for length in lengths:
                    batch = max(1, batch_tokens // length)
                    batcher = TokenBatcher(
                        shards, length, batch, mode="stream", seed=seed + length)
                    batcher.reset(seed + length)
                    loss_sum = 0.0
                    tokens = 0
                    byte_sum = 0
                    for _ in range(batches):
                        inputs, targets = batcher.next_batch()
                        inputs = inputs.to(device)
                        targets = targets.to(device)
                        with autocast_context(device, precision):
                            logits = model(inputs)
                            loss = chunked_cross_entropy(
                                logits, targets, chunk_tokens=ce_chunk)
                        count = int(targets.numel())
                        loss_sum += float(loss) * count
                        tokens += count
                        if token_bytes is not None:
                            ids = targets.detach().cpu().numpy()
                            if int(ids.max(initial=-1)) >= len(token_bytes):
                                raise ValueError(
                                    "hedef token kimligi sozluk boyutunu asiyor; "
                                    "--vocab veriyle uyusmuyor")
                            byte_sum += int(token_bytes[ids].sum())
                    mean = loss_sum / max(1, tokens)
                    cell: dict[str, float] = {"loss": mean, "tokens": tokens}
                    if token_bytes is not None and byte_sum:
                        cell["bytes"] = byte_sum
                        cell["bpb"] = mean / math.log(2) * tokens / byte_sum
                    results[language][length] = cell
    finally:
        model.train()
    return results


def mean_validation_loss(cells: dict[str, dict[int, dict[str, float]]]) -> float:
    values = [cell["loss"] for language in cells.values() for cell in language.values()]
    return statistics.fmean(values) if values else float("nan")


# --------------------------------------------------------------------------- #
# Tek kosu
# --------------------------------------------------------------------------- #
def is_schedule_free(optimizer_label: str) -> bool:
    """Schedule-Free aileleri kendi x/y agirlik yonetimini yapar."""
    return optimizer_label in ("schedule_free", "schedule_free_plus")


def build_optimizer(
    optimizer_label: str,
    model: CausalTransformer,
    learning_rate: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    """P3 optimizer karsilastirmasi icin gercek optimizer baglama.

    - adamw_wsd: torch.optim.AdamW (harici WSD LR zamanlamasi uygulanir).
    - schedule_free: ScheduleFreeAdamW (sqrt(d) gomme olcegi ile).
    - schedule_free_plus: ScheduleFreePlus (sqrt(d) gomme olcegi ile).
    - scale: SCALE (sutun normalizasyonlu).

    Schedule-Free ailelerinde harici LR zamanlamasi UYGULANMAZ (kendi
    interpolasyonlari vardir); LR sabittir ve `train()`/`eval()` gecisleri
    run_single icinde yonetilir.
    """
    if optimizer_label not in OPTIMIZER_LABELS:
        raise ValueError(f"bilinmeyen optimizer etiketi: {optimizer_label}")
    if optimizer_label == "adamw_wsd":
        return torch.optim.AdamW(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    if optimizer_label == "schedule_free":
        from bozkurt.optimizer import ScheduleFreeAdamW

        return ScheduleFreeAdamW(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    if optimizer_label == "schedule_free_plus":
        from bozkurt.optimizer import ScheduleFreePlus

        return ScheduleFreePlus(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    from bozkurt.optimizer import SCALE

    embedding = getattr(model, "token_embedding", None)
    embed_id = id(embedding.weight) if embedding is not None else -1
    main_matrix, main_embed, oned = [], [], []
    for _name, param in model.named_parameters():
        if param.ndim < 2:
            oned.append(param)
        elif id(param) == embed_id:
            main_embed.append(param)
        else:
            main_matrix.append(param)
    groups = [
        {"params": main_matrix, "role": "main", "col_dim": 1},
        {"params": main_embed, "role": "main", "col_dim": 0},
        {"params": oned, "role": "oned", "col_dim": 1},
    ]
    return SCALE(groups, lr=learning_rate, weight_decay=weight_decay)


def run_single(
    args: argparse.Namespace,
    arm: str,
    seed: int,
    train_shards: list,
    dev_shards_by_language: dict[str, list],
    token_bytes: np.ndarray | None,
    config: ModelConfig,
    device: torch.device,
    output_dir: Path,
) -> dict:
    steps, planned_tokens, remainder = plan_steps(args.token_budget, args.batch_tokens)
    phases = plan_arm(arm, steps, args.batch_tokens, args.grad_accum)
    if max(phase.seq_len for phase in phases) > config.max_seq_len:
        raise ValueError("faz seq uzunlugu model baglamini asiyor")
    warmup_steps = resolve_warmup_steps(args.warmup_steps, steps)
    log_interval = args.log_interval if args.log_interval > 0 else max(1, steps // 8)
    tag = run_tag(arm, seed, args.batch_tokens, args.optimizer)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    timing = Timing()
    run_start = time.perf_counter()
    with _MemorySampler() as memory:
        setup_start = time.perf_counter()
        model = CausalTransformer(config).to(device)
        model.train()
        optimizer = build_optimizer(
            args.optimizer, model, args.learning_rate, args.weight_decay)
        if is_schedule_free(args.optimizer):
            # Schedule-Free y agirliklariyla egitir; eval() x'e gecirir.
            optimizer.train()
        lr_state = SimpleNamespace(
            learning_rate=args.learning_rate,
            lr_schedule=args.lr_schedule,
            warmup_steps=warmup_steps,
            steps=steps,
            lr_min_ratio=args.lr_min_ratio,
            wsd_warmup_frac=args.wsd_warmup_frac,
            wsd_stable_frac=args.wsd_stable_frac,
            wsd_decay=args.wsd_decay,
        )
        _sync(device)
        timing.setup_s = time.perf_counter() - setup_start
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        accounting = TokenAccounting(phases)
        phase_stats: dict[int, dict[str, float]] = {
            phase.index: {
                "elapsed_s": 0.0, "forward_s": 0.0, "backward_s": 0.0,
                "optimizer_s": 0.0, "data_wait_s": 0.0, "rebuild_s": 0.0,
            }
            for phase in phases
        }
        events: list[dict] = []
        validation_history: list[dict] = []
        grad_norms: list[float] = []
        step_records: list[dict] = []
        batcher = None
        current_phase = -1
        last_lr = 0.0
        last_loss = float("nan")

        def run_validation(step: int) -> float:
            if not dev_shards_by_language:
                return float("nan")
            sf = is_schedule_free(args.optimizer)
            started = time.perf_counter()
            if sf:
                optimizer.eval()  # validasyon x (eval) agirliklariyla yapilir
            try:
                cells = evaluate_development(
                    model, dev_shards_by_language, args.seq_eval_lengths,
                    args.batch_tokens, args.eval_batches, seed, device,
                    args.precision, token_bytes, args.ce_chunk,
                )
            finally:
                if sf:
                    optimizer.train()
            elapsed = time.perf_counter() - started
            timing.validation_s += elapsed
            loss_mean = mean_validation_loss(cells)
            entry = {
                "step": step,
                "tokens_processed": accounting.total_real_tokens,
                "wall_s": time.perf_counter() - run_start,
                "validation_s": elapsed,
                "mean_loss": loss_mean,
                "by_language": cells,
            }
            validation_history.append(entry)
            events.append({
                "event": "validation", "step": step,
                "mean_loss": loss_mean, "elapsed_s": elapsed,
            })
            return elapsed

        def save_checkpoint(step: int) -> float:
            path = checkpoint_dir / f"{tag}.pt"
            temporary = path.with_suffix(".pt.tmp")
            started = time.perf_counter()
            sf = is_schedule_free(args.optimizer)
            if sf:
                optimizer.eval()  # checkpoint x (eval) agirliklariyla kaydedilir
            payload = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "config": asdict(config),
                "step": step,
                "tokens_processed": accounting.total_real_tokens,
                "arm": arm,
                "seed": seed,
                "seq_plan": ARM_SCHEDULES[arm],
                "batch_tokens": args.batch_tokens,
                "optimizer_label": args.optimizer,
            }
            torch.save(payload, temporary)
            temporary.replace(path)
            if sf:
                optimizer.train()
            elapsed = time.perf_counter() - started
            timing.checkpoint_s += elapsed
            events.append({
                "event": "checkpoint", "step": step,
                "path": str(path), "elapsed_s": elapsed,
            })
            return elapsed

        for step in range(1, steps + 1):
            phase = phase_for_step(phases, step)
            extra_s = 0.0
            if phase.index != current_phase:
                rebuild_start = time.perf_counter()
                batcher = TokenBatcher(
                    train_shards, phase.seq_len, phase.micro_batch,
                    mode="stream",
                    seed=phase_seed(seed, phase.index, phase.seq_len),
                )
                _sync(device)
                rebuild_s = time.perf_counter() - rebuild_start
                timing.rebuild_s += rebuild_s
                phase_stats[phase.index]["rebuild_s"] += rebuild_s
                extra_s += rebuild_s
                current_phase = phase.index
                events.append({
                    "event": "seq_phase", "step": step,
                    "phase": phase.index, "seq_len": phase.seq_len,
                    "micro_batch": phase.micro_batch,
                    "grad_accum": phase.grad_accum,
                    "tokens_per_step": phase.tokens_per_step,
                    "rebuild_s": rebuild_s,
                })

            if is_schedule_free(args.optimizer):
                # Kendi x/y interpolasyonu var: harici LR zamanlamasi uygulanmaz.
                last_lr = args.learning_rate
            else:
                last_lr = _lr_at(step - 1, lr_state)
            for group in optimizer.param_groups:
                group["lr"] = last_lr

            step_started = time.perf_counter()
            step_tokens_before = accounting.total_real_tokens
            forward_s = backward_s = data_s = 0.0
            micro_loss = torch.zeros((), device=device)
            optimizer.zero_grad(set_to_none=True)
            for micro in range(phase.grad_accum):
                data_started = time.perf_counter()
                inputs, targets = batcher.next_batch()
                # Hash/muhasebe CPU tensorlari uzerinde: GPU senkronu yaratmaz.
                accounting.record(
                    phase.index, step, micro, inputs, targets,
                    pad_token_id=args.pad_token_id,
                )
                inputs = inputs.to(device)
                targets = targets.to(device)
                _sync(device)
                data_s += time.perf_counter() - data_started

                forward_started = time.perf_counter()
                with autocast_context(device, args.precision):
                    logits = model(inputs)
                    loss = chunked_cross_entropy(
                        logits, targets, chunk_tokens=args.ce_chunk)
                _sync(device)
                forward_s += time.perf_counter() - forward_started

                backward_started = time.perf_counter()
                (loss / phase.grad_accum).backward()
                _sync(device)
                backward_s += time.perf_counter() - backward_started
                micro_loss = micro_loss + loss.detach()

            optimizer_started = time.perf_counter()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), args.max_grad_norm)
            if isinstance(optimizer, ScheduleFreePlus):
                # Polyak adimi kayip degerini ister (resmi arayuz).
                optimizer.step(function_value=float(micro_loss) / phase.grad_accum)
            else:
                optimizer.step()
            _sync(device)
            optimizer_s = time.perf_counter() - optimizer_started

            step_elapsed = time.perf_counter() - step_started
            step_tokens = accounting.total_real_tokens - step_tokens_before
            last_loss = float(micro_loss) / phase.grad_accum
            grad_norms.append(float(grad_norm))

            timing.step_s += step_elapsed
            timing.forward_s += forward_s
            timing.backward_s += backward_s
            timing.optimizer_s += optimizer_s
            timing.data_wait_s += data_s
            timing.step_other_s += max(
                0.0, step_elapsed - (forward_s + backward_s + data_s + optimizer_s))
            if step <= warmup_steps:
                timing.warmup_s += step_elapsed
            stats = phase_stats[phase.index]
            stats["elapsed_s"] += step_elapsed
            stats["forward_s"] += forward_s
            stats["backward_s"] += backward_s
            stats["optimizer_s"] += optimizer_s
            stats["data_wait_s"] += data_s

            validation_s = 0.0
            checkpoint_s = 0.0
            if args.eval_every > 0 and step % args.eval_every == 0:
                validation_s += run_validation(step)
            if args.checkpoint_every > 0 and step % args.checkpoint_every == 0:
                checkpoint_s += save_checkpoint(step)
            step_records.append({
                "step": step,
                "phase": phase.index,
                "seq_len": phase.seq_len,
                "tokens": step_tokens,
                "train_s": step_elapsed,
                "elapsed_s": step_elapsed + extra_s + validation_s + checkpoint_s,
            })

        if not accounting.summary()["match"]:
            summary = accounting.summary()
            raise RuntimeError(
                "token muhasebesi tutmadi: islenen "
                f"{summary['processed_tokens']} != planlanan {summary['planned_tokens']} "
                f"(padding {summary['padding_tokens']}); plan gercek token butcesi uzerindendir")
        if not validation_history or validation_history[-1]["step"] != steps:
            run_validation(steps)
        save_checkpoint(steps)
        total_s = time.perf_counter() - run_start
        cpu_s = time.process_time()

    peak_vram_allocated = (
        torch.cuda.max_memory_allocated(device) / 1024 ** 3
        if device.type == "cuda" else None)
    peak_vram_reserved = (
        torch.cuda.max_memory_reserved(device) / 1024 ** 3
        if device.type == "cuda" else None)

    # --- Faz sonuclari ---------------------------------------------------- #
    phase_results = []
    for phase in phases:
        stats = phase_stats[phase.index]
        account = accounting.phases[phase.index]
        elapsed = stats["elapsed_s"]
        tokens_per_second = account.real_tokens / elapsed if elapsed > 0 else 0.0
        mfu = None
        if args.peak_tflops:
            flops = account.real_tokens * estimate_flops_per_token(config, phase.seq_len)
            mfu = flops / elapsed / (args.peak_tflops * 1e12) if elapsed > 0 else None
        phase_results.append({
            "index": phase.index,
            "seq_len": phase.seq_len,
            "token_fraction": phase.token_fraction,
            "start_step": phase.start_step,
            "end_step": phase.end_step,
            "steps": phase.steps,
            "micro_batch": phase.micro_batch,
            "grad_accum": phase.grad_accum,
            "tokens_per_step": phase.tokens_per_step,
            "planned_tokens": phase.tokens,
            "processed_tokens": account.real_tokens,
            "padding_tokens": account.padding_tokens,
            "elapsed_s": elapsed,
            "tokens_per_second": tokens_per_second,
            "forward_s": stats["forward_s"],
            "backward_s": stats["backward_s"],
            "optimizer_s": stats["optimizer_s"],
            "data_wait_s": stats["data_wait_s"],
            "rebuild_s": stats["rebuild_s"],
            "micro_batches": account.micro_batches,
            "unique_batches": account.unique_batches,
            "duplicate_batches": account.duplicate_batches,
            "first_batch": account.first_batch,
            "last_batch": account.last_batch,
            "mfu": mfu,
        })

    # --- Hiz metrikleri: pilot tarzi agirlikli ortalama vs durust toplam --- #
    interval_records: list[dict] = []
    cumulative = 0
    for start in range(0, len(step_records), log_interval):
        chunk = step_records[start:start + log_interval]
        chunk_tokens = sum(record["tokens"] for record in chunk)
        chunk_elapsed = sum(record["elapsed_s"] for record in chunk)
        cumulative += chunk_tokens
        interval_records.append({
            "event": "train",
            "step": chunk[-1]["step"],
            "tokens_processed": cumulative,
            "tokens_per_second": chunk_tokens / chunk_elapsed if chunk_elapsed else 0.0,
        })
    pilot_weighted = (
        _weighted_tokens_per_second(interval_records) if interval_records else 0.0)
    interval_mean = (
        statistics.fmean(r["tokens_per_second"] for r in interval_records)
        if interval_records else 0.0)
    warm_records = [r for r in step_records if r["step"] <= warmup_steps]
    steady_records = [r for r in step_records if r["step"] > warmup_steps]

    def _rate(records: list[dict], key: str) -> float:
        tokens = sum(r["tokens"] for r in records)
        seconds = sum(r[key] for r in records)
        return tokens / seconds if seconds > 0 else 0.0

    total_tps = accounting.total_real_tokens / total_s if total_s > 0 else 0.0
    speed = {
        "total_tokens_per_second": total_tps,
        "train_loop_tokens_per_second": (
            accounting.total_real_tokens / timing.step_s if timing.step_s > 0 else 0.0),
        "pilot_weighted_tokens_per_second": pilot_weighted,
        "interval_mean_tokens_per_second": interval_mean,
        "interval_count": len(interval_records),
        "warmup_tokens_per_second": _rate(warm_records, "elapsed_s"),
        "steady_state_tokens_per_second": _rate(steady_records, "elapsed_s"),
        "steady_state_train_tokens_per_second": _rate(steady_records, "train_s"),
        "warmup_steps": warmup_steps,
        "log_interval": log_interval,
    }

    mfu_overall = None
    if args.peak_tflops:
        flops = sum(
            record["tokens"] * estimate_flops_per_token(config, record["seq_len"])
            for record in step_records)
        mfu_overall = (
            flops / timing.step_s / (args.peak_tflops * 1e12)
            if timing.step_s > 0 else None)

    final_validation = validation_history[-1] if validation_history else None
    target_reached = None
    if args.target_loss is not None:
        for entry in validation_history:
            if entry["mean_loss"] <= args.target_loss:
                target_reached = {
                    "step": entry["step"],
                    "tokens": entry["tokens_processed"],
                    "wall_s": entry["wall_s"],
                    "mean_loss": entry["mean_loss"],
                }
                break

    result = {
        "run": tag,
        "label": {
            "arm": arm,
            "seed": seed,
            "seq_plan": ARM_SCHEDULES[arm],
            "batch_tokens": args.batch_tokens,
            "optimizer": args.optimizer,
            "grad_accum_requested": args.grad_accum,
        },
        "device": str(device),
        "precision": args.precision,
        "model": {"params": config.parameter_count, "config": asdict(config)},
        "budget": {
            "token_budget": args.token_budget,
            "steps": steps,
            "batch_tokens": args.batch_tokens,
            "planned_tokens": planned_tokens,
            "remainder_tokens": remainder,
            "tokens_per_optimizer_step": args.batch_tokens,
        },
        "phases": phase_results,
        "timing": {
            **asdict(timing),
            "total_s": total_s,
            "cpu_s": cpu_s,
            "cpu_efficiency": cpu_s / total_s if total_s > 0 else 0.0,
            "breakdown": timing.breakdown(total_s),
        },
        "speed": speed,
        "accounting": accounting.summary(),
        "validation": {
            "dev_validation": bool(dev_shards_by_language),
            "source": "data-dir development dilimi (nihai holdout degil)",
            "final_mean_loss": (
                final_validation["mean_loss"] if final_validation else None),
            "final": final_validation["by_language"] if final_validation else None,
            "history": validation_history,
            "target_loss": args.target_loss,
            "target_reached": target_reached,
        },
        "memory": {
            "peak_rss_mb": memory.peak_mb,
            "peak_vram_allocated_gib": peak_vram_allocated,
            "peak_vram_reserved_gib": peak_vram_reserved,
        },
        "gradient_norm": {
            "final": grad_norms[-1] if grad_norms else None,
            "mean": statistics.fmean(grad_norms) if grad_norms else None,
            "max": max(grad_norms) if grad_norms else None,
        },
        "mfu": mfu_overall,
        "final_loss": last_loss,
        "final_learning_rate": last_lr,
        "step_records": step_records,
        "events": events,
        "checkpoint": str(checkpoint_dir / f"{tag}.pt"),
        "wall_s": total_s,
    }
    return result


# --------------------------------------------------------------------------- #
# Protokol kosusu + ciktilar
# --------------------------------------------------------------------------- #
def run_tag(arm: str, seed: int, batch_tokens: int, optimizer: str) -> str:
    return f"arm{arm}_seed{seed}_bt{batch_tokens}_{optimizer}"


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("--device cuda istendi ama CUDA yok")
    return device


def configure_threads(threads: int, device: torch.device) -> int:
    count = max(1, int(threads))
    if device.type == "cpu":
        # CPU olcumlerinde en fazla 3 thread (paylasimli makine kurali).
        count = min(count, 3)
    torch.set_num_threads(count)
    return count


def build_model_config(
    args: argparse.Namespace, vocab_size: int, max_seq_len: int
) -> ModelConfig:
    if args.model_size:
        config = get_model_config(args.model_size)
        if config.vocab_size != vocab_size:
            raise ValueError(
                f"model sozlugu {config.vocab_size}, veri sozlugu {vocab_size}")
    else:
        config = ModelConfig(
            d_model=args.d_model, n_layers=args.n_layers,
            n_heads=args.n_heads, ffn_dim=args.ffn_dim,
            vocab_size=vocab_size, max_seq_len=max_seq_len,
        )
    if max_seq_len > config.max_seq_len:
        config = replace(config, max_seq_len=max_seq_len)
    if is_schedule_free(args.optimizer):
        # P3 adayi: Schedule-Free + sqrt(d) gomme olcegi.
        config = replace(config, scale_embedding_by_sqrt_d=True)
    return config


def _max_sequence(args: argparse.Namespace) -> int:
    lengths = [
        int(part)
        for arm in args.arms
        for part, _fraction in parse_seq_schedule(ARM_SCHEDULES[arm])
    ]
    lengths.extend(args.seq_eval_lengths)
    return max(lengths)


def run_protocol(args: argparse.Namespace) -> list[dict]:
    device = resolve_device(args.device)
    threads = configure_threads(args.threads, device)
    data_dir = Path(args.data_dir)
    train_paths, dev_paths = select_train_dev_paths(
        data_dir, args.shard_glob, args.train_shards_per_lang,
        args.dev_shards_per_lang if args.dev_validation else 0,
    )
    expected_fingerprint = (
        fingerprint_of_vocab(args.vocab) if args.vocab else None)
    train_shards = [
        load_shard(path, expected_fingerprint=expected_fingerprint)
        for path in train_paths
    ]
    dev_shards_by_language = {
        language: [
            load_shard(path, expected_fingerprint=expected_fingerprint)
            for path in paths
        ]
        for language, paths in dev_paths.items()
    }
    vocab = Vocab.load(args.vocab) if args.vocab else None
    token_bytes = token_byte_lengths(vocab) if vocab is not None else None
    config = build_model_config(args, train_shards[0].vocab_size, _max_sequence(args))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    try:
        for seed in args.seeds:
            for arm in args.arms:
                print(
                    f"[bench] arm={arm} seed={seed} batch_tokens={args.batch_tokens} "
                    f"grad_accum={args.grad_accum} optimizer={args.optimizer} "
                    f"device={device} threads={threads}",
                    flush=True,
                )
                result = run_single(
                    args, arm, seed, train_shards, dev_shards_by_language,
                    token_bytes, config, device, output_dir,
                )
                results.append(result)
                timing = result["timing"]
                print(
                    f"[bench]   {result['run']}: steps={result['budget']['steps']} "
                    f"tokens={result['accounting']['processed_tokens']}"
                    f"/{result['accounting']['planned_tokens']} "
                    f"total={timing['total_s']:.2f}s "
                    f"tok/s={result['speed']['total_tokens_per_second']:.0f} "
                    f"(pilot-AM={result['speed']['pilot_weighted_tokens_per_second']:.0f})",
                    flush=True,
                )
    finally:
        for shard in train_shards:
            shard.close()
        for shards in dev_shards_by_language.values():
            for shard in shards:
                shard.close()

    meta = {
        "protocol_version": PROTOCOL_VERSION,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "command": " ".join(sys.argv),
        "device": str(device),
        "threads": threads,
        "data_dir": str(data_dir),
        "shard_glob": args.shard_glob,
        "vocab": str(args.vocab) if args.vocab else None,
        "arms": list(args.arms),
        "seeds": list(args.seeds),
        "token_budget": args.token_budget,
        "batch_tokens": args.batch_tokens,
        "grad_accum": args.grad_accum,
        "optimizer": args.optimizer,
        "dev_validation": bool(args.dev_validation),
        "seq_eval_lengths": list(args.seq_eval_lengths),
        "note": (
            "Optimizer etiketi yalniz tasinir; gercek P3 karsilastirmasi GPU'da. "
            "Dev validasyon data-dir icindendir; nihai holdout kullanilmaz."
        ),
    }
    write_outputs(results, args, output_dir, meta)
    return results


def write_outputs(
    results: list[dict], args: argparse.Namespace, output_dir: Path, meta: dict
) -> None:
    payload = {
        "protocol_version": PROTOCOL_VERSION,
        "meta": meta,
        "runs": results,
    }
    json_path = Path(args.json_out) if args.json_out else output_dir / "results.json"
    md_path = Path(args.md_out) if args.md_out else output_dir / "summary.md"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(render_markdown(results, meta), encoding="utf-8")


def render_markdown(results: list[dict], meta: dict) -> str:
    lines = [
        f"# GPU Benchmark Protokolu - {meta['generated_at']}",
        "",
        f"- Cihaz: `{meta['device']}` ({meta['threads']} thread)",
        f"- Token butcesi / batch token / birikim: "
        f"{meta['token_budget']} / {meta['batch_tokens']} / {meta['grad_accum']}",
        f"- Dev validasyon: {meta['dev_validation']} "
        f"(uzunluklar {','.join(str(x) for x in meta['seq_eval_lengths'])})",
        "- Not: optimizer gercek sinifa baglidir (adamw_wsd/AdamW, schedule_free/ScheduleFreeAdamW, schedule_free_plus/ScheduleFreePlus, scale/SCALE); Schedule-Free'ta harici LR zamanlamasi uygulanmaz ve validasyon/checkpoint x (eval) agirliklariyla yapilir.",
        "",
        "## Ozet",
        "",
        "| Kosu | Arm | Seed | Seq plani | Batch tok | Optimizer | Adim | Planlanan | Gercek | "
        "Padding | Toplam s | tok/s (durust) | pilot-AM tok/s | Zirve bellek | Son val |",
        "|---|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for result in results:
        label = result["label"]
        timing = result["timing"]
        accounting = result["accounting"]
        memory = result["memory"]
        peak = (
            f"{memory['peak_vram_allocated_gib']:.2f} GiB VRAM"
            if memory["peak_vram_allocated_gib"] is not None
            else f"{memory['peak_rss_mb']:.0f} MB RSS"
        )
        final_val = result["validation"]["final_mean_loss"]
        lines.append("| " + " | ".join([
            result["run"], label["arm"], str(label["seed"]),
            label["seq_plan"], str(label["batch_tokens"]), label["optimizer"],
            str(result["budget"]["steps"]),
            str(accounting["planned_tokens"]),
            str(accounting["processed_tokens"]),
            str(accounting["padding_tokens"]),
            f"{timing['total_s']:.2f}",
            f"{result['speed']['total_tokens_per_second']:.0f}",
            f"{result['speed']['pilot_weighted_tokens_per_second']:.0f}",
            peak,
            "-" if final_val is None else f"{final_val:.4f}",
        ]) + " |")

    for result in results:
        timing = result["timing"]
        lines += [
            "",
            f"## {result['run']}",
            "",
            f"- Etiket: arm {result['label']['arm']}, seed {result['label']['seed']}, "
            f"seq plani `{result['label']['seq_plan']}`, batch token "
            f"{result['label']['batch_tokens']}, optimizer {result['label']['optimizer']}",
            f"- Model: {result['model']['params']} parametre; adim: "
            f"{result['budget']['steps']}; planlanan token: "
            f"{result['budget']['planned_tokens']} (artan {result['budget']['remainder_tokens']})",
            f"- Muhasebe: eslesme={result['accounting']['match']}, faz eslesmesi="
            f"{result['accounting']['phase_match']}, tekrar batch="
            f"{result['accounting']['duplicate_batches']}, padding="
            f"{result['accounting']['padding_tokens']}",
            f"- Durust toplam: {result['speed']['total_tokens_per_second']:.1f} tok/s; "
            f"pilot tarzi agirlikli ortalama: "
            f"{result['speed']['pilot_weighted_tokens_per_second']:.1f} tok/s; "
            f"steady-state: {result['speed']['steady_state_tokens_per_second']:.1f} tok/s",
            "",
            "| Sure bolumu | s | Pay |",
            "|---|---:|---:|",
        ]
        for row in timing["breakdown"]:
            prefix = "" if not row["subset"] else ""
            share = (
                100.0 * row["seconds"] / timing["total_s"]
                if timing["total_s"] > 0 else 0.0)
            label = row["label"]
            if row["subset"]:
                label = f"{prefix}{label}"
            lines.append(
                f"| {label} | {row['seconds']:.3f} | {share:.1f}% |")
        lines += [
            "",
            "| Faz | Seq | Adim | Mikro-batch | Birikim | Token | Sure s | tok/s | "
            "Veri bekleme s | Yeniden kurulum s |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for phase in result["phases"]:
            lines.append(
                f"| {phase['index']} | {phase['seq_len']} | {phase['steps']} | "
                f"{phase['micro_batch']} | {phase['grad_accum']} | "
                f"{phase['processed_tokens']} | {phase['elapsed_s']:.3f} | "
                f"{phase['tokens_per_second']:.0f} | {phase['data_wait_s']:.3f} | "
                f"{phase['rebuild_s']:.3f} |")
        validation = result["validation"]
        if validation["final"]:
            lines += ["", "| Dil | Uzunluk | Loss | BPB | Token |", "|---|---:|---:|---:|---:|"]
            for language in sorted(validation["final"]):
                for length in sorted(validation["final"][language],
                                     key=lambda value: int(value)):
                    cell = validation["final"][language][length]
                    bpb = cell.get("bpb")
                    lines.append(
                        f"| {language} | {length} | {cell['loss']:.4f} | "
                        f"{'-' if bpb is None else f'{bpb:.4f}'} | {cell['tokens']} |")
        if validation["target_reached"] is not None:
            reached = validation["target_reached"]
            lines.append(
                f"\nHedef loss {validation['target_loss']} ilk kez adim "
                f"{reached['step']} / {reached['tokens']} token / "
                f"{reached['wall_s']:.1f} s'de asildi.")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# GPU komut matrisi (P0 eleme -> finalist -> 150M; P2 batch; P3 optimizer)
# --------------------------------------------------------------------------- #
def build_command_matrix(args: argparse.Namespace) -> list[dict]:
    top_arms = [arm.strip() for arm in args.matrix_top_arms.split(",") if arm.strip()]
    if not top_arms:
        raise ValueError("--matrix-top-arms bos olamaz")
    for arm in top_arms:
        if arm not in ARM_SCHEDULES:
            raise ValueError(f"bilinmeyen kol: {arm}")
    entries: list[dict] = []

    def add(stage: str, model_size: str, arm: str, seed: int,
            batch_tokens: int, optimizer: str, token_budget: int) -> None:
        command = [
            "python", "scripts/gpu_bench_protocol.py",
            "--device", "cuda", "--precision", "bf16",
            "--data-dir", str(args.data_dir), "--dev-validation",
            "--vocab", "data/v6_tokenizer/final_bpe_16k.vocab",
            "--model-size", model_size,
            "--arms", arm, "--seeds", str(seed),
            "--token-budget", str(token_budget),
            "--batch-tokens", str(batch_tokens),
            "--grad-accum", "2",
            "--optimizer", optimizer,
            "--lr-schedule", "wsd" if optimizer == "adamw_wsd" else "cosine",
            "--seq-eval-lengths", "512,1024,2048",
            "--eval-every", "500", "--eval-batches", "20",
            "--output-dir", f"checkpoints/bench_protocol/{stage}",
        ]
        entries.append({
            "stage": stage,
            "model_size": model_size,
            "arm": arm,
            "seed": seed,
            "batch_tokens": batch_tokens,
            "optimizer": optimizer,
            "token_budget": token_budget,
            "command": " ".join(command),
        })

    # P0: 50M tek seed eleme (A-F), sonra en iyi 2 x 3 seed, sonra 150M.
    for arm in ARM_SCHEDULES:
        add("P0-50m-eleme", "50m", arm, 17, 4096, "adamw_wsd", args.matrix_token_budget)
    for arm in top_arms:
        for seed in (17, 23, 29):
            add("P0-50m-finalist", "50m", arm, seed, 4096, "adamw_wsd",
                args.matrix_token_budget)
    for arm in top_arms:
        for seed in (17, 23, 29):
            add("P0-150m", "150m", arm, seed, 4096, "adamw_wsd",
                args.matrix_token_budget * 5)
    # P2: batch token adaylari (en iyi baglam kolu).
    for batch_tokens in BATCH_TOKEN_CANDIDATES:
        add("P2-batch", "50m", top_arms[0], 17, batch_tokens, "adamw_wsd",
            args.matrix_token_budget)
    # P3: optimizer kombinasyonlari (en iyi baglam kolu, ayni LR zamanlamasi kosu icinde).
    for optimizer in OPTIMIZER_LABELS:
        add("P3-optimizer", "50m", top_arms[0], 17, 4096, optimizer,
            args.matrix_token_budget)
    return entries


def render_matrix_markdown(entries: list[dict]) -> str:
    lines = [
        "# GPU Komut Matrisi (PLAN)",
        "",
        "Bu matris GPU'da kosulacak komutlarin planidir; bu oturumda GPU",
        "kullanilmadi. Her satir ayni protokol harness'ini cagirir.",
        "",
    ]
    stages: dict[str, list[dict]] = {}
    for entry in entries:
        stages.setdefault(entry["stage"], []).append(entry)
    for stage in stages:
        lines += [f"## {stage}", ""]
        for entry in stages[stage]:
            lines += [
                f"- arm {entry['arm']}, seed {entry['seed']}, batch token "
                f"{entry['batch_tokens']}, optimizer {entry['optimizer']} "
                f"({entry['model_size']})",
                "",
                "```",
                entry["command"],
                "```",
                "",
            ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="GPU benchmark protokolu: esit butce, token muhasebesi, faz bazli olcum.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/tokenized_v7"))
    parser.add_argument("--shard-glob", default="*/general/*.btok",
                        help="data-dir altinda egitim/dev shard deseni")
    parser.add_argument("--train-shards-per-lang", type=int, default=20)
    parser.add_argument("--dev-shards-per-lang", type=int, default=1)
    parser.add_argument("--dev-validation", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="data-dir icinden dev dilimiyle dogrula (nihai holdout kullanilmaz)")
    parser.add_argument("--vocab", type=Path, default=None,
                        help="BPB ve parmak izi icin sozluk (orn. data/v6_tokenizer/final_bpe_16k.vocab)")
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/bench_protocol"))
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--md-out", type=Path, default=None)
    parser.add_argument("--arms", default="A,B,C,D,E,F",
                        help="virgulle ayrilmis kollar: A,B,C,D,E,F")
    parser.add_argument("--seeds", default="17", help="virgulle ayrilmis seed'ler")
    parser.add_argument("--token-budget", type=int, default=1_048_576,
                        help="kol basina toplam gercek token; batch token'a kirpilir")
    parser.add_argument("--batch-tokens", type=int, default=4096,
                        help=f"optimizer adimi basina token; adaylar {BATCH_TOKEN_CANDIDATES}")
    parser.add_argument("--grad-accum", type=int, default=2,
                        help="istenen gradient birikimi; seq buyukse kucultulur")
    parser.add_argument("--optimizer", choices=OPTIMIZER_LABELS, default="adamw_wsd",
                        help="P3 etiketi; gercek karsilastirma GPU'da")
    parser.add_argument("--lr-schedule", choices=("cosine", "linear", "wsd"), default="wsd")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--lr-min-ratio", type=float, default=0.1)
    parser.add_argument("--wsd-warmup-frac", type=float, default=0.02)
    parser.add_argument("--wsd-stable-frac", type=float, default=0.78)
    parser.add_argument("--wsd-decay", choices=("exponential", "linear"),
                        default="exponential")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--warmup-steps", type=int, default=None,
                        help="warmup adimi (varsayilan: adimlarin %%2'si); sure ayri raporlanir")
    parser.add_argument("--eval-every", type=int, default=0,
                        help="dev validasyon araligi (adim; 0 = yalniz final)")
    parser.add_argument("--eval-batches", type=int, default=2)
    parser.add_argument("--seq-eval-lengths", default="512,1024,2048")
    parser.add_argument("--checkpoint-every", type=int, default=0,
                        help="checkpoint araligi (adim; 0 = yalniz final)")
    parser.add_argument("--log-interval", type=int, default=0,
                        help="pilot tarzi aralik uzunlugu (0 = adimlar/8)")
    parser.add_argument("--ce-chunk", type=int, default=4096)
    parser.add_argument("--pad-token-id", type=int, default=None,
                        help="padding kimligi; verilirse throughput'tan dusulur")
    parser.add_argument("--target-loss", type=float, default=None,
                        help="hedef dev loss; ilk asildigi adim/token/sure raporlanir")
    parser.add_argument("--peak-tflops", type=float, default=None,
                        help="MFU icin GPU tepe fp16/bf16 TFLOPs degeri")
    parser.add_argument("--threads", type=int, default=3,
                        help="torch thread; CPU'da en fazla 3")
    parser.add_argument("--device", default="auto", help="auto, cpu veya cuda")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default=None,
                        help="varsayilan: cuda'da bf16, cpu'da fp32")
    parser.add_argument("--model-size", choices=sorted(MODEL_SIZES), default=None,
                        help="hazir model olcegi; verilmezse d-model/n-layers/... kullanilir")
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--ffn-dim", type=int, default=384)
    parser.add_argument("--emit-matrix", action="store_true",
                        help="kosu yapmadan GPU komut matrisini yaz ve cik")
    parser.add_argument("--matrix-top-arms", default="D,F",
                        help="finalist/150M/P2/P3 icin kollar")
    parser.add_argument("--matrix-token-budget", type=int, default=20_000_000,
                        help="matristeki 50M kosularinin token butcesi")
    return parser


def _parse_int_list(text: str, name: str) -> list[int]:
    values = [int(part) for part in text.split(",") if part.strip()]
    if not values:
        raise ValueError(f"{name} bos olamaz")
    return values


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    args = build_parser().parse_args(argv)
    args.arms = [part.strip() for part in args.arms.split(",") if part.strip()]
    for arm in args.arms:
        if arm not in ARM_SCHEDULES:
            raise ValueError(f"bilinmeyen kol: {arm}")
    if not args.arms:
        raise ValueError("en az bir kol gerekli")
    args.seeds = _parse_int_list(args.seeds, "seeds")
    args.seq_eval_lengths = tuple(
        _parse_int_list(args.seq_eval_lengths, "seq-eval-lengths"))
    if args.batch_tokens < 1:
        raise ValueError("--batch-tokens pozitif olmali")
    if args.grad_accum < 1:
        raise ValueError("--grad-accum pozitif olmali")
    if args.precision is None:
        args.precision = (
            "bf16" if resolve_device(args.device).type == "cuda" else "fp32")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.emit_matrix:
        entries = build_command_matrix(args)
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "benchmark-matrix.json").write_text(
            json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8")
        (output_dir / "benchmark-matrix.md").write_text(
            render_matrix_markdown(entries), encoding="utf-8")
        print(f"[bench] matris: {len(entries)} komut -> {output_dir}")
        return
    run_protocol(args)


if __name__ == "__main__":
    main()
