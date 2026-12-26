"""Egitim dongusu: BTID shard'larindan pencere ornekleme, AdamW, kosinus LR.

Checkpointler atomik yazilir (gecici dosya + rename). --resume optimizer ve
adimi geri yukler; --init-from yalnizca agirliklari alir (yeni asama baslangici).
"""

import argparse
import json
import math
import os
import pickle
import random
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from bozkurt.config import (
    MODEL_SIZES,
    QUANT_SCHEMES,
    ModelConfig,
    get_hybrid_fp_config,
    get_hlt_config,
    get_model_config,
    get_ternary_config,
)
from bozkurt.dataset import TokenBatcher, load_shards, split_train_validation
from bozkurt.dataset.native_batcher import NativeTokenBatcher, available as native_batcher_available
from bozkurt.model.transformer import CausalTransformer
from bozkurt.model.ternary import QuantizedLinear, _row_alpha
from bozkurt.optimizer import ScheduleFreeAdamW, set_native_step


@dataclass(slots=True)
class TrainSettings:
    data_dir: Path
    output: Path
    steps: int
    model_size: str = "50m"
    model_config_override: ModelConfig | None = None
    sequence_length: int | None = None
    batch_size: int = 8
    learning_rate: float = 3e-4
    warmup_steps: int = 100
    gradient_accumulation: int = 1
    max_grad_norm: float = 1.0
    eval_interval: int = 500
    eval_batches: int = 20
    checkpoint_interval: int = 500
    log_interval: int = 50
    seed: int = 17
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    precision: str = "bf16"
    training_window_mode: str = "stream"
    gradient_checkpointing: bool = False
    compile_model: bool = False
    compile_mode: str | None = None
    fused_ce: bool = False
    optimizer_name: str = "adamw"
    muon_lr: float = 0.02
    muon_ns: str = "quintic"
    weight_decay: float = 0.01
    # Schedule-Free (yalniz optimizer_name == "schedule_free" iken kullanilir).
    sf_beta1: float = 0.9
    sf_beta2: float = 0.998
    sf_r: float = 0.0
    sf_weight_lr_power: float = 2.0
    native_sf: bool = False
    # Gomme cikti olcegi: none | sqrt_d | linear.
    embedding_scale: str = "none"
    quant_anneal_steps: int = 0
    quant_snap: float = 0.0
    mtp_weight: float = 0.0
    completion_only: bool = False
    muon_batched_ns: bool = False
    adamw_foreach: bool = False
    prefetch_batches: int = 0
    data_engine: str = "python"
    vocab: Path | None = None
    validation_data_dir: Path | None = None
    index_manifest: Path | None = None
    checkpoint_format: str = "torch"
    profile: bool = False
    chunked_head: bool = False
    checkpoint_mirror_dir: Path | None = None
    checkpoint_mirror_keep: int = 3
    auto_resume: bool = False
    resume: Path | None = None
    resume_allow_batch_change: bool = False
    init_from: Path | None = None
    metrics_path: Path | None = None
    # LR zamanlamasi (varsayilan mevcut davranis: cosine).
    lr_schedule: str = "cosine"
    lr_min_ratio: float = 0.1
    wsd_warmup_frac: float = 0.02
    wsd_stable_frac: float = 0.78
    wsd_decay: str = "exponential"
    # Progressive context (varsayilan kapali).
    seq_schedule: str | None = None
    seq_batch_mode: str = "constant-tokens"
    seq_eval_lengths: tuple[int, ...] | None = None


def _ce_chunk(logits_chunk: torch.Tensor, targets_chunk: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits_chunk.float(), targets_chunk, reduction="sum")


def _ce_chunk_masked(
    logits_chunk: torch.Tensor, targets_chunk: torch.Tensor, mask_chunk: torch.Tensor
) -> torch.Tensor:
    ce = F.cross_entropy(logits_chunk.float(), targets_chunk, reduction="none")
    return (ce * mask_chunk.float()).sum()


def chunked_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    chunk_tokens: int = 4096,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Logitlerin fp32 kopyasini tum matriste olusturmadan parcali CE.

    Backward'da parcalar checkpoint ile yeniden hesaplanir; fp32 logit
    kopyalari backward'a kadar tutulmaz (bellek). mask verilirse kayip
    yalniz gecerli (maskeli) tokenlarin ortalamasidir.
    """
    flat_logits = logits.reshape(-1, logits.shape[-1])
    flat_targets = targets.reshape(-1)
    flat_mask = mask.reshape(-1) if mask is not None else None
    total = flat_logits.new_zeros(())
    use_ckpt = torch.is_grad_enabled() and flat_logits.requires_grad
    for start in range(0, flat_targets.shape[0], chunk_tokens):
        end = start + chunk_tokens
        if flat_mask is not None:
            fn = _ce_chunk_masked
            args = (flat_logits[start:end], flat_targets[start:end], flat_mask[start:end])
        else:
            fn = _ce_chunk
            args = (flat_logits[start:end], flat_targets[start:end])
        if use_ckpt:
            total = total + torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=False)
        else:
            total = total + fn(*args)
    if flat_mask is not None:
        return total / flat_mask.sum().clamp_min(1)
    return total / flat_targets.shape[0]


def _ce_hidden_chunk(
    hidden_chunk: torch.Tensor,
    embedding_weight: torch.Tensor,
    targets_chunk: torch.Tensor,
    softcap: float | None = None,
) -> torch.Tensor:
    logits = torch.nn.functional.linear(hidden_chunk, embedding_weight)
    if softcap is not None:
        logits = softcap * torch.tanh(logits / softcap)
    return F.cross_entropy(logits.float(), targets_chunk, reduction="sum")


def _ce_hidden_chunk_masked(
    hidden_chunk: torch.Tensor,
    embedding_weight: torch.Tensor,
    targets_chunk: torch.Tensor,
    mask_chunk: torch.Tensor,
    softcap: float | None = None,
) -> torch.Tensor:
    logits = torch.nn.functional.linear(hidden_chunk, embedding_weight)
    if softcap is not None:
        logits = softcap * torch.tanh(logits / softcap)
    ce = F.cross_entropy(logits.float(), targets_chunk, reduction="none")
    return (ce * mask_chunk.float()).sum()


def chunked_cross_entropy_from_hidden(
    hidden: torch.Tensor,
    embedding_weight: torch.Tensor,
    targets: torch.Tensor,
    softcap: float | None = None,
    chunk_tokens: int = 4096,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """LM-head'i parca parca hesaplayarak tam logit matrisini olusturmadan CE.

    Parca kayiplari backward'da checkpoint ile yeniden hesaplanir.
    mask verilirse normalizasyon maskeli token sayisina gore yapilir.
    """
    flat_hidden = hidden.reshape(-1, hidden.shape[-1])
    flat_targets = targets.reshape(-1)
    flat_mask = mask.reshape(-1) if mask is not None else None
    total = flat_hidden.new_zeros(())
    use_ckpt = torch.is_grad_enabled() and (
        flat_hidden.requires_grad or embedding_weight.requires_grad
    )
    for start in range(0, flat_targets.shape[0], chunk_tokens):
        end = start + chunk_tokens
        if flat_mask is not None:
            fn = lambda h, w, t, m: _ce_hidden_chunk_masked(h, w, t, m, softcap)  # noqa: E731
            args = (flat_hidden[start:end], embedding_weight,
                    flat_targets[start:end], flat_mask[start:end])
        else:
            fn = lambda h, w, t: _ce_hidden_chunk(h, w, t, softcap)  # noqa: E731
            args = (flat_hidden[start:end], embedding_weight, flat_targets[start:end])
        if use_ckpt:
            total = total + torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=False)
        else:
            total = total + fn(*args)
    if flat_mask is not None:
        return total / flat_mask.sum().clamp_min(1)
    return total / flat_targets.shape[0]


def apply_completion_mask_targets(targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Maskesiz tokenlari Liger CE ignore_index (-100) ile isaretler.

    Liger reduction='mean' sayaci yalnizca -100 olmayan tokenlar uzerinden
    aldigindan chunked maskeli CE ile ayni normalizasyonu verir.
    """
    return torch.where(mask.to(torch.bool), targets, torch.full_like(targets, -100))


LR_SCHEDULES = ("cosine", "linear", "wsd")
WSD_DECAYS = ("exponential", "linear")
SEQ_BATCH_MODES = ("constant-tokens", "constant-batch")
OPTIMIZER_CHOICES = ("adamw", "normuon", "schedule_free")
EMBEDDING_SCALES = ("none", "sqrt_d", "linear")
_NATIVE_SF_DIR = (
    Path(__file__).resolve().parents[2] / "native" / "cuda" / "schedulefree"
)


@dataclass
class NativeStepStats:
    """Native SF adiminin gercek kullanim sayaclari (dürüst raporlama icin)."""

    calls: int = 0
    accepted: int = 0


def _load_sf_ops():
    """native/cuda/schedulefree/sf_ops modulunu yukler; yoksa None."""
    if not _NATIVE_SF_DIR.exists():
        return None
    import importlib

    added = str(_NATIVE_SF_DIR) not in sys.path
    if added:
        sys.path.insert(0, str(_NATIVE_SF_DIR))
    try:
        return importlib.import_module("sf_ops")
    except Exception:  # noqa: BLE001 - uzanti yoksa saf PyTorch yolu
        return None
    finally:
        if added:
            sys.path.remove(str(_NATIVE_SF_DIR))


def native_sf_requested(cli_flag: bool) -> bool:
    """--native-sf bayragi veya BOZKURT_SF_NATIVE ortam degiskeni."""
    return bool(cli_flag) or os.environ.get(
        "BOZKURT_SF_NATIVE", "").strip().lower() in ("1", "true", "yes")


def configure_schedulefree_native(
    enabled: bool,
) -> tuple[str, NativeStepStats | None]:
    """Native SF adimini baglar; (rapor yolu, sayaclar) dondurur.

    Uzanti yoksa acikca uyari verir ve PyTorch yoluna duser; bu durumda
    "native" raporlanmaz. Uzanti varsa ilk adimdan sonra gercek kabul
    sayacina gore "native"/"pytorch" olarak kesinlesir (baslangicta
    "pending").
    """
    if not enabled:
        set_native_step(None)
        return "pytorch", None
    sf_ops = _load_sf_ops()
    if sf_ops is None:
        print(
            "UYARI: native Schedule-Free uzantisi bulunamadi "
            f"({_NATIVE_SF_DIR}); PyTorch optimizer yolu kullanilacak.",
            file=sys.stderr, flush=True,
        )
        set_native_step(None)
        return "pytorch", None
    try:
        available = bool(sf_ops.available())
    except Exception as exc:  # noqa: BLE001 - yukleme hatasi fallback
        available = False
        error: object = exc
    else:
        error = sf_ops.load_error() if hasattr(sf_ops, "load_error") else None
    if not available:
        print(
            f"UYARI: native Schedule-Free uzantisi yuklenemedi ({error}); "
            "PyTorch optimizer yolu kullanilacak.",
            file=sys.stderr, flush=True,
        )
        set_native_step(None)
        return "pytorch", None
    stats = NativeStepStats()
    base_step = sf_ops.native_step

    def counting_step(*args, **kwargs) -> bool:
        stats.calls += 1
        accepted = bool(base_step(*args, **kwargs))
        stats.accepted += int(accepted)
        return accepted

    set_native_step(counting_step)
    return "pending", stats


def assert_fp32_optimizer_state(optimizer, model=None) -> None:
    """Parametreler ve optimizer state'inin fp32 kaldigini dogrular.

    Karisik hassasiyet (bf16 autocast) yalnizca aktivasyonlari etkiler;
    agirliklar ve moment tamponlari fp32 kalmali (native kernel de bunu
    gerektirir).
    """
    if model is not None:
        for name, parameter in model.named_parameters():
            if parameter.dtype != torch.float32:
                raise AssertionError(
                    f"parametre fp32 degil: {name} ({parameter.dtype})")
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            for key, value in optimizer.state.get(parameter, {}).items():
                if (torch.is_tensor(value) and value.is_floating_point()
                        and value.dtype != torch.float32):
                    raise AssertionError(
                        f"optimizer state fp32 degil: {key} ({value.dtype})")


def export_inference_weights(model, optimizer=None) -> dict[str, torch.Tensor]:
    """Cikarim icin agirlik kopyasi; Schedule-Free'de x (ortalama) noktasi.

    Model ve optimizer durumu disariya sizmaz: eval'e gecici gecilir ve
    egitim modundaysa geri donulur.
    """
    schedule_free = isinstance(optimizer, ScheduleFreeAdamW)
    was_training = bool(
        schedule_free and optimizer.param_groups[0].get("train_mode"))
    if schedule_free:
        optimizer.eval()
    try:
        return {
            name: tensor.detach().clone()
            for name, tensor in model.state_dict().items()
        }
    finally:
        if schedule_free and was_training:
            optimizer.train()


def _linear_warmup(step: int, settings: TrainSettings) -> float:
    return settings.learning_rate * (step + 1) / max(1, settings.warmup_steps)


def _wsd_boundaries(settings: TrainSettings) -> tuple[int, int]:
    """(warmup adimi, decay baslangici) - 0 tabanli adim sinirlari."""
    total = max(1, settings.steps)
    warmup = int(round(total * settings.wsd_warmup_frac))
    decay_start = int(round(total * (settings.wsd_warmup_frac + settings.wsd_stable_frac)))
    warmup = max(0, min(warmup, total))
    decay_start = max(warmup, min(decay_start, total))
    return warmup, decay_start


def _lr_at(step: int, settings: TrainSettings) -> float:
    """0 tabanli `step` icin ogrenme orani.

    cosine: mevcut davranis (degismedi).
    linear: warmup sonrasi lineer dusus, son adimda min_lr'a iner.
    wsd: %2 warmup, %78 sabit, %20 decay (varsayilan ustel; --wsd-decay lineer).
    min_lr = learning_rate * lr_min_ratio.
    """
    schedule = settings.lr_schedule
    if schedule not in LR_SCHEDULES:
        raise ValueError(f"bilinmeyen lr_schedule: {schedule}")
    peak = settings.learning_rate
    min_lr = peak * settings.lr_min_ratio
    total = max(1, settings.steps)
    if schedule == "cosine":
        if step < settings.warmup_steps:
            return _linear_warmup(step, settings)
        progress = (step - settings.warmup_steps) / max(1, total - settings.warmup_steps)
        progress = min(progress, 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr + (peak - min_lr) * cosine
    if schedule == "linear":
        if step < settings.warmup_steps:
            return _linear_warmup(step, settings)
        # Son adimda tam min_lr: payda son adimi da kapsar.
        progress = (step - settings.warmup_steps) / max(1, total - 1 - settings.warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        return peak - (peak - min_lr) * progress
    # WSD
    warmup, decay_start = _wsd_boundaries(settings)
    if step < warmup:
        return peak * (step + 1) / warmup
    if step < decay_start:
        return peak
    progress = (step - decay_start + 1) / max(1, total - decay_start)
    progress = min(max(progress, 0.0), 1.0)
    if settings.wsd_decay not in WSD_DECAYS:
        raise ValueError(f"bilinmeyen wsd_decay: {settings.wsd_decay}")
    if settings.wsd_decay == "linear":
        return peak - (peak - min_lr) * progress
    # Ustel: peak -> min_lr (MiniCPM WSD decay fazi).
    return peak * (settings.lr_min_ratio ** progress)


@dataclass(frozen=True, slots=True)
class SeqPhase:
    """Progressive context fazi: [start_step, end_step] (1 tabanli, dahil)."""

    seq_len: int
    batch_size: int
    token_fraction: float
    start_step: int
    end_step: int

    @property
    def step_count(self) -> int:
        return self.end_step - self.start_step + 1


def parse_seq_schedule(text: str) -> tuple[tuple[int, float], ...]:
    """'512:0.6,1024:0.25,2048:0.15' -> ((512, .6), (1024, .25), (2048, .15))."""
    entries: list[tuple[int, float]] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(f"seq-schedule girdisi 'uzunluk:oran' olmali: {part!r}")
        raw_len, raw_frac = part.split(":", 1)
        try:
            seq_len = int(raw_len)
            fraction = float(raw_frac)
        except ValueError as error:
            raise ValueError(f"seq-schedule girdisi sayisal degil: {part!r}") from error
        if seq_len < 1:
            raise ValueError(f"seq uzunlugu pozitif olmali: {part!r}")
        if not math.isfinite(fraction) or fraction <= 0:
            raise ValueError(f"seq orani pozitif ve sonlu olmali: {part!r}")
        if any(existing == seq_len for existing, _ in entries):
            raise ValueError(f"seq-schedule'de yinelenen uzunluk: {seq_len}")
        entries.append((seq_len, fraction))
    if not entries:
        raise ValueError("seq-schedule bos")
    total = sum(fraction for _, fraction in entries)
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"seq-schedule oranlari 1.0'a toplanmali (toplam {total})")
    return tuple(entries)


def build_seq_phases(
    steps: int,
    schedule: tuple[tuple[int, float], ...],
    base_batch_size: int,
    gradient_accumulation: int = 1,
    batch_mode: str = "constant-tokens",
) -> list[SeqPhase]:
    """Token butcesi oranlarini adim fazlarina cevirir.

    constant-tokens: batch, ilk fazin token/adim sayisi sabit kalacak sekilde
    olceklenir (seq x2 -> batch /2, min 1); token oranlari adim oranlarina esit.
    constant-batch: batch sabit; daha uzun seq daha cok token/adim tuketir, bu
    yuzden token oranlarini tutturmak icin fazlarin adim sayilari agirliklanir.
    """
    if steps < 1:
        raise ValueError("steps pozitif olmali")
    if batch_mode not in SEQ_BATCH_MODES:
        raise ValueError(f"bilinmeyen seq batch modu: {batch_mode}")
    if not schedule:
        raise ValueError("seq schedule bos")
    grad = max(1, gradient_accumulation)
    reference_seq = schedule[0][0]
    entries = []
    for seq_len, fraction in schedule:
        if batch_mode == "constant-tokens":
            batch = max(1, int(round(base_batch_size * reference_seq / seq_len)))
        else:
            batch = base_batch_size
        entries.append((seq_len, batch, fraction, batch * seq_len * grad))
    weights = [fraction / tokens_per_step for _, _, fraction, tokens_per_step in entries]
    weight_sum = sum(weights)
    raw = [steps * weight / weight_sum for weight in weights]
    counts = [int(math.floor(value)) for value in raw]
    remaining = steps - sum(counts)
    order = sorted(range(len(raw)), key=lambda index: (-(raw[index] - counts[index]), index))
    for offset in range(remaining):
        counts[order[offset % len(order)]] += 1
    phases: list[SeqPhase] = []
    start = 1
    for (seq_len, batch, fraction, _tokens), count in zip(entries, counts):
        if count <= 0:
            continue
        phases.append(SeqPhase(seq_len, batch, fraction, start, start + count - 1))
        start += count
    return phases


def _phase_index_for_step(phases: list[SeqPhase], step: int) -> int:
    for index, phase in enumerate(phases):
        if phase.start_step <= step <= phase.end_step:
            return index
    return len(phases) - 1


class MetricsWriter:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: dict) -> None:
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")


class _NullMetricsWriter:
    def write(self, record: dict) -> None:
        return None


@dataclass(frozen=True, slots=True)
class _DistContext:
    enabled: bool
    rank: int
    local_rank: int
    world_size: int
    is_main: bool
    device: torch.device
    owns_group: bool


def _setup_distributed(device_str: str) -> _DistContext:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return _DistContext(
            enabled=False,
            rank=0,
            local_rank=0,
            world_size=1,
            is_main=True,
            device=torch.device(device_str),
            owns_group=False,
        )
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    requested = torch.device(device_str)
    if requested.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("DDP CUDA istendi ama CUDA kullanilamiyor")
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        backend = "nccl"
    else:
        device = torch.device("cpu")
        backend = "gloo"
    owns_group = False
    if not dist.is_initialized():
        dist.init_process_group(backend=backend, init_method="env://")
        owns_group = True
    return _DistContext(
        enabled=True,
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        is_main=(rank == 0),
        device=device,
        owns_group=owns_group,
    )


def _teardown_distributed(ctx: _DistContext) -> None:
    if ctx.owns_group and dist.is_initialized():
        dist.destroy_process_group()


def _encode_state(value) -> torch.Tensor:
    """Pickle'lanmis durumu safetensors'a sigacak uint8 tensor'a cevirir."""
    blob = pickle.dumps(value)
    return torch.frombuffer(bytearray(blob), dtype=torch.uint8).clone()


def _decode_state(tensor: torch.Tensor):
    return pickle.loads(bytes(tensor.cpu().numpy().tobytes()))


def _is_safetensors_checkpoint(path: Path) -> bool:
    return path.with_suffix(".safetensors").exists()


def _save_checkpoint(path: Path, payload: dict, safetensors: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not safetensors:
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, temporary)
        temporary.replace(path)
        return
    from bozkurt.checkpoint import save_checkpoint

    rng = {
        "torch": payload["rng_torch"],
        "python": _encode_state(payload["rng_python"]),
    }
    if payload.get("rng_cuda") is not None:
        rng["cuda"] = payload["rng_cuda"]
    meta = {
        "config": payload["config"],
        "step": payload["step"],
        "tokens_processed": payload["tokens_processed"],
        "vocab_fingerprint": payload["vocab_fingerprint"],
        "train_settings": payload["train_settings"],
        "batcher_rng_state": _encode_state(payload["batcher_rng_state"]),
    }
    if payload.get("batcher_rng_states_by_rank") is not None:
        meta["batcher_rng_states_by_rank"] = _encode_state(
            payload["batcher_rng_states_by_rank"]
        )
    save_checkpoint(
        path, model=payload["model"], optimizer=payload["optimizer"], rng=rng, meta=meta
    )


def _flatten_keys(value, prefix: str = "") -> dict:
    """Ic ice sozlugu noktali anahtarlara acar (state_dict bicimi)."""
    if isinstance(value, dict):
        out: dict = {}
        for key, item in value.items():
            out.update(_flatten_keys(item, f"{prefix}.{key}" if prefix else str(key)))
        return out
    return {prefix: value}


def _load_checkpoint(path: Path, device) -> dict:
    if _is_safetensors_checkpoint(path):
        from bozkurt.checkpoint import load_checkpoint

        loaded = load_checkpoint(path)
        rng = loaded.get("rng") or {}
        payload = dict(loaded.get("meta") or {})
        payload["model"] = _flatten_keys(loaded["model"])
        payload["optimizer"] = loaded["optimizer"]
        payload["rng_torch"] = rng["torch"]
        payload["rng_python"] = _decode_state(rng["python"])
        payload["rng_cuda"] = rng.get("cuda")
        payload["batcher_rng_state"] = _decode_state(payload["batcher_rng_state"])
        if payload.get("batcher_rng_states_by_rank") is not None:
            payload["batcher_rng_states_by_rank"] = _decode_state(
                payload["batcher_rng_states_by_rank"]
            )
        return payload
    return torch.load(path, map_location=device, weights_only=True)


def _sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _restore_latest_valid_mirror(output: Path, mirror_dir: Path) -> Path | None:
    """En yeni checksum-dogrulamali aynayı birincil ciktiya atomik geri yukler."""
    import shutil

    if not mirror_dir.is_dir():
        return None
    copies = sorted(mirror_dir.glob(f"{output.stem}-step*.pt"))
    for copy_path in reversed(copies):
        sidecar = copy_path.with_suffix(".pt.sha256")
        if not sidecar.exists():
            continue
        recorded = sidecar.read_text(encoding="utf-8").split()[0]
        if _sha256_file(copy_path) != recorded:
            print(f"UYARI: mirror checksum uyusmazligi, atlandi: {copy_path.name}",
                  file=sys.stderr, flush=True)
            continue
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix + ".tmp")
        shutil.copyfile(copy_path, temporary)
        temporary.replace(output)
        # coklu dosya formatlarinin yan parcalari da geri yuklenir
        for suffix in (".json", ".sha256"):
            companion = copy_path.with_suffix(suffix)
            if companion.exists():
                tmp = output.with_suffix(suffix + ".tmp")
                shutil.copyfile(companion, tmp)
                tmp.replace(output.with_suffix(suffix))
        print(f"Mirror'dan checkpoint geri yuklendi: {copy_path}", flush=True)
        return output
    return None


def _is_transient_mirror_dir(path: Path) -> bool:
    """Colab /content (drive haric) gecicidir; kalici sanilmasini onler."""
    text = str(path).replace("\\", "/")
    return text.startswith("/content") and not text.startswith("/content/drive")


def _mirror_checkpoint(source: Path, mirror_dir: Path, step: int, keep: int,
                       source_stem: str | None = None) -> Path:
    """Checkpoint'i aynaya atomik kopyalar, checksum yan dosyasi yazar, retention uygular."""
    import shutil

    mirror_dir.mkdir(parents=True, exist_ok=True)
    stem = source_stem or source.stem
    target = mirror_dir / f"{stem}-step{step:06d}.pt"
    temporary = target.with_suffix(".pt.tmp")
    shutil.copyfile(source, temporary)
    temporary.replace(target)
    # coklu dosya formatlari (safetensors: .json + .sha256) birlikte aynalanir
    for suffix in (".json", ".sha256"):
        companion = source.with_suffix(suffix)
        if companion.exists():
            dest = target.with_suffix(suffix)
            dest_tmp = dest.with_suffix(dest.suffix + ".tmp")
            shutil.copyfile(companion, dest_tmp)
            dest_tmp.replace(dest)
    sidecar = target.with_suffix(".pt.sha256")
    side_tmp = sidecar.with_suffix(".sha256.tmp")
    side_tmp.write_text(f"{_sha256_file(target)}  {target.name}\n", encoding="utf-8")
    side_tmp.replace(sidecar)
    copies = sorted(mirror_dir.glob(f"{stem}-step*.pt"))
    for stale in copies[:-keep] if keep > 0 else copies:
        stale.unlink(missing_ok=True)
        for suffix in (".pt.sha256", ".json", ".sha256"):
            stale.with_suffix(suffix).unlink(missing_ok=True)
    return target


def _resolve_config(settings: TrainSettings) -> ModelConfig:
    config = (
        settings.model_config_override
        if settings.model_config_override is not None
        else get_model_config(settings.model_size)
    )
    if settings.sequence_length is not None:
        if settings.sequence_length > config.max_seq_len:
            raise ValueError("sequence_length, modelin azami uzunlugunu asamiyor")
        # Train penceresi model baglamindan ayrilor: daha kisa pencereyle
        # egitim checkpoint config'ini kuculmez (baglam modeli config'te kalir).
    if settings.gradient_checkpointing:
        config = replace(config, gradient_checkpointing=True)
    if settings.embedding_scale not in EMBEDDING_SCALES:
        raise ValueError(f"bilinmeyen embedding_scale: {settings.embedding_scale}")
    if settings.embedding_scale != "none":
        config = replace(config, embedding_scale=settings.embedding_scale)
    return config


def train(settings: TrainSettings) -> Path:
    dist_ctx = _setup_distributed(settings.device)
    try:
        return _train_impl(settings, dist_ctx)
    finally:
        _teardown_distributed(dist_ctx)


def _train_impl(settings: TrainSettings, dist_ctx: _DistContext) -> Path:
    if settings.resume is not None and settings.init_from is not None:
        raise ValueError("--resume ve --init-from birlikte kullanilamaz")
    if (settings.auto_resume and settings.resume is None
            and settings.init_from is None):
        if dist_ctx.is_main and not settings.output.exists() and settings.checkpoint_mirror_dir is not None:
            # Birincil kayip (oturum sonu): checksum-dogrulamali en yeni ayna.
            _restore_latest_valid_mirror(
                settings.output, settings.checkpoint_mirror_dir)
        if dist_ctx.enabled:
            dist.barrier()
        if settings.output.exists():
            # Atomik yazim sayesinde mevcut dosya ya tam eski ya tam yeni checkpoint'tir.
            settings = replace(settings, resume=settings.output)
    if settings.steps < 1 or settings.batch_size < 1:
        raise ValueError("steps/batch_size pozitif olmali")
    if settings.lr_schedule not in LR_SCHEDULES:
        raise ValueError(f"bilinmeyen lr_schedule: {settings.lr_schedule}")
    if settings.optimizer_name not in OPTIMIZER_CHOICES:
        raise ValueError(f"bilinmeyen optimizer_name: {settings.optimizer_name}")
    if settings.embedding_scale not in EMBEDDING_SCALES:
        raise ValueError(f"bilinmeyen embedding_scale: {settings.embedding_scale}")
    if settings.wsd_decay not in WSD_DECAYS:
        raise ValueError(f"bilinmeyen wsd_decay: {settings.wsd_decay}")
    if settings.seq_batch_mode not in SEQ_BATCH_MODES:
        raise ValueError(f"bilinmeyen seq_batch_mode: {settings.seq_batch_mode}")
    if settings.lr_min_ratio < 0:
        raise ValueError("lr_min_ratio negatif olamaz")
    if settings.wsd_warmup_frac < 0 or settings.wsd_stable_frac < 0:
        raise ValueError("wsd oranlari negatif olamaz")
    if settings.wsd_warmup_frac + settings.wsd_stable_frac > 1.0 + 1e-9:
        raise ValueError("wsd warmup + stable orani 1.0'i asamaz")
    seq_entries = (
        parse_seq_schedule(settings.seq_schedule)
        if settings.seq_schedule is not None
        else None
    )
    if settings.seq_eval_lengths is not None:
        if any(int(length) < 1 for length in settings.seq_eval_lengths):
            raise ValueError("seq_eval_lengths pozitif olmali")
        settings = replace(
            settings,
            seq_eval_lengths=tuple(dict.fromkeys(int(x) for x in settings.seq_eval_lengths)),
        )
    random.seed(settings.seed + dist_ctx.rank)
    np.random.seed(settings.seed + dist_ctx.rank)
    torch.manual_seed(settings.seed + dist_ctx.rank)
    device = dist_ctx.device
    if settings.precision == "bf16" and device.type != "cuda":
        # CPU autocast bf16 destekler; sorun degil, yine de logla.
        pass

    expected_fp = None
    loaded_vocab = None
    if settings.vocab is not None:
        from bozkurt.dataset import Vocab
        from bozkurt.dataset.btid import fingerprint_of_vocab

        loaded_vocab = Vocab.load(settings.vocab)
        expected_fp = fingerprint_of_vocab(settings.vocab)
    shards = load_shards(settings.data_dir, expected_fingerprint=expected_fp)
    if not shards:
        raise ValueError(f"veri dizininde .btok bulunamadi: {settings.data_dir}")
    fingerprints = {shard.fingerprint for shard in shards}
    if len(fingerprints) != 1:
        raise ValueError("shard gruplari farkli sozluk parmak izine sahip")
    if settings.index_manifest is not None:
        import json as _json

        manifest = _json.loads(Path(settings.index_manifest).read_text(encoding="utf-8"))
        manifest_corpus = manifest.get("corpus")
        if manifest_corpus is not None and Path(manifest_corpus).resolve() != settings.data_dir.resolve():
            raise ValueError(
                f"indeks manifesindeki corpus ({manifest_corpus}) veri diziniyle uyusmuyor: {settings.data_dir}"
            )
        manifest_fp = manifest.get("vocab_fingerprint") or manifest.get("tokenizer", {}).get("fingerprint")
        if manifest_fp is not None and int(manifest_fp) != shards[0].fingerprint:
            raise ValueError(
                f"indeks manifesindeki tokenizer fingerprint ({manifest_fp}) veriyle uyusmuyor "
                f"({shards[0].fingerprint})"
            )
    if settings.validation_data_dir is not None:
        train_shards = shards
        validation_shards = load_shards(
            settings.validation_data_dir, expected_fingerprint=shards[0].fingerprint
        )
        if not validation_shards:
            raise ValueError(
                f"validasyon veri dizininde .btok bulunamadi: {settings.validation_data_dir}"
            )
    else:
        train_shards, validation_shards = split_train_validation(shards)
        if not validation_shards:
            if len(shards) <= 2:
                raise ValueError(
                    "yalnizca 2 veya daha az shard var; otomatik bolme veri kaybina "
                    "yol acacagi icin --validation-data belirtin"
                )
            validation_shards = [shards[-1]]
            train_shards = shards[:-1] or shards

    config = _resolve_config(settings)
    if loaded_vocab is not None and loaded_vocab.total_size != config.vocab_size:
        raise ValueError(
            f"sozluk boyutu {loaded_vocab.total_size}, model {config.vocab_size}: {settings.vocab}"
        )
    if shards[0].vocab_size != config.vocab_size:
        raise ValueError(
            f"veri sozluk boyutu {shards[0].vocab_size}, model {config.vocab_size}"
        )
    seq_len = settings.sequence_length if settings.sequence_length is not None else config.max_seq_len

    seq_phases: list[SeqPhase] | None = None
    if seq_entries is not None:
        for phase_seq, _fraction in seq_entries:
            if phase_seq > config.max_seq_len:
                raise ValueError(
                    f"seq-schedule uzunlugu {phase_seq} modelin azami baglamini "
                    f"({config.max_seq_len}) asiyor"
                )
        seq_phases = build_seq_phases(
            settings.steps,
            seq_entries,
            settings.batch_size,
            settings.gradient_accumulation,
            settings.seq_batch_mode,
        )
    model = CausalTransformer(config).to(device)
    lr_scales = [1.0]
    if settings.optimizer_name == "normuon":
        from bozkurt.optimizer import HybridMuonAdamW

        embed_id = id(model.token_embedding.weight)
        matrix_params, wd_params, nowd_params = [], [], []
        for _name, param in model.named_parameters():
            if param.ndim >= 2 and id(param) != embed_id and not _name.endswith("log_alpha"):
                matrix_params.append(param)
            elif param.ndim >= 2 or _name.endswith("log_alpha"):
                wd_params.append(param)
            else:
                # 1B norm/skaler parametreler: weight decay uygulanmaz.
                nowd_params.append(param)
        optimizer = HybridMuonAdamW(
            [
                {"params": matrix_params, "use_muon": True, "lr": settings.muon_lr,
                 "batched_ns": settings.muon_batched_ns},
                {"params": wd_params, "use_muon": False, "lr": settings.learning_rate,
                 "adamw_foreach": settings.adamw_foreach},
                {"params": nowd_params, "use_muon": False, "lr": settings.learning_rate,
                 "weight_decay": 0.0, "adamw_foreach": settings.adamw_foreach},
            ],
            lr=settings.learning_rate,
            weight_decay=settings.weight_decay,
            ns_mode=settings.muon_ns,
        )
        quant_scale = config.quant_lr_scale if config.ternary_weights else 1.0
        lr_scales = [settings.muon_lr / settings.learning_rate * quant_scale, 1.0, 1.0]
    elif settings.optimizer_name == "schedule_free":
        # Schedule-Free: harici LR programi yok; warmup optimizer'in kendi
        # warmup_steps'iyle yapilir (uretim tarifi ~1000).
        optimizer = ScheduleFreeAdamW(
            model.parameters(),
            lr=settings.learning_rate,
            betas=(settings.sf_beta1, settings.sf_beta2),
            weight_decay=settings.weight_decay,
            warmup_steps=settings.warmup_steps,
            r=settings.sf_r,
            weight_lr_power=settings.sf_weight_lr_power,
        )
        lr_scales = [1.0]
    elif config.ternary_weights:
        embed_id = id(model.token_embedding.weight)
        quant_params, other_params = [], []
        for _name, param in model.named_parameters():
            if param.ndim >= 2 and id(param) != embed_id and not _name.endswith("log_alpha"):
                quant_params.append(param)
            else:
                other_params.append(param)
        optimizer = torch.optim.AdamW(
            [
                {"params": quant_params, "lr": settings.learning_rate * config.quant_lr_scale},
                {"params": other_params, "lr": settings.learning_rate},
            ],
            lr=settings.learning_rate,
            weight_decay=settings.weight_decay,
            fused=(device.type == "cuda"),
        )
        lr_scales = [config.quant_lr_scale, 1.0]
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=settings.learning_rate,
            weight_decay=settings.weight_decay,
            fused=(device.type == "cuda"),
        )

    schedule_free_active = isinstance(optimizer, ScheduleFreeAdamW)
    sf_backend = "pytorch"
    sf_native_stats = None
    if schedule_free_active:
        sf_backend, sf_native_stats = configure_schedulefree_native(settings.native_sf)
    else:
        set_native_step(None)

    start_step = 0
    tokens_processed = 0
    restored_batcher_state = None
    restored_phase_index = 0
    resume_overrides: dict[str, dict[str, object]] = {}
    if settings.resume is not None:
        payload = _load_checkpoint(settings.resume, device)
        saved_config = ModelConfig(**payload["config"])
        if saved_config != config:
            raise ValueError("resume konfigurasyonu mevcut ayarlarla uyusmuyor")
        expected_fp = payload.get("vocab_fingerprint")
        if expected_fp is not None and shards and expected_fp != shards[0].fingerprint:
            raise ValueError("resume tokenizer fingerprint'i mevcut veriyle uyusmuyor")
        saved_settings = payload.get("train_settings") or {}
        saved_world_size = int(saved_settings.get("world_size", 1))
        saved_global_batch = (
            int(saved_settings["batch_size"])
            * int(saved_settings["gradient_accumulation"])
            * saved_world_size
            if ("batch_size" in saved_settings and "gradient_accumulation" in saved_settings)
            else None
        )
        current_global_batch = (
            settings.batch_size * settings.gradient_accumulation * dist_ctx.world_size
        )
        batch_changed = (
            saved_global_batch is not None and saved_global_batch != current_global_batch
        )
        if batch_changed and not settings.resume_allow_batch_change:
            raise ValueError(
                f"resume global batch uyumsuzlugu: kayitli={saved_global_batch} "
                f"(bs={saved_settings['batch_size']}, ga={saved_settings['gradient_accumulation']}, "
                f"ws={saved_world_size}), mevcut={current_global_batch} "
                f"(bs={settings.batch_size}, ga={settings.gradient_accumulation}, "
                f"ws={dist_ctx.world_size}); degistirmek icin --resume-allow-batch-change verin"
            )
        override_allowed = {
            "learning_rate", "warmup_steps", "lr_schedule", "weight_decay",
        }
        for field in ("warmup_steps", "learning_rate", "seed", "optimizer_name",
                      "muon_ns", "weight_decay", "lr_schedule", "seq_schedule",
                      "seq_batch_mode"):
            if field in saved_settings and saved_settings[field] != getattr(settings, field):
                if settings.resume_allow_batch_change and field in override_allowed:
                    resume_overrides[field] = {
                        "old": saved_settings[field],
                        "new": getattr(settings, field),
                    }
                else:
                    raise ValueError(f"resume ayar uyumsuzlugu: {field}")
        if batch_changed:
            resume_overrides["global_batch_size"] = {
                "old": saved_global_batch,
                "new": current_global_batch,
            }
            resume_overrides["world_size"] = {
                "old": saved_world_size,
                "new": dist_ctx.world_size,
            }
        saved_rank_states = payload.get("batcher_rng_states_by_rank")
        if (
            isinstance(saved_rank_states, list)
            and len(saved_rank_states) == dist_ctx.world_size
        ):
            restored_batcher_state = saved_rank_states[dist_ctx.rank]
        elif dist_ctx.is_main:
            restored_batcher_state = payload.get("batcher_rng_state")
        else:
            restored_batcher_state = None
        restored_phase_index = int(saved_settings.get("seq_phase_index", 0))
        model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        if schedule_free_active:
            # Checkpoint eval (x) modunda kaydedilir; egitim y (gradyan) noktasindan surer.
            optimizer.train()
        start_step = int(payload["step"])
        tokens_processed = int(payload["tokens_processed"])
        random.setstate(payload["rng_python"])
        torch.set_rng_state(payload["rng_torch"].cpu())
        if device.type == "cuda" and payload.get("rng_cuda") is not None:
            states = payload["rng_cuda"]
            if isinstance(states, torch.Tensor):
                torch.cuda.set_rng_state(states.cpu(), device)
            elif dist_ctx.enabled:
                picked = states[min(dist_ctx.local_rank, len(states) - 1)]
                torch.cuda.set_rng_state(
                    picked.cpu() if isinstance(picked, torch.Tensor) else picked, device
                )
            else:
                torch.cuda.set_rng_state_all(
                    [s.cpu() if isinstance(s, torch.Tensor) else s for s in states]
                )
    elif settings.init_from is not None:
        payload = _load_checkpoint(settings.init_from, device)
        saved = payload["config"]
        for field in ("d_model", "n_layers", "n_heads", "ffn_dim", "vocab_size"):
            if saved[field] != getattr(config, field):
                raise ValueError(f"init-from uyumsuz alan: {field}")
        expected_fp = payload.get("vocab_fingerprint")
        if expected_fp is not None and shards and expected_fp != shards[0].fingerprint:
            raise ValueError("init-from tokenizer fingerprint'i veri ile uyusmuyor")
        model.load_state_dict(payload["model"])
        tokens_processed = int(payload.get("tokens_processed", 0))

    raw_model = model
    if settings.compile_model:
        model = (
            torch.compile(model, mode=settings.compile_mode)
            if settings.compile_mode
            else torch.compile(model)
        )
    ddp_model: DDP | None = None
    if dist_ctx.enabled:
        ddp_kwargs = (
            {"device_ids": [dist_ctx.local_rank], "output_device": dist_ctx.local_rank}
            if device.type == "cuda"
            else {}
        )
        ddp_model = DDP(model, **ddp_kwargs)
        model = ddp_model
    fused_ce_fn = None
    compiled_trunk = None
    if settings.fused_ce and config.final_logit_softcap is not None:
        raise ValueError(
            "fused CE (Liger) logit softcap desteklemiyor; "
            "softcap icin fused_ce=False kullanin (veya Unsloth CE yolu)"
        )
    if settings.fused_ce:
        try:
            from liger_kernel.transformers.functional import (
                liger_fused_linear_cross_entropy,
            )

            fused_ce_fn = liger_fused_linear_cross_entropy
        except ImportError as error:
            raise RuntimeError(
                "fused CE icin liger-kernel gerekli (Linux/Colab): "
                "pip install -r requirements-corpus.txt"
            ) from error
        if settings.compile_model and not dist_ctx.enabled:
            def compiled_trunk_fn(ids: torch.Tensor) -> torch.Tensor:
                return raw_model._run_trunk(ids, None, 0, False, None)[0]

            compiled_trunk = (
                torch.compile(compiled_trunk_fn, mode=settings.compile_mode)
                if settings.compile_mode
                else torch.compile(compiled_trunk_fn)
            )

    metrics_path = settings.metrics_path or settings.output.with_suffix(".metrics.jsonl")
    metrics = MetricsWriter(metrics_path) if dist_ctx.is_main else _NullMetricsWriter()

    mirror_executor = None
    mirror_failures: list[str] = []
    if dist_ctx.is_main and settings.checkpoint_mirror_dir is not None:
        from concurrent.futures import ThreadPoolExecutor

        if _is_transient_mirror_dir(settings.checkpoint_mirror_dir):
            print("UYARI: checkpoint aynasi gecici /content altinda; oturum "
                  "kaybinda bu kopyalar da kaybolur. Kalici alan icin "
                  "/content/drive veya oturum disi bir yol kullanin.",
                  file=sys.stderr, flush=True)
        mirror_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ckpt-mirror")

    def _mirror_failed(step: int, exc: Exception) -> None:
        mirror_failures.append(f"step {step}: {exc}")
        print(f"HATA: checkpoint aynalama basarisiz (adim {step}): {exc}",
              file=sys.stderr, flush=True)
        try:
            metrics.write({"event": "checkpoint_mirror_failed", "step": step,
                           "error": str(exc)})
        except Exception:  # noqa: BLE001
            pass

    mirror_counter = [0]
    last_mirrored_step = [-1]

    def maybe_mirror(step: int) -> None:
        if mirror_executor is None or step == last_mirrored_step[0]:
            return
        last_mirrored_step[0] = step
        mirror_counter[0] += 1
        import os
        import shutil

        mirror_dir = settings.checkpoint_mirror_dir
        snapshot = mirror_dir / f".snap-step{step:06d}-{mirror_counter[0]}.tmp"
        try:
            mirror_dir.mkdir(parents=True, exist_ok=True)
            try:
                os.link(settings.output, snapshot)
            except OSError:
                shutil.copyfile(settings.output, snapshot)
            for suffix in (".json", ".sha256"):
                companion = settings.output.with_suffix(suffix)
                if companion.exists():
                    snap_companion = snapshot.with_suffix(suffix)
                    try:
                        os.link(companion, snap_companion)
                    except OSError:
                        shutil.copyfile(companion, snap_companion)
        except Exception as exc:  # noqa: BLE001
            _mirror_failed(step, exc)
            return

        def _job() -> None:
            try:
                target = _mirror_checkpoint(
                    snapshot, mirror_dir, step, settings.checkpoint_mirror_keep,
                    source_stem=settings.output.stem)
                metrics.write({"event": "checkpoint_mirror_ok", "step": step,
                               "target": str(target)})
            except Exception as exc:  # noqa: BLE001 - hata acikca bildirilir, egitim surer
                _mirror_failed(step, exc)
            finally:
                snapshot.unlink(missing_ok=True)
                for suffix in (".json", ".sha256"):
                    snapshot.with_suffix(suffix).unlink(missing_ok=True)

        mirror_executor.submit(_job)
    response_marker = None
    separator_newline_ids = None
    separator_colon_ids = None
    if settings.completion_only:
        if settings.mtp_weight > 0.0:
            raise ValueError("completion-only MTP ile birlikte kullanilamaz")
        if settings.training_window_mode != "stream":
            raise ValueError("completion-only yalniz stream pencere modunda desteklenir")
        from bozkurt.dataset import Vocab, build_separator_sets

        vocab_path = next(
            (p for p in (settings.vocab,
                         settings.data_dir.parent / "tokenizer_16k_v2.vocab",
                         Path("/content/tokenizer_16k_v2.vocab"),
                         Path("data/tokenizer_16k_v2.vocab")) if p is not None and Path(p).exists()),
            None,
        )
        if vocab_path is None:
            raise ValueError("completion-only icin tokenizer dosyasi bulunamadi")
        loaded_vocab = Vocab.load(vocab_path)
        full_marker = loaded_vocab.encode("\n\n### Response:\n")
        # Son token (':\n') birlesmeleri sinir durumlari yaratir; cekirdek +
        # ayrac kumeleriyle arama yapilir (bkz. batcher.completion_starts).
        response_marker = full_marker[:-1]
        token_bytes = [loaded_vocab.decode_bytes([tid])
                       for tid in range(loaded_vocab.total_size)]
        separator_newline_ids, separator_colon_ids = build_separator_sets(token_bytes)
    initial_phase_index = (
        _phase_index_for_step(seq_phases, start_step + 1) if seq_phases else 0
    )
    current_phase_index = initial_phase_index
    current_seq_len = seq_phases[initial_phase_index].seq_len if seq_phases else seq_len
    current_batch_size = (
        seq_phases[initial_phase_index].batch_size if seq_phases else settings.batch_size
    )

    def _phase_seed(phase_index: int, phase_seq: int) -> int:
        base = (
            settings.seed
            if seq_phases is None
            # Faz basina deterministik akis; resume'da RNG durumu geri yuklenir.
            else settings.seed + 1009 * phase_index + phase_seq
        )
        if not dist_ctx.enabled or dist_ctx.rank == 0:
            return base
        # Rank basina bagimsiz deterministik akis; tek-GPU checkpoint'ten coklu GPU'ya
        # gecerken eski adimlarla ortusmeyi azaltmak icin adim ofseti eklenir.
        step_offset = 7919 * start_step if restored_batcher_state is None else 0
        return base + dist_ctx.rank * 1_000_003 + step_offset

    def _make_train_batcher(phase_index: int, phase_seq: int, phase_batch: int):
        seed = _phase_seed(phase_index, phase_seq)
        if settings.data_engine == "native":
            return NativeTokenBatcher(
                train_shards, phase_seq, phase_batch,
                mode=settings.training_window_mode, seed=seed,
            )
        return TokenBatcher(
            train_shards, phase_seq, phase_batch,
            mode=settings.training_window_mode, seed=seed,
            response_marker=response_marker,
            separator_newline_ids=separator_newline_ids,
            separator_colon_ids=separator_colon_ids,
        )

    if settings.data_engine == "native":
        if settings.completion_only:
            raise ValueError("native veri motoru completion-only ile kullanilamaz")
        if not native_batcher_available():
            raise RuntimeError("native veri motoru istendi ama bozkurt_native.NativeBatcher yok")
    train_batcher = _make_train_batcher(current_phase_index, current_seq_len, current_batch_size)
    if restored_batcher_state is not None and (
        seq_phases is None or restored_phase_index == initial_phase_index
    ):
        # Faz sinirinda checkpoint: yeni faz da sifirdan baslar (ayni sekilde
        # deterministik), eski fazin RNG durumu geri yuklenmez.
        train_batcher._rng.bit_generator.state = restored_batcher_state

    # Asenkron veri hatti (opsiyonel): tek uretici thread batcher'i sirayla
    # cagirir (sira birebir korunur); batch'ler pinned kopyalanir, ana thread
    # non_blocking aktarim yapar. Resume determinizmi: her batch ile birlikte
    # uretim sonrasi RNG durumu kuyruga konur; checkpoint son tuketilen
    # batch'in durumunu yazar, boylece resume uctan uca ayni sirada surer
    # (uretilmis ama tuketilmemis batch'ler resume'da yeniden uretilir).
    batch_queue = None
    prefetch_consumed_state = None
    prefetch_stop = None
    producer_thread = None

    def _start_prefetch(batcher):
        import copy as _copy
        import queue as _queue
        import threading as _threading

        queue_ = _queue.Queue(maxsize=settings.prefetch_batches)

        def _pin(tensor):
            # Pinned bellek yalniz CUDA aktarimi icin anlamli; CPU'da duz kopya.
            if device.type != "cuda":
                return tensor.contiguous()
            pinned = torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=True)
            pinned.copy_(tensor)
            return pinned

        stop_ = _threading.Event()

        def _produce() -> None:
            while not stop_.is_set():
                try:
                    raw = batcher.next_batch()
                    post_state = _copy.deepcopy(batcher._rng.bit_generator.state)
                    item = (post_state, tuple(_pin(t) for t in raw))
                except Exception as exc:  # uretici hatasi ana thread'e tasinir
                    item = exc
                while not stop_.is_set():
                    try:
                        queue_.put(item, timeout=0.2)
                        break
                    except _queue.Full:
                        continue
                if isinstance(item, BaseException):
                    return

        thread_ = _threading.Thread(target=_produce, daemon=True, name="batch-prefetch")
        thread_.start()
        return queue_, stop_, thread_

    if settings.prefetch_batches > 0:
        batch_queue, prefetch_stop, producer_thread = _start_prefetch(train_batcher)

    metrics.write({
        "event": "run_start", "step": start_step, "model_size": settings.model_size,
        "config": asdict(config), "device": str(device),
        "world_size": dist_ctx.world_size,
        "precision": settings.precision, "batch_size": settings.batch_size,
        "global_batch_size": (
            settings.batch_size * settings.gradient_accumulation * dist_ctx.world_size
        ),
        "seed": settings.seed, "resume": bool(settings.resume),
        "init_from": bool(settings.init_from),
        "lr_schedule": settings.lr_schedule,
        "lr_schedule_applied": "none" if schedule_free_active else settings.lr_schedule,
        "optimizer": settings.optimizer_name,
        "sf_step_backend": sf_backend,
        "embedding_scale": config.embedding_scale,
        "seq_schedule": settings.seq_schedule,
        "seq_batch_mode": settings.seq_batch_mode,
        "validation_data_dir": (
            str(settings.validation_data_dir)
            if settings.validation_data_dir is not None
            else None
        ),
    })
    if resume_overrides:
        metrics.write({
            "event": "resume_override",
            "step": start_step,
            "overrides": resume_overrides,
        })

    def autocast_context():
        if settings.precision == "bf16":
            return torch.autocast(device.type, dtype=torch.bfloat16)
        return torch.autocast(device.type, enabled=False)

    if settings.seq_eval_lengths is not None:
        validation_lengths = list(settings.seq_eval_lengths)
    elif seq_phases is not None:
        validation_lengths = sorted({phase.seq_len for phase in seq_phases})
    else:
        validation_lengths = [seq_len]
    for length in validation_lengths:
        if length > config.max_seq_len:
            raise ValueError(
                f"validasyon uzunlugu {length} model baglamini ({config.max_seq_len}) asiyor"
            )

    def _eval_batch_size(length: int) -> int:
        # Daha uzun baglamda batch'i kucult: degerlendirme token/adim sabit.
        # Referans en kisa validasyon uzunlugu: ayni uzunluk listesini kullanan
        # farkli egitim kosulari birebir ayni pencere sayisiyla karsilastirilir.
        shortest = min(validation_lengths)
        return max(1, int(round(settings.batch_size * shortest / length)))

    def run_validation(step: int) -> None:
        # Validation: temsilci stream pencereleri, her olcumde ayni sabit tohumlu
        # orneklem (reset) - dokuman-baslangici yanliligi yok. Her uzunluk ayri
        # raporlanir; boylece sabit ve progressive kosular ayni olcutle karsilastirilir.
        # DDP'de yalnizca rank 0 ham model uzerinden olcer; diger rankler barrier'da bekler.
        if not dist_ctx.is_main:
            dist.barrier()
            return
        if schedule_free_active:
            optimizer.eval()  # dogrulama ortalama x agirliklariyla
        raw_model.eval()
        measured: list[float] = []
        for length in validation_lengths:
            try:
                batcher = TokenBatcher(
                    validation_shards, length, _eval_batch_size(length),
                    mode=settings.training_window_mode, seed=settings.seed + length,
                    response_marker=response_marker,
                    separator_newline_ids=separator_newline_ids,
                    separator_colon_ids=separator_colon_ids,
                )
            except ValueError as error:
                # Kisa dokumanli veri (orn. SFT): bu uzunluk atlanir, egitim surer.
                metrics.write({
                    "event": "validation_skipped", "step": step,
                    "validation_length": length, "reason": str(error),
                })
                continue
            batcher.reset(settings.seed + length)
            total_loss = torch.zeros((), device=device)
            with torch.no_grad():
                for _ in range(settings.eval_batches):
                    if settings.completion_only:
                        inputs, targets, val_mask = batcher.next_batch()
                        inputs = inputs.to(device)
                        targets = targets.to(device)
                        val_mask = val_mask.to(device)
                        with autocast_context():
                            if compiled_trunk is not None:
                                val_hidden = compiled_trunk(inputs)
                            else:
                                val_hidden = raw_model.hidden_states(inputs)
                            loss = chunked_cross_entropy_from_hidden(
                                val_hidden, raw_model.token_embedding.weight, targets,
                                softcap=config.final_logit_softcap, mask=val_mask,
                            )
                        total_loss = total_loss + loss.detach()
                        continue
                    inputs, targets = batcher.next_batch()
                    inputs, targets = inputs.to(device), targets.to(device)
                    with autocast_context():
                        if fused_ce_fn is not None:
                            # Tam logit materializasyonu yok: chunked CE hidden uzerinden.
                            if compiled_trunk is not None:
                                val_hidden = compiled_trunk(inputs)
                            else:
                                val_hidden = raw_model.hidden_states(inputs)
                            loss = chunked_cross_entropy_from_hidden(
                                val_hidden, raw_model.token_embedding.weight, targets,
                                softcap=config.final_logit_softcap,
                            )
                        else:
                            logits = raw_model(inputs)
                            loss = chunked_cross_entropy(logits, targets)
                    total_loss = total_loss + loss.detach()
            avg = float(total_loss.item()) / settings.eval_batches
            measured.append(avg)
            metrics.write({
                "event": "validation", "step": step,
                "validation_length": length,
                "validation_loss": avg, "validation_perplexity": math.exp(avg),
                "tokens_processed": tokens_processed,
            })
        if len(measured) > 1:
            mean_loss = sum(measured) / len(measured)
            metrics.write({
                "event": "validation_mean", "step": step,
                "validation_loss": mean_loss, "tokens_processed": tokens_processed,
            })
        raw_model.train()
        if schedule_free_active:
            optimizer.train()  # egitim y (gradyan) noktasindan surer
        if dist_ctx.enabled:
            dist.barrier()

    def _current_batcher_state():
        return (
            prefetch_consumed_state
            if batch_queue is not None and prefetch_consumed_state is not None
            else train_batcher._rng.bit_generator.state
        )

    def checkpoint_payload(step: int, batcher_states_by_rank: list | None = None) -> dict:
        local_batcher_state = _current_batcher_state()
        payload = {
            "model": raw_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": asdict(config),
            "step": step,
            "tokens_processed": tokens_processed,
            "vocab_fingerprint": shards[0].fingerprint,
            "rng_python": random.getstate(),
            "rng_torch": torch.get_rng_state(),
            "rng_cuda": (
                torch.cuda.get_rng_state(device)
                if dist_ctx.enabled and device.type == "cuda"
                else (torch.cuda.get_rng_state_all() if device.type == "cuda" else None)
            ),
            "batcher_rng_state": local_batcher_state,
            "train_settings": {
                "batch_size": settings.batch_size,
                "gradient_accumulation": settings.gradient_accumulation,
                "world_size": dist_ctx.world_size,
                "global_batch_size": (
                    settings.batch_size * settings.gradient_accumulation * dist_ctx.world_size
                ),
                "steps": settings.steps,
                "warmup_steps": settings.warmup_steps,
                "learning_rate": settings.learning_rate,
                "seed": settings.seed,
                "optimizer_name": settings.optimizer_name,
                "muon_ns": settings.muon_ns,
                "weight_decay": settings.weight_decay,
                "lr_schedule": settings.lr_schedule,
                "embedding_scale": config.embedding_scale,
                "sf_step_backend": sf_backend,
                "seq_schedule": settings.seq_schedule,
                "seq_batch_mode": settings.seq_batch_mode,
                "seq_phase_index": current_phase_index,
                "batcher_weights_version": 2,  # pencere-sayisi agirliklari (bkz. batcher)
            },
        }
        if batcher_states_by_rank is not None:
            payload["batcher_rng_states_by_rank"] = batcher_states_by_rank
        return payload

    def save_checkpoint(step: int) -> None:
        batcher_states_by_rank = None
        if dist_ctx.enabled:
            gathered: list = [None] * dist_ctx.world_size
            dist.all_gather_object(gathered, _current_batcher_state())
            batcher_states_by_rank = gathered
        if dist_ctx.is_main:
            # Schedule-Free checkpoint'i eval (x = ortalama) agirliklariyla yazilir;
            # state_dict tensorleri parametrelerle ayni bellegi paylastigi icin
            # train() geri donusu yazimdan SONRA yapilir. Resume train() ile doner.
            if schedule_free_active:
                optimizer.eval()
            try:
                _save_checkpoint(
                    settings.output,
                    checkpoint_payload(step, batcher_states_by_rank=batcher_states_by_rank),
                    safetensors=settings.checkpoint_format == "safetensors",
                )
            finally:
                if schedule_free_active:
                    optimizer.train()
        if dist_ctx.enabled:
            dist.barrier()

    # Kumülatif sonluluk bayraklari: senkron olmadan birikir, log/checkpoint'te tek seferde okunur.
    loss_ok = torch.ones((), device=device)
    grad_ok = torch.ones((), device=device)
    interval_start = time.time()
    interval_tokens = 0
    data_wait_s = 0.0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    profiler = None
    if dist_ctx.is_main and settings.profile:
        profiler = torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            record_shapes=False,
        )
        profiler.__enter__()

    for step in range(start_step + 1, settings.steps + 1):
        if seq_phases is not None:
            phase_index = _phase_index_for_step(seq_phases, step)
            if phase_index != current_phase_index:
                # Faz gecisi: eski batcher/veri hatti kapatilir, yeni seq ile kurulur.
                if batch_queue is not None:
                    prefetch_stop.set()
                    producer_thread.join(timeout=5)
                    while not batch_queue.empty():
                        batch_queue.get_nowait()
                current_phase_index = phase_index
                current_seq_len = seq_phases[phase_index].seq_len
                current_batch_size = seq_phases[phase_index].batch_size
                train_batcher = _make_train_batcher(
                    current_phase_index, current_seq_len, current_batch_size)
                if batch_queue is not None:
                    batch_queue, prefetch_stop, producer_thread = _start_prefetch(train_batcher)
                metrics.write({
                    "event": "seq_phase", "step": step,
                    "seq_len": current_seq_len, "batch_size": current_batch_size,
                    "tokens_per_step": (
                        current_batch_size * current_seq_len * settings.gradient_accumulation
                    ),
                })
        if schedule_free_active:
            # Sabit program: harici LR scheduler uygulanmaz. Warmup
            # optimizer'in kendi warmup_steps'iyle yapilir.
            optimizer.train()
            lr = settings.learning_rate
        else:
            lr = _lr_at(step - 1, settings)
            for group, scale in zip(optimizer.param_groups, lr_scales):
                group["lr"] = lr * scale
        if settings.quant_anneal_steps > 0:
            anneal_t = min(1.0, step / settings.quant_anneal_steps)
            for module in raw_model.modules():
                if isinstance(module, QuantizedLinear):
                    module.anneal_t = anneal_t
        optimizer.zero_grad(set_to_none=True)
        micro_loss_sum = torch.zeros((), device=device)
        for micro_idx in range(settings.gradient_accumulation):
            _data_t0 = time.perf_counter()
            if batch_queue is not None:
                queued = batch_queue.get()
                if isinstance(queued, BaseException):
                    raise queued
                prefetch_consumed_state, batch = queued
            else:
                batch = train_batcher.next_batch()
            data_wait_s += time.perf_counter() - _data_t0
            completion_mask = None
            non_blocking = batch_queue is not None
            if settings.completion_only:
                inputs, targets, completion_mask = batch
                completion_mask = completion_mask.to(device, non_blocking=non_blocking)
            else:
                inputs, targets = batch
            inputs = inputs.to(device, non_blocking=non_blocking)
            targets = targets.to(device, non_blocking=non_blocking)
            sync_context = (
                ddp_model.no_sync()
                if ddp_model is not None and micro_idx < settings.gradient_accumulation - 1
                else nullcontext()
            )
            with sync_context:
                with autocast_context():
                    hidden_states = None
                    if fused_ce_fn is not None:
                        if compiled_trunk is not None:
                            hidden_states = compiled_trunk(inputs)
                        elif ddp_model is not None:
                            hidden_states = model(inputs, return_hidden=True)
                        else:
                            hidden_states = raw_model.hidden_states(inputs)
                        fused_targets = targets.reshape(-1)
                        fused_kwargs = {}
                        if completion_mask is not None:
                            # ignore_index yalniz maskeli yolda gecer (eski Liger
                            # surumlerinde standart yol birebir korunur).
                            fused_targets = apply_completion_mask_targets(
                                fused_targets, completion_mask.reshape(-1))
                            fused_kwargs["ignore_index"] = -100
                        loss = fused_ce_fn(
                            hidden_states.reshape(-1, hidden_states.shape[-1]),
                            raw_model.token_embedding.weight,
                            fused_targets,
                            **fused_kwargs,
                        )
                    elif settings.completion_only:
                        hidden_states = (
                            model(inputs, return_hidden=True)
                            if ddp_model is not None
                            else raw_model.hidden_states(inputs)
                        )
                        loss = chunked_cross_entropy_from_hidden(
                            hidden_states, raw_model.token_embedding.weight, targets,
                            softcap=config.final_logit_softcap, mask=completion_mask,
                        )
                    elif settings.mtp_weight > 0.0:
                        hidden_states = (
                            model(inputs, return_hidden=True)
                            if ddp_model is not None
                            else raw_model.hidden_states(inputs)
                        )
                        loss = chunked_cross_entropy_from_hidden(
                            hidden_states, raw_model.token_embedding.weight, targets,
                            softcap=config.final_logit_softcap,
                        )
                    elif settings.chunked_head:
                        # Tam logits yerine parcali LM head + CE (Triton gerekmez).
                        hidden_states = (
                            model(inputs, return_hidden=True)
                            if ddp_model is not None
                            else raw_model.hidden_states(inputs)
                        )
                        loss = chunked_cross_entropy_from_hidden(
                            hidden_states, raw_model.token_embedding.weight, targets,
                            softcap=config.final_logit_softcap,
                        )
                    else:
                        logits = model(inputs)
                        loss = chunked_cross_entropy(logits, targets)
                    if settings.mtp_weight > 0.0 and hidden_states is not None:
                        # MTP yardimci kaybi: baslik i, targets'te (i+1) kaydirili tokeni tahmin eder.
                        aux_terms = []
                        for head_index, head in enumerate(raw_model.mtp_heads):
                            fut = head(hidden_states, raw_model.token_embedding.weight)
                            if config.final_logit_softcap is not None:
                                cap = config.final_logit_softcap
                                fut = cap * torch.tanh(fut / cap)
                            shift = head_index + 1
                            if fut.shape[1] > shift:
                                aux_terms.append(
                                    chunked_cross_entropy(fut[:, :-shift], targets[:, shift:])
                                )
                        if aux_terms:
                            loss = loss + settings.mtp_weight * torch.stack(aux_terms).mean()
                if settings.quant_snap > 0.0:
                    snap_terms = []
                    for module in raw_model.modules():
                        if isinstance(module, QuantizedLinear):
                            alpha = _row_alpha(module.weight.detach().float(), module.scheme)
                            err = (module.weight.float() - module.quantized_weight()) / alpha
                            snap_terms.append((err**2).mean())
                    if snap_terms:
                        loss = loss + settings.quant_snap * torch.stack(snap_terms).mean()
                (loss / settings.gradient_accumulation).backward()
            micro_loss_sum = micro_loss_sum + loss.detach()
            loss_ok = loss_ok * torch.isfinite(loss.detach()).float()
            step_tokens = current_batch_size * current_seq_len * dist_ctx.world_size
            tokens_processed += step_tokens
            interval_tokens += step_tokens
        grad_norm = torch.nn.utils.clip_grad_norm_(
            raw_model.parameters(), settings.max_grad_norm
        )
        grad_ok = grad_ok * torch.isfinite(grad_norm).float()
        # P0 koruma: sonlu olmayan adim optimizer'a ulasmaz (state zehirlenmez;
        # onceki checkpoint dosyada saglam kalir). DDP'de tum rankler uzlasir.
        finite_flag = (
            torch.isfinite(grad_norm) & (loss_ok > 0) & (grad_ok > 0)
        ).to(torch.int32)
        if dist_ctx.enabled:
            dist.all_reduce(finite_flag, op=dist.ReduceOp.MIN)
        finite_ok = bool(finite_flag.item() > 0)
        if not finite_ok:
            optimizer.zero_grad(set_to_none=True)
            raise RuntimeError(
                f"sonlu olmayan deger tespit edildi (adim {step}); "
                "optimizer guncellemesi atlandi, onceki checkpoint korunuyor"
            )
        optimizer.step()
        if sf_native_stats is not None and sf_backend == "pending":
            # Gercek kabul sayacina gore raporla: native reddettiyse "native" denmez.
            sf_backend = "native" if sf_native_stats.accepted > 0 else "pytorch"
            metrics.write({
                "event": "sf_step_backend", "step": step, "backend": sf_backend,
                "native_calls": sf_native_stats.calls,
                "native_accepted": sf_native_stats.accepted,
            })
            if sf_native_stats.accepted == 0:
                # Reddin nedeni (cihaz/dtype) adimlar arasinda degismez; bosuna
                # parametre basina cagri yapmayi surdurme.
                set_native_step(None)
                print(
                    "UYARI: native Schedule-Free adimi hicbir parametrede kabul "
                    "edilmedi (cihaz/dtype uygun degil); PyTorch yolu kullanildi.",
                    file=sys.stderr, flush=True,
                )
        if settings.precision == "bf16" and step == start_step + 1:
            # Karisik hassasiyet altinda agirliklar ve optimizer state fp32 kalmali.
            assert_fp32_optimizer_state(optimizer, raw_model)
            metrics.write({"event": "fp32_state_check", "step": step, "status": "ok"})
        for module in raw_model.modules():
            if isinstance(module, QuantizedLinear):
                module.update_ema()

        if step % settings.log_interval == 0 or step == settings.steps:
            # Tek senkron noktasi: sonluluk kontrolleri checkpoint'ten once burada.
            loss_tensor = micro_loss_sum.detach().float() / settings.gradient_accumulation
            if dist_ctx.enabled:
                dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
                loss_tensor = loss_tensor / dist_ctx.world_size
            loss_value = float(loss_tensor.item())
            loss_x_value = None
            if schedule_free_active and dist_ctx.is_main:
                # SF parametreleri y (gradyan) noktasinda tutar; checkpoint'ler ise
                # x (eval) noktasinda saklanir. Egri yaniltici olmasin diye
                # x-noktasi loss'u da raporlanir (ek forward, yalniz log adiminda).
                optimizer.eval()
                try:
                    with torch.no_grad():
                        logits_x = raw_model(inputs)
                        if completion_mask is not None:
                            x_loss = chunked_cross_entropy(
                                logits_x, targets, mask=completion_mask)
                        else:
                            x_loss = chunked_cross_entropy(logits_x, targets)
                    loss_x_value = float(x_loss.item())
                finally:
                    optimizer.train()
            flags_ok = ((loss_ok > 0) & (grad_ok > 0)).to(torch.int32)
            if dist_ctx.enabled:
                dist.all_reduce(flags_ok, op=dist.ReduceOp.MIN)
            if not math.isfinite(loss_value):
                raise RuntimeError(f"sonlu olmayan kayip (adim {step})")
            grad_norm_value = float(grad_norm)
            if not math.isfinite(grad_norm_value):
                raise RuntimeError(f"sonlu olmayan gradyan normu (adim {step})")
            if int(flags_ok.item()) == 0:
                raise RuntimeError(f"sonlu olmayan deger tespit edildi (adim {step})")
            elapsed = max(time.time() - interval_start, 1e-9)
            record = {
                "event": "train", "step": step,
                "loss": loss_value,
                **({"loss_x": loss_x_value} if loss_x_value is not None else {}),
                "learning_rate": (
                    optimizer.param_groups[0].get("scheduled_lr", lr)
                    if schedule_free_active else lr
                ),
                "gradient_norm_pre_clip": grad_norm_value,
                "tokens_processed": tokens_processed,
                "tokens_per_second": interval_tokens / elapsed,
                "data_wait_s": data_wait_s,
                "data_wait_fraction": data_wait_s / elapsed,
            }
            if seq_phases is not None:
                record["seq_len"] = current_seq_len
                record["batch_size"] = current_batch_size
            if device.type == "cuda":
                record["peak_vram_gib"] = torch.cuda.max_memory_allocated() / 1024**3
                torch.cuda.reset_peak_memory_stats()
            metrics.write(record)
            interval_start = time.time()
            interval_tokens = 0
            data_wait_s = 0.0
            loss_ok = torch.ones((), device=device)
            grad_ok = torch.ones((), device=device)

        if settings.eval_interval > 0 and step % settings.eval_interval == 0:
            run_validation(step)
        if settings.checkpoint_interval > 0 and step % settings.checkpoint_interval == 0:
            ckpt_ok = ((loss_ok > 0) & (grad_ok > 0)).to(torch.int32)
            if dist_ctx.enabled:
                dist.all_reduce(ckpt_ok, op=dist.ReduceOp.MIN)
            if int(ckpt_ok.item()) == 0:
                raise RuntimeError(f"sonlu olmayan deger; checkpoint kaydedilmedi (adim {step})")
            save_checkpoint(step)
            maybe_mirror(step)

    if batch_queue is not None:
        prefetch_stop.set()
        producer_thread.join(timeout=5)
    if profiler is not None:
        profiler.__exit__(None, None, None)
        print(profiler.key_averages().table(sort_by="self_cuda_time_total", row_limit=30))
    save_checkpoint(settings.steps)
    maybe_mirror(settings.steps)
    if mirror_executor is not None:
        mirror_executor.shutdown(wait=True)
        if mirror_failures:
            raise RuntimeError(
                "checkpoint aynalama basarisizliklari: " + "; ".join(mirror_failures))
    if sf_native_stats is not None:
        # Global hook'u temizle: ayni surecte sonraki kosular saf PyTorch baslasin.
        set_native_step(None)
    return settings.output


def main() -> None:
    parser = argparse.ArgumentParser(description="Bozkurt egitimi (BTID shard'lari).")
    parser.add_argument("--data", type=Path, default=Path("data/tokenized"))
    parser.add_argument("--validation-data", type=Path, default=None,
                        help="ayri validasyon dizini (verilirse --data'nin tamami egitime gider)")
    parser.add_argument("--vocab", type=Path,
                        help="beklenen tokenizer; veri fingerprint'i buna karsi dogrulanir")
    parser.add_argument("--index-manifest", type=Path,
                        help="dogrulanmis nihai indeks manifesdi; corpus/fingerprint uyusmazliginda durur")
    parser.add_argument("--checkpoint-format", choices=("torch", "safetensors"), default="torch",
                        help="checkpoint bicimi: torch (.pt) veya safetensors + json + sha256")
    parser.add_argument("--profile", action="store_true",
                        help="kisa kosuda torch profiler tablosu bas (kernel darboğaz analizi)")
    parser.add_argument("--chunked-head", action="store_true",
                        help="LM head+CE'yi hidden uzerinden parcali hesapla (tam logits yok)")
    parser.add_argument("--output", type=Path, default=Path("checkpoints/bozkurt.pt"))
    parser.add_argument("--model-size", choices=sorted(MODEL_SIZES), default="50m")
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--sequence-length", type=int)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--lr-schedule", choices=("cosine", "linear", "wsd"), default="cosine",
                        help="LR zamanlamasi (varsayilan cosine; WSD: %%2 warmup, %%78 sabit, %%20 decay)")
    parser.add_argument("--lr-min-ratio", type=float, default=0.1,
                        help="Zamanlama sonundaki min LR / tepe LR orani")
    parser.add_argument("--wsd-warmup-frac", type=float, default=0.02)
    parser.add_argument("--wsd-stable-frac", type=float, default=0.78)
    parser.add_argument("--wsd-decay", choices=("exponential", "linear"), default="exponential",
                        help="WSD decay sekli (varsayilan ustel)")
    parser.add_argument("--seq-schedule", default=None,
                        help='Progressive context, orn. "512:0.6,1024:0.25,2048:0.15" (varsayilan kapali)')
    parser.add_argument("--seq-batch-mode", choices=("constant-tokens", "constant-batch"),
                        default="constant-tokens",
                        help="constant-tokens: uzun seq'te batch kuculur, token/adim sabit")
    parser.add_argument("--seq-eval-lengths", default=None,
                        help="Virgulle ayrilmis validasyon uzunluklari (orn. 512,1024,2048)")
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--checkpoint-interval", type=int, default=500)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--training-window-mode", choices=("stream", "document"), default="stream")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--hlt", action="store_true", help="Hibrit Latent-Ternary preset'i uygula")
    parser.add_argument("--hybrid-fp", action="store_true", help="Hybrid FP preseti: lokal GQA4+pencere, global MHA8")
    parser.add_argument("--ternary", action="store_true", help="Ternary agirliklar (HLT ile ya da tek basina)")
    parser.add_argument(
        "--quant-scheme", choices=QUANT_SCHEMES, default="ternary",
        help="Matris nicemleme modu (--ternary)",
    )
    parser.add_argument("--quant-ratio", type=float, default=0.3)
    parser.add_argument("--quant-debias", action="store_true")
    parser.add_argument("--ternary-plus", action="store_true",
                        help="Ternary++ preseti (SubLN+debias+EMA+EWGS; --quant-scheme ile sema)")
    parser.add_argument("--optimizer", choices=("adamw", "normuon", "schedule_free"),
                        default="adamw")
    parser.add_argument("--native-sf", action="store_true",
                        help="Schedule-Free native CUDA adimini kullan "
                             "(uzanti yoksa uyariyla PyTorch yoluna duser)")
    parser.add_argument("--sf-beta1", type=float, default=0.9,
                        help="Schedule-Free birinci moment katsayisi")
    parser.add_argument("--sf-beta2", type=float, default=0.998,
                        help="Schedule-Free ikinci moment katsayisi (uretim tarifi 0,998)")
    parser.add_argument("--embedding-scale", choices=("none", "sqrt_d", "linear"),
                        default="none",
                        help="Gomme cikti olcegi: none | sqrt_d (d^0.5) | linear (d); "
                             "uretim icin sqrt_d")
    parser.add_argument("--muon-lr", type=float, default=0.02)
    parser.add_argument("--muon-ns", choices=("quintic", "cubic"), default="quintic",
                        help="NS ortogonalizasyon bicimi (cubic: arXiv:2606.00371)")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--quant-anneal-steps", type=int, default=0)
    parser.add_argument("--quant-snap", type=float, default=0.0)
    parser.add_argument("--mtp-depth", type=int, default=0)
    parser.add_argument("--mtp-weight", type=float, default=0.0)
    parser.add_argument("--completion-only", action="store_true",
                        help="SFT: kayip yalniz ### Response sonrasi tokenlara (gecerli sayiya gore normalize)")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--fused-ce", action="store_true", help="Liger fused linear CE (Linux/Colab)")
    parser.add_argument(
        "--compile-mode",
        choices=("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"),
    )
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--resume-allow-batch-change", action="store_true",
                        help="resume sirasinda global batch / LR / warmup / schedule degisimine izin ver")
    parser.add_argument("--init-from", type=Path)
    parser.add_argument("--muon-batched-ns", action="store_true",
                        help="NorMuon NS'yi sekil-gruplu bmm ile hesapla (perf)")
    parser.add_argument("--adamw-foreach", action="store_true",
                        help="AdamW gruplarini cok-tensorlu foreach yoluyla kos (perf)")
    parser.add_argument("--prefetch-batches", type=int, default=0,
                        help="Asenkron veri hatti derinligi (0=kapali)")
    parser.add_argument("--data-engine", choices=("python", "native"), default="python",
                        help="veri batch motoru: python (TokenBatcher) veya native (Rust)")
    parser.add_argument("--fused-rms-norm", action="store_true",
                        help="Fused RMSNorm kerneli kullan (perf)")
    parser.add_argument("--rope-cache", action="store_true",
                        help="RoPE cos/sin tablosunu katmanlar arasi paylas (perf)")
    parser.add_argument("--loop-detach-between", action="store_true",
                        help="Loop gecisleri arasi truncated backprop (recurrent deney)")
    parser.add_argument("--checkpoint-mirror-dir", type=Path, default=None,
                        help="Kalıcı aynalama dizini (asenkron kopya + sha256)")
    parser.add_argument("--checkpoint-mirror-keep", type=int, default=3,
                        help="Aynada tutulacak en fazla checkpoint sayisi")
    parser.add_argument("--auto-resume", action="store_true",
                        help="Cikti dosyasi varsa otomatik resume et")
    args = parser.parse_args()
    if args.quant_scheme != "ternary" and not args.ternary:
        parser.error("--quant-scheme parametresi --ternary gerektirir")
    config_override = None
    if args.hlt:
        config_override = get_hlt_config(
            args.model_size, ternary=args.ternary,
            quant_scheme=args.quant_scheme, quant_ratio=args.quant_ratio,
            quant_debias=args.quant_debias,
            window_backend="flex" if args.compile else "mask",
            max_seq_len=None,
        )
    elif args.ternary_plus:
        config_override = get_ternary_config(
            args.model_size, scheme=args.quant_scheme,
            quant_ratio=args.quant_ratio, max_seq_len=None,
        )
    elif args.hybrid_fp:
        config_override = get_hybrid_fp_config(
            args.model_size, ternary=args.ternary,
            quant_scheme=args.quant_scheme, quant_ratio=args.quant_ratio,
            quant_debias=args.quant_debias,
            window_backend="flex" if args.compile else "mask",
            max_seq_len=None,
        )
    elif args.ternary:
        config_override = replace(
            get_model_config(args.model_size), ternary_weights=True,
            quant_scheme=args.quant_scheme, quant_ratio=args.quant_ratio,
            quant_debias=args.quant_debias,
        )
    if args.mtp_depth > 0:
        config_override = replace(
            config_override or get_model_config(args.model_size),
            mtp_depth=args.mtp_depth,
        )
    if args.fused_rms_norm or args.rope_cache or args.loop_detach_between:
        config_override = replace(
            config_override or get_model_config(args.model_size),
            fused_rms_norm=args.fused_rms_norm,
            rope_cache=args.rope_cache,
            loop_detach_between=args.loop_detach_between,
        )
    native_sf = native_sf_requested(args.native_sf)
    settings = TrainSettings(
        data_dir=args.data, output=args.output, steps=args.steps,
        vocab=args.vocab, validation_data_dir=args.validation_data,
        index_manifest=args.index_manifest,
        checkpoint_format=args.checkpoint_format, profile=args.profile,
        chunked_head=args.chunked_head,
        model_size=args.model_size, model_config_override=config_override,
        sequence_length=args.sequence_length,
        batch_size=args.batch_size, learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        lr_schedule=args.lr_schedule, lr_min_ratio=args.lr_min_ratio,
        wsd_warmup_frac=args.wsd_warmup_frac, wsd_stable_frac=args.wsd_stable_frac,
        wsd_decay=args.wsd_decay,
        seq_schedule=args.seq_schedule, seq_batch_mode=args.seq_batch_mode,
        seq_eval_lengths=(
            tuple(int(part) for part in args.seq_eval_lengths.split(",") if part.strip())
            if args.seq_eval_lengths else None
        ),
        gradient_accumulation=args.gradient_accumulation,
        eval_interval=args.eval_interval,
        eval_batches=args.eval_batches,
        checkpoint_interval=args.checkpoint_interval,
        log_interval=args.log_interval, seed=args.seed, device=args.device,
        precision=args.precision, training_window_mode=args.training_window_mode,
        gradient_checkpointing=args.gradient_checkpointing,
        compile_model=args.compile,
        compile_mode=args.compile_mode,
        fused_ce=args.fused_ce,
        optimizer_name=args.optimizer,
        muon_lr=args.muon_lr,
        muon_ns=args.muon_ns,
        sf_beta1=args.sf_beta1,
        sf_beta2=args.sf_beta2,
        native_sf=native_sf,
        embedding_scale=args.embedding_scale,
        weight_decay=args.weight_decay,
        quant_anneal_steps=args.quant_anneal_steps,
        quant_snap=args.quant_snap,
        mtp_weight=args.mtp_weight,
        completion_only=args.completion_only,
        muon_batched_ns=args.muon_batched_ns,
        adamw_foreach=args.adamw_foreach,
        prefetch_batches=args.prefetch_batches,
        data_engine=args.data_engine,
        checkpoint_mirror_dir=args.checkpoint_mirror_dir,
        checkpoint_mirror_keep=args.checkpoint_mirror_keep,
        auto_resume=args.auto_resume,
        resume=args.resume,
        resume_allow_batch_change=args.resume_allow_batch_change,
        init_from=args.init_from,
    )
    if settings.checkpoint_format == "safetensors":
        # safetensors yazici uzantiyi .safetensors'a cevirir; ayna ve
        # resume ayni yolu kullansin diye cikti adi burada hizalanir.
        settings.output = settings.output.with_suffix(".safetensors")
    output = train(settings)
    if int(os.environ.get("RANK", "0")) == 0:
        print(f"tamam: {output}")


if __name__ == "__main__":
    main()


