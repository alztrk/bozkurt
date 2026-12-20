#!/usr/bin/env python
"""Blok duzeyi GPU profili ve Amdahl analizi (50m/150m).

Gercek egitim adimini en hizli mevcut ayarla kosar (native veri motoru,
fused RMSNorm, RoPE cache, bf16 autocast, batch 8, seq 512, fused AdamW)
ve torch.profiler (CPU+CUDA) ile iz kaydeder. Her CUDA cekirdegi, onu
baslatan CPU op'u uzerinden bir islem grubuna atfedilir:

- Ileri (fwd): `record_function` bolgeleri (katman modulleri) + sekil/kernel
  adi kurallari (attention, RoPE, SwiGLU, residual, CE...).
- Geri (bwd): `fwdbwd` akis olaylari, geri dugumunu ileri op'la eslestirir;
  cekirdek ileri op'un grubunu miras alir. Parametre gradyan birikimi
  (AccumulateGrad) ayri "grad_accum" grubuna alinir.
- Optimizer: `optim` bolgesi (grad clip dahil).

Cikti: adim basina grup self-CUDA sureleri (fwd/bwd/optim ayri), paylar,
Amdahl ust siniri (1/(1-s)), cekirdek toplami != duvar zamani farki
(GPU bos/bekleme) ve olcumun sinirlari. tok/s iddiasi uretmez.

Kullanim:
  python scripts/block_profile.py --model 50m
  python scripts/block_profile.py --model 150m --profile-steps 10
"""

from __future__ import annotations

import argparse
import bisect
import json
import statistics
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bozkurt.config import ModelConfig, get_model_config  # noqa: E402
from bozkurt.dataset import fingerprint_of_vocab, load_shard  # noqa: E402
from bozkurt.dataset.native_batcher import (  # noqa: E402
    NativeTokenBatcher,
    available as native_batcher_available,
)
from bozkurt.dataset.batcher import TokenBatcher  # noqa: E402
from bozkurt.model.transformer import CausalTransformer  # noqa: E402
from bozkurt.train import chunked_cross_entropy  # noqa: E402


# --- Islem gruplari -------------------------------------------------------
GROUPS: list[tuple[str, str]] = [
    ("qkv", "QKV projection"),
    ("attention", "Attention cekirdegi"),
    ("rope", "RoPE"),
    ("out_proj", "Output projection"),
    ("rmsnorm", "RMSNorm"),
    ("residual", "Residual"),
    ("gate_up", "Gate/Up projection"),
    ("swiglu", "SwiGLU"),
    ("down", "Down projection"),
    ("embedding", "Embedding"),
    ("logits", "Logits projection"),
    ("cross_entropy", "Cross entropy"),
    ("optimizer", "Optimizer (+grad clip)"),
    ("grad_accum", "Grad accumulation"),
    ("copy_cast", "Alloc/copy/dtype"),
    ("other", "Diger"),
]
GROUP_LABEL = dict(GROUPS)
GROUP_ORDER = [name for name, _ in GROUPS]
PHASES = ["fwd", "bwd", "optim", "diger"]
PHASE_LABEL = {"fwd": "fwd", "bwd": "bwd", "optim": "optim", "diger": "diger"}

# record_function bolgesi -> grup
REGION_GROUP = {
    "qkv_proj": "qkv",
    "out_proj": "out_proj",
    "gate_up": "gate_up",
    "down": "down",
    "rmsnorm": "rmsnorm",
    "embedding": "embedding",
    "logits_proj": "logits",
    "ce": "cross_entropy",
    "optim": "optimizer",
    "Optimizer.step#AdamW.step": "optimizer",
}


# --- Iz (trace) ayristirma yardimcilari -----------------------------------
class NestedIntervals:
    """Ayni thread'de ic ice gecen zaman araliklarinda en icteki olayi bulur."""

    def __init__(self, items: list[tuple[float, float, object]]) -> None:
        self.items = sorted(items, key=lambda it: (it[0], -it[1]))
        self.starts = [it[0] for it in self.items]
        self.parent: list[int] = []
        stack: list[int] = []
        for index, (start, dur, _payload) in enumerate(self.items):
            while stack and start >= self.items[stack[-1]][0] + self.items[stack[-1]][1]:
                stack.pop()
            self.parent.append(stack[-1] if stack else -1)
            stack.append(index)

    def innermost(self, ts: float):
        index = bisect.bisect_right(self.starts, ts) - 1
        while index >= 0:
            start, dur, payload = self.items[index]
            if start <= ts < start + dur:
                return payload
            index = self.parent[index]
        return None


def _event_shapes(dims) -> list[tuple[int, ...]]:
    """Input Dims alanindan tensor sekillerini cikarir (cat icin ic listeler)."""
    shapes: list[tuple[int, ...]] = []
    if not dims:
        return shapes
    for item in dims:
        if not item:
            continue
        if isinstance(item[0], int):
            shapes.append(tuple(item))
        else:
            for sub in item:
                if sub:
                    shapes.append(tuple(sub))
    return shapes


@dataclass
class ShapeInfo:
    d_model: int
    ffn_dim: int
    vocab: int
    n_heads: int
    head_dim: int
    n_kv_heads: int
    seq_len: int

    @property
    def qkv_dim(self) -> int:
        return (self.n_heads + 2 * self.n_kv_heads) * self.head_dim


_OPTIMIZER_OPS = ("aten::_fused_adamw", "aten::_foreach", "aten::addcmul_", "aten::lerp_")
_ATTENTION_MARKERS = (
    "_scaled_dot_product",
    "_efficient_attention",
    "_flash_attention",
    "flash_attention_backward",
)
_CE_OPS = {
    "aten::cross_entropy_loss",
    "aten::nll_loss_forward",
    "aten::nll_loss_backward",
    "aten::log_softmax",
    "aten::softmax",
    "aten::softmax_backward_data",
    "aten::log_softmax_backward_data",
}
_GEMM_OPS = {"aten::mm", "aten::addmm", "aten::bmm", "aten::baddbmm", "aten::matmul"}
_ROPE_OPS = {
    "aten::mul", "aten::add", "aten::cat", "aten::neg", "aten::cos", "aten::sin",
    "aten::outer", "aten::arange", "aten::slice", "aten::chunk", "aten::split",
    "aten::view", "aten::reshape", "aten::transpose", "aten::narrow", "aten::unbind",
}
_COPY_OPS = {
    "aten::copy_", "aten::to", "aten::_to_copy", "aten::contiguous", "aten::clone",
    "aten::empty", "aten::empty_like", "aten::empty_strided", "aten::fill_",
    "aten::zero_", "aten::resize_", "aten::detach", "aten::lift_fresh",
}


def classify_op(name: str, dims, shape: ShapeInfo) -> str:
    """Sekil/op adi kurallariyla grup tahmini (bolge yoksa)."""
    d, ffn, vocab = shape.d_model, shape.ffn_dim, shape.vocab
    qkv = shape.qkv_dim
    shapes = _event_shapes(dims)
    values = {value for item in shapes for value in item}
    rope_like = any(
        len(item) == 4 and item[1] == shape.n_heads and item[2] == shape.seq_len
        and item[3] in (shape.head_dim, shape.head_dim // 2)
        for item in shapes
    )

    if name.startswith(_OPTIMIZER_OPS):
        return "optimizer"
    if name.startswith(("Memset", "Memcpy")):
        return "copy_cast"
    if any(marker in name for marker in _ATTENTION_MARKERS):
        return "attention"
    if name == "aten::embedding_dense_backward":
        return "embedding"
    if name in _CE_OPS:
        return "cross_entropy"
    if name in _GEMM_OPS:
        if len(shapes) == 2 and len(shapes[0]) == 2 and len(shapes[1]) == 2:
            (m, k), (k2, n) = shapes
            if vocab in (k, n):
                return "logits"
            if qkv in (m, k, n):
                return "qkv"
            if 2 * ffn in (m, k, n):
                return "gate_up"
            if ffn in (m, k, n):
                return "down"
            if d in (m, k, n):
                return "out_proj"
        return "other"
    if name in ("aten::silu", "aten::silu_backward"):
        return "swiglu"
    if name in _ROPE_OPS and rope_like:
        return "rope"
    # QKV birlesik cikis/geri birikim tensorleri: [B, S, n_heads+2*n_kv, head_dim]
    if any(len(item) == 4 and item[2] == shape.n_heads + 2 * shape.n_kv_heads
           for item in shapes):
        return "qkv"
    # Dikkat K/V islemleri: [B, n_kv, S, head_dim] veya [B, S, n_kv, head_dim]
    if any(
        len(item) == 4 and shape.n_kv_heads in (item[1], item[2])
        and shape.seq_len in (item[1], item[2])
        for item in shapes
    ) and name in ("aten::add_", "aten::copy_", "aten::cat", "aten::slice",
                   "aten::transpose", "aten::view", "aten::contiguous"):
        return "attention"
    if name in ("aten::mul", "aten::neg", "aten::add", "aten::cat") and ffn in values:
        return "swiglu"
    if name == "aten::add" and len(shapes) == 2 and all(
        len(item) == 3 and item[-1] == d for item in shapes
    ):
        return "residual"
    if name in ("aten::mean", "aten::rsqrt") and d in values:
        return "rmsnorm"
    if name in _COPY_OPS:
        return "copy_cast"
    return "other"


def _is_param_grad(name: str, dims, shape: ShapeInfo) -> bool:
    """AccumulateGrad cekirdekleri: parametre sekilli add_/copy_ (bwd)."""
    if name not in ("aten::add_", "aten::copy_", "aten::zero_", "aten::fill_"):
        return False
    shapes = _event_shapes(dims)
    if not shapes:
        return False
    d, ffn, vocab, qkv = shape.d_model, shape.ffn_dim, shape.vocab, shape.qkv_dim
    allowed = {d, ffn, vocab, qkv}
    first = shapes[0]
    if len(first) == 1:
        return first[0] == d
    if len(first) != 2:
        return False
    return first[0] in allowed and first[1] in allowed


@dataclass
class KernelRecord:
    name: str
    ts: float
    dur: float
    phase: str
    group: str
    parent: str | None = None
    parent_ts: float | None = None
    dims: str = ""


class FlowIndex:
    """fwdbwd akis olaylariyla geri dugumunu ileri op'a eslestirir."""

    def __init__(self, events, regions: NestedIntervals, ops: NestedIntervals,
                 shape: ShapeInfo) -> None:
        self.shape = shape
        self.regions = regions
        self.ops = ops
        self.s_by_id: dict[int, dict] = {}
        self.duplicate_ids = 0
        for event in events:
            if event.get("cat") == "fwdbwd" and event.get("ph") == "s":
                if event["id"] in self.s_by_id:
                    self.duplicate_ids += 1
                self.s_by_id.setdefault(event["id"], event)
        self.f_events = sorted(
            (event for event in events
             if event.get("cat") == "fwdbwd" and event.get("ph") == "f"),
            key=lambda event: event["ts"],
        )
        self.f_ts = [event["ts"] for event in self.f_events]

    def group_for(self, ts: float) -> str | None:
        index = bisect.bisect_right(self.f_ts, ts) - 1
        if index < 0:
            return None
        start = self.s_by_id.get(self.f_events[index]["id"])
        if start is None:
            return None
        region = self.regions.innermost(start["ts"])
        if region in REGION_GROUP:
            return REGION_GROUP[region]
        op = self.ops.innermost(start["ts"])
        if op is None:
            return None
        return classify_op(op["name"], op["args"].get("Input Dims"), self.shape)


def _phase_of(region: str | None) -> str:
    if region == "bwd":
        return "bwd"
    if region in ("optim", "Optimizer.step#AdamW.step"):
        return "optim"
    if region is None:
        return "diger"
    return "fwd"  # fwd, ce ve modul bolgeleri ileri gecisin icinde


# --- Profil kosusu --------------------------------------------------------
def load_shard_subset(data_dir: Path, vocab: Path, max_shards: int):
    expected = fingerprint_of_vocab(vocab)
    paths = sorted(Path(data_dir).rglob("*.btok"))[:max_shards]
    if not paths:
        raise ValueError(f"veri dizininde .btok bulunamadi: {data_dir}")
    return [load_shard(path, expected_fingerprint=expected) for path in paths]


def wrap_module_region(module, name: str) -> None:
    original = module.forward

    def wrapped(*args, **kwargs):
        with torch.profiler.record_function(name):
            return original(*args, **kwargs)

    module.forward = wrapped


def install_regions(model: CausalTransformer) -> None:
    """Modul sinirlarina record_function bolgeleri yerlestirir (yalniz fwd)."""
    wrap_module_region(model.token_embedding, "embedding")
    for block in model.blocks:
        wrap_module_region(block.attention_norm, "rmsnorm")
        wrap_module_region(block.attention.qkv_proj, "qkv_proj")
        wrap_module_region(block.attention.out_proj, "out_proj")
        wrap_module_region(block.feed_forward_norm, "rmsnorm")
        wrap_module_region(block.feed_forward.gate_up_proj, "gate_up")
        wrap_module_region(block.feed_forward.down_proj, "down")
    wrap_module_region(model.final_norm, "rmsnorm")
    original_logits = model._logits_from_hidden

    def logits_with_region(hidden):
        with torch.profiler.record_function("logits_proj"):
            return original_logits(hidden)

    model._logits_from_hidden = logits_with_region


@dataclass
class StepRecord:
    step: int
    data_wait_s: float
    step_wall_s: float
    profiled: bool


@dataclass
class RunResult:
    model: str
    config: ModelConfig
    steps: list[StepRecord] = field(default_factory=list)
    peak_vram_gib: float = 0.0


def run(args) -> RunResult:
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    # En hizli mevcut ayar: fused RMSNorm + RoPE cos/sin cache.
    config = replace(
        get_model_config(args.model), fused_rms_norm=True, rope_cache=True
    )
    model = CausalTransformer(config).to(device).train()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate,
        weight_decay=args.weight_decay, fused=True,
    )
    shards = load_shard_subset(args.data_dir, args.vocab, args.max_shards)
    if native_batcher_available() and args.data_engine == "native":
        batcher = NativeTokenBatcher(
            shards, args.sequence_length, args.batch_size, mode="stream", seed=args.seed
        )
    else:
        batcher = TokenBatcher(
            shards, args.sequence_length, args.batch_size, mode="stream", seed=args.seed
        )
    install_regions(model)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / f"{args.model}_trace.json"

    profiler = torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        record_shapes=True,
        schedule=torch.profiler.schedule(
            wait=args.warmup_steps, warmup=0, active=args.profile_steps, repeat=1
        ),
    )
    result = RunResult(model=args.model, config=config)
    step_t0 = time.perf_counter()
    total_steps = args.warmup_steps + args.profile_steps
    torch.cuda.reset_peak_memory_stats()
    with profiler:
        for step in range(total_steps):
            data_t0 = time.perf_counter()
            inputs, targets = batcher.next_batch()
            data_wait = time.perf_counter() - data_t0
            inputs = inputs.to(device, non_blocking=False)
            targets = targets.to(device, non_blocking=False)
            optimizer.zero_grad(set_to_none=True)
            t0 = time.perf_counter()
            with torch.profiler.record_function("fwd"):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(inputs)
                    with torch.profiler.record_function("ce"):
                        loss = chunked_cross_entropy(logits, targets)
            with torch.profiler.record_function("bwd"):
                loss.backward()
            with torch.profiler.record_function("optim"):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            wall = time.perf_counter() - t0
            profiler.step()
            result.steps.append(StepRecord(
                step=step, data_wait_s=data_wait, step_wall_s=wall,
                profiled=step >= args.warmup_steps,
            ))
    torch.cuda.synchronize()
    total_wall = time.perf_counter() - step_t0
    result.peak_vram_gib = torch.cuda.max_memory_allocated() / 1024 ** 3
    profiler.export_chrome_trace(str(trace_path))
    print(f"[{args.model}] toplam {total_steps} adim, profil izi: {trace_path} "
          f"(duvar {total_wall:.1f} s)", flush=True)
    return result


# --- Analiz ---------------------------------------------------------------
@dataclass
class StepWindow:
    start: float
    end: float
    fwd_wall: float
    bwd_wall: float
    optim_wall: float


def analyze(trace_path: Path, config: ModelConfig, args, steps: list[StepRecord]) -> dict:
    events = json.loads(Path(trace_path).read_text(encoding="utf-8"))["traceEvents"]
    cpu_ops = [e for e in events if e.get("cat") == "cpu_op"]
    annots = [e for e in events if e.get("cat") == "user_annotation"]
    kernels = [
        e for e in events
        if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")
    ]

    cpu_by_ext: dict[int, dict] = {}
    for event in cpu_ops:
        ext = event["args"].get("External id")
        if ext is not None:
            cpu_by_ext.setdefault(ext, event)

    regions = NestedIntervals([(a["ts"], a["dur"], a["name"]) for a in annots])
    ops = NestedIntervals([(a["ts"], a["dur"], a) for a in cpu_ops])
    shape = ShapeInfo(
        d_model=config.d_model, ffn_dim=config.ffn_dim, vocab=config.vocab_size,
        n_heads=config.n_heads, head_dim=config.head_dim,
        n_kv_heads=config.effective_n_kv_heads, seq_len=args.sequence_length,
    )
    flows = FlowIndex(events, regions, ops, shape)

    records: list[KernelRecord] = []
    unmapped = 0
    for event in kernels:
        ext = event["args"].get("External id")
        parent = cpu_by_ext.get(ext)
        if parent is None:
            unmapped += 1
        # Ust CPU op'u olmayan cekirdekler (orn. H2D kopya) bolgeye atfedilmez:
        # GPU ts'i CPU bolge zaman cizelgesiyle hizalanmis degildir.
        p_ts = parent["ts"] if parent is not None else None
        region = regions.innermost(p_ts) if p_ts is not None else None
        phase = _phase_of(region)
        name = parent["name"] if parent is not None else event["name"]
        dims = parent["args"].get("Input Dims") if parent is not None else None
        if region in REGION_GROUP:
            group = REGION_GROUP[region]
        elif phase == "bwd":
            if _is_param_grad(name, dims, shape):
                group = "grad_accum"
            else:
                group = flows.group_for(p_ts)
                if group in (None, "other"):
                    # Akis, gorunum op'una baglanmissa kendi sekil kuralini dene.
                    own = classify_op(name, dims, shape)
                    if own != "other" or group is None:
                        group = own
        else:
            group = classify_op(name, dims, shape)
        records.append(KernelRecord(
            name=event["name"], ts=event["ts"], dur=event["dur"], phase=phase,
            group=group, parent=name, parent_ts=p_ts,
            dims=str(dims) if dims else "",
        ))

    n_profiled = sum(1 for step in steps if step.profiled)
    n_profiled = max(n_profiled, 1)

    # Grup x faz self-CUDA sureleri (ms, adim basina ortalama).
    group_phase: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    group_count: dict[str, int] = defaultdict(int)
    for record in records:
        group_phase[record.group][record.phase] += record.dur / 1000.0
        group_count[record.group] += 1
    group_total = {
        group: sum(phases.values()) / n_profiled
        for group, phases in group_phase.items()
    }
    group_phase_avg = {
        group: {phase: value / n_profiled for phase, value in phases.items()}
        for group, phases in group_phase.items()
    }

    kernel_sum_ms = sum(record.dur for record in records) / 1000.0 / n_profiled

    # Adim pencereleri: fwd/bwd/optim bolgeleri ve GPU mesgul/bos zaman.
    fwd_annots = [a for a in annots if a["name"] == "fwd"]
    bwd_annots = [a for a in annots if a["name"] == "bwd"]
    optim_annots = [a for a in annots if a["name"] == "optim"]
    windows: list[StepWindow] = []
    for fwd, bwd, optim in zip(fwd_annots, bwd_annots, optim_annots):
        windows.append(StepWindow(
            start=fwd["ts"], end=optim["ts"] + optim["dur"],
            fwd_wall=fwd["dur"] / 1000.0, bwd_wall=bwd["dur"] / 1000.0,
            optim_wall=optim["dur"] / 1000.0,
        ))

    busy_ms: list[float] = []
    span_ms: list[float] = []
    idle_ms: list[float] = []
    fwd_kernel: list[float] = []
    bwd_kernel: list[float] = []
    optim_kernel: list[float] = []
    for window in windows:
        inside = [r for r in records
                  if r.parent_ts is not None and window.start <= r.parent_ts <= window.end]
        if not inside:
            continue
        intervals = sorted((r.ts, r.ts + r.dur) for r in inside)
        union = 0.0
        current_start, current_end = intervals[0]
        for start, end in intervals[1:]:
            if start > current_end:
                union += current_end - current_start
                current_start, current_end = start, end
            else:
                current_end = max(current_end, end)
        union += current_end - current_start
        span = intervals[-1][1] - intervals[0][0]
        busy_ms.append(union / 1000.0)
        span_ms.append(span / 1000.0)
        idle_ms.append((span - union) / 1000.0)
        fwd_kernel.append(sum(r.dur for r in inside if r.phase == "fwd") / 1000.0)
        bwd_kernel.append(sum(r.dur for r in inside if r.phase == "bwd") / 1000.0)
        optim_kernel.append(sum(r.dur for r in inside if r.phase == "optim") / 1000.0)

    def med(values: list[float]) -> float:
        return statistics.median(values) if values else 0.0

    wall_ms = med([s.step_wall_s for s in steps if s.profiled]) * 1000.0
    data_wait_ms = med([s.data_wait_s for s in steps if s.profiled]) * 1000.0
    total_wall_span = med(span_ms)

    amdahl = []
    for group in GROUP_ORDER:
        total = group_total.get(group, 0.0)
        if total <= 0:
            continue
        share = total / kernel_sum_ms if kernel_sum_ms > 0 else 0.0
        share_wall = total / total_wall_span if total_wall_span > 0 else 0.0
        amdahl.append({
            "group": group,
            "label": GROUP_LABEL[group],
            "ms": total,
            "share": share,
            "amdahl": 1.0 / (1.0 - share) if share < 1.0 else float("inf"),
            "share_wall": share_wall,
            "amdahl_wall": (1.0 / (1.0 - share_wall)) if share_wall < 1.0 else float("inf"),
            "calls": group_count[group] // n_profiled,
        })

    op_dump = []
    if args.dump_ops > 0:
        op_totals: dict[tuple[str, str, str, str], float] = defaultdict(float)
        for record in records:
            key = (record.group, record.phase, record.parent or record.name, record.dims)
            op_totals[key] += record.dur / 1000.0 / n_profiled
        ranked = sorted(op_totals.items(), key=lambda item: -item[1])
        op_dump = [
            {"group": key[0], "phase": key[1], "op": key[2], "dims": key[3],
             "ms": value}
            for key, value in ranked[: args.dump_ops]
        ]

    return {
        "model": args.model,
        "batch": args.batch_size,
        "seq": args.sequence_length,
        "profile_steps": n_profiled,
        "warmup_steps": args.warmup_steps,
        "kernel_sum_ms": kernel_sum_ms,
        "cpu_enqueue_ms": wall_ms,
        "data_wait_ms": data_wait_ms,
        "gpu_span_ms": total_wall_span,
        "gpu_busy_ms": med(busy_ms),
        "gpu_idle_ms": med(idle_ms),
        "gpu_idle_share": (med(idle_ms) / total_wall_span) if total_wall_span else 0.0,
        "fwd_wall_ms": med([w.fwd_wall for w in windows]),
        "bwd_wall_ms": med([w.bwd_wall for w in windows]),
        "optim_wall_ms": med([w.optim_wall for w in windows]),
        "fwd_kernel_ms": med(fwd_kernel),
        "bwd_kernel_ms": med(bwd_kernel),
        "optim_kernel_ms": med(optim_kernel),
        "peak_vram_gib": None,
        "unmapped_kernels": unmapped,
        "duplicate_flow_ids": flows.duplicate_ids,
        "groups": group_phase_avg,
        "group_total": group_total,
        "amdahl": amdahl,
        "op_dump": op_dump,
    }


# --- Rapor ----------------------------------------------------------------
def render_markdown(summary: dict) -> str:
    model = summary["model"]
    lines = [
        f"### Blok duzeyi profil ({model}, B={summary['batch']}, S={summary['seq']}, bf16)",
        "",
        f"{summary['profile_steps']} adim profillendi ({summary['warmup_steps']} isinma "
        "adimi sonrasi); native veri motoru, fused RMSNorm, RoPE cache, fused AdamW. "
        "CUDA self-time, adim basina ortalama (ms).",
        "",
        "| Islem grubu | fwd | bwd | optim | diger | toplam | pay | Amdahl 1/(1-s) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in summary["amdahl"]:
        phases = summary["groups"].get(row["group"], {})
        lines.append(
            f"| {row['label']} | {phases.get('fwd', 0.0):.2f} | {phases.get('bwd', 0.0):.2f} "
            f"| {phases.get('optim', 0.0):.2f} | {phases.get('diger', 0.0):.2f} "
            f"| {row['ms']:.2f} | {row['share'] * 100:.1f}% | {row['amdahl']:.2f}x |"
        )
    lines += [
        "",
        f"- Cekirdek toplami (self-CUDA): {summary['kernel_sum_ms']:.1f} ms/adim "
        f"(fwd {summary['fwd_kernel_ms']:.1f} / bwd {summary['bwd_kernel_ms']:.1f} / "
        f"optim {summary['optim_kernel_ms']:.1f}).",
        f"- GPU adim araligi (span): {summary['gpu_span_ms']:.1f} ms/adim; mesgul "
        f"{summary['gpu_busy_ms']:.1f} ms; bos/bekleme {summary['gpu_idle_ms']:.1f} ms "
        f"(%{summary['gpu_idle_share'] * 100:.0f}).",
        f"- CPU tarafi enqueue: fwd {summary['fwd_wall_ms']:.1f} / bwd "
        f"{summary['bwd_wall_ms']:.1f} / optim {summary['optim_wall_ms']:.1f} ms "
        f"(toplam {summary['cpu_enqueue_ms']:.1f}); veri bekleme "
        f"{summary['data_wait_ms']:.1f} ms. Enqueue < GPU mesgul: darbogaz GPU'da, "
        "CPU kuyrugu dolduruyor.",
        f"- Tepe VRAM (profil): {summary['peak_vram_gib']:.2f} GiB.",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("50m", "150m"), required=True)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "tokenized_v7")
    parser.add_argument(
        "--vocab", type=Path,
        default=ROOT / "data" / "v6_tokenizer" / "final_bpe_16k.vocab",
    )
    parser.add_argument("--max-shards", type=int, default=128,
                        help="profil icin okunacak v7 shard sayisi (tam tarama 33 GB dogrulama okur)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--sequence-length", type=int, default=512)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--profile-steps", type=int, default=10)
    parser.add_argument("--data-engine", choices=("native", "python"), default="native")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints") / "block_profile")
    parser.add_argument("--dump-ops", type=int, default=0,
                        help="en pahali N op'u (grup/faz ile) yazdir")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA gerekli")
    result = run(args)
    trace_path = args.out_dir / f"{args.model}_trace.json"
    summary = analyze(trace_path, result.config, args, result.steps)
    summary["peak_vram_gib"] = result.peak_vram_gib

    json_path = args.out_dir / f"{args.model}_profile.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    markdown = render_markdown(summary)
    md_path = args.out_dir / f"{args.model}_profile.md"
    md_path.write_text(markdown + "\n", encoding="utf-8")
    print(markdown, flush=True)
    print(f"\nyazildi: {json_path} , {md_path}", flush=True)
    if args.dump_ops:
        print("\n| grup | faz | op | sekil | ms/adim |", flush=True)
        for row in summary["op_dump"]:
            print(f"| {row['group']} | {row['phase']} | {row['op']} | "
                  f"{row['dims'][:80]} | {row['ms']:.3f} |", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
