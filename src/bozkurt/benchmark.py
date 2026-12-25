"""Tek kanonik egitim adimi benchmarki (gercek yol: govde+Liger+clip+optimizer).

Varsayilan profil: base fp, seq2048, b32 (kanonik egitim tarifi).
Eski cok sayidaki colab_*_bench betigi bu tek API uzerinde toplandi;
deney matrisleri scripts/gpu_bench_protocol.py'den kosulur.
"""

import argparse
import time
from dataclasses import replace

import torch

from bozkurt.config import get_hybrid_fp_config, get_hlt_config, get_model_config
from bozkurt.dataset import TokenBatcher, load_shards, split_train_validation
from bozkurt.model.transformer import CausalTransformer
from bozkurt.train import chunked_cross_entropy, chunked_cross_entropy_from_hidden


def _select_config(arch: str, model_size: str, sequence_length: int | None,
                   compile_model: bool, ternary: bool, quant_scheme: str,
                   quant_ratio: float):
    if arch == "base":
        config = get_model_config(model_size)
        if sequence_length is not None:
            config = replace(config, max_seq_len=sequence_length)
        return config
    backend = "flex" if compile_model else "mask"
    if arch == "hlt":
        return get_hlt_config(
            model_size, ternary=ternary, quant_scheme=quant_scheme,
            quant_ratio=quant_ratio, window_backend=backend,
            max_seq_len=sequence_length,
        )
    if arch == "hybrid":
        return get_hybrid_fp_config(
            model_size, ternary=ternary, quant_scheme=quant_scheme,
            quant_ratio=quant_ratio, window_backend=backend,
            max_seq_len=sequence_length,
        )
    raise ValueError(f"bilinmeyen arch: {arch!r} (base|hlt|hybrid)")


def run_benchmark(
    model_size: str = "50m",
    steps: int = 10,
    warmup: int = 3,
    batch_size: int = 8,
    sequence_length: int | None = None,
    data_dir: str | None = None,
    compile_model: bool = False,
    compile_mode: str | None = None,
    chunked_head: bool = False,
    arch: str = "base",
    ternary: bool = False,
    quant_scheme: str = "ternary",
    quant_ratio: float = 0.3,
    use_liger: bool = True,
    optimizer_name: str = "adamw",
    muon_ns: str = "cubic",
    muon_batched_ns: bool = False,
    adamw_foreach: bool = False,
    fused_rms_norm: bool = False,
    rope_cache: bool = False,
    timing_segments: bool = False,
    profile: bool = False,
    device_name: str = "cuda" if torch.cuda.is_available() else "cpu",
    seed: int = 41,
) -> dict:
    torch.manual_seed(seed)
    device = torch.device(device_name)
    config = _select_config(arch, model_size, sequence_length, compile_model,
                            ternary, quant_scheme, quant_ratio)
    if fused_rms_norm or rope_cache:
        config = replace(config, fused_rms_norm=fused_rms_norm, rope_cache=rope_cache)
    raw_model = CausalTransformer(config).to(device)

    liger_fn = None
    if use_liger and not chunked_head and device.type == "cuda":
        try:
            from liger_kernel.transformers.functional import (
                liger_fused_linear_cross_entropy,
            )

            liger_fn = liger_fused_linear_cross_entropy
        except ImportError:
            liger_fn = None

    trunk = None
    forward_model = raw_model
    if liger_fn is not None:
        if compile_model:
            trunk = torch.compile(
                lambda ids: raw_model._run_trunk(ids, None, 0, False, None)[0],
                mode=compile_mode,
            ) if compile_mode else torch.compile(
                lambda ids: raw_model._run_trunk(ids, None, 0, False, None)[0]
            )
    elif compile_model:
        forward_model = (
            torch.compile(raw_model, mode=compile_mode) if compile_mode
            else torch.compile(raw_model)
        )
        if chunked_head:
            trunk = torch.compile(
                lambda ids: raw_model.hidden_states(ids),
                mode=compile_mode,
            ) if compile_mode else torch.compile(
                lambda ids: raw_model.hidden_states(ids)
            )

    if optimizer_name == "normuon":
        from bozkurt.optimizer import HybridMuonAdamW

        embed_id = id(raw_model.token_embedding.weight)
        matrix_params, wd_params, nowd_params = [], [], []
        for _name, param in raw_model.named_parameters():
            if param.ndim >= 2 and id(param) != embed_id and not _name.endswith("log_alpha"):
                matrix_params.append(param)
            elif param.ndim >= 2 or _name.endswith("log_alpha"):
                wd_params.append(param)
            else:
                nowd_params.append(param)
        optimizer = HybridMuonAdamW(
            [
                {"params": matrix_params, "use_muon": True, "lr": 0.002,
                 "batched_ns": muon_batched_ns},
                {"params": wd_params, "use_muon": False, "lr": 3e-4,
                 "adamw_foreach": adamw_foreach},
                {"params": nowd_params, "use_muon": False, "lr": 3e-4, "weight_decay": 0.0,
                 "adamw_foreach": adamw_foreach},
            ],
            lr=3e-4, weight_decay=0.01, ns_mode=muon_ns,
        )
    else:
        optimizer = torch.optim.AdamW(
            raw_model.parameters(), lr=3e-4, fused=(device.type == "cuda")
        )
    seq_len = config.max_seq_len

    batcher = None
    if data_dir is not None:
        shards, _ = split_train_validation(load_shards(data_dir))
        if not shards:
            shards = load_shards(data_dir)
        batcher = TokenBatcher(shards, seq_len, batch_size, mode="stream", seed=seed)

    def next_batch():
        if batcher is not None:
            inputs, targets = batcher.next_batch()
            return inputs.to(device), targets.to(device)
        ids = torch.randint(0, config.vocab_size, (batch_size, seq_len + 1), device=device)
        return ids[:, :-1], ids[:, 1:]

    loss_accum = torch.zeros((), device=device)
    seg_events: dict[str, list] = {"data": [], "fwd": [], "bwd": [], "opt": []}
    use_timing = timing_segments and device.type == "cuda"

    def _ev():
        return torch.cuda.Event(enable_timing=True)

    def step_once() -> None:
        nonlocal loss_accum
        mark = {}
        if use_timing:
            mark["data_s"] = _ev().record()
        inputs, targets = next_batch()
        if use_timing:
            mark["data_e"] = _ev().record()
            seg_events["data"].append((mark["data_s"], mark["data_e"]))
            mark["fwd_s"] = _ev().record()
        optimizer.zero_grad(set_to_none=True)
        ctx = (
            torch.autocast(device.type, dtype=torch.bfloat16)
            if device.type == "cuda"
            else torch.autocast(device.type, enabled=False)
        )
        with ctx:
            if liger_fn is not None:
                if trunk is not None:
                    hidden = trunk(inputs)
                else:
                    hidden = raw_model.hidden_states(inputs)
                loss = liger_fn(
                    hidden.reshape(-1, hidden.shape[-1]),
                    raw_model.token_embedding.weight,
                    targets.reshape(-1),
                )
            elif chunked_head:
                hidden = trunk(inputs) if trunk is not None else raw_model.hidden_states(inputs)
                loss = chunked_cross_entropy_from_hidden(
                    hidden, raw_model.token_embedding.weight, targets,
                    softcap=config.final_logit_softcap,
                )
            else:
                logits = forward_model(inputs)
                loss = chunked_cross_entropy(logits, targets)
        if use_timing:
            mark["fwd_e"] = _ev().record()
            seg_events["fwd"].append((mark["fwd_s"], mark["fwd_e"]))
            mark["bwd_s"] = _ev().record()
        loss.backward()
        if use_timing:
            mark["bwd_e"] = _ev().record()
            seg_events["bwd"].append((mark["bwd_s"], mark["bwd_e"]))
            mark["opt_s"] = _ev().record()
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        optimizer.step()
        if use_timing:
            mark["opt_e"] = _ev().record()
            seg_events["opt"].append((mark["opt_s"], mark["opt_e"]))
        loss_accum = loss_accum + loss.detach()

    raw_model.train()
    for _ in range(warmup):
        step_once()
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    loss_accum = torch.zeros((), device=device)
    result_extra = {}
    start = time.time()
    if profile:
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=True,
        ) as prof:
            for _ in range(steps):
                step_once()
            if device.type == "cuda":
                torch.cuda.synchronize()
        result_extra["profile_table"] = prof.key_averages(
            group_by_input_shape=True
        ).table(sort_by="cuda_time_total", row_limit=25)
    else:
        for _ in range(steps):
            step_once()
        if device.type == "cuda":
            torch.cuda.synchronize()
    elapsed = max(time.time() - start, 1e-9)
    tokens = steps * batch_size * seq_len
    result = {
        "model_size": model_size,
        "arch": arch,
        "tokens_per_second": tokens / elapsed,
        "final_loss": float(loss_accum.item()) / max(steps, 1),
        "tokens": tokens,
        "liger": liger_fn is not None,
    }
    result.update(result_extra)
    if device.type == "cuda":
        result["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 1024**3
        result["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 1024**3
    if use_timing:
        torch.cuda.synchronize()
        measured = max(steps, 1)
        segments = {}
        for name, pairs in seg_events.items():
            total_ms = sum(s.elapsed_time(e) for s, e in pairs)
            segments[name] = {
                "ms_per_step": total_ms / measured,
                "share": total_ms / max(1e-9, elapsed * 1000),
            }
        result["segments"] = segments
        result["optimizer"] = optimizer_name
        result["muon_batched_ns"] = muon_batched_ns
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Kanonik egitim adimi benchmarki (varsayilan: base/2048/b32).")
    parser.add_argument("--model-size", default="50m")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--sequence-length", type=int, default=2048)
    parser.add_argument("--data", type=str)
    parser.add_argument("--arch", choices=("base", "hlt", "hybrid"), default="base")
    parser.add_argument("--ternary", action="store_true")
    parser.add_argument("--quant-scheme", default="ternary")
    parser.add_argument("--quant-ratio", type=float, default=0.3)
    parser.add_argument("--no-liger", action="store_true")
    parser.add_argument("--optimizer", choices=("adamw", "normuon"), default="adamw")
    parser.add_argument("--muon-ns", choices=("cubic", "quintic"), default="cubic")
    parser.add_argument("--muon-batched-ns", action="store_true")
    parser.add_argument("--adamw-foreach", action="store_true")
    parser.add_argument("--fused-rms-norm", action="store_true")
    parser.add_argument("--rope-cache", action="store_true")
    parser.add_argument("--timing-segments", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--compile", action="store_true", default=True)
    parser.add_argument("--no-compile", dest="compile", action="store_false")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=41)
    args = parser.parse_args()
    result = run_benchmark(
        model_size=args.model_size, steps=args.steps, warmup=args.warmup,
        batch_size=args.batch_size, sequence_length=args.sequence_length,
        data_dir=args.data, compile_model=args.compile,
        arch=args.arch, ternary=args.ternary, quant_scheme=args.quant_scheme,
        quant_ratio=args.quant_ratio, use_liger=not args.no_liger,
        optimizer_name=args.optimizer, muon_ns=args.muon_ns,
        muon_batched_ns=args.muon_batched_ns, adamw_foreach=args.adamw_foreach,
        fused_rms_norm=args.fused_rms_norm, rope_cache=args.rope_cache,
        timing_segments=args.timing_segments,
        profile=args.profile, device_name=args.device, seed=args.seed,
    )
    print(result)
    if args.profile and "profile_table" in result:
        print(result["profile_table"])


if __name__ == "__main__":
    main()
