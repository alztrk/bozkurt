"""Schedule-Free optimizer maliyet profili (P6).

Olcumler (RTX 3060, 50M model):
1. Uctan uca adim: ileri+geri vs optimizer.step payi.
2. Saf optimizer adimi: yerel Schedule-Free dongusu, resmi schedulefree
   (foreach True/False), AdamW (foreach/fused) ayni parametre ve gradyanlarla.
3. Bellek trafigi: adim basina okunan/yazilan bayt (analitik) ve olculen
   optimizer suresi -> etkin GB/s.
4. Gecici allocation: optimizer adimi sirasinda peak allocated farki.
5. Torch profiler ile bir adimin en buyuk allocation olaylari.

Kullanim:
  python scripts/profile_schedulefree.py --model-size 50m --steps 30
"""

import argparse
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import learn_eff_pilot as pilot  # noqa: E402
from bozkurt.model.transformer import CausalTransformer  # noqa: E402
from bozkurt.optimizer import ScheduleFreeAdamW  # noqa: E402
from schedulefree import AdamWScheduleFree  # noqa: E402


def _param_shapes(model):
    return [tuple(p.shape) for p in model.parameters() if p.requires_grad]


def _fresh_params(model, seed=0):
    gen = torch.Generator().manual_seed(seed)
    out = []
    for shape in _param_shapes(model):
        out.append((torch.randn(shape, generator=gen, device="cuda") * 0.02)
                   .requires_grad_(True))
    return out


def _fill_grads(params, seed=1):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    for p in params:
        p.grad = torch.randn(p.shape, generator=gen, device="cuda") * 0.01


def _time_optimizer(optimizer, params, iterations=50):
    _fill_grads(params)
    optimizer.train() if hasattr(optimizer, "train") else None
    for _ in range(5):
        optimizer.step()
    torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(iterations):
        optimizer.step()
    torch.cuda.synchronize()
    return (time.perf_counter() - started) / iterations * 1e3  # ms


def _traffic_bytes(shapes, optimizer_name, element=4):
    """Adim basina yaklasik bellek trafigi (R+W bayt)."""
    per_element = {
        # grad R, p/y R+W, z R+W, exp_avg_sq R+W, denom gecici W+R
        "schedulefree": 1 + 2 + 2 + 2 + 2,
        # grad R, p R+W, exp_avg R+W, exp_avg_sq R+W
        "adamw": 1 + 2 + 2 + 2,
    }[optimizer_name]
    return sum(math.prod(shape) for shape in shapes) * per_element * element


def _peak_alloc_delta(optimizer):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    optimizer.step()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - before


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-size", default="50m")
    parser.add_argument("--seq", type=int, default=256)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--native-sf", action="store_true")
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("GPU gerekli")
    if args.native_sf:
        sys.path.insert(0, str(ROOT / "native" / "cuda" / "schedulefree"))
        import sf_ops  # noqa: E402
        from bozkurt.optimizer import set_native_step  # noqa: E402

        if not sf_ops.available():
            raise SystemExit(f"native SF yuklenemedi: {sf_ops.load_error()}")
        set_native_step(sf_ops.native_step)

    pilot_args = pilot.parse_args([
        "--model-size", args.model_size, "--seq", str(args.seq),
        "--batch", str(args.batch), "--val-batches", "2",
        "--results", str(ROOT / "checkpoints" / "learn_eff" / "profile.jsonl"),
    ])
    data = pilot.load_pilot_data(pilot_args)
    cfg = pilot.get_model_config(args.model_size)
    cfg = replace(cfg, max_seq_len=max(cfg.max_seq_len, args.seq),
                  fused_rms_norm=True, rope_cache=True)
    torch.manual_seed(17)
    model = CausalTransformer(cfg).cuda()
    shapes = [tuple(p.shape) for p in model.parameters() if p.requires_grad]
    autocast_ctx = lambda: torch.autocast("cuda", dtype=torch.bfloat16)  # noqa: E731
    variant = pilot.Variant("profile")
    batcher = pilot.TokenBatcher(data.train_shards, args.seq, args.batch,
                                 mode="stream", seed=17)
    optimizer = ScheduleFreeAdamW(model.parameters(), lr=1e-3)
    optimizer.train()

    # 1) Uctan uca adim: fwd+bwd ve optimizer payi
    fwd_bwd = 0.0
    opt_time = 0.0
    for step in range(args.steps):
        inputs, targets = batcher.next_batch()
        inputs = inputs.cuda()
        targets = targets.cuda()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        started = time.perf_counter()
        with autocast_ctx():
            loss = pilot.compute_loss(model, inputs, targets, variant, step,
                                      args.steps)
        loss.backward()
        torch.cuda.synchronize()
        fwd_bwd += time.perf_counter() - started
        started = time.perf_counter()
        optimizer.step()
        torch.cuda.synchronize()
        opt_time += time.perf_counter() - started
    total = fwd_bwd + opt_time
    print(f"[uctan uca] adim {total/args.steps*1e3:.2f} ms | "
          f"fwd+bwd {fwd_bwd/args.steps*1e3:.2f} ms | "
          f"optimizer {opt_time/args.steps*1e3:.2f} ms "
          f"({opt_time/total*100:.1f}%)", flush=True)
    del optimizer, model
    torch.cuda.empty_cache()

    # 2) Saf optimizer adimi karsilastirmasi (ayni sekiller, ayni gradyanlar)
    results = {}
    params = [(torch.randn(shape, device="cuda") * 0.02).requires_grad_(True)
              for shape in shapes]
    local_sf = ScheduleFreeAdamW(params, lr=1e-3)
    if args.native_sf:
        set_native_step(None)
    results["sf_local(loop)"] = _time_optimizer(local_sf, params)
    if args.native_sf:
        set_native_step(sf_ops.native_step)
        results["sf_native(cuda)"] = _time_optimizer(local_sf, params)
    del local_sf

    params_off = [(torch.randn(shape, device="cuda") * 0.02).requires_grad_(True)
                  for shape in shapes]
    for foreach in (False, True):
        official = AdamWScheduleFree(params_off, lr=1e-3, foreach=foreach)
        results[f"sf_official(foreach={foreach})"] = _time_optimizer(
            official, params_off)
        del official
    for foreach, fused in ((True, False), (False, True)):
        adamw = torch.optim.AdamW(params_off, lr=1e-3, foreach=foreach,
                                 fused=fused)
        results[f"adamw(foreach={foreach},fused={fused})"] = _time_optimizer(
            adamw, params_off)
        del adamw

    print("[saf optimizer] ayni parametre/gradyan, 50 iterasyon:", flush=True)
    for name, milliseconds in sorted(results.items(), key=lambda kv: kv[1]):
        print(f"  {name:32s} {milliseconds:.3f} ms", flush=True)

    # 3-4) Bellek trafigi ve gecici allocation
    total_elements = sum(math.prod(shape) for shape in shapes)
    for name, optimizer_name in (("sf_local(loop)", "schedulefree"),
                                 ("adamw", "adamw")):
        if name not in results:
            continue
        traffic = _traffic_bytes(shapes, optimizer_name)
        bandwidth = traffic / (results[name] * 1e-3) / 1e9
        print(f"[bellek] {name}: {traffic/1e9:.2f} GB/adim -> "
              f"{bandwidth:.0f} GB/s etkin", flush=True)

    params_peak = [(torch.randn(shape, device="cuda") * 0.02).requires_grad_(True)
                   for shape in shapes]
    peak_opt = ScheduleFreeAdamW(params_peak, lr=1e-3)
    peak_opt.train()
    _fill_grads(params_peak)
    peak_opt.step()
    delta = _peak_alloc_delta(peak_opt)
    largest = max(math.prod(shape) for shape in shapes) * 4
    print(f"[gecici allocation] SF adimi peak +{delta/1024**2:.2f} MiB "
          f"(en buyuk parametre {largest/1024**2:.2f} MiB)", flush=True)

    # 5) Profiler: en buyuk allocation olaylari
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                 profile_memory=True, record_shapes=False) as prof:
        peak_opt.step()
    events = sorted(
        (event for event in prof.key_averages()
         if getattr(event, "self_device_memory_usage", 0)),
        key=lambda event: event.self_device_memory_usage, reverse=True)[:5]
    print("[profiler] en buyuk allocation olaylari:", flush=True)
    for event in events:
        print(f"  {event.key[:60]:60s} "
              f"{event.self_device_memory_usage/1024**2:.2f} MiB", flush=True)

    print(f"[ozet] {total_elements/1e6:.1f}M parametre; optimizer payi "
          f"{opt_time/total*100:.1f}% -> native CUDA fusion "
          f"{'gerekli' if opt_time/total > 0.15 else 'gereksiz'}", flush=True)
    print("PROFILE_TAMAM", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
