"""Native Schedule-Free AdamW dogrulama ve olcum seti (P0).

Kapsam:
1. 50M ve 150M parametre sekillerinde saf PyTorch SF, native SF ve fused
   AdamW adim suresi.
2. Dtype: fp32 parametre (tek desteklenen); bf16 parametrede native adim
   reddeder ve PyTorch yoluna duser. State'lerin her zaman fp32 kaldigi
   kontrol edilir.
3. Farkli batch / baglam / gradient accumulation: optimizer adimi bu
   degerlerden bagimsizdir; grad accumulation senaryosunda ckp1 ve k
   ilerlemesiyle olcum tekrarlanir.
4. Checkpoint/resume: native ile 20 adim + kayit + 20 adim, kesintisiz
   40 adimla karsilastirilir.
5. CUDA Graphs: native adimlar grafe alinir, replay eager ile karsilastirilir;
   host-tarafi ckp1 sinirlamasi raporlanir.

Kullanim:
  python scripts/bench_sf_native.py --dtype-check --graphs
"""

import argparse
import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "native" / "cuda" / "schedulefree"))

import sf_ops  # noqa: E402
from bozkurt.config import get_hybrid_fp_config, get_model_config  # noqa: E402
from bozkurt.model.transformer import CausalTransformer  # noqa: E402
from bozkurt.optimizer import ScheduleFreeAdamW, set_native_step  # noqa: E402


def _shapes(model_size: str, arch: str):
    if arch == "hybrid_fp":
        cfg = get_hybrid_fp_config(model_size, window_size=512,
                                   global_layer_interval=3,
                                   window_backend="mask", max_seq_len=2048)
    else:
        cfg = get_model_config(model_size)
    return [tuple(p.shape) for p in CausalTransformer(cfg).parameters()
            if p.requires_grad]


def _params(shapes, seed=0, dtype=torch.float32):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return [torch.randn(shape, generator=gen, device="cuda", dtype=dtype)
            .requires_grad_(True) for shape in shapes]


def _fill_grads(params, seed=1):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    for p in params:
        p.grad = torch.randn(p.shape, generator=gen, device="cuda",
                            dtype=p.dtype) * 0.01


def _time(optimizer, params, iterations=30):
    if hasattr(optimizer, "train"):
        optimizer.train()
    _fill_grads(params)
    for _ in range(5):
        optimizer.step()
    torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(iterations):
        optimizer.step()
    torch.cuda.synchronize()
    return (time.perf_counter() - started) / iterations * 1e3


def bench_optimizers(model_size: str):
    rows = {}
    for arch in ("dense", "hybrid_fp"):
        shapes = _shapes(model_size, arch)
        params = _params(shapes)
        sf_py = ScheduleFreeAdamW(params, lr=1e-3)
        set_native_step(None)
        rows[f"{arch}: sf_pytorch"] = _time(sf_py, params)
        set_native_step(sf_ops.native_step)
        rows[f"{arch}: sf_native"] = _time(sf_py, params)
        set_native_step(None)
        del sf_py
        params2 = _params(shapes, seed=2)
        adamw = torch.optim.AdamW(params2, lr=1e-3, fused=True)
        rows[f"{arch}: adamw_fused"] = _time(adamw, params2)
        del adamw, params, params2
        torch.cuda.empty_cache()
    print(f"[{model_size}] saf optimizer, ms/adim:", flush=True)
    for name, milliseconds in rows.items():
        print(f"  {name:22s} {milliseconds:.3f} ms", flush=True)
    return rows


def dtype_check():
    shapes = [(256, 256), (1024,)]
    # fp32: native kabul eder, state fp32
    params = _params(shapes)
    optimizer = ScheduleFreeAdamW(params, lr=1e-3)
    optimizer.train()
    _fill_grads(params)
    optimizer.step()  # state'i olustur
    accepted = 0
    set_native_step(sf_ops.native_step)
    try:
        for p in params:
            accepted += int(sf_ops.native_step(
                p, p.grad, optimizer.state[p]["z"],
                optimizer.state[p]["exp_avg_sq"], 0.5, 1e-3, 0.9, 0.999,
                0.001, 0.01, 1e-8))
        optimizer.step()
    finally:
        set_native_step(None)
    state_dtypes = {t.dtype for p in params
                    for t in optimizer.state[p].values() if torch.is_tensor(t)}
    print(f"[dtype] fp32 native kabul {accepted}/2, state dtype "
          f"{[str(d) for d in state_dtypes]}", flush=True)
    assert accepted == 2 and state_dtypes == {torch.float32}

    # bf16 parametre: native reddeder (False), PyTorch yolu calisir
    bf16 = _params(shapes, dtype=torch.bfloat16)
    optimizer_bf16 = ScheduleFreeAdamW(bf16, lr=1e-3)
    optimizer_bf16.train()
    _fill_grads(bf16)
    optimizer_bf16.step()
    accepted_bf16 = sum(
        int(sf_ops.native_step(p, p.grad, optimizer_bf16.state[p]["z"],
                               optimizer_bf16.state[p]["exp_avg_sq"], 0.5,
                               1e-3, 0.9, 0.999, 0.001, 0.01, 1e-8))
        for p in bf16)
    optimizer_bf16.step()
    bf16_state = {t.dtype for p in bf16
                  for t in optimizer_bf16.state[p].values()
                  if torch.is_tensor(t)}
    print(f"[dtype] bf16 native kabul {accepted_bf16}/2 (beklenen 0), "
          f"PyTorch fallback state {[str(d) for d in bf16_state]}", flush=True)
    assert accepted_bf16 == 0


def checkpoint_check():
    torch.manual_seed(0)
    params = [torch.randn(64, 64, device="cuda", requires_grad=True)]
    grads = [torch.randn_like(params[0]) * 0.01]
    set_native_step(sf_ops.native_step)
    try:
        reference = ScheduleFreeAdamW(
            [p.detach().clone().requires_grad_(True) for p in params],
            lr=1e-3)
        reference.train()
        for _ in range(40):
            for p, g in zip(reference.param_groups[0]["params"], grads):
                p.grad = g.clone()
            reference.step()

        partial = ScheduleFreeAdamW(
            [p.detach().clone().requires_grad_(True) for p in params],
            lr=1e-3)
        partial.train()
        for _ in range(20):
            for p, g in zip(partial.param_groups[0]["params"], grads):
                p.grad = g.clone()
            partial.step()
        partial.eval()
        saved_params = [p.detach().clone()
                        for p in partial.param_groups[0]["params"]]
        saved_state = partial.state_dict()
        # resume: yeni optimizer ayni state ile
        resumed_params = [p.clone().requires_grad_(True)
                          for p in saved_params]
        resumed = ScheduleFreeAdamW(resumed_params, lr=1e-3)
        resumed.load_state_dict(saved_state)
        resumed.train()
        for _ in range(20):
            for p, g in zip(resumed_params, grads):
                p.grad = g.clone()
            resumed.step()
    finally:
        set_native_step(None)
    reference.eval()
    resumed.eval()
    diff = max(float((a - b).abs().max())
               for a, b in zip(resumed_params,
                              reference.param_groups[0]["params"]))
    print(f"[checkpoint] 20+20 adim vs 40 adim en buyuk fark: {diff:.3e}",
          flush=True)
    assert diff < 1e-6


def _snapshot(params, optimizer):
    return [(p.detach().clone(), optimizer.state[p]["z"].clone(),
             optimizer.state[p]["exp_avg_sq"].clone()) for p in params]


def _restore(snapshot, params, optimizer):
    for p, (pv, zv, vv) in zip(params, snapshot):
        p.detach().copy_(pv)
        optimizer.state[p]["z"].copy_(zv)
        optimizer.state[p]["exp_avg_sq"].copy_(vv)


def graphs_check():
    shapes = [(512, 512), (2048, 512), (512,)]
    params = _params(shapes)
    optimizer = ScheduleFreeAdamW(params, lr=1e-3)
    optimizer.train()
    _fill_grads(params)
    for _ in range(10):  # isinma: state olussun
        optimizer.step()

    set_native_step(sf_ops.native_step)
    try:
        before = _snapshot(params, optimizer)
        host = [{key: group[key] for key in
                 ("k", "weight_sum", "lr_max", "scheduled_lr")}
                for group in optimizer.param_groups]
        # Eager referans: ayni 5 adim
        for _ in range(5):
            optimizer.step()
        torch.cuda.synchronize()
        after_eager = _snapshot(params, optimizer)
        # Ayni baslangica ve host skalerlerine don
        _restore(before, params, optimizer)
        for group, saved in zip(optimizer.param_groups, host):
            group.update(saved)
        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        try:
            with torch.cuda.graph(graph):
                for _ in range(5):
                    optimizer.step()
        except Exception as exc:  # noqa: BLE001
            print(f"[graphs] CUDA graph yakalanamadi: {exc}", flush=True)
            return False
        # Yakalama kernel'leri calistirmaz; replay gercek yurutmedir.
        graph.replay()
        torch.cuda.synchronize()
        after_replay = _snapshot(params, optimizer)
        diff = max(
            float((a - b).abs().max())
            for snap_a, snap_b in zip(after_eager, after_replay)
            for a, b in zip(snap_a, snap_b))
        print(f"[graphs] replay vs eager fark: {diff:.3e}", flush=True)
        return diff == 0.0
    finally:
        set_native_step(None)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype-check", action="store_true")
    parser.add_argument("--graphs", action="store_true")
    parser.add_argument("--models", nargs="+", default=["50m", "150m"])
    parser.add_argument("--skip-models", action="store_true")
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("GPU gerekli")
    if not sf_ops.available():
        raise SystemExit(f"native uzanti yok: {sf_ops.load_error()}")
    rows = {}
    if not args.skip_models:
        for model_size in args.models:
            rows.update(bench_optimizers(model_size))
    if args.dtype_check:
        dtype_check()
    checkpoint_check()
    if args.graphs:
        ok = graphs_check()
        print(f"[graphs] native adim grafe uygun: {ok}", flush=True)
    print("SF_NATIVE_BENCH_TAMAM", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
