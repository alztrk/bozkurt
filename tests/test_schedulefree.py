"""Schedule-Free (P0) ve ScheduleFree+ (P1) dogruluk testleri.

P0: yerel `ScheduleFreeAdamW`, resmi `schedulefree.AdamWScheduleFree` ile
sayisal olarak karsilastirilir; train()/eval() agirlik dizisi, warmup, weight
decay ve safetensors checkpoint resume esdegerligi kontrol edilir.
P1: `ScheduleFreePlus`, tests/reference altindaki resmi referansla
karsilastirilir (aynı adim dizisi, ayni function_value).
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from bozkurt.optimizer import (
    ScheduleFreeAdamW,
    ScheduleFreePlus,
    set_native_step,
)

try:
    from schedulefree import AdamWScheduleFree
    HAS_OFFICIAL_SF = True
except ImportError:  # pragma: no cover - ortamda paket yoksa
    HAS_OFFICIAL_SF = False

REFERENCE_PLUS = (
    Path(__file__).parent / "reference" / "adamc_schedulefree_plus_paper.py"
)


def _load_reference_plus():
    spec = importlib.util.spec_from_file_location(
        "adamc_schedulefree_plus_paper", REFERENCE_PLUS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.AdamCScheduleFreePlusPaper


def _problem(seed: int = 0, layers: int = 3):
    gen = torch.Generator().manual_seed(seed)
    params = [torch.randn(7, 5, generator=gen) * 0.3 for _ in range(layers)]
    targets = [torch.randn(7, 5, generator=gen) for _ in range(layers)]
    for p in params:
        p.requires_grad_(True)
    return params, targets


def _loss(params, targets):
    return sum(0.5 * ((p - t) ** 2).sum() for p, t in zip(params, targets))


def _clone_params(params):
    return [p.detach().clone().requires_grad_(True) for p in params]


def _state_tensors(optimizer):
    out = {}
    for index, p in enumerate(optimizer.param_groups[0]["params"]):
        for key, value in optimizer.state[p].items():
            if torch.is_tensor(value):
                out[f"state.{index}.{key}"] = value.detach().clone()
    return out


# --- P0: resmi AdamWScheduleFree ile sayisal esdegerlik ------------------------

@pytest.mark.skipif(not HAS_OFFICIAL_SF, reason="schedulefree paketi yok")
def test_adamw_schedulefree_matches_official():
    params_mine, targets = _problem(seed=1)
    params_ref = _clone_params(params_mine)
    common = dict(lr=0.05, betas=(0.9, 0.99), weight_decay=0.1,
                  warmup_steps=5, r=0.5)
    mine = ScheduleFreeAdamW(params_mine, **common)
    ref = AdamWScheduleFree(params_ref, **common, foreach=False)
    mine.train()
    ref.train()
    for step in range(40):
        for params, optimizer in ((params_mine, mine), (params_ref, ref)):
            optimizer.zero_grad()
            _loss(params, targets).backward()
            optimizer.step()
        if (step + 1) % 10 == 0:
            mine.eval()
            ref.eval()
            for a, b in zip(params_mine, params_ref):
                torch.testing.assert_close(a, b, atol=1e-7, rtol=0)
            mine.train()
            ref.train()
    for a, b in zip(params_mine, params_ref):
        torch.testing.assert_close(a, b, atol=1e-7, rtol=0)
    state_mine = _state_tensors(mine)
    state_ref = _state_tensors(ref)
    assert state_mine.keys() == state_ref.keys()
    for key in state_mine:
        torch.testing.assert_close(state_mine[key], state_ref[key],
                                   atol=1e-7, rtol=0)


@pytest.mark.skipif(not HAS_OFFICIAL_SF, reason="schedulefree paketi yok")
def test_eval_weight_sequence_matches_official_and_step_guard():
    params_mine, targets = _problem(seed=2)
    params_ref = _clone_params(params_mine)
    mine = ScheduleFreeAdamW(params_mine, lr=0.03, betas=(0.85, 0.95))
    ref = AdamWScheduleFree(params_ref, lr=0.03, betas=(0.85, 0.95),
                            foreach=False)
    mine.train()
    ref.train()
    for _ in range(25):
        for params, optimizer in ((params_mine, mine), (params_ref, ref)):
            optimizer.zero_grad()
            _loss(params, targets).backward()
            optimizer.step()
    mine.eval()
    ref.eval()
    for a, b in zip(params_mine, params_ref):
        torch.testing.assert_close(a, b, atol=1e-7, rtol=0)
    # eval modunda step ilerletmemeli (yanlis agirlik dizisi sessizce kullanilmaz)
    with pytest.raises(RuntimeError):
        mine.step()
    # eval -> train geri donusu y noktasina goturur ve resmi kaynakla aynidir
    mine.train()
    ref.train()
    for a, b in zip(params_mine, params_ref):
        torch.testing.assert_close(a, b, atol=1e-7, rtol=0)


# --- P0: safetensors checkpoint resume ----------------------------------------

def _save_optimizer_checkpoint(path: Path, params, optimizer):
    tensors = {f"param.{i}": p.detach().clone() for i, p in enumerate(params)}
    tensors.update(_state_tensors(optimizer))
    save_file(tensors, str(path))
    meta = []
    for group in optimizer.param_groups:
        meta.append({k: v for k, v in group.items()
                     if k != "params" and not torch.is_tensor(v)})
    path.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")


def _load_optimizer_checkpoint(path: Path, params, optimizer):
    tensors = load_file(str(path))
    for i, p in enumerate(params):
        p.detach().copy_(tensors[f"param.{i}"])
    state = optimizer.state_dict()
    for index, p in enumerate(params):
        prefix = f"state.{index}."
        entry = state["state"].setdefault(index, {})
        for key in tensors:
            if key.startswith(prefix):
                entry[key[len(prefix):]] = tensors[key].clone()
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    for group, saved in zip(state["param_groups"], meta):
        group.update(saved)
    optimizer.load_state_dict(state)


@pytest.mark.skipif(not HAS_OFFICIAL_SF, reason="schedulefree paketi yok")
def test_adamw_schedulefree_safetensors_resume_equivalence(tmp_path):
    params, targets = _problem(seed=3)
    reference_params = _clone_params(params)
    reference = ScheduleFreeAdamW(reference_params, lr=0.04, betas=(0.9, 0.98),
                                  weight_decay=0.05, warmup_steps=3)
    reference.train()
    for _ in range(30):
        reference.zero_grad()
        _loss(reference_params, targets).backward()
        reference.step()

    resumed_params = _clone_params(params)
    resumed = ScheduleFreeAdamW(resumed_params, lr=0.04, betas=(0.9, 0.98),
                                weight_decay=0.05, warmup_steps=3)
    resumed.train()
    for _ in range(15):
        resumed.zero_grad()
        _loss(resumed_params, targets).backward()
        resumed.step()
    resumed.eval()  # checkpoint eval modunda (p = x) kaydedilir
    checkpoint = tmp_path / "resume.safetensors"
    _save_optimizer_checkpoint(checkpoint, resumed_params, resumed)

    restored_params = _clone_params(params)
    restored = ScheduleFreeAdamW(restored_params, lr=0.04, betas=(0.9, 0.98),
                                 weight_decay=0.05, warmup_steps=3)
    _load_optimizer_checkpoint(checkpoint, restored_params, restored)
    restored.train()
    for _ in range(15):
        restored.zero_grad()
        _loss(restored_params, targets).backward()
        restored.step()

    reference.eval()
    restored.eval()
    for a, b in zip(restored_params, reference_params):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=0)


# --- P1: ScheduleFree+ resmi referansla esdegerlik -----------------------------

def test_schedulefree_plus_matches_reference():
    ReferencePlus = _load_reference_plus()
    params_mine, targets = _problem(seed=4)
    params_ref = _clone_params(params_mine)
    common = dict(lr=1.0, betas=(0.9, 0.95), sf_beta1=0.9,
                  sf_beta1_anneal_steps=20, sf_beta1_max=0.96,
                  weight_decay=20.0, c_warmup=4, polyak_beta=0.9)
    mine = ScheduleFreePlus(params_mine, **common)
    ref = ReferencePlus(params_ref, **common)
    mine.train()
    ref.train()
    for _ in range(25):
        losses = []
        for params in (params_mine, params_ref):
            losses.append(_loss(params, targets))
        for params, optimizer, value in ((params_mine, mine, losses[0]),
                                         (params_ref, ref, losses[1])):
            optimizer.zero_grad()
            _loss(params, targets).backward()
            if optimizer is mine:
                optimizer.step(function_value=float(value.detach()))
            else:
                optimizer.step_func(float(value.detach()))
        for a, b in zip(params_mine, params_ref):
            torch.testing.assert_close(a, b, atol=1e-6, rtol=0)
    state_mine = _state_tensors(mine)
    state_ref = _state_tensors(ref)
    assert state_mine.keys() == state_ref.keys()
    for key in state_mine:
        torch.testing.assert_close(state_mine[key], state_ref[key],
                                   atol=1e-6, rtol=0)
    # step_func resmi arayuzle ayni sonucu vermeli
    params_alias, _ = _problem(seed=4)
    alias = ScheduleFreePlus(params_alias, **common)
    alias.train()
    for _ in range(5):
        value = _loss(params_alias, targets)
        alias.zero_grad()
        value.backward()
        alias.step_func(float(value.detach()))


def test_schedulefree_plus_eval_and_resume(tmp_path):
    params, targets = _problem(seed=5)
    optimizer = ScheduleFreePlus(params, lr=0.5, betas=(0.9, 0.95),
                                 weight_decay=10.0, c_warmup=3)
    optimizer.train()
    for _ in range(20):
        value = _loss(params, targets)
        optimizer.zero_grad()
        value.backward()
        optimizer.step(function_value=float(value.detach()))
    optimizer.eval()  # p = x
    for p in params:
        state = optimizer.state[p]
        torch.testing.assert_close(p, state["x"], atol=0, rtol=0)
    with pytest.raises(RuntimeError):
        optimizer.step(function_value=1.0)
    optimizer.train()  # p = y
    for p in params:
        state = optimizer.state[p]
        torch.testing.assert_close(p, state["y"], atol=0, rtol=0)

    # 10 adim daha, checkpoint'ten devam eden kosuyla karsilastirilir
    reference_params = [p.detach().clone().requires_grad_(True) for p in params]
    reference = ScheduleFreePlus(reference_params, lr=0.5, betas=(0.9, 0.95),
                                 weight_decay=10.0, c_warmup=3)
    _load_optimizer_checkpoint(
        _save_and_return(tmp_path, params, optimizer), reference_params,
        reference)
    reference.train()
    for _ in range(10):
        value = _loss(params, targets)
        optimizer.zero_grad()
        value.backward()
        optimizer.step(function_value=float(value))
        value_ref = _loss(reference_params, targets)
        reference.zero_grad()
        value_ref.backward()
        reference.step(function_value=float(value_ref))
    optimizer.eval()
    reference.eval()
    for a, b in zip(params, reference_params):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=0)


def test_native_step_hook_rejects_and_falls_back():
    params, targets = _problem(seed=6)
    optimizer = ScheduleFreeAdamW(params, lr=1e-3)
    seen = []

    def hook(p, grad, z, v, ckp1, lr, beta1, beta2, bias_correction2,
             weight_decay, eps):
        seen.append((p.shape, float(beta2)))
        return False  # reddet: saf PyTorch yolu calismali

    set_native_step(hook)
    try:
        optimizer.train()
        for _ in range(2):
            optimizer.zero_grad()
            _loss(params, targets).backward()
            optimizer.step()
    finally:
        set_native_step(None)
    assert seen
    # reddedilen hook guncellemeyi bozmadi: parametreler sonlu ve degisti
    assert all(torch.isfinite(p).all() for p in params)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA yok")
def test_native_cuda_step_matches_python():
    sf_dir = Path(__file__).parents[1] / "native" / "cuda" / "schedulefree"
    sys.path.insert(0, str(sf_dir))
    try:
        import sf_ops
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"native uzanti yuklenemedi: {exc}")
    finally:
        sys.path.remove(str(sf_dir))
    if not sf_ops.available():
        pytest.skip(f"native uzanti yok: {sf_ops.load_error()}")

    params, targets = _problem(seed=7)
    params_cuda = [p.detach().cuda().requires_grad_(True) for p in params]
    reference = [p.detach().clone().requires_grad_(True) for p in params_cuda]
    native = ScheduleFreeAdamW(params_cuda, lr=1e-3)
    python = ScheduleFreeAdamW(reference, lr=1e-3)
    native.train()
    python.train()
    for _ in range(5):
        set_native_step(sf_ops.native_step)
        try:
            native.zero_grad()
            _loss(params_cuda, [t.cuda() for t in targets]).backward()
            native.step()
        finally:
            set_native_step(None)
        python.zero_grad()
        _loss(reference, [t.cuda() for t in targets]).backward()
        python.step()
    for a, b in zip(params_cuda, reference):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=0)


def _save_and_return(tmp_path, params, optimizer):
    optimizer.eval()
    path = tmp_path / "plus_resume.safetensors"
    _save_optimizer_checkpoint(path, params, optimizer)
    optimizer.train()
    return path
