"""train.py Schedule-Free entegrasyonu testleri.

(a) SF secilince harici LR scheduler uygulanmaz (sabit LR, warmup optimizer'da).
(b) eval/train gecis sirasi validasyon ve checkpoint cevresinde dogru.
(c) checkpoint-resume esdegerligi (CPU deterministik).
(d) native yokken fallback dogru raporlanir; native varken cagri sayaci > 0 ve
    PyTorch yoluyla ayni sonuc.
(e) bf16 autocast altinda parametreler ve optimizer state fp32 kalir.
"""

import json
import struct
from pathlib import Path

import numpy as np
import pytest
import torch

import bozkurt.train as train_module
from bozkurt.config import ModelConfig
from bozkurt.model.transformer import CausalTransformer
from bozkurt.optimizer import ScheduleFreeAdamW, set_native_step
from bozkurt.train import (
    TrainSettings,
    assert_fp32_optimizer_state,
    export_inference_weights,
    train,
)


def write_btok(path: Path, tokens: list[int], vocab_size: int = 512,
               fingerprint: int = 7) -> None:
    header = struct.pack("<4sHHIQ", b"BTID", 2, 0, vocab_size, fingerprint)
    body = np.asarray(tokens, dtype="<u2").tobytes()
    path.write_bytes(header + body)


def make_dataset(tmp_path: Path) -> Path:
    directory = tmp_path / "tokenized"
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for shard_index in range(3):
        tokens: list[int] = []
        for _ in range(6):
            doc = rng.integers(260, 512, size=80).tolist()
            tokens += [256, *doc, 257]
        write_btok(directory / f"shard_{shard_index:05d}.btok", tokens)
    return directory


def small_settings(data_dir: Path, output: Path, **overrides) -> TrainSettings:
    config = ModelConfig(
        d_model=32, n_layers=2, n_heads=4, ffn_dim=64,
        vocab_size=512, max_seq_len=16,
    )
    kwargs = dict(
        data_dir=data_dir,
        output=output,
        steps=3,
        model_config_override=config,
        batch_size=2,
        warmup_steps=1,
        eval_interval=0,
        eval_batches=1,
        checkpoint_interval=0,
        log_interval=100,
        device="cpu",
        precision="fp32",
    )
    kwargs.update(overrides)
    return TrainSettings(**kwargs)


def _problem(seed: int = 0, layers: int = 2):
    generator = torch.Generator().manual_seed(seed)
    params = [torch.randn(5, 3, generator=generator) * 0.3 for _ in range(layers)]
    targets = [torch.randn(5, 3, generator=generator) for _ in range(layers)]
    for parameter in params:
        parameter.requires_grad_(True)
    return params, targets


def _loss(params, targets):
    return sum(0.5 * ((p - t) ** 2).sum() for p, t in zip(params, targets))


# --- (a) sabit LR, harici scheduler yok ---------------------------------------

def test_schedule_free_uses_constant_lr_without_external_scheduler(
        tmp_path, monkeypatch):
    def _boom(*_args, **_kwargs):
        raise AssertionError("Schedule-Free icin harici LR scheduler uygulanmamali")

    monkeypatch.setattr(train_module, "_lr_at", _boom)
    observed_lrs: list[float] = []
    scheduled_lrs: list[float] = []
    original_step = ScheduleFreeAdamW.step

    def wrapped_step(self, closure=None):
        result = original_step(self, closure=closure)
        observed_lrs.append(self.param_groups[0]["lr"])
        scheduled_lrs.append(self.param_groups[0]["scheduled_lr"])
        return result

    monkeypatch.setattr(ScheduleFreeAdamW, "step", wrapped_step)
    data_dir = make_dataset(tmp_path)
    settings = small_settings(
        data_dir, tmp_path / "model.pt", optimizer_name="schedule_free",
        steps=3, warmup_steps=2,
    )
    train(settings)

    assert observed_lrs
    assert all(lr == settings.learning_rate for lr in observed_lrs)
    # Warmup optimizer'in kendi icinde: ilk adim yarim LR, sonra tepe LR.
    assert scheduled_lrs[0] < settings.learning_rate
    assert scheduled_lrs[-1] == pytest.approx(settings.learning_rate)


# --- (b) eval/train gecis sirasi ----------------------------------------------

def test_eval_train_transitions_around_validation_and_checkpoint(
        tmp_path, monkeypatch):
    events: list[str] = []
    saved_train_modes: list[bool] = []
    mode_state = {"train_mode": False}
    original_eval = ScheduleFreeAdamW.eval
    original_train = ScheduleFreeAdamW.train

    def eval_hook(self):
        events.append("eval")
        result = original_eval(self)
        mode_state["train_mode"] = False
        mode_state["optimizer"] = self
        return result

    def train_hook(self):
        events.append("train")
        result = original_train(self)
        mode_state["train_mode"] = True
        return result

    monkeypatch.setattr(ScheduleFreeAdamW, "eval", eval_hook)
    monkeypatch.setattr(ScheduleFreeAdamW, "train", train_hook)

    ce_modes: list[tuple[bool, bool]] = []
    original_ce = train_module.chunked_cross_entropy

    def ce_hook(*args, **kwargs):
        ce_modes.append((torch.is_grad_enabled(), mode_state["train_mode"]))
        return original_ce(*args, **kwargs)

    monkeypatch.setattr(train_module, "chunked_cross_entropy", ce_hook)

    original_save = train_module._save_checkpoint

    def save_hook(path, payload, safetensors=False):
        saved_train_modes.append(
            bool(payload["optimizer"]["param_groups"][0]["train_mode"]))
        # Payload tensorleri parametrelerle ayni bellegi paylasir; save aninda
        # (train() geri donusunden once) model gercekten x noktasinda olmali.
        optimizer_ref = mode_state["optimizer"]
        payload_tensors = list(payload["model"].values())
        for parameter in (p for group in optimizer_ref.param_groups
                          for p in group["params"]):
            assert any(
                tensor.shape == parameter.shape
                and torch.equal(tensor, parameter.detach())
                for tensor in payload_tensors
            )
        events.append("save")
        return original_save(path, payload, safetensors=safetensors)

    monkeypatch.setattr(train_module, "_save_checkpoint", save_hook)
    data_dir = make_dataset(tmp_path)
    settings = small_settings(
        data_dir, tmp_path / "model.pt", optimizer_name="schedule_free",
        steps=2, warmup_steps=1, eval_interval=2, eval_batches=1,
        checkpoint_interval=2,
    )
    train(settings)

    # Validasyon no_grad altinda ve optimizer eval (x) modunda kosar.
    validation_modes = [mode for grad_enabled, mode in ce_modes if not grad_enabled]
    assert validation_modes
    assert not any(validation_modes)
    assert any(grad_enabled and mode for grad_enabled, mode in ce_modes)
    # Checkpoint payload'i eval (x) modunda uretilir.
    assert saved_train_modes
    assert not any(saved_train_modes)
    # Her eval bir train ile kapanir (arada ikinci eval yok).
    pending_eval = False
    for event in events:
        if event == "eval":
            assert not pending_eval
            pending_eval = True
        elif event == "train":
            pending_eval = False
    assert not pending_eval


# --- (c) checkpoint-resume esdegerligi ----------------------------------------

def _tensor_state(payload: dict) -> dict:
    return payload["optimizer"]["state"]


def test_checkpoint_resume_equivalence_cpu(tmp_path):
    data_dir = make_dataset(tmp_path)
    full = small_settings(
        data_dir, tmp_path / "full.pt", optimizer_name="schedule_free",
        steps=4, warmup_steps=2, checkpoint_interval=4,
    )
    train(full)

    first = small_settings(
        data_dir, tmp_path / "part.pt", optimizer_name="schedule_free",
        steps=2, warmup_steps=2, checkpoint_interval=2,
    )
    train(first)
    resumed = small_settings(
        data_dir, tmp_path / "resumed.pt", optimizer_name="schedule_free",
        steps=4, warmup_steps=2, checkpoint_interval=4, resume=first.output,
    )
    train(resumed)

    full_payload = torch.load(full.output, weights_only=True)
    resumed_payload = torch.load(resumed.output, weights_only=True)
    assert full_payload["step"] == resumed_payload["step"] == 4
    # Checkpoint eval (x) modunda yazilir; resume train moduna doner.
    assert full_payload["optimizer"]["param_groups"][0]["train_mode"] is False
    assert resumed_payload["optimizer"]["param_groups"][0]["train_mode"] is False
    # Checkpoint x (ortalama) noktasinda kaydedilir; resume'da y'ye donus
    # kayan nokta yuvarlamasi icerir, bu yuzden tensorler toleransla, sayaclar
    # (k, weight_sum) birebir karsilastirilir.
    assert full_payload["model"].keys() == resumed_payload["model"].keys()
    for key in full_payload["model"]:
        torch.testing.assert_close(
            full_payload["model"][key], resumed_payload["model"][key],
            atol=1e-4, rtol=0,
        )

    full_state = _tensor_state(full_payload)
    resumed_state = _tensor_state(resumed_payload)
    assert full_state.keys() == resumed_state.keys()
    for index in full_state:
        assert full_state[index].keys() == resumed_state[index].keys()
        for key, value in full_state[index].items():
            restored = resumed_state[index][key]
            if torch.is_tensor(value):
                torch.testing.assert_close(value, restored, atol=1e-4, rtol=0)
            else:
                assert value == restored
    full_group = full_payload["optimizer"]["param_groups"][0]
    resumed_group = resumed_payload["optimizer"]["param_groups"][0]
    for key in ("k", "weight_sum", "lr_max", "scheduled_lr", "train_mode"):
        assert full_group[key] == resumed_group[key]


# --- (d) native fallback / sayac / ayni sonuc ----------------------------------

class _FakeSFOps:
    def __init__(self, calls: list[int], accept: bool = True) -> None:
        self._calls = calls
        self._accept = accept

    def available(self) -> bool:
        return True

    def load_error(self):
        return None

    def native_step(self, p, grad, z, v, ckp1, lr, beta1, beta2,
                    bias_correction2, weight_decay, eps) -> bool:
        self._calls.append(1)
        if not self._accept:
            return False
        # ScheduleFreeAdamW.step'in saf PyTorch daliyla birebir ayni matematik.
        v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
        denom = v.div(bias_correction2).sqrt_().add_(eps)
        normalized = grad / denom
        if weight_decay != 0:
            normalized.add_(p, alpha=weight_decay)
        p.lerp_(end=z, weight=ckp1)
        p.add_(normalized, alpha=lr * (beta1 * (1 - ckp1) - 1))
        z.sub_(normalized, alpha=lr)
        return True


def test_native_missing_falls_back_and_reports_pytorch(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(train_module, "_load_sf_ops", lambda: None)
    backend, stats = train_module.configure_schedulefree_native(True)
    assert backend == "pytorch"
    assert stats is None
    assert "UYARI" in capsys.readouterr().err

    data_dir = make_dataset(tmp_path)
    settings = small_settings(
        data_dir, tmp_path / "model.pt", optimizer_name="schedule_free",
        native_sf=True, steps=2, warmup_steps=1,
    )
    train(settings)
    records = [
        json.loads(line)
        for line in settings.output.with_suffix(".metrics.jsonl").read_text().splitlines()
    ]
    assert records[0]["sf_step_backend"] == "pytorch"
    assert not [r for r in records if r["event"] == "sf_step_backend"]


def test_native_sf_env_var(monkeypatch):
    monkeypatch.delenv("BOZKURT_SF_NATIVE", raising=False)
    assert not train_module.native_sf_requested(False)
    assert train_module.native_sf_requested(True)
    monkeypatch.setenv("BOZKURT_SF_NATIVE", "1")
    assert train_module.native_sf_requested(False)
    monkeypatch.setenv("BOZKURT_SF_NATIVE", "true")
    assert train_module.native_sf_requested(False)
    monkeypatch.setenv("BOZKURT_SF_NATIVE", "0")
    assert not train_module.native_sf_requested(False)


def test_native_counter_and_same_result_as_pytorch(monkeypatch):
    calls: list[int] = []
    ops = _FakeSFOps(calls, accept=True)
    monkeypatch.setattr(train_module, "_load_sf_ops", lambda: ops)
    backend, stats = train_module.configure_schedulefree_native(True)
    assert backend == "pending"
    assert stats is not None
    try:
        params_native, targets = _problem(seed=3)
        params_python = [p.detach().clone().requires_grad_(True) for p in params_native]
        native_opt = ScheduleFreeAdamW(params_native, lr=1e-3, betas=(0.9, 0.99))
        python_opt = ScheduleFreeAdamW(params_python, lr=1e-3, betas=(0.9, 0.99))
        native_opt.train()
        python_opt.train()
        for _ in range(3):
            native_opt.zero_grad()
            _loss(params_native, targets).backward()
            native_opt.step()
            python_opt.zero_grad()
            _loss(params_python, targets).backward()
            python_opt.step()
    finally:
        set_native_step(None)
    assert stats.calls > 0
    assert stats.accepted == stats.calls
    for native_param, python_param in zip(params_native, params_python):
        torch.testing.assert_close(native_param, python_param, atol=1e-7, rtol=0)


def test_train_reports_native_backend_from_acceptance(tmp_path, monkeypatch):
    calls: list[int] = []
    ops = _FakeSFOps(calls, accept=True)
    monkeypatch.setattr(train_module, "_load_sf_ops", lambda: ops)
    data_dir = make_dataset(tmp_path)
    settings = small_settings(
        data_dir, tmp_path / "model.pt", optimizer_name="schedule_free",
        native_sf=True, steps=2, warmup_steps=1, checkpoint_interval=2,
    )
    train(settings)
    records = [
        json.loads(line)
        for line in settings.output.with_suffix(".metrics.jsonl").read_text().splitlines()
    ]
    assert records[0]["sf_step_backend"] == "pending"
    backend_events = [r for r in records if r["event"] == "sf_step_backend"]
    assert backend_events
    assert backend_events[0]["backend"] == "native"
    assert backend_events[0]["native_calls"] > 0
    payload = torch.load(settings.output, weights_only=True)
    assert payload["train_settings"]["sf_step_backend"] == "native"


# --- (e) fp32 parametre ve optimizer state ------------------------------------

def test_fp32_parameters_and_state_under_bf16_autocast():
    config = ModelConfig(
        d_model=32, n_layers=2, n_heads=4, ffn_dim=64,
        vocab_size=512, max_seq_len=16,
    )
    torch.manual_seed(0)
    model = CausalTransformer(config)
    optimizer = ScheduleFreeAdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.99))
    optimizer.train()
    ids = torch.randint(0, 512, (2, 8))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits = model(ids)
        loss = logits.float().mean()
    loss.backward()
    optimizer.step()

    assert_fp32_optimizer_state(optimizer, model)
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            state = optimizer.state[parameter]
            assert state["z"].dtype == torch.float32
            assert state["exp_avg_sq"].dtype == torch.float32

    # Bozuk (bf16) state yakalanir.
    parameter = optimizer.param_groups[0]["params"][0]
    optimizer.state[parameter]["z"] = optimizer.state[parameter]["z"].to(torch.bfloat16)
    with pytest.raises(AssertionError):
        assert_fp32_optimizer_state(optimizer, model)


# --- Gomme olcegi ve x (ortalama) disa aktarma --------------------------------

def test_embedding_scale_resolves_into_config(tmp_path):
    data_dir = make_dataset(tmp_path)
    config = ModelConfig(
        d_model=32, n_layers=2, n_heads=4, ffn_dim=64,
        vocab_size=512, max_seq_len=16,
    )
    settings = TrainSettings(
        data_dir=data_dir, output=tmp_path / "model.pt", steps=1,
        model_config_override=config, embedding_scale="sqrt_d",
    )
    resolved = train_module._resolve_config(settings)
    assert resolved.embedding_scale == "sqrt_d"
    assert resolved.embedding_scale_exponent == 0.5
    # Global varsayilan degismedi.
    assert ModelConfig(
        d_model=32, n_layers=2, n_heads=4, ffn_dim=64,
    ).embedding_scale == "none"


def test_export_inference_weights_returns_x_and_restores_y():
    params, targets = _problem(seed=5)
    optimizer = ScheduleFreeAdamW(params, lr=1e-2, betas=(0.9, 0.99))
    optimizer.train()
    for _ in range(5):
        optimizer.zero_grad()
        _loss(params, targets).backward()
        optimizer.step()
    beta1 = optimizer.param_groups[0]["betas"][0]
    expected_x = [
        p.detach().lerp(optimizer.state[p]["z"], 1.0 - 1.0 / beta1).clone()
        for p in params
    ]
    y_before = [p.detach().clone() for p in params]

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ParameterList(params)

    exported = export_inference_weights(_Model(), optimizer)
    for index, expected in enumerate(expected_x):
        torch.testing.assert_close(
            exported[f"layers.{index}"], expected, atol=0, rtol=0)
    # Egitim noktasi (y) geri yuklendi.
    assert optimizer.param_groups[0]["train_mode"] is True
    for parameter, before in zip(params, y_before):
        torch.testing.assert_close(parameter, before, atol=0, rtol=0)
