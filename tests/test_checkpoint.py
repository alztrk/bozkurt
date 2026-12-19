"""Safetensors checkpoint: tam resume durumu, checksum, kurtarma, retention."""

import sys
import time
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from bozkurt.checkpoint import (  # noqa: E402
    load_checkpoint,
    load_latest_valid,
    prune_checkpoints,
    save_checkpoint,
)


def _state():
    model = torch.nn.Linear(4, 3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss = model(torch.randn(8, 4)).sum()
    loss.backward()
    optimizer.step()
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    rng = {"torch": torch.get_rng_state(), "cuda": [], "python_hash": "abc"}
    sampler = {"epoch": 2, "rng": {"draws": 17}}
    cursor = {"shard": 3, "offset": 1200}
    meta = {"step": 10, "tokens_processed": 40_960}
    return model, optimizer, scheduler, rng, sampler, cursor, meta


def test_full_resume_roundtrip(tmp_path):
    model, optimizer, scheduler, rng, sampler, cursor, meta = _state()
    path = tmp_path / "ckpt-10"
    save_checkpoint(path, model=model.state_dict(), optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(), rng=rng, sampler=sampler,
                    data_cursor=cursor, meta=meta)
    payload = load_checkpoint(path)
    for key, value in model.state_dict().items():
        assert torch.equal(payload["model"][key], value)
    assert torch.equal(payload["rng"]["torch"], rng["torch"])
    assert payload["sampler"] == sampler
    assert payload["data_cursor"] == cursor
    assert payload["meta"] == meta
    assert "python_hash" in payload["rng"]
    # optimizer state'i int anahtarlarla geri yuklenebilmeli
    model2 = torch.nn.Linear(4, 3)
    optimizer2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
    optimizer2.load_state_dict(payload["optimizer"])
    assert len(optimizer2.state) == len(optimizer.state)


def test_corruption_and_missing_parts_detected(tmp_path):
    model, optimizer, scheduler, rng, sampler, cursor, meta = _state()
    path = tmp_path / "ckpt"
    save_checkpoint(path, model=model.state_dict(), optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(), rng=rng, sampler=sampler,
                    data_cursor=cursor, meta=meta)
    st = path.with_suffix(".safetensors")
    data = bytearray(st.read_bytes())
    data[-1] ^= 0xFF
    st.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="checksum"):
        load_checkpoint(path)


def test_missing_sidecar_rejected(tmp_path):
    model, optimizer, scheduler, rng, sampler, cursor, meta = _state()
    path = tmp_path / "ckpt"
    save_checkpoint(path, model=model.state_dict(), optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(), rng=rng, sampler=sampler,
                    data_cursor=cursor, meta=meta)
    path.with_suffix(".json").unlink()
    with pytest.raises(ValueError, match="eksik"):
        load_checkpoint(path)


def test_latest_valid_falls_back(tmp_path):
    model, optimizer, scheduler, rng, sampler, cursor, meta = _state()
    old = tmp_path / "ckpt-1"
    save_checkpoint(old, model=model.state_dict(), optimizer=optimizer.state_dict(),
                    rng=rng, sampler=sampler, data_cursor=cursor, meta={"step": 1})
    time.sleep(0.05)
    new = tmp_path / "ckpt-2"
    save_checkpoint(new, model=model.state_dict(), optimizer=optimizer.state_dict(),
                    rng=rng, sampler=sampler, data_cursor=cursor, meta={"step": 2})
    # en yeni checkpoint'i boz: kurtarma bir öncekine düşmeli
    new.with_suffix(".json").write_text("bozuk", encoding="utf-8")
    recovered = load_latest_valid(tmp_path)
    assert recovered is not None and recovered["meta"]["step"] == 1


def test_prune_keeps_newest(tmp_path):
    model, optimizer, scheduler, rng, sampler, cursor, meta = _state()
    paths = []
    for step in (1, 2, 3):
        path = tmp_path / f"ckpt-{step}"
        save_checkpoint(path, model=model.state_dict(), optimizer=optimizer.state_dict(),
                        rng=rng, sampler=sampler, data_cursor=cursor, meta={"step": step})
        paths.append(path)
        time.sleep(0.05)
    removed = prune_checkpoints(tmp_path, keep=2)
    assert len(removed) == 1
    assert not paths[0].with_suffix(".safetensors").exists()
    assert load_checkpoint(paths[1])["meta"]["step"] == 2
    assert load_checkpoint(paths[2])["meta"]["step"] == 3
