"""Safetensors tabanlı checkpoint: tam resume durumu.

Tasarım:
- Tensörler (`model`, optimizer momentleri, torch/cuda RNG) tek bir
  `<ad>.safetensors` dosyasına yazılır.
- Tensör olmayan durum (config, step, tokens, scheduler, Python/NumPy RNG,
  sampler RNG'si, veri imleci) `<ad>.json` yan dosyasına yazılır.
- `<ad>.sha256` iki dosyanın birleşik özetini tutar; yükleme önce bunu doğrular.
- Yazım atomiktir: `.tmp` + `os.replace`; yan dosya ve checksum en son yazılır.
- Bozuk checkpoint tespit edilirse `load_latest_valid` sıradaki eski poll'a düşer.

Kullanim:
    save_checkpoint(path, model=model.state_dict(),
                     optimizer=optimizer.state_dict(), scheduler=sched.state_dict(),
                     rng={"python": ..., "numpy": ..., "torch": torch.get_rng_state(),
                          "cuda": torch.cuda.get_rng_state_all() if ...},
                     sampler={"rng": ..., "epoch": ...}, data_cursor={"shard": 3, "offset": 1200},
                     meta={"step": 1000, "tokens_processed": 4096000})
    payload = load_checkpoint(path)
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

FORMAT_VERSION = 1

_FLAT_PREFIXES = ("model.", "optimizer.")


def _flatten(value, prefix, tensors: dict[str, torch.Tensor], plain: dict) -> None:
    if isinstance(value, torch.Tensor):
        tensors[prefix] = value.detach().cpu().contiguous()
    elif isinstance(value, dict):
        int_keys = [k for k in value if isinstance(k, int)]
        if int_keys and prefix:
            plain[f"{prefix}.__int_keys__"] = int_keys
        for key, item in value.items():
            _flatten(item, f"{prefix}.{key}", tensors, plain)
    elif isinstance(value, (list, tuple)) and value and all(
            isinstance(x, torch.Tensor) for x in value):
        for i, item in enumerate(value):
            tensors[f"{prefix}.{i}"] = item.detach().cpu().contiguous()
        plain[f"{prefix}.__len__"] = len(value)
    else:
        plain[prefix] = value


def _unflatten(tensors: dict[str, torch.Tensor], plain: dict) -> dict:
    out: dict = {}
    for key, value in plain.items():
        parts = key.split(".")
        target = out
        for part in parts[:-1]:
            target = target.setdefault(part, {})
        target[parts[-1]] = value
    for key, tensor in tensors.items():
        parts = key.split(".")
        target = out
        for part in parts[:-1]:
            target = target.setdefault(part, {})
        if parts[-1] == "__len__":
            continue
        target[parts[-1]] = tensor
    # tensor listelerini yeniden kur
    for key, value in list(plain.items()):
        if key.endswith(".__len__"):
            prefix = key[: -len(".__len__")].split(".")
            target = out
            for part in prefix[:-1]:
                target = target[part]
            parent_key = prefix[-1]
            count = value
            target[parent_key] = [tensors[f"{key[:-len('.__len__')]}.{i}"] for i in range(count)]
    # JSON'un stringe cevirdigi int anahtarlari geri donustur
    for key, value in list(plain.items()):
        if key.endswith(".__int_keys__"):
            prefix = key[: -len(".__int_keys__")].split(".")
            target = out
            for part in prefix:
                target = target[part]
            target.pop("__int_keys__", None)
            for int_key in value:
                if str(int_key) in target:
                    target[int_key] = target.pop(str(int_key))
    return out


def _sha256(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.read_bytes())
    return digest.hexdigest()


def save_checkpoint(path: Path, *, model, optimizer=None, scheduler=None,
                    rng=None, sampler=None, data_cursor=None, meta=None) -> Path:
    """Tam eğitim durumunu atomik olarak yazar; checksum dosyasını döndürür."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    plain: dict = {"format_version": FORMAT_VERSION}
    _flatten(model, "model", tensors, plain)
    if optimizer is not None:
        _flatten(optimizer, "optimizer", tensors, plain)
    for name, value in (("scheduler", scheduler), ("sampler", sampler),
                        ("data_cursor", data_cursor), ("meta", meta)):
        if value is not None:
            _flatten(value, name, tensors, plain)
    if rng is not None:
        def _tensor_list(value) -> bool:
            return (isinstance(value, list) and bool(value)
                    and all(isinstance(x, torch.Tensor) for x in value))

        rng_plain = {k: v for k, v in rng.items()
                     if not isinstance(v, torch.Tensor) and not _tensor_list(v)}
        if rng_plain:
            plain["rng"] = rng_plain
        for key, value in rng.items():
            if isinstance(value, torch.Tensor):
                tensors[f"rng.{key}"] = value.detach().cpu().contiguous()
            elif _tensor_list(value):
                for i, item in enumerate(value):
                    tensors[f"rng.{key}.{i}"] = item.detach().cpu().contiguous()
                plain[f"rng.{key}.__len__"] = len(value)

    st_path = path.with_suffix(".safetensors")
    json_path = path.with_suffix(".json")
    sum_path = path.with_suffix(".sha256")
    st_tmp = st_path.with_suffix(".safetensors.tmp")
    json_tmp = json_path.with_suffix(".json.tmp")
    save_file(tensors, str(st_tmp))
    json_tmp.write_text(json.dumps(plain, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(st_tmp, st_path)
    os.replace(json_tmp, json_path)
    checksum = _sha256([st_path, json_path])
    sum_tmp = sum_path.with_suffix(".sha256.tmp")
    sum_tmp.write_text(checksum, encoding="utf-8")
    os.replace(sum_tmp, sum_path)
    return sum_path


def load_checkpoint(path: Path) -> dict:
    """Checkpoint'i doğrulayarak yükler; bozuksa ValueError."""
    path = Path(path)
    st_path = path.with_suffix(".safetensors")
    json_path = path.with_suffix(".json")
    sum_path = path.with_suffix(".sha256")
    for p in (st_path, json_path, sum_path):
        if not p.exists():
            raise ValueError(f"checkpoint eksik parca: {p}")
    if _sha256([st_path, json_path]) != sum_path.read_text(encoding="utf-8").strip():
        raise ValueError(f"checksum uyusmuyor: {path}")
    tensors = load_file(str(st_path))
    plain = json.loads(json_path.read_text(encoding="utf-8"))
    if plain.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"desteklenmeyen checkpoint surumu: {plain.get('format_version')}")
    payload = _unflatten(tensors, plain)
    payload.pop("format_version", None)
    return payload


def load_latest_valid(directory: Path) -> dict | None:
    """Dizindeki en yeni sağlam checkpoint'i yükler; bozukları atlar."""
    directory = Path(directory)
    candidates = sorted(directory.glob("*.sha256"), key=lambda p: p.stat().st_mtime, reverse=True)
    for sum_path in candidates:
        path = sum_path.with_suffix("")
        try:
            return load_checkpoint(path)
        except ValueError:
            continue
    return None


def prune_checkpoints(directory: Path, keep: int = 2) -> list[Path]:
    """En yeni `keep` checkpoint dışındakileri siler (safetensors+json+sha256)."""
    directory = Path(directory)
    groups = [p.with_suffix("")
              for p in sorted(directory.glob("*.sha256"),
                              key=lambda p: p.stat().st_mtime, reverse=True)]
    removed = []
    for base in groups[keep:]:
        for suffix in (".safetensors", ".json", ".sha256"):
            candidate = base.with_suffix(suffix)
            if candidate.exists():
                candidate.unlink()
        removed.append(base)
    return removed
