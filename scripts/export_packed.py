"""Ternary checkpoint'leri bit-paketli formata aktarir (cikarim boyutu).

Desteklenen semalar: ternary (2-bit), sym13 (4-bit), sym15 (4-bit).
Her QuantizedLinear icin satir olcekleri + paketli indeksler .npz'e yazilir;
geri yukleme (dequantize) quantize_weight() ciktisiyle birebir dogrulanir.
Bu, ozel matmul cekirdegi degildir: amaci saklama/aktarim boyutunu dusurmek
ve gercek dusuk-bit cikarim icin temel formati sabitlemektir.

Kullanim:
    python scripts/export_packed.py checkpoints/ternary.pt out/packed.npz
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from bozkurt.config import ModelConfig
from bozkurt.model.ternary import QuantizedLinear


def pack_indices(indices: np.ndarray, bits: int) -> bytes:
    flat = indices.reshape(-1).astype(np.int64)
    if bits == 2:
        pad = (-len(flat)) % 4
        grouped = np.pad(flat, (0, pad)).reshape(-1, 4)
        packed = (grouped << (2 * np.arange(4))).sum(axis=1).astype(np.uint8)
        return packed.tobytes()
    pad = (-len(flat)) % 2
    grouped = np.pad(flat, (0, pad)).reshape(-1, 2)
    packed = (grouped[:, 0] | (grouped[:, 1] << 4)).astype(np.uint8)
    return packed.tobytes()


def unpack_indices(data: bytes, count: int, bits: int) -> np.ndarray:
    raw = np.frombuffer(data, dtype=np.uint8)
    if bits == 2:
        idx = np.empty(count, dtype=np.int64)
        for shift in range(4):
            sel = np.arange(shift, count, 4)
            idx[sel] = (raw[sel // 4] >> (2 * shift)) & 0b11
        return idx
    idx = np.empty(count, dtype=np.int64)
    idx[0::2] = raw[: (count + 1) // 2] & 0xF
    if count > 1:
        idx[1::2] = raw[: count // 2] >> 4
    return idx


def layer_scales_and_indices(src: torch.Tensor, module: QuantizedLinear,
                             state: dict, prefix: str):
    scheme = module.scheme
    if scheme == "ternary":
        if module.learn_scale:
            alpha = torch.exp(state[f"{prefix}.log_alpha"].float())
        else:
            alpha = src.abs().mean(dim=1, keepdim=True).clamp_min(1e-8)
        idx = torch.clamp(torch.round(src / alpha), -1, 1) + 1
        return alpha, idx.numpy().astype(np.int64), 2, -1
    if scheme == "sym13":
        if module.learn_scale:
            alpha = torch.exp(state[f"{prefix}.log_alpha"].float())
        else:
            alpha = src.abs().mean(dim=1, keepdim=True).clamp_min(1e-8)
        # quantize_weight ile birebir ayni aritmetik sirasi (sinir yuvarlamasi).
        idx = torch.clamp(torch.round((src / alpha) * 3.0), -6, 6) + 6
        return alpha / 3.0, idx.numpy().astype(np.int64), 4, -6
    if scheme == "sym15":
        rms = src.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-8)
        step = rms * (2.5 / 7)
        idx = torch.clamp(torch.round(src / step), -7, 7) + 7
        return step, idx.numpy().astype(np.int64), 4, -7
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Ternary checkpoint paketleyici.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = ModelConfig(**payload["config"])
    from bozkurt.model.transformer import CausalTransformer

    model = CausalTransformer(config)
    state = payload["model"]
    arrays: dict[str, np.ndarray] = {}
    meta: dict = {}
    total_packed = 0
    total_bf16 = 0
    skipped: list[str] = []
    for name, module in model.named_modules():
        if not isinstance(module, QuantizedLinear):
            continue
        src_key = f"{name}.ema_weight" if f"{name}.ema_weight" in state else f"{name}.weight"
        src = state[src_key].float()
        packed = layer_scales_and_indices(src, module, state, name)
        if packed is None:
            skipped.append(f"{name} ({module.scheme})")
            continue
        scale, idx, bits, offset = packed
        data = pack_indices(idx, bits)
        key = name.replace(".", "__")
        arrays[key] = np.frombuffer(data, dtype=np.uint8).copy()
        arrays[key + "__scale"] = scale.numpy().astype(np.float32)
        meta[key] = {"scheme": module.scheme, "bits": bits, "offset": offset,
                     "shape": list(src.shape), "debias": bool(module.debias)}
        total_packed += len(data) + scale.numel() * 4
        total_bf16 += src.numel() * 2
        # dogrulama: geri acma, modulun kendi quantized_weight() ciktisi ile
        # birebir mi? (learn_scale dahil: src + log_alpha modulu yuklenip sorulur)
        restored_idx = unpack_indices(data, idx.size, bits).reshape(src.shape) + offset
        restored = torch.tensor(restored_idx, dtype=torch.float32) * scale
        with torch.no_grad():
            module.weight.data.copy_(src)
            if hasattr(module, "ema_weight"):
                module.ema_weight.copy_(src)
            if module.learn_scale and f"{name}.log_alpha" in state:
                module.log_alpha.copy_(state[f"{name}.log_alpha"].float())
            expected = module.quantized_weight().detach()
        err = float((restored - expected).abs().max())
        assert err < 1e-5, f"{name} geri acma hatasi {err}"
        if module.debias:
            # Debias katsayisi geri acilmis q'dan uretilemez; satir bazli saklanir.
            debias_c = (src - restored).mean(dim=1, keepdim=True).float()
            arrays[key + "__debias"] = debias_c.numpy().astype(np.float32)
    arrays["__meta__"] = np.array([json.dumps(meta)])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **arrays)
    print(f"paketlendi: {len(meta)} katman, {total_packed/1e6:.2f} MB "
          f"(bf16 karsiligi {total_bf16/1e6:.2f} MB) -> {args.output}")
    if skipped:
        print(f"atlanan semalar: {skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
