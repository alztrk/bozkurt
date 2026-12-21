"""Egitim metriklerini rapor icin ozetler.

Kullanim:
    python scripts/colab_train/summarize_metrics.py <metrics.jsonl>
"""
import json
import sys


def main() -> int:
    path = sys.argv[1]
    recs = []
    for line in open(path, errors="replace"):
        try:
            recs.append(json.loads(line))
        except Exception:
            continue

    train = [r for r in recs if r.get("event") == "train"]
    val = [r for r in recs if r.get("event") == "validation_mean"]
    nonfinite = [r for r in recs if "nonfinite" in str(r.get("event"))]
    ckpts = [r for r in recs if str(r.get("event", "")).startswith("checkpoint")]

    speeds = [r["tokens_per_second"] for r in train if r.get("tokens_per_second")]
    speeds = speeds[2:]  # compile isinmasi haric
    grad = [r["gradient_norm_pre_clip"] for r in train if r.get("gradient_norm_pre_clip")]
    wait = [r.get("data_wait_fraction", 0) for r in train]
    vram = [r.get("peak_vram_gib") or 0 for r in train]

    summary = {
        "kayit": len(recs),
        "son_adim": train[-1]["step"] if train else None,
        "islenen_token": train[-1]["tokens_processed"] if train else None,
        "tok_s_ortalama": round(sum(speeds) / len(speeds), 1) if speeds else None,
        "tok_s_son": round(speeds[-1], 1) if speeds else None,
        "grad_norm_ort": round(sum(grad) / len(grad), 3) if grad else None,
        "grad_norm_maks": round(max(grad), 3) if grad else None,
        "veri_bekleme_yuzde": round(100 * sum(wait) / len(wait), 2) if wait else None,
        "vram_tepe_gib": round(max(vram), 2) if vram else None,
        "nonfinite_olay": len(nonfinite),
        "checkpoint_olay": len(ckpts),
        "ilk_val": round(val[0]["validation_loss"], 4) if val else None,
        "son_val": round(val[-1]["validation_loss"], 4) if val else None,
        "val_egrisi": [round(r["validation_loss"], 4) for r in val[::max(1, len(val) // 10)]],
        "son_kayip": round(train[-1]["loss"], 4) if train else None,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
