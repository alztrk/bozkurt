"""Colab A100: tam kosu metriklerinden pencere ortalamali loss egrisi."""

import json
from collections import defaultdict
from pathlib import Path

METRICS = Path("/content/checkpoints/bozkurt-50m.metrics.jsonl")
BUCKET = 250


def main() -> int:
    buckets: dict[int, list[float]] = defaultdict(list)
    validations = []
    last_step = 0
    for line in METRICS.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if rec.get("event") == "train":
            buckets[rec["step"] // BUCKET].append(rec["loss"])
            last_step = rec["step"]
        elif rec.get("event") == "validation":
            validations.append((rec["step"], rec["validation_loss"]))
    print(f"son adim: {last_step}")
    for key in sorted(buckets):
        vals = buckets[key]
        print(f"adim {key*BUCKET:>6}-{(key+1)*BUCKET:>6}: ort_loss={sum(vals)/len(vals):.3f} "
              f"min={min(vals):.3f} max={max(vals):.3f} n={len(vals)}")
    print("--- validation ---")
    for step, loss in validations:
        print(f"adim {step:>6}: validation_loss={loss:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
