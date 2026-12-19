"""Metin içindeki aritmetik zincirlerini bağımsız doğrular.

Tam ifade zincirini bulur: "410 × 100 × 0.8 = 32800". Sayılar Fraction olarak
değerlendirilir (kayan nokta hatası yok); tolerans |fark| <= max(0,5, |beklenen|/100)
yuvarlama içindir. Bir kayıtta en az bir zincir varsa ve hepsi tutuyorsa 'pass';
tutan yoksa 'unchecked'. Birim dönüşümü hataları (J -> kWh) kapsam dışıdır
(ayrı raporlanır).

Kullanım:
  python scripts/dataset_expansion/verify_arith.py --input <text dir> [--clean-out <dir>]
"""

from __future__ import annotations

import argparse
import re
from fractions import Fraction
from pathlib import Path

NUM = r"-?\d+(?:[.,]\d+)?"
OP = r"×|x|\*|·|\+|−|-|/|÷"
CHAIN = re.compile(rf"(?<![\w.,])((?:{NUM})(?:\s*(?:{OP})\s*(?:{NUM}))+)\s*=\s*({NUM})(?![\d.,])")
NUM_RE = re.compile(NUM)
SAFE = re.compile(r"^[\d\s.+\-*/()]+$")
# Bilinen hata sinifi: joule -> kilovat-saat donusumu (1 kWh = 3.6e6 J)
UNIT_J_KWH = re.compile(rf"({NUM})\s*J\b\s*=\s*({NUM})\s*kWh")


def to_fraction(text: str) -> Fraction:
    return Fraction(text.replace(",", "."))


def evaluate(expr: str) -> Fraction | None:
    norm = (expr.replace("×", "*").replace("x", "*").replace("·", "*")
            .replace("÷", "/").replace("−", "-").replace(",", "."))
    if not SAFE.match(norm):
        return None
    # Sayilari Fraction('...') ile degistir: kayan nokta yok.
    subst = NUM_RE.sub(lambda m: f"Fraction('{m.group(0)}')", norm)
    try:
        return eval(subst, {"__builtins__": {}}, {"Fraction": Fraction})  # noqa: S307 - whitelisted
    except (ZeroDivisionError, SyntaxError, ValueError):
        return None


def split_records(text: str) -> list[str]:
    return [r for r in re.split(r"\n\s*\n", text) if r.strip()]


def verify_record(record: str) -> tuple[str, int, int]:
    checks = fails = 0
    for m in CHAIN.finditer(record):
        expected = evaluate(m.group(1))
        if expected is None:
            continue
        try:
            stated = to_fraction(m.group(2))
        except ValueError:
            continue
        checks += 1
        tol = max(Fraction(1, 2), abs(expected) / 100)
        if abs(expected - stated) > tol:
            fails += 1
    for m in UNIT_J_KWH.finditer(record):
        try:
            joules, stated = to_fraction(m.group(1)), to_fraction(m.group(2))
        except ValueError:
            continue
        checks += 1
        expected = joules / 3600000
        if abs(expected - stated) > max(Fraction(1, 2), abs(stated) / 100):
            fails += 1
    if checks == 0:
        return "unchecked", 0, 0
    return ("fail" if fails else "pass"), checks, fails


def main() -> int:
    ap = argparse.ArgumentParser(description="Aritmetik zincir doğrulayıcı")
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--clean-out", type=Path, default=None)
    args = ap.parse_args()

    stats = {"pass": 0, "fail": 0, "unchecked": 0}
    checks_total = fails_total = 0
    kept: list[str] = []
    fail_examples: list[str] = []
    for path in sorted(args.input.rglob("*.txt")):
        for record in split_records(path.read_text(encoding="utf-8", errors="replace")):
            verdict, checks, fails = verify_record(record)
            stats[verdict] += 1
            checks_total += checks
            fails_total += fails
            if verdict == "pass":
                kept.append(record)
            elif verdict == "fail" and len(fail_examples) < 5:
                fail_examples.append(record[:300].replace("\n", " | "))
    total = sum(stats.values())
    print(f"kayit: {total:,} | {stats} | dogrulanan zincir: {checks_total:,} | hatali: {fails_total:,}")
    for ex in fail_examples:
        print("HATA ORNEGI:", ex)
    if args.clean_out:
        args.clean_out.mkdir(parents=True, exist_ok=True)
        out = args.clean_out / "shard_00000.txt"
        out.write_text("\n\n".join(kept) + "\n", encoding="utf-8")
        print(f"temiz cikti: {out} ({len(kept):,} kayit)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
