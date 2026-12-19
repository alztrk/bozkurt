"""Mantiksal subset gorunumleri: fiziksel kopya yerine manifest referansi.

data/subsets altindaki her subset dizini ayni havuzdan (ayni seed, ayni vocab
fingerprint) hash-tabanli secimle uretilir; manifest.json bunu kaydeder.
Ayni (pool_tokens, seed, vocab_fingerprint) grubundaki %100 kapsamli
dizinler icerik olarak esdegerdir; yalnizca biri fiziksel tutulur,
digerleri bu registry'de mantiksal ad olarak referanslanir.

Kullanim:
  python scripts/dataset_expansion/logical_subset.py --root D:\\...\\data\\subsets --list
  python scripts/dataset_expansion/logical_subset.py --root ... --plan
  python scripts/dataset_expansion/logical_subset.py --root ... --plan --write-registry data/subsets/logical_registry.json
  # Silme yalnizca acik --apply-delete + --keep ile; varsayilan yalniz plan.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path


def tree_bytes(root: Path) -> int:
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


def scan(root: Path) -> dict:
    entries = {}
    for manifest in sorted(root.glob("*/manifest.json")):
        try:
            m = json.loads(manifest.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        d = manifest.parent
        entries[d.name] = {
            "path": str(d),
            "pool_tokens": m.get("pool_tokens"),
            "unique_tokens": m.get("unique_tokens"),
            "holdout_tokens": m.get("holdout_tokens"),
            "unique_fraction_of_pool": m.get("unique_fraction_of_pool"),
            "seed": m.get("seed"),
            "vocab_fingerprint": m.get("vocab_fingerprint"),
            "recommended_epochs": m.get("recommended_epochs"),
            "bytes": tree_bytes(d),
        }
    return entries


def group_key(e: dict) -> tuple:
    return (e["pool_tokens"], e["seed"], e["vocab_fingerprint"])


def plan(entries: dict, keep: set[str]) -> dict:
    groups = defaultdict(list)
    for name, e in entries.items():
        if e["unique_fraction_of_pool"] == 1.0:
            groups[group_key(e)].append(name)
    redundant = []
    for key, names in groups.items():
        present = [n for n in sorted(names) if n in entries]
        canonical = next((n for n in keep if n in present), present[-1] if present else None)
        for n in present:
            if n != canonical:
                redundant.append({
                    "name": n, "canonical": canonical, "bytes": entries[n]["bytes"],
                    "reason": "ayni havuz+seed+vocab, %100 kapsam (manifest'e gore icerik esdeger)",
                })
    return {"groups": {str(k): v for k, v in groups.items()}, "redundant": redundant,
            "redundant_bytes": sum(r["bytes"] for r in redundant)}


def main() -> int:
    ap = argparse.ArgumentParser(description="Manifest tabanli mantiksal subset yonetimi")
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--keep", nargs="*", default=["1b"], help="kanonik tutulacak adlar")
    ap.add_argument("--write-registry", type=Path, default=None)
    ap.add_argument("--apply-delete", action="store_true",
                    help="fazlalik dizinleri sil (geri alinamaz; --plan cikti ile dogrula)")
    args = ap.parse_args()

    entries = scan(args.root)
    if args.list or not (args.plan or args.apply_delete):
        for n, e in entries.items():
            print(f"{n:12s} {e['bytes']/1e9:7.2f} GB  unique={e['unique_tokens']:,} "
                  f"pool={e['pool_tokens']:,} frac={e['unique_fraction_of_pool']} epochs={e['recommended_epochs']}")
    if args.plan or args.apply_delete:
        p = plan(entries, set(args.keep))
        print(json.dumps({k: p[k] for k in ("groups", "redundant_bytes")}, ensure_ascii=False, indent=1))
        for r in p["redundant"]:
            print(f"fazlalik: {r['name']:10s} -> kanonik {r['canonical']:10s} {r['bytes']/1e9:6.2f} GB")
        if args.write_registry:
            args.write_registry.parent.mkdir(parents=True, exist_ok=True)
            tmp = args.write_registry.with_suffix(".json.tmp")
            tmp.write_text(json.dumps({"entries": entries, "plan": p}, ensure_ascii=False, indent=1),
                           encoding="utf-8")
            tmp.replace(args.write_registry)
            print(f"registry yazildi: {args.write_registry}")
        if args.apply_delete:
            freed = 0
            for r in p["redundant"]:
                path = Path(entries[r["name"]]["path"])
                if path.resolve() == Path(entries[r["canonical"]]["path"]).resolve():
                    continue
                size = entries[r["name"]]["bytes"]
                shutil.rmtree(path)
                freed += size
                print(f"silindi: {path} ({size/1e9:.2f} GB)")
            print(f"toplam kazanilan: {freed/1e9:.2f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
