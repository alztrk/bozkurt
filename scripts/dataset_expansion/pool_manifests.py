"""Havuz manifestleri: pretraining, midtraining, SFT, RLVR ve MoE uzmanlari.

Fiziksel kopya URETMEZ. Her havuz, mevcut mantiksal kaynaklara (ana corpus
final indeksi + staging keep-list) referans verir; token sayilari olculmus
manifestlerden toplanir.

Kullanim:
  python scripts/dataset_expansion/pool_manifests.py \
      --out-dir data/pools
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

MATH = re.compile(r"finemath|openwebmath", re.I)
CODE = re.compile(r"en_code", re.I)
WEB_TR = re.compile(r"tr_web", re.I)
SCIENCE = re.compile(r"openstax", re.I)
INSTRUCT = re.compile(r"synth|tr_zlm", re.I)


def merged(counters: list[dict[str, int]]) -> dict[str, int]:
    out: dict[str, int] = defaultdict(int)
    for counter in counters:
        for key, value in counter.items():
            out[key] += value
    return dict(sorted(out.items()))


def main() -> int:
    ap = argparse.ArgumentParser(description="Mantiksal havuz manifestleri (kopyasiz)")
    ap.add_argument(
        "--final-index",
        type=Path,
        default=ROOT / "data" / "v6_index" / "final_index_manifest.json",
    )
    ap.add_argument(
        "--staging-manifest",
        type=Path,
        default=ROOT / "data" / "v6_index" / "staging_keep" / "staging_keep_manifest.json",
    )
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "pools")
    args = ap.parse_args()

    final = json.loads(args.final_index.read_text(encoding="utf-8"))
    staging = json.loads(args.staging_manifest.read_text(encoding="utf-8"))
    fingerprint = final["tokenizer"]["fingerprint"]

    # --- Kaynak birimleri -------------------------------------------------
    # unit = {"id", "kind", "tokens", "docs", "by_lang", "by_category", "selection"}
    units: dict[str, dict] = {}

    main = final["main"]
    main_by_lc = main["by_lang_category_train"]
    main_docs_lc = main.get("docs_by_lang_category_train", {})
    for cat, tokens in main["by_category_train"].items():
        by_lang = {
            k.split("/", 1)[0]: v
            for k, v in main_by_lc.items()
            if k.split("/", 1)[1] == cat
        }
        docs = sum(v for k, v in main_docs_lc.items() if k.split("/", 1)[1] == cat)
        units[f"main:{cat}"] = {
            "id": f"main:{cat}",
            "kind": "main_index",
            "selection": f"data/tokenized_v6 {cat} (exact-dedup + holdout + benchmark dislanmis)",
            "tokens": int(tokens),
            "docs": int(docs),
            "by_lang": dict(sorted(by_lang.items())),
            "by_category": {cat: int(tokens)},
        }

    coll_lang: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    coll_cat: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    coll_docs: dict[str, int] = defaultdict(int)
    coll_tokens: dict[str, int] = defaultdict(int)

    def collection_of(row: dict) -> str:
        # Tek kok (dataset_expansion) altinda koleksiyon adi rel yolun ilk parcasidir.
        root = Path(row["root"])
        rel = str(row["path"])
        if root.name == "dataset_expansion" and "/" in rel:
            return rel.split("/", 1)[0]
        return root.name

    for row in staging["files"]:
        if int(row["kept"]) == 0:
            continue
        collection = collection_of(row)
        coll_lang[collection][row["lang"]] += int(row["kept_tokens"])
        coll_cat[collection][row["category"]] += int(row["kept_tokens"])
        coll_docs[collection] += int(row["kept"])
        coll_tokens[collection] += int(row["kept_tokens"])
    def semantic_category(collection: str) -> str:
        if MATH.search(collection):
            return "math"
        if CODE.search(collection):
            return "code"
        if WEB_TR.search(collection):
            return "web"
        if SCIENCE.search(collection):
            return "science"
        if INSTRUCT.search(collection):
            return "instruction"
        return "other"

    for collection, tokens in sorted(coll_tokens.items()):
        if tokens == 0:
            continue
        units[f"staging:{collection}"] = {
            "id": f"staging:{collection}",
            "kind": "staging_keep",
            "selection": f"data/dataset_expansion/{collection} keep-list (holdout/ana/staging kopyalari disinda)",
            "tokens": int(tokens),
            "docs": int(coll_docs.get(collection, 0)),
            "by_lang": dict(sorted(coll_lang.get(collection, {}).items())),
            "by_category": {
                semantic_category(collection): sum(coll_cat.get(collection, {}).values())
            },
            "path_category_tokens": dict(sorted(coll_cat.get(collection, {}).items())),
        }

    def sum_units(ids: list[str]) -> dict:
        chosen = [units[i] for i in ids if i in units]
        return {
            "tokens": sum(u["tokens"] for u in chosen),
            "docs": sum(u["docs"] for u in chosen),
            "by_lang": merged([u["by_lang"] for u in chosen]),
            "by_category": merged([u["by_category"] for u in chosen]),
            "sources": [
                {"id": u["id"], "kind": u["kind"], "tokens": u["tokens"], "selection": u["selection"]}
                for u in chosen
            ],
        }

    all_ids = sorted(units)
    math_ids = [i for i in all_ids if i.startswith("main:math") or (
        i.startswith("staging:") and MATH.search(i)
    )]
    code_ids = [i for i in all_ids if i.startswith("main:code") or (
        i.startswith("staging:") and CODE.search(i)
    )]
    web_ids = [i for i in all_ids if i.startswith("main:general") or (
        i.startswith("staging:") and WEB_TR.search(i)
    )]
    mid_ids = [i for i in all_ids if i not in web_ids]
    sft_ids = [
        i for i in all_ids
        if i.startswith("staging:")
        and (INSTRUCT.search(i) or SCIENCE.search(i) or CODE.search(i))
    ]
    rlvr_ids = [i for i in all_ids if i.startswith("main:math") or (
        i.startswith("staging:") and MATH.search(i)
    )]

    def pool(name: str, ids: list[str], quality: str, note: str) -> dict:
        data = sum_units(ids)
        return {
            "schema": "bozkurt.pool/1",
            "pool": name,
            "physical_copy": False,
            "tokenizer_fingerprint": fingerprint,
            "tokens": data["tokens"],
            "docs": data["docs"],
            "by_lang": data["by_lang"],
            "by_category": data["by_category"],
            "sources": data["sources"],
            "quality_note": quality,
            "note": note,
        }

    pretraining = pool(
        "pretraining",
        all_ids,
        "Exact-dedup, holdout ve benchmark dislanmis ana corpus + staging keep-list. "
        "Near-duplicate ve ogrenilmis kalite skoru bu manifestte yok.",
        "Genis on-egitim havuzu; tum mantiksal birimler.",
    )
    midtraining = pool(
        "midtraining",
        mid_ids,
        "Sezgisel secim: genel web (main general + tr_web) haric. Olculmus kalite skoru degil.",
        "Matematik/bilim/kod/tarih-kultur agirlikli ara asama havuzu.",
    )
    sft = pool(
        "sft",
        sft_ids,
        "Aday havuz: ders kitabi, sentetik ve kod koleksiyonlari. Talimat/sohbet bicimi ayri islenmeli.",
        "Sohbet sablonu ve cevap dogrulamasi bu manifestte yok.",
    )
    rlvr = pool(
        "rlvr",
        rlvr_ids,
        "Aday havuz: matematik metinleri. Dogrulanabilir soru-cevap ciftleri henuz ayiklanmadi.",
        "RLVR icin odul dogrulayicisi gerektirir; burada yalniz kaynak havuzu tanimli.",
    )

    # --- MoE uzmanlari: birimleri tam bolen atama -------------------------
    def expert_of(unit_id: str) -> str:
        if unit_id.startswith("main:"):
            cat = unit_id.split(":", 1)[1]
            return {
                "math": "math",
                "code": "code",
                "history": "language_history",
                "culture": "language_history",
                "general": "general_web",
            }.get(cat, "general_web")
        collection = unit_id.split(":", 1)[1]
        if MATH.search(collection):
            return "math"
        if CODE.search(collection):
            return "code"
        if WEB_TR.search(collection):
            return "language_history"
        if SCIENCE.search(collection) or INSTRUCT.search(collection):
            return "science_instruction"
        return "science_instruction"

    expert_ids: dict[str, list[str]] = defaultdict(list)
    for unit_id in all_ids:
        expert_ids[expert_of(unit_id)].append(unit_id)

    expert_names = ["math", "code", "language_history", "science_instruction", "general_web"]
    expert_quality = {
        "math": "Matematik agirlikli: ana math + finemath/openwebmath keep-list. Seviye etiketi yok.",
        "code": "Kod agirlikli: ana code + en_code_csn keep-list. Dil/etiket dengesi ayrica olculmeli.",
        "language_history": "Tarih/kultur + TR web: ana history/culture + tr_web keep-list.",
        "science_instruction": "Bilim/talimat: openstax + synth + tr_zlm ve kalan staging koleksiyonlari.",
        "general_web": "Genel web: ana corpus general kategorisi.",
    }
    experts = []
    for name in expert_names:
        data = sum_units(expert_ids.get(name, []))
        experts.append({
            "name": name,
            "tokens": data["tokens"],
            "docs": data["docs"],
            "share_of_pool": round(data["tokens"] / max(1, pretraining["tokens"]), 6),
            "by_lang": data["by_lang"],
            "category_overlap": data["by_category"],
            "quality_note": expert_quality[name],
            "sources": data["sources"],
        })

    # Bolusum kaniti: uzman birimleri ayrik ve birlesimleri tum havuz.
    assigned: dict[str, str] = {}
    overlap = []
    for name in expert_names:
        for unit_id in expert_ids.get(name, []):
            if unit_id in assigned:
                overlap.append([unit_id, assigned[unit_id], name])
            assigned[unit_id] = name
    uncovered = [u for u in all_ids if u not in assigned]
    moe = {
        "schema": "bozkurt.moe_experts/1",
        "physical_copy": False,
        "tokenizer_fingerprint": fingerprint,
        "expert_count": len(experts),
        "experts": experts,
        "partition_check": {
            "assigned_units": len(assigned),
            "total_units": len(all_ids),
            "uncovered": uncovered,
            "overlap": overlap,
            "sum_expert_tokens": sum(e["tokens"] for e in experts),
            "pool_tokens": pretraining["tokens"],
            "ok": not uncovered and not overlap
            and sum(e["tokens"] for e in experts) == pretraining["tokens"],
        },
        "note": "Uzmanlar havuzu tam boler; kategori ortusmesi her uzmanin kendi bilesimidir, uzmanlar arasi kesisim yoktur.",
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "pretraining.json": pretraining,
        "midtraining.json": midtraining,
        "sft.json": sft,
        "rlvr.json": rlvr,
        "moe_experts.json": moe,
    }
    for name, payload in outputs.items():
        path = args.out_dir / name
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(path)

    summary = {
        "schema": "bozkurt.pool_summary/1",
        "physical_copy": False,
        "tokenizer_fingerprint": fingerprint,
        "pools": {
            name.removesuffix(".json"): {
                "tokens": payload.get("tokens"),
                "docs": payload.get("docs"),
                "by_lang": payload.get("by_lang"),
                "by_category": payload.get("by_category"),
            }
            for name, payload in outputs.items()
            if name != "moe_experts.json"
        },
        "moe_experts": {
            e["name"]: {"tokens": e["tokens"], "share_of_pool": e["share_of_pool"]}
            for e in experts
        },
        "partition_ok": moe["partition_check"]["ok"],
        "quality_note": "Havuzlar mantiksal referanstir; kalite notlari sezgisel ve olculmemis sinyallerdir.",
    }
    (args.out_dir / "pool_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    print(f"pretraining      : {pretraining['tokens']:,} token")
    print(f"midtraining      : {midtraining['tokens']:,} token")
    print(f"sft (aday)       : {sft['tokens']:,} token")
    print(f"rlvr (aday)      : {rlvr['tokens']:,} token")
    for e in experts:
        print(f"  moe {e['name']:20s} {e['tokens']:>14,} token ({e['share_of_pool']:.3%})")
    print(f"MoE bolusum ok   : {moe['partition_check']['ok']}")
    print(f"cikti            : {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
