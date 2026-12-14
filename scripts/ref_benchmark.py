"""Referans modellerle kalite karsilastirmasi.

Metrikler (tokenizer'dan bagimsiz):
- bits/byte: ayni holdout metinlerinde toplam NLL / toplam bayt.
- Uretim tekrar orani: ayni promptlarla greedy 40 token, 4-gram tekrari.

Kullanim:
    python scripts/ref_benchmark.py download   # HF modellerini indirir
    python scripts/ref_benchmark.py eval        # BPB + uretim probu
"""

import argparse
import gc
import json
import math
import sys
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

REF_MODELS = [
    ("smollm2-135m", "HuggingFaceTB/SmolLM2-135M"),
    ("smollm2-360m", "HuggingFaceTB/SmolLM2-360M"),
    ("pythia-160m", "EleutherAI/pythia-160m"),
    ("pythia-410m", "EleutherAI/pythia-410m"),
    ("gpt2", "openai-community/gpt2"),
]
OUR_MODELS = [
    ("bozkurt-v2", "checkpoints/bozkurt-50m-v2-bf16.pt"),
    ("bozkurt-v3", "checkpoints/bozkurt-50m-v3-bf16.pt"),
]
PROMPTS = [
    ("TR bilgi", "Türkiye'nin başkenti"),
    ("TR devam", "Ayşe sabah erkenden kalktı ve"),
    ("TR matematik", "2 + 2 ="),
    ("TR soru", "Python'da bir liste nasıl oluşturulur?"),
    ("EN bilgi", "The capital of France is"),
    ("EN devam", "Once upon a time, there was a young"),
    ("EN kod", "def fibonacci(n):"),
    ("EN matematik", "The chemical symbol for water is"),
]
GROUPS = [("tr", "general"), ("tr", "history"), ("en", "general"), ("en", "code")]

# (dogru, bozuk) minimal ciftleri: TR gramer testi (sahis/ek uyumu, unlu uyumu, hal ekleri, yazim)
GRAMMAR_PAIRS = [
    ("Ben dün okula gittim.", "Ben dün okula gitti."),
    ("Biz yarın sinemaya gideceğiz.", "Biz yarın sinemaya gideceksiniz."),
    ("Çocuklar parkta oynuyor.", "Çocuklar parkta oynuyorsun."),
    ("Kitaplarımı dün satın aldım.", "Kitaplarımı dün satın aldın."),
    ("Eve erken gidiyorum.", "Eve erken gidiyirum."),
    ("Okula otobüsle gittik.", "Okula otobüsla gittik."),
    ("Onun kitabını çok beğendim.", "Onun kitabıni çok beğendim."),
    ("Kitabı masanın üstüne koydum.", "Kitabı masanın üstünde koydum."),
    ("Yarın erken kalkacağım.", "Yarın erken kalkacağim."),
    ("Sen buraya neden geldin?", "Sen buraya neden geldi?"),
    ("Dün hava çok güzeldi.", "Dün hava çok güzeldin."),
    ("Kitapları rafa dizdi.", "Kitabları rafa dizdi."),
    ("Onlar bu filmi daha önce izlemişler.", "Onlar bu filmi daha önce izlemişim."),
    ("Yemekten sonra biraz yürüyüş yaptık.", "Yemekten sonra biraz yürüyüş yaptılar."),
    ("Bu soruyu kimse çözemedi.", "Bu soruyu kimse çözemedik."),
    ("Geldin mi, gelmedin mi?", "Geldinmi, gelmedinmi?"),
    ("Arabayı garaja park ettim.", "Arabayı garajı park ettim."),
    ("Öğretmen öğrencilere ödev verdi.", "Öğretmen öğrencilere ödev verdin."),
    ("Annem her akşam bize masal anlatır.", "Annem her akşam bize masal anlatırsın."),
    ("Benim arabam kırmızıdır.", "Benim arabam kırmızısiniz."),
    ("Onun arabası kırmızıdır.", "Onun arabası kırmızısin."),
    ("Sabah kahvaltıda çay içtim.", "Sabah kahvaltıda çay içtin."),
]


def _generated_pairs() -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    past = {
        "git": (["gittim", "gittin", "gitti", "gittik", "gittiniz", "gittiler"], "okula"),
        "gel": (["geldim", "geldin", "geldi", "geldik", "geldiniz", "geldiler"], "eve"),
        "al": (["aldım", "aldın", "aldı", "aldık", "aldınız", "aldılar"], "ekmeği"),
        "ver": (["verdim", "verdin", "verdi", "verdik", "verdiniz", "verdiler"], "mektubu"),
        "oku": (["okudum", "okudun", "okudu", "okuduk", "okudunuz", "okudular"], "kitabı"),
        "yaz": (["yazdım", "yazdın", "yazdı", "yazdık", "yazdınız", "yazdılar"], "mektubu"),
        "gör": (["gördüm", "gördün", "gördü", "gördük", "gördünüz", "gördüler"], "arkadaşı"),
        "yap": (["yaptım", "yaptın", "yaptı", "yaptık", "yaptınız", "yaptılar"], "ödevini"),
    }
    for forms, ctx in past.values():
        pairs.append((f"Ben dün {ctx} {forms[0]}.", f"Ben dün {ctx} {forms[2]}."))
        pairs.append((f"Biz dün {ctx} {forms[3]}.", f"Biz dün {ctx} {forms[4]}."))
    present = {
        "gel": (["geliyorum", "geliyorsun", "geliyor", "geliyoruz", "geliyorsunuz", "geliyorlar"], "eve"),
        "git": (["gidiyorum", "gidiyorsun", "gidiyor", "gidiyoruz", "gidiyorsunuz", "gidiyorlar"], "okula"),
        "oku": (["okuyorum", "okuyorsun", "okuyor", "okuyoruz", "okuyorsunuz", "okuyorlar"], "kitabı"),
        "ye": (["yiyorum", "yiyorsun", "yiyor", "yiyoruz", "yiyorsunuz", "yiyorlar"], "yemeği"),
        "iç": (["içiyorum", "içiyorsun", "içiyor", "içiyoruz", "içiyorsunuz", "içiyorlar"], "çayı"),
    }
    for forms, ctx in present.values():
        pairs.append((f"Sen şu anda {ctx} {forms[1]}.", f"Sen şu anda {ctx} {forms[0]}."))
        pairs.append((f"Biz şu anda {ctx} {forms[3]}.", f"Biz şu anda {ctx} {forms[2]}."))
    future = {
        "gel": (["geleceğim", "geleceksin", "gelecek", "geleceğiz", "geleceksiniz", "gelecekler"], "eve"),
        "git": (["gideceğim", "gideceksin", "gidecek", "gideceğiz", "gideceksiniz", "gidecekler"], "okula"),
        "oku": (["okuyacağım", "okuyacaksın", "okuyacak", "okuyacağız", "okuyacaksınız", "okuyacaklar"], "kitabı"),
        "al": (["alacağım", "alacaksın", "alacak", "alacağız", "alacaksınız", "alacaklar"], "ekmeği"),
        "yaz": (["yazacağım", "yazacaksın", "yazacak", "yazacağız", "yazacaksınız", "yazacaklar"], "mektubu"),
    }
    for forms, ctx in future.values():
        pairs.append((f"Ben yarın {ctx} {forms[0]}.", f"Ben yarın {ctx} {forms[2]}."))
        pairs.append((f"Siz yarın {ctx} {forms[4]}.", f"Siz yarın {ctx} {forms[3]}."))
    neg_past = {
        "gel": (["gelmedim", "gelmedin", "gelmedi", "gelmedik", "gelmediniz", "gelmediler"], "eve"),
        "oku": (["okumadım", "okumadın", "okumadı", "okumadık", "okumadınız", "okumadılar"], "kitabı"),
    }
    for forms, ctx in neg_past.values():
        pairs.append((f"Ben dün {ctx} {forms[0]}.", f"Ben dün {ctx} {forms[1]}."))
        pairs.append((f"Biz dün {ctx} {forms[3]}.", f"Biz dün {ctx} {forms[4]}."))
    evidential = {
        "gel": (["gelmişim", "gelmişsin", "gelmiş", "gelmişiz", "gelmişsiniz", "gelmişler"], "eve"),
        "yap": (["yapmışım", "yapmışsın", "yapmış", "yapmışız", "yapmışsınız", "yapmışlar"], "ödevini"),
    }
    for forms, ctx in evidential.values():
        pairs.append((f"Sen {ctx} {forms[1]}.", f"Sen {ctx} {forms[0]}."))
        pairs.append((f"Biz {ctx} {forms[3]}.", f"Biz {ctx} {forms[2]}."))
    aorist = {
        "yaz": (["yazarım", "yazarsın", "yazar", "yazarız", "yazarsınız", "yazarlar"], "her gün mektup"),
        "oku": (["okurum", "okursun", "okur", "okuruz", "okursunuz", "okurlar"], "her akşam kitap"),
        "gel": (["gelirim", "gelirsin", "gelir", "geliriz", "gelirsiniz", "gelirler"], "her sabah erken"),
    }
    for forms, ctx in aorist.values():
        pairs.append((f"Sen {ctx} {forms[1]}.", f"Sen {ctx} {forms[0]}."))
        pairs.append((f"Biz {ctx} {forms[3]}.", f"Biz {ctx} {forms[4]}."))
    explicit = [
        ("Kitabı arabayla eve götürdüm.", "Kitabı arabale eve götürdüm."),
        ("Okula trenle gittik.", "Okula trenla gittik."),
        ("Şehir merkezine otobüsle ulaştık.", "Şehir merkezine otobüsla ulaştık."),
        ("Mektubu kalemle yazdım.", "Mektubu kalemla yazdım."),
        ("Çocuk evde uyuyor.", "Çocuk evda uyuyor."),
        ("Kitap masada duruyor.", "Kitap masade duruyor."),
        ("Çocuklar bahçede oynuyor.", "Çocuklar bahçda oynuyor."),
        ("Araba sokakta park halinde.", "Araba sokakte park halinde."),
        ("Okuldan erken çıktım.", "Okulden erken çıktım."),
        ("Bahçeden eve girdim.", "Bahçdan eve girdim."),
        ("İşten akşam döndüm.", "İştan akşam döndüm."),
        ("Evler çok güzeldi.", "Evlar çok güzeldi."),
        ("Arabalar yolda kaldı.", "Arabaler yolda kaldı."),
        ("Çocuklar bahçede oynuyor.", "Çocukler bahçede oynuyor."),
        ("Kitabımı dün kaybettim.", "Kitabimi dün kaybettim."),
        ("O arabasını yeni aldı.", "O arabasini yeni aldı."),
        ("Gözlüğümü masada unuttum.", "Gözlüğümi masada unuttum."),
        ("Evini çok beğendim.", "Evinı çok beğendim."),
        ("Yarın okula erken gideceğim.", "Yarın okulu erken gideceğim."),
        ("Akşam eve döneceğim.", "Akşam evi döneceğim."),
        ("Kitabı kutunun içine koydum.", "Kitabı kutunun içinde koydum."),
        ("Arabayı evin yanına park ettik.", "Arabayı evin yanında park ettik."),
        ("Her gün bir mektup yazarım.", "Her gün bir mektup yazirim."),
        ("Her akşam kitap okurum.", "Her akşam kitap okurim."),
        ("Benim arabam çok hızlı.", "Benim araban çok hızlı."),
        ("Senin araban çok hızlı.", "Senin arabam çok hızlı."),
        ("Bizim arabamız çok hızlı.", "Bizim arabası çok hızlı."),
        ("Sizin arabanız çok hızlı.", "Sizin arabamız çok hızlı."),
        ("Benim kitabım masada.", "Benim kitabın masada."),
        ("Ben bir öğretmenim.", "Ben bir öğretmensin."),
        ("Sen bir öğretmensin.", "Sen bir öğretmenim."),
        ("Biz öğrenciyiz.", "Biz öğrencisiniz."),
        ("O bir doktordur.", "O bir doktorsun."),
        ("Yarın geliyor musun?", "Yarın geliyor misin?"),
        ("Okula mı gidiyorsun?", "Okulamı gidiyorsun?"),
        ("Kitabı okudun mu?", "Kitabı okudunmu?"),
    ]
    pairs.extend(explicit)
    return pairs


GRAMMAR_PAIRS = list(dict.fromkeys(GRAMMAR_PAIRS + _generated_pairs()))


def download_only() -> int:
    from huggingface_hub import snapshot_download

    for name, repo in REF_MODELS:
        print(f"indiriliyor: {name} ({repo})", flush=True)
        path = snapshot_download(repo_id=repo)
        print(f"  -> {path}", flush=True)
    return 0


def holdout_texts(max_docs_per_group: int = 12, max_chars: int = 1800) -> dict:
    from bozkurt.dataset import BOS_ID, EOS_ID, Vocab, load_shards
    from bozkurt.sample import decode_text

    vocab = Vocab.load(ROOT / "data" / "tokenizer_16k_v2.vocab")
    texts: dict[tuple[str, str], list[str]] = {}
    for lang, cat in GROUPS:
        directory = ROOT / "data" / "subsets" / "holdout" / lang / cat
        docs: list[str] = []
        for shard in load_shards(directory)[:2]:
            for start, end in shard.document_spans():
                toks = [int(t) for t in shard.tokens[start:end]
                        if int(t) not in (BOS_ID, EOS_ID)]
                if len(toks) < 40:
                    continue
                text = decode_text(vocab.decode_bytes(toks))[:max_chars].strip()
                if len(text) >= 200:
                    docs.append(text)
                if len(docs) >= max_docs_per_group:
                    break
            shard.close()
            if len(docs) >= max_docs_per_group:
                break
        texts[(lang, cat)] = docs
        print(f"metin: {lang}/{cat} {len(docs)} dokuman", flush=True)
    return texts


def nll_sum(logits: torch.Tensor, ids: torch.Tensor) -> float:
    return float(cross_entropy(
        logits[0, :-1].float(), ids[0, 1:], reduction="sum").item())


def repeat_metrics(gen_ids: list[int]) -> dict:
    if not gen_ids:
        return {"distinct1": 0.0, "repeat4": 0.0}
    distinct1 = len(set(gen_ids)) / len(gen_ids)
    grams = [tuple(gen_ids[i:i + 4]) for i in range(len(gen_ids) - 3)]
    repeat4 = 1.0 - len(set(grams)) / len(grams) if grams else 0.0
    return {"distinct1": round(distinct1, 3), "repeat4": round(repeat4, 3)}


def ref_mean_nll(model, tok, text: str, device) -> float:
    ids = tok(text, return_tensors="pt")["input_ids"].to(device)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=ids).logits
    return nll_sum(logits, ids) / (ids.shape[1] - 1)


def ours_mean_nll(model, vocab, text: str, device) -> float:
    from bozkurt.dataset import BOS_ID

    ids = torch.tensor([[BOS_ID, *vocab.encode(text)]],
                         dtype=torch.long, device=device)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(ids)
    return nll_sum(logits, ids) / (ids.shape[1] - 1)


def grammar_accuracy(score) -> dict:
    correct = 0
    details = []
    for good, bad in GRAMMAR_PAIRS:
        g, b = score(good), score(bad)
        ok = g < b
        correct += int(ok)
        details.append({"good": good, "bad": bad,
                        "nll_good": round(g, 3), "nll_bad": round(b, 3), "ok": ok})
    return {"accuracy": round(correct / len(GRAMMAR_PAIRS), 3),
            "correct": correct, "total": len(GRAMMAR_PAIRS), "details": details}


def load_ref(repo: str, device: torch.device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(repo)
    try:
        model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.bfloat16)
    return model.to(device).eval(), tok


def eval_ref(name: str, repo: str, texts: dict, device) -> dict:
    model, tok = load_ref(repo, device)
    result: dict = {"model": name, "repo": repo, "bpb": {}, "generation": {}}
    for (lang, cat), docs in texts.items():
        nats = 0.0
        nbytes = 0
        for text in docs:
            enc = tok(text, return_tensors="pt", truncation=True, max_length=1024)
            ids = enc["input_ids"].to(device)
            if ids.shape[1] < 2:
                continue
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=ids).logits
            nats += nll_sum(logits, ids)
            nbytes += len(text.encode("utf-8"))
        result["bpb"][f"{lang}/{cat}"] = round(nats / math.log(2) / max(nbytes, 1), 4)
    for label, prompt in PROMPTS:
        enc = tok(prompt, return_tensors="pt")
        ids = enc["input_ids"].to(device)
        if tok.bos_token_id is not None and tok.bos_token_id != tok.eos_token_id:
            ids = torch.cat([torch.full((1, 1), tok.bos_token_id, device=device), ids], dim=1)
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=40, do_sample=False,
                                 pad_token_id=tok.eos_token_id or 0)
        gen = out[0, ids.shape[1]:].tolist()
        result["generation"][label] = {
            "text": tok.decode(out[0].tolist(), skip_special_tokens=True)[:300],
            **repeat_metrics(gen),
        }
    result["grammar"] = grammar_accuracy(
        lambda t: ref_mean_nll(model, tok, t, device))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return result


def eval_ours(name: str, ckpt: str, texts: dict, device) -> dict:
    from bozkurt.dataset import BOS_ID, Vocab
    from bozkurt.evaluate import load_model
    from bozkurt.sample import decode_text

    vocab = Vocab.load(ROOT / "data" / "tokenizer_16k_v2.vocab")
    model, _ = load_model(ROOT / ckpt, device)
    model.eval()
    result: dict = {"model": name, "bpb": {}, "generation": {}}
    for (lang, cat), docs in texts.items():
        nats = 0.0
        nbytes = 0
        for text in docs:
            ids = torch.tensor([[BOS_ID, *vocab.encode(text)]],
                                 dtype=torch.long, device=device)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(ids)
            nats += nll_sum(logits, ids)
            nbytes += len(text.encode("utf-8"))
        result["bpb"][f"{lang}/{cat}"] = round(nats / math.log(2) / max(nbytes, 1), 4)
    for label, prompt in PROMPTS:
        ids = torch.tensor([[BOS_ID, *vocab.encode(prompt)]],
                             dtype=torch.long, device=device)
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=40, temperature=0.0)
        gen = out[0, ids.shape[1]:].tolist()
        result["generation"][label] = {
            "text": decode_text(vocab.decode_bytes(out[0].tolist()))[:300],
            **repeat_metrics(gen),
        }
    result["grammar"] = grammar_accuracy(
        lambda t: ours_mean_nll(model, vocab, t, device))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Referans model benchmarki.")
    parser.add_argument("mode", choices=("download", "eval"))
    args = parser.parse_args()
    if args.mode == "download":
        return download_only()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    texts = holdout_texts()
    results = []
    for name, ckpt in OUR_MODELS:
        print(f"=== {name} ===", flush=True)
        res = eval_ours(name, ckpt, texts, device)
        results.append(res)
        print(json.dumps(res["bpb"], ensure_ascii=False), flush=True)
    for name, repo in REF_MODELS:
        print(f"=== {name} ===", flush=True)
        res = eval_ref(name, repo, texts, device)
        results.append(res)
        print(json.dumps(res["bpb"], ensure_ascii=False), flush=True)

    out_path = ROOT / "data" / "notes" / "ref-benchmark.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=1),
                        encoding="utf-8")
    print(f"sonuclar: {out_path}", flush=True)
    print("\n--- bits/byte (dusuk iyi) ---")
    header = "model".ljust(16) + "".join(f"{l}/{c}".ljust(14) for l, c in texts)
    print(header)
    for res in results:
        row = res["model"].ljust(16)
        row += "".join(str(res["bpb"].get(f"{l}/{c}", "-")).ljust(14) for l, c in texts)
        print(row)
    print(f"\n--- TR gramer dogrulugu ({len(GRAMMAR_PAIRS)} cift) ---")
    for res in results:
        g = res.get("grammar", {})
        print(res["model"].ljust(16), f"{g.get('correct', '-')}/{g.get('total', '-')}",
              f"({g.get('accuracy', '-')})")
    print("\n--- tekrar4 (dusuk iyi) ---")
    for res in results:
        vals = [str(res["generation"][label]["repeat4"]) for label, _ in PROMPTS]
        print(res["model"].ljust(16), " ".join(vals))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
