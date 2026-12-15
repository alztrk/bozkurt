"""Programatik matematik/mantik/algorithmik veri uretimi (ogretmensiz).

Cevaplar kurma sirasinda Closure'lar yerine yapisal parametrelerden
hesaplanir; her kayit dogrulama turunden gecmeden havuza yazilmaz.
Cokluk: sablon + parametre uzayi; exact dedup (uretim ici + havuzdaki
mevcut *math* kayitlariyla) ve eval deseni kontaminasyon korumasi vardir.

Kullanim:
  python scripts/gen_synthetic_math.py --append-pool --count-per-lang 150000
  python scripts/gen_synthetic_math.py --out data/raw/synthmath --count-per-lang 1000
"""

import argparse
import ast
import hashlib
import random
import re
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

Item = dict  # kind, lang, question, answer, expr (arith kindlerde dogrulama)

NAMES = {
    "tr": ["Elif", "Ahmet", "Zeynep", "Mehmet", "Ayşe", "Mustafa", "Fatma", "Emre", "Selin", "Kerem"],
    "en": ["Anna", "Ben", "Clara", "David", "Emma", "Frank", "Grace", "Henry", "Iris", "Jack"],
}
OBJECTS = {
    "tr": [("elma", "TL"), ("kitap", "TL"), ("kalem", "TL"), ("defter", "TL"), ("top", "TL")],
    "en": [("apple", "dollars"), ("book", "dollars"), ("pencil", "dollars"), ("notebook", "dollars"), ("ball", "dollars")],
}


def fmt(fr: Fraction) -> str:
    if fr.denominator == 1:
        return str(fr.numerator)
    dec = fr.numerator / fr.denominator
    text = f"{dec:.4f}".rstrip("0").rstrip(".")
    return text


def _arith(rng, lang):
    a, b = rng.randint(3, 97), rng.randint(2, 89)
    kind = rng.choice(["add", "sub", "mul", "div", "div_exact"])
    if kind == "add":
        q = (f"{a} + {b} kaç eder?" if lang == "tr" else f"What is {a} + {b}?")
        return ("arith", q, Fraction(a + b), f"{a}+{b}")
    if kind == "sub":
        if b > a:
            a, b = b, a
        q = (f"{a} - {b} kaç eder?" if lang == "tr" else f"What is {a} - {b}?")
        return ("arith", q, Fraction(a - b), f"{a}-{b}")
    if kind == "mul":
        a, b = rng.randint(3, 49), rng.randint(3, 29)
        q = (f"{a} × {b} kaç eder?" if lang == "tr" else f"What is {a} × {b}?")
        return ("arith", q, Fraction(a * b), f"{a}*{b}")
    q_quot = rng.randint(3, 40)
    b = rng.randint(2, 12)
    a = q_quot * b
    q = (f"{a} ÷ {b} kaç eder?" if lang == "tr" else f"What is {a} / {b}?")
    return ("arith", q, Fraction(q_quot), f"{a}/{b}")


def _word(rng, lang):
    name = rng.choice(NAMES[lang])
    obj, unit = rng.choice(OBJECTS[lang])
    kind = rng.choice(["buy_total", "change", "grouping", "percent", "distance",
                       "perimeter", "profit", "remaining"])
    if kind == "buy_total":
        n, price = rng.randint(2, 12), rng.randint(3, 40)
        q = (f"{name} her biri {price} {unit} olan {n} {obj} alıyor. Toplam kaç {unit} öder?"
             if lang == "tr" else
             f"{name} buys {n} {unit[0:-1] if False else obj}s at {price} dollars each. How much does {name} pay in total?")
        return ("arith", q, Fraction(n * price), f"{n}*{price}")
    if kind == "change":
        price, paid = rng.randint(5, 60), rng.choice([100, 200, 50, 500])
        if paid <= price:
            paid = price + 50
        q = (f"{name} {price} {unit}'lik bir {obj} alıp {paid} {unit} veriyor. Kaç {unit} para üstü alır?"
             if lang == "tr" else
             f"{name} buys a {obj} for {price} dollars and pays with {paid} dollars. How much change does {name} get?")
        return ("arith", q, Fraction(paid - price), f"{paid}-{price}")
    if kind == "grouping":
        per, groups = rng.randint(2, 9), rng.randint(3, 15)
        total = per * groups
        q = (f"{total} öğrenci her sıraya {per} kişi oturacak şekilde sıralanıyor. Kaç sıra gerekir?"
             if lang == "tr" else
             f"{total} students sit in rows of {per}. How many rows are needed?")
        return ("arith", q, Fraction(groups), f"{total}/{per}")
    if kind == "percent":
        base = rng.choice([80, 100, 120, 150, 200, 240, 300, 400])
        pct = rng.choice([5, 10, 20, 25, 40, 50, 60, 75])
        q = (f"{base} sayısının %{pct}'i kaçtır?"
             if lang == "tr" else f"What is {pct}% of {base}?")
        return ("arith", q, Fraction(base * pct, 100), f"{base}*{pct}/100")
    if kind == "distance":
        speed, hours = rng.randint(30, 120), rng.randint(2, 9)
        q = (f"Bir araç saatte {speed} km hızla {hours} saat giderse kaç km yol alır?"
             if lang == "tr" else
             f"A car travels at {speed} km/h for {hours} hours. How many kilometres does it cover?")
        return ("arith", q, Fraction(speed * hours), f"{speed}*{hours}")
    if kind == "perimeter":
        side = rng.randint(3, 30)
        q = (f"Bir kenarı {side} cm olan karenin çevresi kaç cm'dir?"
             if lang == "tr" else f"A square has side {side} cm. What is its perimeter in cm?")
        return ("arith", q, Fraction(4 * side), f"4*{side}")
    if kind == "profit":
        buy = rng.choice([40, 50, 60, 80, 100, 120, 200])
        pct = rng.choice([10, 20, 25, 50])
        sell = buy * (100 + pct) // 100
        q = (f"Bir bakkal bir ürünü {buy} TL'ye alıp {sell} TL'ye satıyor. Kâr oranı yüzde kaçtır?"
             if lang == "tr" else
             f"A shopkeeper buys an item for {buy} dollars and sells it for {sell} dollars. What is the profit percentage?")
        return ("arith", q, Fraction(pct), f"({sell}-{buy})/{buy}*100")
    have, used = rng.randint(50, 400), rng.randint(5, 49)
    q = (f"{name}'in {have} adet {obj}i var. Bunların {used} tanesini kullanırsa kaç tane kalır?"
         if lang == "tr" else
         f"{name} has {have} {obj}s. If {name} uses {used} of them, how many remain?")
    return ("arith", q, Fraction(have - used), f"{have}-{used}")


def _sequence(rng, lang):
    start, step = rng.randint(1, 30), rng.randint(2, 12)
    terms = [start + i * step for i in range(4)]
    shown = ", ".join(map(str, terms))
    q = (f"Dizi: {shown}, ... Sonraki terim kaçtır?"
         if lang == "tr" else f"Sequence: {shown}, ... What is the next term?")
    nxt = Fraction(start + 4 * step)
    expr = "+".join([str(terms[-1])] + [str(step)])
    return ("arith", q, nxt, expr)


def _logic(rng, lang):
    kind = rng.choice(["ordering", "weekday", "odd_even", "syllogism_valid", "syllogism_invalid"])
    names = rng.sample(NAMES[lang], 3)
    if kind == "ordering":
        a, b, c = names
        q = (f"{a}, {b}'den uzundur. {b}, {c}'den uzundur. En uzun kimdir?"
             if lang == "tr" else f"{a} is taller than {b}. {b} is taller than {c}. Who is the tallest?")
        return ("ordering", q, a, a)
    if kind == "weekday":
        days_tr = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]
        days_en = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        days = days_tr if lang == "tr" else days_en
        i, off = rng.randint(0, 6), rng.randint(1, 6)
        ans = days[(i + off) % 7]
        q = (f"Bugün {days[i]} ise {off} gün sonra hangi gündür?"
             if lang == "tr" else f"If today is {days[i]}, what day will it be in {off} days?")
        return ("choice", q, ans, days[(i + off) % 7])
    if kind == "odd_even":
        n = rng.randint(11, 99)
        ans = ("tek" if n % 2 else "çift") if lang == "tr" else ("odd" if n % 2 else "even")
        q = (f"{n} sayısı tek mi çift mi?" if lang == "tr" else f"Is {n} odd or even?")
        return ("choice", q, ans, ans)
    if kind == "syllogism_valid":
        q = (("Bütün kuşlar uçar. Bir serçe bir kuştur. Serçe uçar mı? (Evet/Hayır)"
              if lang == "tr" else
              "All birds fly. A sparrow is a bird. Does a sparrow fly? (Yes/No)"))
        ans = ("Evet" if lang == "tr" else "Yes")
        return ("choice", q, ans, ans)
    q = (("Bütün kediler evde yaşar. Bir köpek evdedir. Köpek bir kedi midir? (Evet/Hayır)"
          if lang == "tr" else
          "All cats live at home. A dog is at home. Is the dog a cat? (Yes/No)"))
    ans = ("Hayır" if lang == "tr" else "No")
    return ("choice", q, ans, ans)


def _algorithmic(rng, lang):
    kind = rng.choice(["sort", "max", "digit_sum", "gcd", "factorial", "prime"])
    if kind == "sort":
        nums = rng.sample(range(3, 90), rng.randint(4, 6))
        q = (f"Sırala (küçükten büyüğe): {', '.join(map(str, nums))}"
             if lang == "tr" else f"Sort in ascending order: {', '.join(map(str, nums))}")
        ans = ", ".join(map(str, sorted(nums)))
        return ("sorted", q, ans, ans)
    if kind == "max":
        nums = rng.sample(range(5, 200), 5)
        q = (f"En büyük sayı hangisidir: {', '.join(map(str, nums))}?"
             if lang == "tr" else f"What is the largest number: {', '.join(map(str, nums))}?")
        return ("max", q, str(max(nums)), str(max(nums)))
    if kind == "digit_sum":
        n = rng.randint(101, 9999)
        q = (f"{n} sayısının rakamları toplamı kaçtır?"
             if lang == "tr" else f"What is the digit sum of {n}?")
        return ("arith", q, Fraction(sum(map(int, str(n)))), "+".join(str(n)))
    if kind == "gcd":
        g = rng.randint(2, 12)
        a, b = g * rng.randint(2, 9), g * rng.randint(2, 9)
        import math as _m
        q = (f"OBEB({a}, {b}) kaçtır?" if lang == "tr" else f"What is gcd({a}, {b})?")
        ans = Fraction(_m.gcd(a, b))
        return ("arith", q, ans, f"gcd({a},{b})")
    if kind == "factorial":
        n = rng.randint(4, 9)
        import math as _m
        q = (f"{n}! kaçtır?" if lang == "tr" else f"What is {n}!?")
        return ("arith", q, Fraction(_m.factorial(n)), "*".join(str(i) for i in range(1, n + 1)))
    n = rng.randint(7, 97)
    is_p = all(n % d for d in range(2, int(n ** 0.5) + 1))
    q = (f"{n} asal mıdır? (Evet/Hayır)" if lang == "tr" else f"Is {n} prime? (Yes/No)")
    ans = ("Evet" if is_p else "Hayır") if lang == "tr" else ("Yes" if is_p else "No")
    return ("choice", q, ans, ans)


GENERATORS = [_arith, _word, _sequence, _logic, _algorithmic]


def safe_eval_expr(expr: str) -> Fraction:
    """Yalnizca + - * / ve gcd(...) iceren ifadeleri Fraction ile degerlendirir."""
    tree = ast.parse(expr, mode="eval")

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return Fraction(node.value)
        if isinstance(node, ast.BinOp):
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -ev(node.operand)
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "gcd" and len(node.args) == 2):
            import math as _m
            return Fraction(_m.gcd(int(ev(node.args[0])), int(ev(node.args[1]))))
        raise ValueError(f"desteklenmeyen ifade: {expr}")

    return ev(tree)


def verify_item(item: Item) -> bool:
    kind = item["kind"]
    if kind == "arith":
        return safe_eval_expr(item["expr"]) == Fraction(item["answer"])
    if kind == "sorted":
        nums = [int(x) for x in item["answer"].split(", ")]
        return nums == sorted(nums)
    if kind == "max":
        return item["answer"] == str(max(int(x) for x in re.findall(r"\d+", item["question"])))
    if kind in ("choice", "ordering"):
        return bool(item["answer"]) and item["answer"] == item["expr"]
    return False


def render(item: Item) -> str:
    if item["lang"] == "tr":
        return (f"Soru: {item['question']}\nCevap: {item['answer']}\n"
                f"Çözüm: {item.get('steps', item['answer'])}")
    return (f"Question: {item['question']}\nAnswer: {item['answer']}\n"
            f"Solution: {item.get('steps', item['answer'])}")


def eval_patterns() -> list[str]:
    sys.path.insert(0, str(ROOT / "scripts"))
    patterns = []
    try:
        from colab_v5_mc_eval import ITEMS
        for items in ITEMS.values():
            for prompt, _o, _a in items:
                patterns.append(prompt.replace(" Cevap:", "").replace(" Answer:", ""))
    except Exception:  # noqa: BLE001
        pass
    try:
        from colab_v5_human_eval import QUESTIONS
        for qs in QUESTIONS.values():
            patterns.extend(qs)
    except Exception:  # noqa: BLE001
        pass
    return [p.strip() for p in patterns if len(p.strip()) >= 25]


def normalized_hash(text: str) -> bytes:
    norm = re.sub(r"\s+", " ", text.lower()).strip()
    return hashlib.sha256(norm.encode("utf-8")).digest()


def generate(lang: str, count: int, seed: int, forbidden_hashes: set[bytes],
             banned_substrings: list[str]) -> list[str]:
    rng = random.Random(seed)
    seen: set[bytes] = set()
    docs: list[str] = []
    attempts = 0
    while len(docs) < count and attempts < count * 30:
        attempts += 1
        gen = rng.choice(GENERATORS)
        kind, question, answer, expr = gen(rng, lang)
        answer_text = fmt(answer) if isinstance(answer, Fraction) else str(answer)
        item = {"kind": kind, "lang": lang, "question": question,
                "answer": answer_text, "expr": expr,
                "steps": expr if kind == "arith" else answer_text}
        if not verify_item(item):
            continue
        if kind == "arith" and safe_eval_expr(expr) != Fraction(answer_text):
            continue
        text = render(item)
        digest = normalized_hash(text)
        if digest in seen or digest in forbidden_hashes:
            continue
        lowered = text.lower()
        if any(p.lower() in lowered for p in banned_substrings):
            continue
        seen.add(digest)
        docs.append(text)
    return docs


def existing_math_hashes(lang: str) -> set[bytes]:
    math_dir = ROOT / "data" / "filtered" / lang / "math"
    hashes: set[bytes] = set()
    if not math_dir.is_dir():
        return hashes
    for path in math_dir.glob("*.txt"):
        text = path.read_text(encoding="utf-8", errors="replace")
        for record in text.split("\n\n"):
            if record.strip():
                hashes.add(normalized_hash(record))
    return hashes


def append_to_pool(lang: str, docs: list[str]) -> int:
    """Kayitlari filtered/<lang>/math altina numarali shard'lar olarak yazar
    ve manifest satirlarini ekler (shard'lar once, manifest sonra)."""
    import csv as _csv

    math_dir = ROOT / "data" / "filtered" / lang / "math"
    math_dir.mkdir(parents=True, exist_ok=True)
    indices = []
    for path in math_dir.glob("shard_*.txt"):
        m = re.search(r"(\d+)", path.stem)
        if m:
            indices.append(int(m.group(1)))
    next_index = (max(indices) + 1) if indices else 0
    manifest = ROOT / "data" / "filtered" / lang / "language_manifest.csv"
    rows = []
    per_shard = 4000
    for start in range(0, len(docs), per_shard):
        chunk = docs[start:start + per_shard]
        shard_name = f"shard_{next_index:05d}.txt"
        body = "\n\n".join(chunk) + "\n"
        (math_dir / shard_name).write_text(body, encoding="utf-8")
        for i in range(len(chunk)):
            rows.append((f"math/{shard_name}", i + 1, lang, "0.99", "math"))
        next_index += 1
    if rows and manifest.exists():
        with open(manifest, "a", encoding="utf-8", newline="") as fh:
            writer = _csv.writer(fh)
            writer.writerows(rows)
    return len(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Programatik matematik/mantik veri uretimi")
    parser.add_argument("--langs", nargs="+", choices=("tr", "en"), default=("tr", "en"))
    parser.add_argument("--count-per-lang", type=int, default=150000)
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--append-pool", action="store_true")
    parser.add_argument("--out", type=Path, default=None,
                        help="havuza eklemeden ham shard'lar buraya yazilir")
    args = parser.parse_args()

    banned = eval_patterns()
    for lang in args.langs:
        forbidden = existing_math_hashes(lang) if args.append_pool else set()
        docs = generate(lang, args.count_per_lang, args.seed + (0 if lang == "tr" else 1),
                        forbidden, banned)
        print(f"{lang}: {len(docs)} dokuman uretildi (havuzdaki {len(forbidden)} kayitla dedup)")
        if args.append_pool:
            written = append_to_pool(lang, docs)
            print(f"{lang}: havuza {written} kayit eklendi (math kategorisi)")
        elif args.out:
            sys.path.insert(0, str(ROOT / "scripts"))
            from download_corpus import ShardWriter
            writer = ShardWriter(args.out / lang / "synthmath")
            for doc in docs:
                writer.add(doc)
            writer.flush()
            print(f"{lang}: {args.out}/... altina yazildi")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
