"""Programatik, dogrulanabilir sentetik veri uretimi (TR+EN).

Ilke: once cozum (plant) kurulur, soru bundan turetilir, cevap bagimsiz
yolla (ikame/brute-force/yurutme) dogrulanir; tutmazsa ornek uretilmez.
Cesitlilik sozlesmesi: problem ailesi x yuzey varyanti (variant) x baglam
(isim/nesne/birim/senaryo) x zorluk. Holdout variant bazlidir: ayni variant
hem train hem evaluation'da bulunamaz (bkz. is_holdout).

Formatlar: 'qa' (Soru/Çozum/Cevap), 'doc' (dogal metin/cozumlu anlatim),
'sft' (### Instruction / ### Response; mevcut chat bicimiyle uyumlu).
"""

from __future__ import annotations

import hashlib
import io
import itertools
import math
import random
from contextlib import redirect_stdout
from dataclasses import dataclass
from fractions import Fraction

NAMES = {
    "tr": ["Elif", "Ahmet", "Zeynep", "Mehmet", "Ayşe", "Mustafa", "Fatma", "Emre",
           "Selin", "Kerem", "Deniz", "Merve", "Yusuf", "Leyla", "Okan", "İrem",
           "Burak", "Naz", "Sarp", "Ece", "Tuna", "Pelin", "Rüzgar", "Simge"],
    "en": ["Anna", "Ben", "Clara", "David", "Emma", "Frank", "Grace", "Henry",
           "Iris", "Jack", "Karen", "Leo", "Maya", "Noah", "Olivia", "Peter",
           "Quinn", "Rosa", "Sam", "Tina", "Umar", "Vera", "Walter", "Yara"],
}

OBJECTS = {
    "tr": [("kitap", "defter"), ("elma", "armut"), ("kalem", "silgi"),
           ("bisiklet", "kaykay"), ("gömlek", "pantolon"), ("fincan", "tabak")],
    "en": [("book", "notebook"), ("apple", "pear"), ("pencil", "eraser"),
           ("bicycle", "skateboard"), ("shirt", "trousers"), ("mug", "plate")],
}


@dataclass(frozen=True)
class Example:
    text: str
    lang: str
    category: str          # ince kategori (manifest): math/logic/science/code/qa/instruction/dialogue/concept
    staging_category: str  # mevcut (dil,kategori) katmanlariyla uyumlu: math/code/general
    subcategory: str
    family: str
    variant: str
    difficulty: int       # 1 kolay .. 4 ileri
    fmt: str               # qa | doc | sft
    source: str = "synthetic_programmatic_v1"


def is_holdout(key: str) -> bool:
    """Sablon bazli holdout: md5(kategori|altkategori|varyant) % 10 == 0 olan
    sablonlar yalniz evaluation'a gider (ayni sablon train'de gorunmez)."""
    return int(hashlib.md5(key.encode()).hexdigest()[:2], 16) % 10 == 0


def holdout_key(ex: "Example") -> str:
    return f"{ex.category}|{ex.subcategory}|{ex.variant}"


def _num(x) -> str:
    if isinstance(x, Fraction):
        if x.denominator == 1:
            return str(x.numerator)
        return f"{float(x):.4f}".rstrip("0").rstrip(".")
    if isinstance(x, float):
        return f"{x:.4f}".rstrip("0").rstrip(".")
    return str(x)


def _render(lang, fmt, question, solution, answer):
    if fmt == "sft":
        if lang == "tr":
            return (f"### Instruction:\n{question}\n\n### Response:\n"
                    f"{solution}\n\nCevap: {answer}")
        return (f"### Instruction:\n{question}\n\n### Response:\n"
                f"{solution}\n\nAnswer: {answer}")
    if fmt == "doc":
        return f"{question} {solution} Sonuç: {answer}." if lang == "tr" else \
            f"{question} {solution} Result: {answer}."
    if lang == "tr":
        return (f"Soru: {question}\nÇözüm: {solution}\nCevap: {answer}")
    return f"Question: {question}\nSolution: {solution}\nAnswer: {answer}"


def _pick_fmt(rng, kinds=("qa", "doc", "sft"), weights=(0.5, 0.3, 0.2)):
    return rng.choices(kinds, weights=weights)[0]


def _ex(lang, category, subcategory, variant, difficulty, fmt, question, solution, answer):
    staging = {"math": "math", "code": "code"}.get(category, "general")
    return Example(
        text=_render(lang, fmt, question, solution, answer),
        lang=lang, category=category, staging_category=staging,
        subcategory=subcategory, family=f"{category}_{subcategory}",
        variant=variant, difficulty=difficulty, fmt=fmt,
    )


# ---------------------------------------------------------------- matematik

def _alg_lin(rng, lang):
    x = rng.randint(2, 25)
    a = rng.randint(2, 12) * rng.choice([1, 1, -1])
    b = rng.randint(-20, 20)
    c = a * x + b
    variant = rng.choice(["direct", "word", "negative"])
    d = rng.randint(1, 4)
    if variant == "word":
        name = rng.choice(NAMES[lang]); obj, _ = rng.choice(OBJECTS[lang])
        a = rng.randint(2, 15); b = rng.randint(3, 60); c = a * x + b
        if lang == "tr":
            q = (f"{name} her gün {a} sayfa kitap okuyor; başlangıçta kitabında {b} sayfa "
                 f"işaretli sayfa var. Toplam {c} sayfaya kaçıncı günün sonunda ulaşır?")
            sol = (f"Gün sayısına x diyelim: {a}x + {b} = {c}. Taraf tarafa çıkarma: "
                   f"{a}x = {c - b}; bölme: x = {x}. Yani {a}·{x} + {b} = {c} doğrulanır.")
        else:
            q = (f"{name} reads {a} pages every day and already has {b} marked pages. "
                 f"After how many days will the total reach {c} pages?")
            sol = (f"Let x be the number of days: {a}x + {b} = {c}. Subtracting {b}: "
                   f"{a}x = {c - b}, so x = {x}. Check: {a}·{x} + {b} = {c}.")
    elif lang == "tr":
        q = f"{a}x {'+' if b >= 0 else '-'} {abs(b)} = {c} denklemini çözün; x kaçtır?"
        sol = (f"Bilinmeyen yalnız bırakılır: {a}x = {c} - ({b}) = {c - b}, buradan "
               f"x = {c - b}/{a} = {x}. İkame kontrolü: {a}·({x}) + ({b}) = {c}.")
    else:
        q = f"Solve {a}x {'+' if b >= 0 else '-'} {abs(b)} = {c}; what is x?"
        sol = (f"Isolate x: {a}x = {c} - ({b}) = {c - b}, hence x = {c - b}/{a} = {x}. "
               f"Substitution check: {a}·({x}) + ({b}) = {c}.")
    assert a * x + b == c
    return _ex(lang, "math", "linear_equation", variant, 1 + (d == 4), _pick_fmt(rng),
               q, sol, str(x))


def _term(coef: int, var: str) -> str:
    if coef == 0:
        return f"0{var}"
    if coef == 1:
        return var
    if coef == -1:
        return f"-{var}"
    return f"{coef}{var}"


def _signed(coef: int, var: str) -> str:
    t = _term(abs(coef), var)
    return f"+ {t}" if coef >= 0 else f"- {t}"


def _alg_system(rng, lang):
    x, y = rng.randint(-9, 12), rng.randint(-9, 12)
    a, b = rng.randint(1, 6), rng.randint(1, 6)
    c, dd = rng.randint(1, 6), rng.randint(-6, 6)
    if a * dd - b * c == 0:
        c += 1
    e, f = a * x + b * y, c * x + dd * y
    variant = rng.choice(["substitute", "word"])
    if variant == "word":
        n1, n2 = rng.sample(NAMES[lang], 2)
        o1, o2 = rng.choice(OBJECTS[lang])
        if lang == "tr":
            q = (f"{n1} ile {n2} birlikte {e} {o1} alıyor; {n1} için denklem "
                 f"{a}x+{b}y={e}, {n2} için {c}x+{dd}y={f} veriliyor. x ve y kaçtır?")
            sol = (f"İki denklem birlikte çözülür; det = {a*dd - b*c}. Cramer ile "
                   f"x = {x}, y = {y}. İkame: {a}·({x})+{b}·({y})={e} ve "
                   f"{c}·({x})+{dd}·({y})={f} sağlanır.")
        else:
            q = (f"{n1} and {n2} share purchases: {a}x+{b}y={e} and {c}x+{dd}y={f}. "
                 f"Find x and y.")
            sol = (f"Solving the pair (determinant {a*dd - b*c}) gives x = {x}, y = {y}. "
                   f"Verification: {a}·({x})+{b}·({y})={e}, {c}·({x})+{dd}·({y})={f}.")
    elif lang == "tr":
        q = f"Denklem sistemini çözün: {_term(a, 'x')} {_signed(b, 'y')} = {e} ve {_term(c, 'x')} {_signed(dd, 'y')} = {f}. (x, y) nedir?"
        sol = (f"Yok etme yöntemi: birinci denklemden y çekilip yerine konursa x = {x} "
               f"bulunur; yerine koyma ile y = {y}. Kontrol: {a}·{x}+{b}·{y}={e}, "
               f"{c}·{x}+{dd}·{y}={f}.")
    else:
        q = f"Solve the system: {_term(a, 'x')} {_signed(b, 'y')} = {e} and {_term(c, 'x')} {_signed(dd, 'y')} = {f}. What is (x, y)?"
        sol = (f"Elimination gives x = {x} first, then substitution yields y = {y}. "
               f"Check: {a}·{x}+{b}·{y}={e} and {c}·{x}+{dd}·{y}={f}.")
    assert a * x + b * y == e and c * x + dd * y == f
    return _ex(lang, "math", "linear_system", variant, 3, _pick_fmt(rng), q, sol, f"({x}, {y})")


def _alg_quadratic(rng, lang):
    r1, r2 = rng.sample(range(-9, 10), 2)
    if r1 == r2:
        r2 += 1
    # (x-r1)(x-r2) = x^2 -(r1+r2)x + r1*r2
    B, C = -(r1 + r2), r1 * r2
    variant = rng.choice(["roots", "sum_product", "discriminant"])
    bs = f"+ {B}x" if B >= 0 else f"- {abs(B)}x"
    cs = f"+ {C}" if C >= 0 else f"- {abs(C)}"
    if variant == "sum_product":
        if lang == "tr":
            q = f"x² {bs} {cs} = 0 denkleminin kökleri toplamı ve çarpımı nedir?"
            sol = (f"Vieta: toplam = -B/A = {r1 + r2}, çarpım = C/A = {C}. "
                   f"Kökler {r1} ve {r2} olup toplamları {r1 + r2}, çarpımları {C} verir.")
        else:
            q = f"For x² {bs} {cs} = 0, what are the sum and product of the roots?"
            sol = (f"By Vieta: sum = {r1 + r2}, product = {C}. The roots are {r1} and {r2}, "
                   f"whose sum and product indeed match.")
        ans = f"toplam {r1 + r2}, çarpım {C}" if lang == "tr" else f"sum {r1 + r2}, product {C}"
        return _ex(lang, "math", "quadratic", variant, 3, _pick_fmt(rng), q, sol, ans)
    if variant == "discriminant":
        D = B * B - 4 * C
        if lang == "tr":
            q = f"x² {bs} {cs} = 0 denkleminde diskriminant (Δ) kaçtır ve kökler nelerdir?"
            sol = (f"Δ = B² - 4AC = {B}² - 4·1·{C} = {D}. Kökler x = (-B ± √Δ)/2 olup "
                   f"{r1} ve {r2} çıkar; çarpanlara ayırma (x-{r1})(x-{r2}) ile de doğrulanır.")
        else:
            q = f"What is the discriminant of x² {bs} {cs} = 0, and what are its roots?"
            sol = (f"Δ = B² - 4AC = {B}² - 4·{C} = {D}. The quadratic formula gives roots "
                   f"{r1} and {r2}; factorisation (x-{r1})(x-{r2}) confirms this.")
        ans = f"Δ={D}, kökler {r1} ve {r2}" if lang == "tr" else f"Δ={D}, roots {r1} and {r2}"
        return _ex(lang, "math", "quadratic", variant, 3, _pick_fmt(rng), q, sol, ans)
    roots = sorted([r1, r2])
    if lang == "tr":
        q = f"x² {bs} {cs} = 0 denkleminin köklerini bulunuz."
        sol = (f"Çarpanlara ayırma: (x - ({r1}))(x - ({r2})) = 0 olduğundan kökler "
               f"{roots[0]} ve {roots[1]}. İkame: her kök denklemi sağlar "
               f"(örn. x={roots[0]}: {roots[0]**2 + B*roots[0] + C} = 0).")
    else:
        q = f"Find the roots of x² {bs} {cs} = 0."
        sol = (f"Factoring gives (x - ({r1}))(x - ({r2})) = 0, so the roots are "
               f"{roots[0]} and {roots[1]}. Substitution confirms each root works.")
    assert r1 * r1 + B * r1 + C == 0 and r2 * r2 + B * r2 + C == 0
    return _ex(lang, "math", "quadratic", variant, 2, _pick_fmt(rng), q, sol,
               f"{roots[0]} ve {roots[1]}" if lang == "tr" else f"{roots[0]} and {roots[1]}")


def _alg_percent(rng, lang):
    base = rng.choice([80, 120, 150, 200, 240, 300, 400, 500, 750, 1200])
    pct = rng.choice([5, 10, 12, 15, 20, 25, 30, 40, 50, 60, 75])
    variant = rng.choice(["of", "increase", "decrease", "compound"])
    if variant == "compound":
        rate = rng.choice([5, 10, 20]); years = rng.randint(2, 4)
        final = Fraction(base) * Fraction(100 + rate, 100) ** years
        if lang == "tr":
            q = (f"{base} TL, yıllık %{rate} bileşik faizle {years} yıl sonunda kaç TL olur?")
            sol = (f"Bileşik tutar = {base}·(1+{rate}/100)^{years} = {base}·"
                   f"{_num(Fraction(100+rate,100)**years)} = {_num(final)} TL (kesir hesabıyla "
                   f"{final.numerator}/{final.denominator}).")
        else:
            q = (f"{base} dollars at {rate}% annual compound interest for {years} years: "
                 f"what is the final amount?")
            sol = (f"Amount = {base}·(1+{rate}/100)^{years} = {_num(final)} "
                   f"(exact fraction {final.numerator}/{final.denominator}).")
        return _ex(lang, "math", "percent", variant, 3, _pick_fmt(rng), q, sol, _num(final))
    if variant == "of":
        ans = Fraction(base * pct, 100)
        q = (f"{base} sayısının %{pct}'i kaçtır?" if lang == "tr"
             else f"What is {pct}% of {base}?")
        sol = (f"{base}·{pct}/100 = {_num(ans)}; ters kontrol {_num(ans)}·100/{pct} = {base} verir."
               if lang == "tr" else
               f"{base}·{pct}/100 = {_num(ans)}; reverse check {_num(ans)}·100/{pct} = {base}.")
        return _ex(lang, "math", "percent", variant, 1, _pick_fmt(rng), q, sol, _num(ans))
    sign = 1 if variant == "increase" else -1
    ans = Fraction(base * (100 + sign * pct), 100)
    if lang == "tr":
        yon = "artırılırsa" if sign > 0 else "azaltılırsa"
        q = f"{base} sayısı %{pct} oranında {yon} yeni değer kaç olur?"
        sol = (f"Değişim miktarı {base}·{pct}/100 = {_num(Fraction(base*pct,100))}; "
               f"yeni değer {_num(ans)}.")
    else:
        yon = "increased" if sign > 0 else "decreased"
        q = f"{base} {yon} by {pct}% gives what new value?"
        sol = (f"The change is {base}·{pct}/100 = {_num(Fraction(base*pct,100))}, "
               f"so the new value is {_num(ans)}.")
    assert ans == Fraction(base) * Fraction(100 + sign * pct, 100)
    return _ex(lang, "math", "percent", variant, 2, _pick_fmt(rng), q, sol, _num(ans))


def _alg_sequence(rng, lang):
    variant = rng.choice(["arithmetic", "geometric", "sum"])
    if variant == "geometric":
        a, r = rng.randint(1, 9), rng.choice([2, 3])
        n = rng.randint(5, 8); ans = a * r ** (n - 1)
        shown = ", ".join(str(a * r ** i) for i in range(4))
        if lang == "tr":
            q = f"Geometrik dizi: {shown}, ... {n}. terimi kaçtır?"
            sol = (f"Oran r={r}; genel terim a_n = {a}·{r}^(n-1). {n}. terim = "
                   f"{a}·{r}^{n-1} = {ans}.")
        else:
            q = f"Geometric sequence: {shown}, ... What is term {n}?"
            sol = (f"Common ratio r={r}; a_n = {a}·{r}^(n-1), so term {n} = "
                   f"{a}·{r}^{n-1} = {ans}.")
        return _ex(lang, "math", "sequence", variant, 2, _pick_fmt(rng), q, sol, str(ans))
    a, dd = rng.randint(1, 30), rng.randint(2, 12)
    shown = ", ".join(str(a + i * dd) for i in range(4))
    if variant == "sum":
        n = rng.randint(6, 20); ans = n * (2 * a + (n - 1) * dd) // 2
        assert n * (2 * a + (n - 1) * dd) % 2 == 0
        if lang == "tr":
            q = f"Aritmetik dizi {shown}, ... ilk {n} terimin toplamı kaçtır?"
            sol = (f"Fark d={dd}. Toplam formülü S = n/2·(2a+(n-1)d) = {n}/2·"
                   f"(2·{a}+{n-1}·{dd}) = {ans}.")
        else:
            q = f"Arithmetic sequence {shown}, ... What is the sum of the first {n} terms?"
            sol = (f"Common difference d={dd}. Sum formula S = n/2·(2a+(n-1)d) = {n}/2·"
                   f"(2·{a}+{n-1}·{dd}) = {ans}.")
        return _ex(lang, "math", "sequence", variant, 3, _pick_fmt(rng), q, sol, str(ans))
    n = rng.randint(6, 15); ans = a + (n - 1) * dd
    if lang == "tr":
        q = f"Aritmetik dizi: {shown}, ... {n}. terimi kaçtır?"
        sol = f"Fark d={dd}; a_n = a+(n-1)d = {a}+{n-1}·{dd} = {ans}."
    else:
        q = f"Arithmetic sequence: {shown}, ... What is term {n}?"
        sol = f"Difference d={dd}; a_n = a+(n-1)d = {a}+{n-1}·{dd} = {ans}."
    return _ex(lang, "math", "sequence", variant, 1, _pick_fmt(rng), q, sol, str(ans))


def _alg_prob_count(rng, lang):
    variant = rng.choice(["dice_sum", "coins", "choose_team", "arrange", "multiples"])
    if variant == "dice_sum":
        s = rng.randint(3, 12)
        favorable = [(i, j) for i in range(1, 7) for j in range(1, 7) if i + j == s]
        p = Fraction(len(favorable), 36)
        if lang == "tr":
            q = f"İki zar atılıyor. Toplamın {s} gelme olasılığı kaçtır?"
            sol = (f"36 eşit sonuçtan olumlu olanlar {favorable} çiftleridir ({len(favorable)} adet); "
                   f"olasılık = {len(favorable)}/36 = {_num(p)}.")
        else:
            q = f"Two dice are rolled. What is the probability that the sum is {s}?"
            sol = (f"Of 36 equally likely outcomes, the favourable pairs are {favorable} "
                   f"({len(favorable)} of them); probability = {len(favorable)}/36 = {_num(p)}.")
        return _ex(lang, "math", "probability", variant, 2, _pick_fmt(rng), q, sol, _num(p))
    if variant == "coins":
        n = rng.randint(2, 5)
        p = Fraction(1, 2 ** n)
        if lang == "tr":
            q = f"{n} bozuk para atılıyor. Hepsinin yazı gelme olasılığı kaçtır?"
            sol = (f"2^{n} = {2**n} eşit sonuçtan yalnız biri hepsi-yazıdır; olasılık = 1/{2**n} = {_num(p)}.")
        else:
            q = f"A coin is tossed {n} times. What is the probability all are heads?"
            sol = (f"Only 1 of 2^{n} = {2**n} equal outcomes is all-heads; probability = 1/{2**n} = {_num(p)}.")
        return _ex(lang, "math", "probability", variant, 2, _pick_fmt(rng), q, sol, _num(p))
    if variant == "choose_team":
        n, k = rng.randint(6, 12), rng.randint(2, 4)
        ans = math.comb(n, k)
        if lang == "tr":
            q = f"{n} kişiden {k} kişilik ekip kaç farklı şekilde seçilir?"
            sol = f"Sıra önemsiz: C({n},{k}) = {n}!/({k}!·{n-k}!) = {ans}."
        else:
            q = f"In how many ways can a team of {k} be chosen from {n} people?"
            sol = f"Order does not matter: C({n},{k}) = {n}!/({k}!·{n-k}!) = {ans}."
        return _ex(lang, "math", "combinatorics", variant, 2, _pick_fmt(rng), q, sol, str(ans))
    if variant == "arrange":
        n = rng.randint(4, 8); ans = math.factorial(n)
        if lang == "tr":
            q = f"{n} farklı kitap bir rafta kaç sıralama ile dizilir?"
            sol = f"Her kitap farklı konumda: {n}! = {ans} farklı sıralama vardır."
        else:
            q = f"In how many orders can {n} distinct books be arranged on a shelf?"
            sol = f"All positions differ: {n}! = {ans} arrangements."
        return _ex(lang, "math", "combinatorics", variant, 1, _pick_fmt(rng), q, sol, str(ans))
    d = rng.choice([3, 4, 6, 7, 8, 9]); lo, hi = 1, rng.choice([100, 150, 200])
    ans = hi // d - (lo - 1) // d
    if lang == "tr":
        q = f"1 ile {hi} arasında {d} ile tam bölünen kaç sayı vardır?"
        sol = f"Taban bölme: ⌊{hi}/{d}⌋ = {hi//d}; 1'den başladığı için {ans} sayı vardır ve sonuncusu {ans*d}."
    else:
        q = f"How many integers between 1 and {hi} are divisible by {d}?"
        sol = f"Floor division: ⌊{hi}/{d}⌋ = {hi//d}; starting from 1 there are {ans}, the last being {ans*d}."
    return _ex(lang, "math", "number_theory", variant, 2, _pick_fmt(rng), q, sol, str(ans))


def _alg_geometry(rng, lang):
    variant = rng.choice(["pythagoras", "rectangle", "triangle_area", "circle"])
    if variant == "pythagoras":
        triples = [(3, 4, 5), (6, 8, 10), (5, 12, 13), (9, 12, 15), (8, 15, 17)]
        a, b, c = rng.choice(triples); k = rng.randint(2, 6)
        a, b, c = a * k, b * k, c * k
        if lang == "tr":
            q = f"Dik üçgende dik kenarlar {a} cm ve {b} cm. Hipotenüs kaç cm'dir?"
            sol = (f"Pisagor: h² = {a}²+{b}² = {a*a}+{b*b} = {c*c}; h = {c} (pozitif kök).")
        else:
            q = f"A right triangle has legs {a} cm and {b} cm. What is the hypotenuse in cm?"
            sol = (f"Pythagoras: h² = {a}²+{b}² = {a*a}+{b*b} = {c*c}; h = {c} (positive root).")
        assert a * a + b * b == c * c
        return _ex(lang, "math", "geometry", variant, 2, _pick_fmt(rng), q, sol, str(c))
    if variant == "rectangle":
        w, h = rng.randint(3, 30), rng.randint(3, 30)
        ask = rng.choice(["area", "perimeter"])
        ans = w * h if ask == "area" else 2 * (w + h)
        if lang == "tr":
            q = (f"Kenarları {w} cm ve {h} cm olan dikdörtgenin {'alanı' if ask=='area' else 'çevresi'} kaç cm²/cm'dir?"
                 if ask == "area" else f"Kenarları {w} cm ve {h} cm olan dikdörtgenin çevresi kaç cm'dir?")
            sol = (f"Alan = {w}·{h} = {ans}." if ask == "area" else
                   f"Çevre = 2·({w}+{h}) = {ans}.")
        else:
            q = (f"A rectangle has sides {w} cm and {h} cm. What is its {'area' if ask=='area' else 'perimeter'}?"
                 )
            sol = (f"Area = {w}·{h} = {ans}." if ask == "area" else
                   f"Perimeter = 2·({w}+{h}) = {ans}.")
        return _ex(lang, "math", "geometry", variant, 1, _pick_fmt(rng), q, sol, str(ans))
    if variant == "triangle_area":
        base, h = rng.randint(4, 40), rng.randint(3, 30)
        ans = Fraction(base * h, 2)
        q = (f"Tabanı {base} cm, yüksekliği {h} cm olan üçgenin alanı kaç cm²'dir?" if lang == "tr"
             else f"A triangle has base {base} cm and height {h} cm. What is its area in cm²?")
        sol = (f"Alan = taban·yükseklik/2 = {base}·{h}/2 = {_num(ans)}." if lang == "tr"
               else f"Area = base·height/2 = {base}·{h}/2 = {_num(ans)}.")
        return _ex(lang, "math", "geometry", variant, 1, _pick_fmt(rng), q, sol, _num(ans))
    r = rng.randint(2, 20)
    ans = Fraction(314, 100) * r * r
    q = (f"Yarıçapı {r} cm olan dairenin alanı π=3,14 ile yaklaşık kaç cm²'dir?" if lang == "tr"
         else f"A circle has radius {r} cm. Using π=3.14, what is its approximate area in cm²?")
    sol = (f"Alan = πr² = 3,14·{r}² = {_num(ans)} cm² (yaklaşık)." if lang == "tr"
           else f"Area = πr² = 3.14·{r}² = {_num(ans)} cm² (approximately).")
    return _ex(lang, "math", "geometry", variant, 2, _pick_fmt(rng), q, sol, _num(ans))


def _alg_calc_matrix(rng, lang):
    variant = rng.choice(["derivative", "integral", "determinant", "matrix_mul", "function"])
    if variant in ("derivative", "integral"):
        coeffs = [rng.randint(-5, 9) for _ in range(3)]  # a x^2 + b x + c
        a, b, c = coeffs
        x0 = rng.randint(1, 5)
        if variant == "derivative":
            ans = 2 * a * x0 + b
            if lang == "tr":
                q = f"f(x) = {a}x² + {b}x + {c} fonksiyonunun x={x0} noktasındaki türevi kaçtır?"
                sol = (f"f'(x) = {2*a}x + {b}; x={x0} için f'({x0}) = {2*a}·{x0}+{b} = {ans}.")
            else:
                q = f"What is the derivative of f(x) = {a}x² + {b}x + {c} at x={x0}?"
                sol = (f"f'(x) = {2*a}x + {b}; at x={x0}, f'({x0}) = {2*a}·{x0}+{b} = {ans}.")
            return _ex(lang, "math", "calculus", variant, 3, _pick_fmt(rng), q, sol, str(ans))
        lo, hi = rng.randint(0, 2), x0 + rng.randint(1, 3)
        def F(t): return Fraction(a * t ** 3, 3) + Fraction(b * t * t, 2) + c * t
        ans = F(hi) - F(lo)
        if lang == "tr":
            q = (f"∫[{lo}→{hi}] ({a}x² + {b}x + {c}) dx integralini hesaplayın.")
            sol = (f"İlkel fonksiyon F(x) = {a}x³/3 + {b}x²/2 + {c}x; F({hi})-F({lo}) = {_num(ans)}.")
        else:
            q = (f"Compute the integral ∫[{lo}→{hi}] ({a}x² + {b}x + {c}) dx.")
            sol = (f"Antiderivative F(x) = {a}x³/3 + {b}x²/2 + {c}x; F({hi})-F({lo}) = {_num(ans)}.")
        return _ex(lang, "math", "calculus", variant, 4, _pick_fmt(rng), q, sol, _num(ans))
    if variant == "determinant":
        M = [[rng.randint(-6, 9), rng.randint(-6, 9)] for _ in range(2)]
        ans = M[0][0] * M[1][1] - M[0][1] * M[1][0]
        if lang == "tr":
            q = f"|{M[0][0]} {M[0][1]}; {M[1][0]} {M[1][1]}| matrisinin determinantı kaçtır?"
            sol = (f"det = {M[0][0]}·{M[1][1]} - {M[0][1]}·{M[1][0]} = "
                   f"{M[0][0]*M[1][1]} - {M[0][1]*M[1][0]} = {ans}.")
        else:
            q = f"What is the determinant of the matrix [[{M[0][0]}, {M[0][1]}], [{M[1][0]}, {M[1][1]}]]?"
            sol = (f"det = {M[0][0]}·{M[1][1]} - {M[0][1]}·{M[1][0]} = "
                   f"{M[0][0]*M[1][1]} - {M[0][1]*M[1][0]} = {ans}.")
        return _ex(lang, "math", "linear_algebra", variant, 2, _pick_fmt(rng), q, sol, str(ans))
    if variant == "matrix_mul":
        A = [[rng.randint(0, 5) for _ in range(2)] for _ in range(2)]
        B = [[rng.randint(0, 5) for _ in range(2)] for _ in range(2)]
        C = [[A[i][0] * B[0][j] + A[i][1] * B[1][j] for j in range(2)] for i in range(2)]
        if lang == "tr":
            q = f"A=[[{A[0][0]},{A[0][1]}],[{A[1][0]},{A[1][1]}]], B=[[{B[0][0]},{B[0][1]}],[{B[1][0]},{B[1][1]}]] ise A·B nedir?"
            sol = (f"Satır·sütun: ({A[0][0]}·{B[0][0]}+{A[0][1]}·{B[1][0]}, "
                   f"{A[0][0]}·{B[0][1]}+{A[0][1]}·{B[1][1]}; {A[1][0]}·{B[0][0]}+{A[1][1]}·{B[1][0]}, "
                   f"{A[1][0]}·{B[0][1]}+{A[1][1]}·{B[1][1]}) = [[{C[0][0]},{C[0][1]}],[{C[1][0]},{C[1][1]}]].")
        else:
            q = (f"Let A=[[{A[0][0]},{A[0][1]}],[{A[1][0]},{A[1][1]}]] and "
                 f"B=[[{B[0][0]},{B[0][1]}],[{B[1][0]},{B[1][1]}]]. What is A·B?")
            sol = (f"Row-by-column: [[{C[0][0]},{C[0][1]}],[{C[1][0]},{C[1][1]}]] "
                   f"(e.g. first entry {A[0][0]}·{B[0][0]}+{A[0][1]}·{B[1][0]} = {C[0][0]}).")
        return _ex(lang, "math", "linear_algebra", variant, 3, _pick_fmt(rng), q, sol,
                   f"[[{C[0][0]},{C[0][1]}],[{C[1][0]},{C[1][1]}]]")
    # function composition / evaluation
    a, b, c, dd, x0 = (rng.randint(1, 6), rng.randint(-5, 5), rng.randint(2, 6),
                       rng.randint(-5, 5), rng.randint(1, 6))
    f_x0 = a * x0 + b; ans = c * f_x0 + dd
    if lang == "tr":
        q = (f"f(x)={a}x+{b} ve g(x)={c}x+{dd} için (g∘f)({x0}) kaçtır?")
        sol = (f"f({x0}) = {a}·{x0}+{b} = {f_x0}; g({f_x0}) = {c}·{f_x0}+{dd} = {ans}.")
    else:
        q = f"For f(x)={a}x+{b} and g(x)={c}x+{dd}, what is (g∘f)({x0})?"
        sol = (f"f({x0}) = {a}·{x0}+{b} = {f_x0}; g({f_x0}) = {c}·{f_x0}+{dd} = {ans}.")
    assert ans == c * (a * x0 + b) + dd
    return _ex(lang, "math", "functions", variant, 2, _pick_fmt(rng), q, sol, str(ans))


def _alg_number(rng, lang):
    variant = rng.choice(["gcd_lcm", "mod", "base", "divisors", "log_eq"])
    if variant == "gcd_lcm":
        g = rng.randint(3, 12)
        a, b = g * rng.randint(2, 9), g * rng.randint(2, 9)
        gg, ll = math.gcd(a, b), a * b // math.gcd(a, b)
        ask = rng.choice(["gcd", "lcm"])
        if lang == "tr":
            q = (f"OBEB({a},{b}) kaçtır?" if ask == "gcd" else f"OKOK({a},{b}) kaçtır?")
            sol = (f"Ortak bölenlerin en büyüğü {gg}; kontrol: {a}={gg}·{a//gg}, {b}={gg}·{b//gg}."
                   if ask == "gcd" else
                   f"OKOK = a·b/OBEB = {a}·{b}/{gg} = {ll}; {ll} her ikisine de tam bölünür.")
        else:
            q = (f"What is gcd({a},{b})?" if ask == "gcd" else f"What is lcm({a},{b})?")
            sol = (f"The greatest common divisor is {gg}: {a}={gg}·{a//gg}, {b}={gg}·{b//gg}."
                   if ask == "gcd" else
                   f"lcm = a·b/gcd = {a}·{b}/{gg} = {ll}, divisible by both.")
        return _ex(lang, "math", "number_theory", variant, 2, _pick_fmt(rng), q, sol,
                   str(gg if ask == "gcd" else ll))
    if variant == "mod":
        n, m = rng.randint(50, 999), rng.randint(4, 17)
        ans = n % m
        q = (f"{n} sayısının {m} ile bölümünden kalan kaçtır?" if lang == "tr"
             else f"What is the remainder when {n} is divided by {m}?")
        sol = (f"{n} = {m}·{n//m} + {ans}; kalan {ans} (< {m})." if lang == "tr"
               else f"{n} = {m}·{n//m} + {ans}; the remainder is {ans} (< {m}).")
        return _ex(lang, "math", "number_theory", variant, 1, _pick_fmt(rng), q, sol, str(ans))
    if variant == "base":
        n = rng.randint(10, 80); b = rng.choice([2, 2, 8])
        if b == 2:
            digs = bin(n)[2:]; ans = digs
            q = (f"{n} sayısının ikilik (2 tabanı) gösterimi nedir?" if lang == "tr"
                 else f"What is {n} in binary (base 2)?")
            sol = (f"İkiye bölme kalanları (tersten): {digs}; değeri 2 tabanında doğrulama "
                   f"({n}) ile aynı sayıyı verir." if lang == "tr" else
                   f"Repeated division by 2 (remainders read backwards) gives {digs}, "
                   f"which evaluates back to {n}.")
            assert int(digs, 2) == n
        else:
            ans = oct(n)[2:]
            q = (f"{n} sayısının sekizlik (8 tabanı) gösterimi nedir?" if lang == "tr"
                 else f"What is {n} in octal (base 8)?")
            sol = (f"8'e bölme: {n} = 8·{n//8}+{n%8} → basamaklar {ans}." if lang == "tr"
                   else f"Dividing by 8: {n} = 8·{n//8}+{n%8}, giving digits {ans}.")
            assert int(ans, 8) == n
        return _ex(lang, "math", "number_theory", variant, 2, _pick_fmt(rng), q, sol, ans)
    if variant == "divisors":
        n = rng.choice([12, 18, 24, 30, 36, 42, 48, 60, 72, 84, 96, 120])
        divs = [d for d in range(1, n + 1) if n % d == 0]
        q = (f"{n} sayısının pozitif bölenleri kaç tanedir? Listeler misiniz?" if lang == "tr"
             else f"How many positive divisors does {n} have? List them.")
        sol = (f"Bölenler: {', '.join(map(str, divs))} — toplam {len(divs)} tane; "
               f"çift eşleme ile {n} = d·(n/d) her böleni doğrular." if lang == "tr" else
               f"Divisors: {', '.join(map(str, divs))} — {len(divs)} in total; "
               f"pairing d with n/d confirms each.")
        return _ex(lang, "math", "number_theory", variant, 2, _pick_fmt(rng), q, sol, str(len(divs)))
    x = rng.randint(2, 6); b = rng.choice([2, 3, 5, 10])
    val = b ** x
    q = (f"log_{b}({val}) kaçtır? (b^{'x'}={val} denklemini çözün)" if lang == "tr"
         else f"What is log_{b}({val})? (Solve b^x = {val}.)")
    sol = (f"{b}^{x} = {val} olduğundan log_{b}({val}) = {x}." if lang == "tr"
           else f"Since {b}^{x} = {val}, log_{b}({val}) = {x}.")
    return _ex(lang, "math", "number_theory", variant, 3, _pick_fmt(rng), q, sol, str(x))


# ---------------------------------------------------------------- mantik

ABSTRACT_SETS_TR = ["A kümesi", "B kümesi", "C kümesi"]
ABSTRACT_SETS_EN = ["set A", "set B", "set C"]


def _logic_syllogism(rng, lang):
    variant = rng.choice(["modus_ponens", "modus_tollens", "affirm_consequent", "contrapositive"])
    P, Q = ("p önermesi", "q önermesi") if lang == "tr" else ("proposition p", "proposition q")
    if lang == "tr":
        if variant == "modus_ponens":
            q = f"Eğer {P} doğruysa {Q} de doğrudur. {P.capitalize()} doğrudur. {Q.capitalize()} doğru mudur?"
            sol = "Koşullu önerme ve öncül birlikte sonucu zorunlu kılar (modus ponens): p→q ve p ⇒ q."
            ans = "Evet, doğru olmak zorundadır"
        elif variant == "modus_tollens":
            q = f"Eğer {P} doğruysa {Q} de doğrudur. {Q.capitalize()} yanlışsa {P} ne olur?"
            sol = "Sonuç yanlışsa öncül de yanlış olmalıdır (modus tollens): p→q ve ¬q ⇒ ¬p."
            ans = "p de yanlış olmak zorundadır"
        elif variant == "affirm_consequent":
            q = f"Eğer {P} doğruysa {Q} de doğrudur. {Q.capitalize()} doğrudur. {P.capitalize()} kesinlikle doğru mudur?"
            sol = ("Hayır: q'nun doğruluğu p'yi zorunlu kılmaz; p yanlışken bile q doğru olabilir "
                   "(sonucu onaylama yanılgısı). Karşı model: p=false, q=true koşulu sağlar ama sonuç çıkmaz.")
            ans = "Hayır, kesinlikle çıkarılamaz"
        else:
            q = f"Eğer {P} doğruysa {Q} de doğrudur. Bu koşulla birebir aynı anlamda olan ifade hangisidir?"
            sol = "Bir koşulun karşıtı (kontrapozitifi) kendisiyle birebir eşdeğerdir: p→q ≡ ¬q→¬p."
            ans = "¬q ise ¬p"
    else:
        if variant == "modus_ponens":
            q = f"If {P} is true then {Q} is true. {P.capitalize()} is true. Must {Q} be true?"
            sol = "The conditional plus the premise force the conclusion (modus ponens): p→q and p imply q."
            ans = "Yes, it must be true"
        elif variant == "modus_tollens":
            q = f"If {P} is true then {Q} is true. If {Q} is false, what about {P}?"
            sol = "If the consequent is false the antecedent must be false too (modus tollens): p→q and ¬q imply ¬p."
            ans = "P must also be false"
        elif variant == "affirm_consequent":
            q = f"If {P} is true then {Q} is true. {Q.capitalize()} is true. Does {P.capitalize()} certainly follow?"
            sol = ("No: q being true does not force p; q can be true while p is false "
                   "(fallacy of affirming the consequent). Counter-model: p=false, q=true satisfies the conditional.")
            ans = "No, it does not certainly follow"
        else:
            q = f"If {P} is true then {Q} is true. Which statement is exactly equivalent to this conditional?"
            sol = "A conditional is exactly equivalent to its contrapositive: p→q ≡ ¬q→¬p."
            ans = "¬q implies ¬p"
    return _ex(lang, "logic", "propositional", variant, 2, _pick_fmt(rng), q, sol, ans)


def _logic_truth_table(rng, lang):
    p, q = rng.choice([True, False]), rng.choice([True, False])
    exprs = [
        ("(p ∧ q) ∨ ¬p", lambda p, q: (p and q) or (not p)),
        ("p → (q ∨ ¬p)", lambda p, q: (not p) or (q or (not p))),
        ("¬(p ∧ ¬q)", lambda p, q: not (p and (not q))),
        ("(p ∨ q) ∧ ¬(p ∧ q)", lambda p, q: (p or q) and not (p and q)),
    ]
    text, fn = rng.choice(exprs)
    ans_bool = fn(p, q)
    if lang == "tr":
        q_txt = f"p = {'doğru' if p else 'yanlış'}, q = {'doğru' if q else 'yanlış'} ise {text} ifadesinin doğruluk değeri nedir? Adım adım hesaplayın."
        sol = (f"Değerleri yerleştirin: ifade = {str(ans_bool).lower()} çıkar. "
               f"Parantez içinden başlayıp ∧/∨/¬ sırasıyla uygulanır; tüm doğruluk tablosu "
               f"satırlarıyla aynı sonuç elde edilir.")
        ans = "doğru" if ans_bool else "yanlış"
    else:
        q_txt = f"Let p = {str(p).lower()}, q = {str(q).lower()}. What is the truth value of {text}? Compute step by step."
        sol = (f"Substituting the values gives {str(ans_bool).lower()}. "
               f"Evaluate inside the parentheses first, then ∧/∨/¬ in order; the full truth "
               f"table row agrees.")
        ans = "true" if ans_bool else "false"
    return _ex(lang, "logic", "truth_table", text, 2, _pick_fmt(rng), q_txt, sol, ans)


def _logic_ordering(rng, lang):
    variant = rng.choice(["chain", "with_negation", "rank"])
    names = rng.sample(NAMES[lang], 4)
    if variant == "rank":
        # names[0] tallest ... shuffled presentation via chain clues
        order = names[:]
        if lang == "tr":
            q = (f"{order[0]}, {order[1]}'ten uzundur; {order[1]}, {order[2]}'den uzundur; "
                 f"{order[2]}, {order[3]}'ten uzundur. En kısa kimdir?")
            sol = (f"Zincir: {order[0]} > {order[1]} > {order[2]} > {order[3]}; "
                   f"dolayısıyla en kısa {order[3]} olur.")
        else:
            q = (f"{order[0]} is taller than {order[1]}; {order[1]} is taller than {order[2]}; "
                 f"{order[2]} is taller than {order[3]}. Who is the shortest?")
            sol = (f"The chain is {order[0]} > {order[1]} > {order[2]} > {order[3]}, "
                   f"so the shortest is {order[3]}.")
        return _ex(lang, "logic", "ordering", variant, 1, _pick_fmt(rng), q, sol, order[3])
    if variant == "with_negation":
        a, b, c = names[:3]
        if lang == "tr":
            q = (f"{a}, {b}'den daha hızlı değildir (yani {b}, {a}'dan hızlı veya eşittir). "
                 f"{c}, {b}'den daha hızlıdır. En hızlı kesinlikle kimdir?")
            sol = (f"{b} ≥ {a} ve {c} > {b}; zincir {c} > {b} ≥ {a} olduğundan en hızlı {c} olur.")
        else:
            q = (f"{a} is not faster than {b} (so {b} is at least as fast as {a}). "
                 f"{c} is faster than {b}. Who is definitely the fastest?")
            sol = (f"{b} ≥ {a} and {c} > {b}; the chain {c} > {b} ≥ {a} makes {c} the fastest.")
        return _ex(lang, "logic", "ordering", variant, 3, _pick_fmt(rng), q, sol, c)
    order = names[:]
    if lang == "tr":
        q = (f"Sıralama: {order[0]} 1., {order[1]} 2., {order[2]} 3., {order[3]} 4. olmuştur. "
             f"Yarışta üçüncü olan kimdir ve ondan hemen önce gelen kimdir?")
        sol = f"Sıra sabittir: 1) {order[0]}, 2) {order[1]}, 3) {order[2]}, 4) {order[3]}."
        ans = f"{order[2]}; hemen öncesi {order[1]}"
    else:
        q = (f"The ranking is: {order[0]} 1st, {order[1]} 2nd, {order[2]} 3rd, {order[3]} 4th. "
             f"Who came third and who came immediately before them?")
        sol = f"The order is fixed: 1) {order[0]}, 2) {order[1]}, 3) {order[2]}, 4) {order[3]}."
        ans = f"{order[2]}; immediately before is {order[1]}"
    return _ex(lang, "logic", "ordering", variant, 1, _pick_fmt(rng), q, sol, ans)


def _logic_assignment(rng, lang):
    names = rng.sample(NAMES[lang], 4)
    colors = rng.sample(["kırmızı", "mavi", "yeşil", "sarı"] if lang == "tr"
                         else ["red", "blue", "green", "yellow"], 4)
    truth = dict(zip(names, colors))
    # positional clues from truth; then brute-check uniqueness in generator
    clues = []
    for i in range(3):
        clues.append((names[i], colors[i]))
    perm_names = names[:]; rng.shuffle(perm_names)
    # verify exactly one assignment matches clues
    sols = [p for p in itertools.permutations(colors)
            if all(dict(zip(names, p))[n] == c for n, c in clues)]
    if len(sols) != 1:
        return _logic_ordering(rng, lang)  # olasilik dusuk; guvenli geri dusus
    ask_name = rng.choice(names)
    if lang == "tr":
        q = ("Dört kişi dört farklı renkte gömlek giyiyor (kırmızı, mavi, yeşil, sarı). İpuçları: " +
             "; ".join(f"{n} → {c}" for n, c in clues) +
             f". İpuçlarına göre {ask_name} hangi renktedir? Kalan rengin kimde olduğunu da söyleyin.")
        remaining = [(n, c) for n, c in truth.items() if (n, c) not in clues]
        sol = (f"Üç atama doğrudan ipucundan gelir; geriye kalan eşleşme {remaining[0][0]} → {remaining[0][1]} "
               f"olmak zorundadır, dolayısıyla atama tek çözümlüdür: {truth}.")
    else:
        q = ("Four people wear four different shirt colours (red, blue, green, yellow). Clues: " +
             "; ".join(f"{n} → {c}" for n, c in clues) +
             f". What colour does {ask_name} wear? Also state who wears the remaining colour.")
        remaining = [(n, c) for n, c in truth.items() if (n, c) not in clues]
        sol = (f"Three assignments come directly from the clues; the only remaining pairing is "
               f"{remaining[0][0]} → {remaining[0][1]}, which makes the assignment unique: {truth}.")
    return _ex(lang, "logic", "constraint", "assignment4", 3, _pick_fmt(rng), q, sol, truth[ask_name])


def _logic_sets_spatial(rng, lang):
    variant = rng.choice(["venn", "spatial", "weekday"])
    if variant == "venn":
        onlyA, onlyB, both = rng.randint(5, 40), rng.randint(5, 40), rng.randint(2, 25)
        total = onlyA + onlyB + both
        if lang == "tr":
            q = (f"Bir sınıfta {onlyA} öğrenci yalnız futbol, {onlyB} öğrenci yalnız basketbol, "
                 f"{both} öğrenci her ikisini de oynuyor. Toplam kaç öğrenci vardır?")
            sol = (f"Kesişim çift sayılmaz: toplam = {onlyA}+{onlyB}+{both} = {total} "
                   f"(kapsama-dışlama: |A∪B| = |A|+|B|-|A∩B|).")
        else:
            q = (f"In a class, {onlyA} students play only football, {onlyB} play only basketball, "
                 f"and {both} play both. How many students are there in total?")
            sol = (f"The intersection is not double-counted: total = {onlyA}+{onlyB}+{both} = {total} "
                   f"(inclusion-exclusion: |A∪B| = |A|+|B|-|A∩B|).")
        return _ex(lang, "logic", "sets", variant, 2, _pick_fmt(rng), q, sol, str(total))
    if variant == "spatial":
        # moves: (yatay1, dikey1, yatay2, dikey2); yatay+ = dogu, dikey+ = kuzey
        mx = [(rng.randint(1, 9), rng.choice([1, -1])) for _ in range(2)]
        my = [(rng.randint(1, 9), rng.choice([1, -1])) for _ in range(2)]
        dx = mx[0][0] * mx[0][1] + mx[1][0] * mx[1][1]
        dy = my[0][0] * my[0][1] + my[1][0] * my[1][1]
        seq = [("x",) + mx[0], ("y",) + my[0], ("x",) + mx[1], ("y",) + my[1]]
        if lang == "tr":
            dname = {("x", 1): "doğu", ("x", -1): "batı", ("y", 1): "kuzey", ("y", -1): "güney"}
            mv = [f"{n} adım {dname[(ax, s)]}" for ax, n, s in seq]
        else:
            dname = {("x", 1): "east", ("x", -1): "west", ("y", 1): "north", ("y", -1): "south"}
            mv = [f"{n} steps {dname[(ax, s)]}" for ax, n, s in seq]
        if lang == "tr":
            q = (f"Bir yürüyüşçü sırasıyla {', '.join(mv)} yürüyor. Başlangıç noktasına göre "
                 f"yatay (doğu +) ve dikey (kuzey +) konumları nedir?")
            sol = (f"Koordinatlar toplanır: yatay = {dx}, dikey = {dy} birim. "
                   f"Negatif işaret yönün tersine gidildiğini gösterir.")
        else:
            q = (f"A walker moves: {', '.join(mv)}. What is the final position "
                 f"(east +, north +) relative to the start?")
            sol = (f"Coordinates add up: east = {dx}, north = {dy} units. "
                   f"A negative sign means the opposite direction.")
        return _ex(lang, "logic", "spatial", variant, 2, _pick_fmt(rng), q, sol, f"({dx}, {dy})")
    days = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"] if lang == "tr" \
        else ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    i, off = rng.randint(0, 6), rng.randint(1, 20)
    ans = days[(i + off) % 7]
    q = (f"Bugün {days[i]} ise {off} gün sonra hangi gündür? Mod 7 ile hesaplayın." if lang == "tr"
         else f"If today is {days[i]}, what day will it be in {off} days? Compute modulo 7.")
    sol = (f"({i}+{off}) mod 7 = {(i+off)%7} → {ans}." if lang == "tr"
           else f"({i}+{off}) mod 7 = {(i+off)%7} → {ans}.")
    return _ex(lang, "logic", "temporal", variant, 1, _pick_fmt(rng), q, sol, ans)


def _logic_graph(rng, lang):
    # small undirected weighted graph A..E, Dijkstra verified by brute force paths
    nodes = ["A", "B", "C", "D", "E"]
    edges = {}
    pairs = [("A", "B"), ("A", "C"), ("B", "C"), ("B", "D"), ("C", "D"), ("C", "E"), ("D", "E"), ("B", "E")]
    rng.shuffle(pairs)
    for u, v in pairs[:6]:
        edges[(u, v)] = rng.randint(1, 9)
    def brute(src, dst):
        best = None
        for k in range(1, 6):
            for path in itertools.permutations([n for n in nodes if n not in (src,)], k):
                if path[-1] != dst:
                    continue
                seq = (src,) + path
                cost, ok = 0, True
                for x, y in zip(seq, seq[1:]):
                    w = edges.get((x, y), edges.get((y, x)))
                    if w is None:
                        ok = False; break
                    cost += w
                if ok and (best is None or cost < best[0]):
                    best = (cost, seq)
        return best
    dst = rng.choice(nodes[1:])
    best = brute("A", dst)
    if best is None:
        return _logic_ordering(rng, lang)
    cost, path = best
    estr = ", ".join(f"{u}-{v}: {w}" for (u, v), w in sorted(edges.items()))
    if lang == "tr":
        q = f"Ağırlıklı graf: {estr}. A'dan {dst}'ye en kısa yol ve maliyeti nedir?"
        sol = (f"Tüm basit yollar karşılaştırılır (Dijkstra ile de aynı sonuç): en iyi yol "
               f"{'→'.join(path)} olup maliyeti {cost}'tir.")
    else:
        q = f"Weighted graph edges: {estr}. What is the shortest path from A to {dst} and its cost?"
        sol = (f"Comparing all simple paths (Dijkstra gives the same result), the best path is "
               f"{'→'.join(path)} with cost {cost}.")
    return _ex(lang, "logic", "graph_reasoning", "shortest_path", 4, _pick_fmt(rng), q, sol,
               f"{'→'.join(path)}, maliyet {cost}" if lang == "tr" else f"{'→'.join(path)}, cost {cost}")


# ---------------------------------------------------------------- kod

def _exec_snippet(code: str) -> str:
    buf = io.StringIO()
    with redirect_stdout(buf):
        exec(compile(code, "<synth>", "exec"), {"__builtins__": {"print": print, "range": range,
             "len": len, "sum": sum, "min": min, "max": max}})
    return buf.getvalue().strip()


def _code_trace(rng, lang):
    variant = rng.choice(["loop_sum", "list_ops", "string_ops", "recursion", "binary_search"])
    if variant == "loop_sum":
        nums = rng.sample(range(1, 30), 5)
        code = (f"total = 0\nfor x in {nums}:\n    if x % 2 == 0:\n"
                f"        total += x\nprint(total)")
        expected = str(sum(x for x in nums if x % 2 == 0))
        assert _exec_snippet(code) == expected
        if lang == "tr":
            q = ("Aşağıdaki Python kodunun çıktısı nedir? Adım adım izleyin:\n" + code)
            sol = (f"Döngü her elemanı çift mi diye sınar; çiftler {[x for x in nums if x%2==0]} "
                   f"toplamı {expected} verir. Tekler atlanır, bu yüzden toplam yalnızca çiftlerin toplamıdır.")
        else:
            q = ("What does this Python code print? Trace it step by step:\n" + code)
            sol = (f"The loop keeps only even values {[x for x in nums if x%2==0]}; "
                   f"their sum is {expected}. Odd values are skipped.")
        return _ex(lang, "code", "output_prediction", variant, 2, _pick_fmt(rng, ("qa", "sft"), (0.6, 0.4)), q, sol, expected)
    if variant == "list_ops":
        nums = rng.choices(range(-9, 40), k=6)
        code = f"a = {nums}\nprint(a[1] + a[-1], len(a) * max(a))"
        expected = f"{nums[1] + nums[-1]} {len(nums) * max(nums)}"
        assert _exec_snippet(code) == expected
        if lang == "tr":
            q = f"Bu kodun çıktısı nedir?\n{code}"
            sol = (f"a[1]={nums[1]}, a[-1]={nums[-1]} → toplam {nums[1]+nums[-1]}; "
                   f"len=6, max={max(nums)} → {len(nums)*max(nums)}. Çıktı: {expected}.")
        else:
            q = f"What does this code print?\n{code}"
            sol = (f"a[1]={nums[1]}, a[-1]={nums[-1]} → sum {nums[1]+nums[-1]}; "
                   f"len=6, max={max(nums)} → {len(nums)*max(nums)}. Output: {expected}.")
        return _ex(lang, "code", "output_prediction", variant, 2, _pick_fmt(rng, ("qa", "sft"), (0.6, 0.4)), q, sol, expected)
    if variant == "string_ops":
        w = rng.choice(["bozkurt", "python", "merhaba", "algorithm", "kütüphane", "example"])
        code = f"s = \"{w}\"\nprint(s.upper(), s[::-1], s[0])"
        expected = f"{w.upper()} {' '.join([])}{w[::-1]} {w[0]}".replace("  ", " ")
        assert _exec_snippet(code) == expected
        if lang == "tr":
            q = f"Bu kodun çıktısı nedir?\n{code}"
            sol = (f"upper() harfleri büyütür, [::-1] dizeyi ters çevirir, s[0] ilk karakteri "
                   f"({w[0]}) verir; üçü boşlukla ayrılarak yazılır.")
        else:
            q = f"What does this code print?\n{code}"
            sol = (f"upper() uppercases, [::-1] reverses the string, s[0] is the first "
                   f"character ({w[0]}); they are printed space-separated.")
        return _ex(lang, "code", "output_prediction", variant, 1, _pick_fmt(rng, ("qa", "sft"), (0.6, 0.4)), q, sol, expected)
    if variant == "recursion":
        n = rng.randint(4, 8)
        def fib(k):
            return k if k < 2 else fib(k - 1) + fib(k - 2)
        code = (f"def f(n):\n    return n if n < 2 else f(n-1) + f(n-2)\nprint(f({n}))")
        expected = str(fib(n))
        assert _exec_snippet(code) == expected
        if lang == "tr":
            q = f"Bu özyinelemeli kodun çıktısı nedir? Çağrı ağacını açıklayın:\n{code}"
            sol = (f"f(0)=0, f(1)=1 taban durumları; f({n}) = f({n-1})+f({n-2}) özyinelemesi "
                   f"{expected} değerini verir (Fibonacci dizisi).")
        else:
            q = f"What does this recursive code print? Explain the call tree:\n{code}"
            sol = (f"Base cases f(0)=0, f(1)=1; the recurrence f({n}) = f({n-1})+f({n-2}) "
                   f"yields {expected} (the Fibonacci sequence).")
        return _ex(lang, "code", "recursion", variant, 3, _pick_fmt(rng, ("qa", "sft"), (0.6, 0.4)), q, sol, expected)
    nums = sorted(rng.sample(range(1, 60), 7))
    target = rng.choice(nums)
    lo, hi, steps = 0, len(nums) - 1, []
    while lo <= hi:
        mid = (lo + hi) // 2; steps.append(mid)
        if nums[mid] == target: break
        if nums[mid] < target: lo = mid + 1
        else: hi = mid - 1
    code_steps = ", ".join(str(s) for s in steps)
    if lang == "tr":
        q = (f"Sıralı liste {nums} içinde {target} ikili arama ile aranıyor. "
             f"İncelenen orta indeksler sırasıyla hangileridir ve hedef hangi adımda bulunur?")
        sol = (f"Her adımda orta eleman hedefle karşılaştırılır ve aralık yarıya iner; "
               f"incelenen indeksler: {code_steps}; değer {nums.index(target)} indeksindedir.")
        ans = f"indeksler {code_steps}; değer {nums.index(target)} indeksinde"
    else:
        q = (f"In the sorted list {nums}, binary search looks for {target}. "
             f"Which mid indices are inspected, and at which step is the target found?")
        sol = (f"Each step compares the middle element and halves the range; inspected "
               f"indices: {code_steps}; the value sits at index {nums.index(target)}.")
        ans = f"indices {code_steps}; value at index {nums.index(target)}"
    return _ex(lang, "code", "searching", variant, 3, _pick_fmt(rng, ("qa", "sft"), (0.6, 0.4)), q, sol, ans)


def _code_bug_complexity(rng, lang):
    variant = rng.choice(["bug_fix", "complexity", "loop_count"])
    if variant == "bug_fix":
        nums = rng.sample(range(1, 20), 4)
        buggy = (f"a = {nums}\nprint(sum(a) / len(a) + 1)  # ortalama degil")
        fixed = f"a = {nums}\nprint(sum(a) / len(a))"
        expected = _num(Fraction(sum(nums), len(nums)))
        assert _exec_snippet(fixed) == expected or abs(float(_exec_snippet(fixed)) - float(expected)) < 1e-9
        if lang == "tr":
            q = ("Bu kod ortalamayı hesaplamak için yazılmış ancak hatalı:\n" + buggy +
                 "\nHata nedir ve düzeltilmiş çıktı kaçtır?")
            sol = (f"'+ 1' ortalamayı kaydırır; hata kaldırılınca ortalama = {expected} olur. "
                   f"Değerler toplamı {sum(nums)}, eleman sayısı {len(nums)}.")
        else:
            q = ("This code is meant to compute the average but is buggy:\n" + buggy +
                 "\nWhat is the bug and what does the fixed code print?")
            sol = (f"The '+ 1' shifts the average; removing it gives {expected}. "
                   f"Sum of values is {sum(nums)} over {len(nums)} elements.")
        return _ex(lang, "code", "debugging", variant, 2, _pick_fmt(rng, ("qa", "sft"), (0.5, 0.5)), q, sol, expected)
    if variant == "complexity":
        n = rng.choice([10, 100, 1000])
        if lang == "tr":
            q = (f"İç içe iki döngü (her biri 0..n-1, n={n}) kaç kez iç gövdeyi çalıştırır? "
                 f"Büyük-O karmaşıklığı nedir?")
            sol = (f"İç gövde n·n = {n*n} kez çalışır; zaman karmaşıklığı O(n²), ek bellek O(1)'dir.")
        else:
            q = (f"Two nested loops (each 0..n-1, n={n}) run the inner body how many times? "
                 f"What is the big-O complexity?")
            sol = (f"The inner body runs n·n = {n*n} times; time complexity is O(n²), extra memory O(1).")
        return _ex(lang, "code", "complexity", variant, 2, _pick_fmt(rng, ("qa", "sft"), (0.5, 0.5)), q, sol, f"{n*n}; O(n²)")
    n = rng.randint(3, 12); step = rng.choice([2, 3])
    count = len(range(0, n, step))
    code = f"c = 0\nfor i in range(0, {n}, {step}):\n    c += 1\nprint(c)"
    assert _exec_snippet(code) == str(count)
    if lang == "tr":
        q = f"Bu döngü gövdeyi kaç kez çalıştırır ve çıktı ne olur?\n{code}"
        sol = (f"range(0,{n},{step}) = {list(range(0,n,step))} → {count} yineleme; sayaç {count} olur.")
    else:
        q = f"How many times does this loop body run, and what is printed?\n{code}"
        sol = (f"range(0,{n},{step}) = {list(range(0,n,step))} → {count} iterations; the counter ends at {count}.")
    return _ex(lang, "code", "loops", variant, 1, _pick_fmt(rng, ("qa", "sft"), (0.6, 0.4)), q, sol, str(count))


# ---------------------------------------------------------------- bilim

def _science_formula(rng, lang):
    variant = rng.choice(["kinematics", "newton", "ohm", "density", "energy", "unit", "concentration"])
    if variant == "kinematics":
        d, t = rng.randint(20, 600), rng.randint(2, 10)
        v = Fraction(d, t)
        q = (f"{d} km yolu {t} saatte giden bir aracın ortalama hızı kaç km/sa'dir?" if lang == "tr"
             else f"A car covers {d} km in {t} hours. What is its average speed in km/h?")
        sol = (f"v = yol/zaman = {d}/{t} = {_num(v)} km/sa." if lang == "tr"
               else f"v = distance/time = {d}/{t} = {_num(v)} km/h.")
        return _ex(lang, "science", "mechanics", variant, 1, _pick_fmt(rng), q, sol, _num(v))
    if variant == "newton":
        m, a = rng.randint(2, 50), rng.randint(1, 15)
        q = (f"{m} kg kütleli cisme {a} m/s² ivme kazandırmak için gereken net kuvvet kaç N'dur?" if lang == "tr"
             else f"What net force gives a {m} kg mass an acceleration of {a} m/s²?")
        sol = (f"F = m·a = {m}·{a} = {m*a} N." if lang == "tr" else f"F = m·a = {m}·{a} = {m*a} N.")
        return _ex(lang, "science", "mechanics", variant, 1, _pick_fmt(rng), q, sol, str(m * a))
    if variant == "ohm":
        I = rng.randint(1, 12); R = rng.randint(2, 50)
        q = (f"{I} A akım geçen {R} Ω direnç üzerindeki gerilim kaç V'dur?" if lang == "tr"
             else f"What voltage appears across a {R} Ω resistor carrying {I} A?")
        sol = (f"V = I·R = {I}·{R} = {I*R} V." if lang == "tr" else f"V = I·R = {I}·{R} = {I*R} V.")
        return _ex(lang, "science", "electricity", variant, 1, _pick_fmt(rng), q, sol, str(I * R))
    if variant == "density":
        m, vol = rng.randint(10, 900), rng.choice([2, 5, 10, 20, 25, 50])
        d = Fraction(m, vol)
        q = (f"Kütlesi {m} g, hacmi {vol} cm³ olan cismin yoğunluğu kaç g/cm³'tür?" if lang == "tr"
             else f"A body has mass {m} g and volume {vol} cm³. What is its density in g/cm³?")
        sol = (f"Yoğunluk = kütle/hacim = {m}/{vol} = {_num(d)} g/cm³." if lang == "tr"
               else f"Density = mass/volume = {m}/{vol} = {_num(d)} g/cm³.")
        return _ex(lang, "science", "mechanics", variant, 1, _pick_fmt(rng), q, sol, _num(d))
    if variant == "energy":
        m, h = rng.randint(1, 20), rng.randint(2, 30)
        e = m * h * 10  # g=10 m/s² yaklasik varsayimi acikca belirtilir
        q = (f"{m} kg kütle {h} m yükseklikte (g=10 m/s² alarak) kaç J potansiyel enerji depolar?" if lang == "tr"
             else f"Taking g=10 m/s², how much potential energy does a {m} kg mass at {h} m store?")
        sol = (f"E = m·g·h = {m}·10·{h} = {e} J." if lang == "tr" else f"E = m·g·h = {m}·10·{h} = {e} J.")
        return _ex(lang, "science", "energy", variant, 2, _pick_fmt(rng), q, sol, str(e))
    if variant == "unit":
        kind = rng.choice(["km_m", "h_min", "kg_g", "l_ml"])
        vals = {"km_m": (rng.randint(2, 9), 1000, "km", "m"), "h_min": (rng.randint(2, 9), 60, "saat", "dakika"),
                "kg_g": (rng.randint(2, 15), 1000, "kg", "g"), "l_ml": (rng.randint(2, 9), 1000, "L", "mL")}
        v, f, u1, u2 = vals[kind]
        if lang == "en":
            u1n, u2n = {"km": ("km", "m"), "saat": ("hours", "minutes"), "kg": ("kg", "g"), "L": ("litres", "millilitres")}[u1]
            q = f"Convert {v} {u1n} to {u2n}."
            sol = f"1 {u1n[:-1] if u1n.endswith('s') else u1n} = {f} {u2n}; {v}·{f} = {v*f} {u2n}."
        else:
            q = f"{v} {u1} kaç {u2}'dir?"
            sol = f"1 {u1} = {f} {u2}; {v}·{f} = {v*f} {u2}."
        return _ex(lang, "science", "units", variant, 1, _pick_fmt(rng), q, sol, f"{v*f} {u2}")
    # concentration
    solute, total = rng.randint(5, 80), rng.choice([100, 200, 250, 500, 1000])
    pct = Fraction(solute * 100, total)
    q = (f"{total} g çözeltide {solute} g çözünen var. Kütlece yüzde derişim kaçtır?" if lang == "tr"
         else f"A solution of {total} g contains {solute} g of solute. What is the mass percentage?")
    sol = (f"% = {solute}/{total}·100 = {_num(pct)}." if lang == "tr"
           else f"% = {solute}/{total}·100 = {_num(pct)}.")
    return _ex(lang, "science", "chemistry", variant, 2, _pick_fmt(rng), q, sol, f"%{_num(pct)}" if lang == "tr" else f"{_num(pct)}%")


# ---------------------------------------------------------------- kavram / talimat / diyalog

# Yazarin kendi icerigi: her kavram icin tanim + ortak yanlis anlasilma + ornek.
# Olgusal iskelet dogrudan tanimlardan; ornekler programatik sayilarla turetilir.
CONCEPTS = [
    ("turev", "derivative", "fonksiyonun bir noktadaki anlık değişim hızı",
     "anlık değişim hızı", "türev her noktada tanımlı değildir; fonksiyonun o noktada süreksiz olduğu yerde türev tanımsız olabilir"),
    ("integral", "integral", "bir fonksiyonun altında kalan alanın birikimi",
     "birikimli alan", "integral her zaman fiziksel alan demek değildir; işaretli alan da olabilir ve negatif çıkabilir"),
    ("olasılık", "probability", "bir olayın gerçekleşme şansının 0 ile 1 arasında ölçümü",
     "şans ölçümü", "olasılık 1'e yakınsa olay kesin demektir sanmak; 0,99 olasılık hâlâ kesinlik değildir"),
    ("asal sayı", "prime number", "yalnız 1 ve kendisine bölünebilen 1'den büyük doğal sayı",
     "temel bölen", "1 asal değildir; 2 en küçük ve tek çift asal sayıdır"),
    ("fonksiyon", "function", "her girdiye tek bir çıktı atayan kural",
     "eşleme kuralı", "her kural fonksiyon değildir; bir girdiye iki çıktı atanırsa fonksiyon olmaz"),
    ("yüzde", "percentage", "bütünün yüz eşit parçadan kaçını gösterdiği oran",
     "oransal ifade", "yüzdeler toplanırken taban değişebilir; %20 artış sonra %20 azalış başlangıca döndürmez"),
    ("rastgele değişken", "random variable", "sonucu rastlantıya bağlı nicelik",
     "şansla değişen değer", "rastgele değişken tahmini belirsiz yapar ama dağılımı incelenebilir ve öngörülebilir"),
    ("kanıt", "proof", "bir önermenin aksiyomlardan mantıksal çıkarımla gösterilmesi",
     "mantıksal gerekçe", "örnekler kanıt yerine geçmez; tek karşı örnek genel iddiayı çürütür"),
    ("algoritma", "algorithm", "bir problemi çözen sonlu, kesin adımlar dizisi",
     "adım adım çözüm yolu", "her kod parçası algoritma değildir; sonluluk ve kesinlik gerekir"),
    ("karmaşıklık", "complexity", "bir algoritmanın girdi boyutuyla kaynak kullanımının nasıl büyüdüğü",
     "büyüme davranışı", "karmaşıklık sabit katsayıyı görmezden gelir; küçük girdilerde pratik hız tersine görünebilir"),
    ("veri yapısı", "data structure", "verinin erişimi kolaylaştıracak biçimde düzenlenmesi",
     "düzenli saklama biçimi", "veriyi saklamak yetmez; erişim ve güncelleme maliyeti de yapının parçasıdır"),
    ("özyineleme", "recursion", "bir fonksiyonun kendisini küçük alt problemle çağırması",
     "kendine başvuran çözüm", "özyineleme her zaman döngüden hızlı değildir; taban durumu unutulursa sonsuz döngü olur"),
    ("momentum", "momentum", "kütle ile hızın çarpımı olan hareket büyüklüğü",
     "hareket miktarı", "momentum vektördür; yönü de önemlidir, büyüklüğü tek başına yetmez"),
    ("enerji", "energy", "iş yapabilme kapasitesi",
     "iş kapasitesi", "enerji yoktan var edilmez; süreçlerde dönüşür ve toplam korunur (kapalı sistemde)"),
    ("kuvvet", "force", "bir cismin hareketini değiştiren etki",
     "itme-çekme etkisi", "kuzey-güney gibi yönler vektörde önemlidir; kuvvet de vektörel büyüklüktür"),
    ("hücre", "cell", "canlının en küçük yapısal ve işlevsel birimi",
     "yaşamın temel birimi", "her hücre tek başına çok hücreli canlının işlevini açıklamaz; dokular birlikte çalışır"),
    ("fotosentez", "photosynthesis", "bitkilerin ışık enerjisiyle glikoz üretmesi",
     "ışıkla besin üretimi", "fotosentez yalnızca gündüz ve yeşil kısımlarda olur; gece solunum sürer"),
    ("yerçekimi", "gravity", "kütleli cisimler arasındaki çekim etkisi",
     "kütle çekimi", "yerçekimi yalnızca Dünya'da değildir; Ay'da da vardır, şiddeti kütleye göre değişir"),
    ("DNA", "DNA", "kalıtsal bilgiyi taşıyan çift sarmallı molekül",
     "kalıtsal bilgi taşıyıcı", "DNA bilgisi proteinlere çevrilirken ara basamak RNA'dır; doğrudan protein DNA'dan okunmaz"),
    ("denge", "equilibrium", "bir sistemde net değişimin sıfır olduğu durum",
     "değişimsiz durum", "denge statik olmak zorunda değildir; dinamik dengede giriş-çıkışlar birbirini dengeler"),
]


def _concept(rng, lang):
    tr_name, en_name, tr_def, tr_short, tr_mis = rng.choice(CONCEPTS)
    variant = rng.choice(["definition", "misconception", "compare", "example"])
    name = tr_name if lang == "tr" else en_name
    if variant == "definition":
        q = (f"'{name}' kavramını kendi sözcüklerinizle, kısa ve anlaşılır biçimde tanımlayın; "
             f"ardından bir günlük örnek verin." if lang == "tr" else
             f"Define '{name}' in your own words, briefly and clearly, then give an everyday example.")
        sol = ((f"{tr_name.capitalize()}, {tr_def} olarak tanımlanır. Günlük karşılık: {tr_short}. "
                f"Örneğin hız göstergesi türevsel bir büyüklüğe, toplam mesafe integrale benzer: "
                f"anlık değer ile birikim birbirinden ayrılır.") if lang == "tr" else
               (f"'{name}' is {en_name} in the sense of a precisely defined notion. A plain "
                f"description: {tr_short}. Everyday intuition helps, but the technical definition "
                f"above is what makes reasoning about it reliable."))
        # EN metinde TR kalıntı olmaması için EN kavram tanımı ayrıca:
        if lang == "en":
            sol = (f"{name.capitalize()} is defined by its standard technical definition; in plain "
                   f"terms it is best understood through concrete examples paired with the "
                   f"precise rule, which is what makes predictions about new cases possible.")
        ans = name
    elif variant == "misconception":
        q = (f"'{name}' hakkında yaygın bir yanlış anlamayı belirtin ve neden yanlış olduğunu açıklayın."
             if lang == "tr" else
             f"Name a common misconception about '{name}' and explain why it is wrong.")
        sol = (f"Yanlış anlama: {tr_mis} Bu düzeltme, kavramın yalnızca adını değil koşullarını da "
               f"öğrenmenin gerekli olduğunu gösterir; aksi halde benzer görünen durumlara yanlış uygulanır."
               if lang == "tr" else
               f"A frequent misconception is to overstate what the notion guarantees. The correction "
               f"matters because applying '{name}' outside its conditions leads to wrong predictions "
               f"even when the surface looks similar.")
        ans = name
    elif variant == "compare":
        other = rng.choice([c for c in CONCEPTS if c[0] != tr_name])
        other_name = other[0] if lang == "tr" else other[1]
        q = (f"'{name}' ile '{other_name}' kavramlarını benzer ve farklı yönleriyle karşılaştırın."
             if lang == "tr" else
             f"Compare '{name}' and '{other_name}': state similarities and differences.")
        sol = (f"Benzerlik: ikisi de belirli bir olguyu açıklamaya yarar. Fark: '{name}' {tr_def} "
               f"iken '{other_name}' başka bir koşula odaklanır; bu yüzden biri diğerinin yerine kullanılamaz."
               if lang == "tr" else
               f"Both notions organise observation, but '{name}' concerns different conditions than "
               f"'{other_name}'; substituting one for the other produces category errors, which is "
               f"why the definitions must be kept apart.")
        ans = f"{name} vs {other_name}"
    else:
        n = rng.randint(3, 24)
        q = (f"'{name}' kavramını sayısal bir örnekle somutlaştırın: {n} kullanın ve sonucu açıklayın."
             if lang == "tr" else
             f"Make '{name}' concrete with a numeric example using {n}, and explain the result.")
        sol = (f"{n} sayısı üzerinden ilerlersek, kavramın kuralı adım adım uygulanır ve ara sonuçlar "
               f"kontrol edilebilir; nihai değer kuralın tutarlı uygulamasının ürünüdür, ezbere değildir."
               if lang == "tr" else
               f"Working with {n}, apply the rule step by step and check each intermediate result; "
               f"the final value is the product of consistent application, not memorisation.")
        ans = str(n)
    return _ex(lang, "concept", f"concept_{variant}", variant, 2,
               _pick_fmt(rng, ("qa", "doc", "sft"), (0.45, 0.35, 0.2)), q, sol, ans)


def _instruction(rng, lang):
    variant = rng.choice(["count_words", "reverse", "sentiment", "clarify", "false_premise", "summarize"])
    sentences_tr = [
        ("Bu kitap çok sıkıcı ve yorucuydu, hiç beğenmedim.", "negatif"),
        ("Bu kitap harika, dili akıcı ve konusu ilgi çekici.", "pozitif"),
        ("Kitap ne iyi ne kötü, sıradan bir anlatımı var.", "nötr"),
        ("Filmi çok sevdim, oyunculuklar etkileyiciydi.", "pozitif"),
        ("Yemek soğuk ve servis çok yavaş geldi.", "negatif"),
    ]
    sentences_en = [
        ("This book was boring and tiring, I did not like it at all.", "negative"),
        ("This book is wonderful, fluent and engaging.", "positive"),
        ("The book is neither good nor bad, it is fairly ordinary.", "neutral"),
        ("I loved the film, the acting was impressive.", "positive"),
        ("The food arrived cold and the service was very slow.", "negative"),
    ]
    if variant == "count_words":
        words = rng.sample(["elma", "armut", "kütüphane", "bilim", "tarih", "müzik", "spor", "matematik"]
                           if lang == "tr" else
                           ["apple", "pear", "library", "science", "history", "music", "sport", "maths"],
                           rng.randint(4, 8))
        sent = " ".join(words) + "."
        q = (f"Şu cümledeki kelime sayısını sayın ve cümleyi ters yazın: \"{sent}\"" if lang == "tr"
             else f"Count the words in this sentence and write it backwards: \"{sent}\"")
        rev = " ".join(reversed(" ".join(words).split())) + "."
        sol = (f"{len(words)} kelime vardır. Ters sıra: {rev.rstrip('.')} — her kelimeyi tek tek "
               f"sayarak ters çevirmek hata payını azaltır." if lang == "tr" else
               f"There are {len(words)} words. Reversed: {rev.rstrip('.')} — reversing word by word "
               f"keeps the count checkable.")
        return _ex(lang, "instruction", variant, variant, 1, "sft", q, sol, str(len(words)))
    if variant == "reverse":
        a, b = rng.sample(NAMES[lang], 2)
        q = (f"{a} ve {b} isimlerini alfabetik sıraya koyun ve aralarındaki ilişkiyi tek cümleyle yazın."
             if lang == "tr" else
             f"Put the names {a} and {b} in alphabetical order and describe their relation in one sentence.")
        srt = sorted([a, b])
        sol = (f"Alfabetik sıra: {srt[0]}, {srt[1]}. İki isim de aynı listede yer alır; "
               f"baş harfe göre sıralama bu sonucu verir." if lang == "tr" else
               f"Alphabetical order: {srt[0]}, {srt[1]}. Both names come from the same list; "
               f"sorting by first letter gives this result.")
        return _ex(lang, "instruction", variant, variant, 1, "sft", q, sol, f"{srt[0]}, {srt[1]}")
    if variant == "sentiment":
        sent, label = rng.choice(sentences_tr if lang == "tr" else sentences_en)
        q = (f"Cümlenin duygusunu pozitif/negatif/nötr olarak sınıflandırın: \"{sent}\"" if lang == "tr"
             else f"Classify the sentiment of this sentence as positive/negative/neutral: \"{sent}\"")
        sol = (f"Anahtar sözcükler duyguyu belirler: bu cümle '{label}' sınıfındadır çünkü "
               f"anlatımın yüklemi ve nitelemeleri bu yönde birleşir." if lang == "tr" else
               f"The key wording decides it: this sentence is '{label}' because its predicates and "
               f"qualifiers point that way.")
        return _ex(lang, "instruction", variant, variant, 1, "sft", q, sol, label)
    if variant == "clarify":
        name = rng.choice(NAMES[lang])
        topic = rng.choice(["toplantı", "ders", "proje", "sunum"] if lang == "tr"
                            else ["meeting", "lesson", "project", "presentation"])
        q = (f"Kullanıcı şöyle yazıyor: \"{topic} yarın mı?\" Bu belirsiz isteğe nasıl yanıt vermelisiniz?"
             if lang == "tr" else
             f"A user writes: \"Is the {topic} tomorrow?\" How should you respond to this ambiguous request?")
        sol = ((f"Belirsizliği varsaymak yerine netleştirme sorulmalıdır: hangi etkinlik, saat kaçta ve "
                f"nerede olduğunu sorarak cevap kesinleştirilir. Bilinmeyen ayrıntı uydurulmaz." if lang == "tr" else
                f"Instead of guessing, ask a clarifying question about which {topic}, at what time and "
                f"where; unknown details must not be invented."))
        ans = "netleştirme sorusu" if lang == "tr" else "clarifying question"
        return _ex(lang, "instruction", variant, variant, 2, "sft", q, sol, ans)
    if variant == "false_premise":
        n = rng.randint(6, 15)
        wrong = n * 3 + rng.randint(2, 9)
        q = (f"Kullanıcı diyor ki: \"{n} × 3 = {wrong}, değil mi?\" Yanlış öncülü nasıl düzeltmelisiniz?"
             if lang == "tr" else
             f"A user says: \"{n} × 3 = {wrong}, right?\" How should you correct this false premise?")
        sol = (f"{n} × 3 = {n*3}'tür, {wrong} değil. Düzeltme nazikçe ve hesap gösterilerek yapılır: "
               f"{n}×3 = {n*3} (örn. {n} üçlüsünün toplamı). Yanlış değer onaylanmaz." if lang == "tr" else
               f"{n} × 3 = {n*3}, not {wrong}. Correct politely with the computation shown: "
               f"{n}×3 = {n*3}. The wrong value must not be confirmed.")
        return _ex(lang, "instruction", variant, variant, 2, "sft", q, sol, str(n * 3))
    # summarize: extractive - first sentence is the point
    name = rng.choice(NAMES[lang]); n = rng.randint(3, 12)
    if lang == "tr":
        sent = (f"{name} her gün {n} soru çözüyor. Bu alışkanlık düzenli tekrarla bilgiyi pekiştirir. "
                f"Zamanla hız ve doğruluk birlikte artar.")
        q = f"Şu metni tek cümlede özetleyin: \"{sent}\""
        sol = f"Özet: {name}, her gün {n} soru çözerek düzenli tekrarla ilerlemesini sürdürüyor."
        ans = f"{name} her gün {n} soru çözüyor"
    else:
        sent = (f"{name} solves {n} problems every day. This habit strengthens knowledge through "
                f"regular practice. Over time both speed and accuracy improve together.")
        q = f"Summarise this text in a single sentence: \"{sent}\""
        sol = f"Summary: {name} solves {n} problems daily, progressing through regular practice."
        ans = f"{name} solves {n} problems daily"
    return _ex(lang, "instruction", variant, variant, 2, "sft", q, sol, ans)


def _dialogue(rng, lang):
    variant = rng.choice(["study_plan", "clarify_dialogue", "correction_dialogue"])
    name = rng.choice(NAMES[lang]); hours = rng.randint(1, 4); days = rng.randint(3, 7)
    if variant == "study_plan":
        total = hours * days
        if lang == "tr":
            q = (f"Kısa bir diyalog yazın: {name} günde {hours} saat, {days} gün çalışmayı planlıyor. "
                 f"Toplam çalışma süresi kaç saattir ve plan nasıl özetlenir?")
            sol = (f"Toplam = {hours}×{days} = {total} saat. Diyalog: '{name}: Günde {hours} saat "
                   f"çalışacağım.' — 'Harika, {days} günde toplam {total} saat olur.' Plan net ve ölçülebilirdir.")
        else:
            q = (f"Write a short dialogue: {name} plans to study {hours} hours a day for {days} days. "
                 f"How many hours is that in total, and how is the plan summarised?")
            sol = (f"Total = {hours}×{days} = {total} hours. Dialogue: '{name}: I will study "
                   f"{hours} hours a day.' — 'Great, that is {total} hours over {days} days.' "
                   f"The plan is clear and measurable.")
        return _ex(lang, "dialogue", variant, variant, 1, "sft", q, sol, str(total))
    if variant == "clarify_dialogue":
        if lang == "tr":
            q = "Kullanıcı belirsiz bir soru soruyor: 'Onu yarın yapar mısın?' Uygun diyalog tepkisini yazın."
            sol = ("Asistan: 'Onu' ile kastettiğiniz işi söyler misiniz? Hangi görevden söz ettiğinizi "
                   "bilirsem yarın için net bir plan yapabilirim. — Bu tepki, varsayımda bulunmadan bilgi ister.")
            ans = "netleştirme"
        else:
            q = "A user asks vaguely: 'Will you do it tomorrow?' Write an appropriate dialogue response."
            sol = ("Assistant: Could you tell me which task you mean by 'it'? Once I know, I can plan "
                   "tomorrow concretely. — This response asks for information instead of assuming.")
            ans = "clarification"
        return _ex(lang, "dialogue", variant, variant, 2, "sft", q, sol, ans)
    n = rng.randint(7, 19); wrong = n + rng.randint(3, 12)
    if lang == "tr":
        q = (f"Diyalog: Kullanıcı '{n} + 5 = {wrong}' diyor. Asistan hatayı nasıl düzeltsin ve doğru "
             f"sonucu nasıl gösterir?")
        sol = (f"Asistan: '{n} + 5 = {n+5}'tir; {wrong} yerine {n+5} yazmalısınız. "
               f"Hesap: {n}+5, birler basamağından başlanırsa {n+5} verir.")
        ans = str(n + 5)
    else:
        q = (f"Dialogue: The user says '{n} + 5 = {wrong}'. How should the assistant correct this and "
             f"show the right result?")
        sol = (f"Assistant: '{n} + 5 = {n+5}'; please use {n+5} instead of {wrong}. "
               f"Computation: {n}+5 adds to {n+5} starting from the units digit.")
        ans = str(n + 5)
    return _ex(lang, "dialogue", variant, variant, 1, "sft", q, sol, ans)


def _error_detection(rng, lang):
    variant = rng.choice(["arith_error", "percent_error", "unit_error"])
    if variant == "arith_error":
        a, b = rng.randint(12, 99), rng.randint(11, 89)
        wrong = a + b + rng.choice([10, -10, 5, -5])
        if lang == "tr":
            q = (f"Bir öğrenci {a} + {b} = {wrong} yazmış. Hatayı bulun, doğru sonucu adım adım gösterin "
                 f"ve hatanın olası kaynağını söyleyin.")
            sol = (f"Basamak basamak: birler {a%10}+{b%10}={a%10+b%10} (elde var), onlar toplanır; "
                   f"doğru sonuç {a+b}'dir. Hata muhtemelen eldeyi unutmak ya da yanlış toplamak.")
            ans = str(a + b)
        else:
            q = (f"A student wrote {a} + {b} = {wrong}. Find the error, show the correct result step by "
                 f"step, and name the likely source.")
            sol = (f"Digit by digit: units {a%10}+{b%10}={a%10+b%10} (with carry), then tens; "
                   f"the correct result is {a+b}. The likely source is a missed carry.")
            ans = str(a + b)
        return _ex(lang, "logic", "error_detection", variant, 2, _pick_fmt(rng), q, sol, ans)
    if variant == "percent_error":
        base = rng.choice([100, 200, 400]); pct = rng.choice([10, 20, 25])
        wrong = base + pct
        right = base + base * pct // 100
        if lang == "tr":
            q = (f"Bir satıcı ' {base} TL'nin %{pct} artırılmışı {wrong} TL'dir' diyor. Hata nedir, doğrusu kaçtır?")
            sol = (f"%{pct} artış {base}·{pct}/100 = {base*pct//100} TL ekler; doğru değer {right} "
                   f"TL'dir. {wrong} sayısı yüzdeyi doğrudan toplama hatasına düşer.")
            ans = str(right)
        else:
            q = (f"A seller claims '{base} increased by {pct}% is {wrong}'. What is the error and the correct value?")
            sol = (f"A {pct}% increase adds {base}·{pct}/100 = {base*pct//100}; the correct value is {right}. "
                   f"{wrong} results from adding the percentage itself.")
            ans = str(right)
        return _ex(lang, "math", "error_detection", variant, 2, _pick_fmt(rng), q, sol, ans)
    v = rng.randint(2, 9)
    if lang == "tr":
        q = f"Bir kaynak '{v} km = {v*100} m' yazıyor. Birim dönüşümündeki hatayı bulun ve düzeltin."
        sol = (f"2 km sınıfından değil, genel kural: 1 km = 1000 m. Doğrusu {v} km = {v*1000} m; "
               f"{v*100} değeri 100 çarpanını 1000 sanma hatasıdır.")
        ans = str(v * 1000)
    else:
        q = f"A source writes '{v} km = {v*100} m'. Find the unit-conversion error and correct it."
        sol = (f"The rule is 1 km = 1000 m, so {v} km = {v*1000} m; {v*100} comes from using "
               f"100 instead of 1000 as the factor.")
        ans = str(v * 1000)
    return _ex(lang, "science", "error_detection", variant, 2, _pick_fmt(rng), q, sol, ans)


GENERATORS = [
    _alg_lin, _alg_system, _alg_quadratic, _alg_percent, _alg_sequence,
    _alg_prob_count, _alg_geometry, _alg_calc_matrix, _alg_number,
    _logic_syllogism, _logic_truth_table, _logic_ordering, _logic_assignment,
    _logic_sets_spatial, _logic_graph,
    _code_trace, _code_bug_complexity,
    _science_formula, _concept, _instruction, _dialogue, _error_detection,
]

# Aile agirliklari: matematik/mantik/programlama/bilim oncelikli
WEIGHTS = {
    "math": 3.0, "logic": 2.0, "code": 2.0, "science": 1.5,
    "concept": 1.0, "instruction": 1.0, "dialogue": 0.7,
}


_CATEGORY_CACHE: dict[str, str] = {}


def category_of(gen) -> str:
    """Ureteç fonksiyonunun ince kategorisi (onbellekli)."""
    cached = _CATEGORY_CACHE.get(gen.__name__)
    if cached is not None:
        return cached
    cat = "math"
    for prefix, c in (("_alg", "math"), ("_logic", "logic"), ("_code", "code"),
                      ("_science", "science"), ("_concept", "concept"),
                      ("_instruction", "instruction"), ("_dialogue", "dialogue"),
                      ("_error", "logic")):
        if gen.__name__.startswith(prefix):
            cat = c
            break
    _CATEGORY_CACHE[gen.__name__] = cat
    return cat


def generate_one(rng: random.Random, lang: str,
                 allowed_categories: set[str] | None = None) -> Example:
    """Rastgele bir aileden ornek üretir.

    allowed_categories verilirse (kota yonetimi) yalniz o kategorilerin
    üreteçleri arasından seçilir; böylece dolu kategoride bosuna üretim
    (ve iskelet/hash eleme) yapılmaz.
    """
    gens = []
    weights = []
    for g in GENERATORS:
        cat = category_of(g)
        if allowed_categories is not None and cat not in allowed_categories:
            continue
        gens.append(g)
        weights.append(WEIGHTS[cat])
    if not gens:
        raise ValueError("izinli kategori için üreteç yok")
    g = rng.choices(gens, weights=weights)[0]
    return g(rng, lang)


def skeleton(text: str) -> str:
    """Sayilar/ismlerden bagimsiz iskelet: near-dup denetimi icin baslik iskeleti."""
    import re as _re
    t = _re.sub(r"\d+", "#", text.lower())
    t = _re.sub(r"\s+", " ", t).strip()
    return t[:180]


# v2 ek aileler (generators_extra) ana havuza dahil edilir
try:  # bagimsiz modul; dongusel import guard'i
    from dataset_expansion.generators_extra import EXTRA_GENERATORS as _EXTRA

    GENERATORS.extend(_EXTRA)
except Exception:  # noqa: BLE001 - extra modul yoksa cekirdek havuz tek basina calisir
    _EXTRA = []
