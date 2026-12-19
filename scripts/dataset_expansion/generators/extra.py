"""Ek programatik aileler (v2): cok adimli matematik, istatistik, kalkulus,
lineer cebir, kimya/fizik hesaplar, planlama, nedensel ve zamansal muhakeme,
veri yapisi izleri. Her aile plant + bagimsiz dogrulama ile calisir."""

from __future__ import annotations

from fractions import Fraction

from dataset_expansion.generators.core import NAMES, OBJECTS, _ex, _num, _pick_fmt


def _alg_multistep(rng, lang):
    variant = rng.choice(["shopping_discount_tax", "two_stage_speed", "work_together"])
    if variant == "shopping_discount_tax":
        n1, p1 = rng.randint(2, 6), rng.randint(10, 80)
        n2, p2 = rng.randint(1, 4), rng.randint(5, 50)
        subtotal = n1 * p1 + n2 * p2
        disc = rng.choice([10, 20])
        after = Fraction(subtotal * (100 - disc), 100)
        tax = rng.choice([10, 20])
        final = after * Fraction(100 + tax, 100)
        if lang == "tr":
            q = (f"Bir müşteri {p1} TL'lik kalemden {n1} adet ve {p2} TL'lik üründen {n2} adet alıyor. "
                 f"%{disc} indirim sonrası %{tax} KDV eklenirse ödenecek tutar kaç TL'dir? Adım adım hesaplayın.")
            sol = (f"Ara toplam = {n1}·{p1}+{n2}·{p2} = {subtotal} TL. İndirim sonrası: "
                   f"{subtotal}·%{100-disc} = {_num(after)} TL. KDV ile: {_num(after)}·%{100+tax} = {_num(final)} TL.")
        else:
            q = (f"A customer buys {n1} items at {p1} dollars and {n2} items at {p2} dollars. "
                 f"After a {disc}% discount and {tax}% tax, how much is paid? Compute step by step.")
            sol = (f"Subtotal = {n1}·{p1}+{n2}·{p2} = {subtotal}. After discount: {_num(after)}. "
                   f"After tax: {_num(final)}.")
        return _ex(lang, "math", "multistep_word", variant, 4, _pick_fmt(rng), q, sol, _num(final))
    if variant == "two_stage_speed":
        v1, t1 = rng.randint(40, 90), rng.randint(2, 5)
        v2, t2 = rng.randint(50, 110), rng.randint(1, 4)
        total_d, total_t = v1 * t1 + v2 * t2, t1 + t2
        avg = Fraction(total_d, total_t)
        if lang == "tr":
            q = (f"Bir araç ilk etapta {t1} saat {v1} km/sa, ikinci etapta {t2} saat {v2} km/sa gidiyor. "
                 f"Toplam ortalama hız kaç km/sa'dir? (Aritmetik ortalama ile karşılaştırın.)")
            sol = (f"Yollar: {v1}·{t1}={v1*t1} km ve {v2}·{t2}={v2*t2} km, toplam {total_d} km; "
                   f"süre {total_t} sa. Ortalama = {total_d}/{total_t} = {_num(avg)} km/sa "
                   f"(hızların düz ortalaması {_num(Fraction(v1+v2,2))} olurdu; süreler eşit olmadığı için ağırlıklı ortalama doğrudur).")
        else:
            q = (f"A car goes {v1} km/h for {t1} hours, then {v2} km/h for {t2} hours. "
                 f"What is the overall average speed? (Compare with the plain mean of speeds.)")
            sol = (f"Distances: {v1*t1} km and {v2*t2} km, total {total_d} km in {total_t} h. "
                   f"Average = {total_d}/{total_t} = {_num(avg)} km/h (the plain mean {_num(Fraction(v1+v2,2))} "
                   f"would be wrong because the times differ).")
        return _ex(lang, "math", "multistep_word", variant, 3, _pick_fmt(rng), q, sol, _num(avg))
    r1, r2 = rng.randint(2, 9), rng.randint(3, 12)
    t = rng.choice([6, 12, 24, 60])  # birlikte tam bolunecek sure
    if t % r1 or t % r2:
        t = 36
    w1, w2 = Fraction(t, r1), Fraction(t, r2)
    if lang == "tr":
        q = (f"Bir işi tek başına birinci işçi {r1} günde, ikinci işçi {r2} günde bitiriyor. "
             f"Birlikte kaç günde bitirirler? Günlük iş paylarından hesaplayın.")
        sol = (f"Günlük paylar: 1/{r1} ve 1/{r2}; toplam = {_num(Fraction(1,r1)+Fraction(1,r2))} iş/gün. "
               f"Süre = 1/({_num(Fraction(1,r1)+Fraction(1,r2))}) = {_num(Fraction(1,1)/(Fraction(1,r1)+Fraction(1,r2)))} gün; "
               f"{t} günlük ortak katta paylar {w1.numerator}+{w2.numerator} = {t} birim işi doğrular.")
    else:
        q = (f"Alone, the first worker finishes a job in {r1} days and the second in {r2} days. "
             f"Working together, how many days do they need? Use daily work rates.")
        sol = (f"Daily rates: 1/{r1} and 1/{r2}; combined {_num(Fraction(1,r1)+Fraction(1,r2))} jobs/day. "
               f"Time = {_num(Fraction(1,1)/(Fraction(1,r1)+Fraction(1,r2)))} days.")
    ans = Fraction(1, 1) / (Fraction(1, r1) + Fraction(1, r2))
    return _ex(lang, "math", "multistep_word", variant, 3, _pick_fmt(rng), q, sol, _num(ans))


def _alg_stats(rng, lang):
    variant = rng.choice(["mean_median", "variance", "weighted", "chart_change"])
    if variant == "chart_change":
        y1 = rng.randint(20, 80); pct = rng.choice([10, 20, 25, 50])
        y2 = Fraction(y1 * (100 + pct), 100)
        if lang == "tr":
            q = (f"Bir kütüphanenin üye sayısı 2024'te {y1}, 2025'te {_num(y2)} olmuştur. "
                 f"Yıllık yüzde değişim kaçtır ve bu artış mı azalış mıdır?")
            sol = (f"Değişim = ({_num(y2)}-{y1})/{y1}·100 = %{pct}; değer büyüdüğü için artıştır. "
                   f"Taban {y1} alındığı için yüzde doğrudan {pct} bulunur.")
        else:
            q = (f"A library had {y1} members in 2024 and {_num(y2)} in 2025. "
                 f"What is the yearly percentage change, and is it an increase or decrease?")
            sol = (f"Change = ({_num(y2)}-{y1})/{y1}·100 = {pct}%; the value grew, so it is an increase "
                   f"relative to base {y1}.")
        return _ex(lang, "math", "statistics", variant, 2, _pick_fmt(rng), q, sol, f"%{pct} artış" if lang == "tr" else f"{pct}% increase")
    data = sorted(rng.randint(1, 50) for _ in range(6))
    mean = Fraction(sum(data), len(data))
    median = Fraction(data[2] + data[3], 2)
    if variant == "variance":
        d = [x - mean for x in data]
        var = sum(x * x for x in d) / len(d)
        if lang == "tr":
            q = f"Veri: {data}. Ortalamayı ve varyansı (popülasyon, N'e bölerek) hesaplayın."
            sol = (f"Ortalama = {sum(data)}/{len(data)} = {_num(mean)}. Sapmaların kareleri ortalaması "
                   f"varyansı verir: {_num(var)}.")
        else:
            q = f"Data: {data}. Compute the mean and the (population) variance."
            sol = (f"Mean = {sum(data)}/{len(data)} = {_num(mean)}. Averaging squared deviations "
                   f"from the mean gives variance {_num(var)}.")
        return _ex(lang, "math", "statistics", variant, 4, _pick_fmt(rng), q, sol, f"ort {_num(mean)}, var {_num(var)}" if lang == "tr" else f"mean {_num(mean)}, var {_num(var)}")
    if variant == "weighted":
        values = [rng.randint(40, 100) for _ in range(3)]
        weights = [rng.choice([1, 2, 3]) for _ in range(3)]
        wm = Fraction(sum(v * w for v, w in zip(values, weights)), sum(weights))
        if lang == "tr":
            q = (f"Üç sınavın puanları {values}, ağırlıkları {weights} (sırasıyla) ise ağırlıklı ortalama kaçtır?")
            sol = (f"Ağırlıklı toplam = {'+'.join(f'{v}·{w}' for v, w in zip(values, weights))} = "
                   f"{sum(v*w for v,w in zip(values,weights))}; ağırlık toplamı {sum(weights)}; sonuç {_num(wm)}.")
        else:
            q = (f"Exam scores are {values} with weights {weights} (respectively). What is the weighted mean?")
            sol = (f"Weighted sum = {'+'.join(f'{v}·{w}' for v, w in zip(values, weights))} = "
                   f"{sum(v*w for v,w in zip(values,weights))}; total weight {sum(weights)}; result {_num(wm)}.")
        return _ex(lang, "math", "statistics", variant, 3, _pick_fmt(rng), q, sol, _num(wm))
    if lang == "tr":
        q = f"Veri: {data}. Aritmetik ortalama ile medyanı (ortanca) hesaplayın; hangisi daha büyük?"
    else:
        q = f"Data: {data}. Compute the arithmetic mean and the median; which is larger?"
        sol = (f"Mean = {sum(data)}/6 = {_num(mean)}; median = ({data[2]}+{data[3]})/2 = {_num(median)}; "
               f"the larger one is {'the mean' if mean > median else 'the median'} (ties are possible).")
    if lang == "tr":
        sol = (f"Ortalama = {sum(data)}/6 = {_num(mean)}; medyan = ({data[2]}+{data[3]})"
               f"/2 = {_num(median)}; büyük olan {'ortalamadır' if mean>median else 'medyandır' if median>mean else 'ikisi de eşittir'}.")
        ans = "ortalama" if mean > median else "medyan" if median > mean else "eşit"
    else:
        ans = "mean" if mean > median else "median" if median > mean else "equal"
    return _ex(lang, "math", "statistics", variant, 2, _pick_fmt(rng), q, sol,
               f"ort {_num(mean)}, med {_num(median)} ({ans} büyük)" if lang == "tr" else f"mean {_num(mean)}, median {_num(median)} ({ans} larger)")


def _alg_bayes_vertex_limit(rng, lang):
    variant = rng.choice(["bayes_table", "quadratic_vertex", "limit_rational", "tangent"])
    if variant == "bayes_table":
        # counts table: disease/condition vs test result
        sick_pos, sick_neg = rng.choice([(90, 10), (80, 20), (95, 5)])
        well_pos, well_neg = rng.choice([(20, 980), (50, 950), (10, 990)])
        p = Fraction(sick_pos, sick_pos + well_pos)
        if lang == "tr":
            q = (f"1000 kişilik tabloda hasta olanların {sick_pos}'u testi pozitif, {sick_neg}'u negatif; "
                 f"sağlıklıların {well_pos}'u pozitif, {well_neg}'u negatif çıkıyor. Testi pozitif çıkan "
                 f"birinin hasta olma olasılığı (sonuçsal olasılık) kaçtır?")
            sol = (f"Pozitif çıkanların toplamı = {sick_pos}+{well_pos} = {sick_pos+well_pos}; "
                   f"bunların {sick_pos}'u hastadır. Koşullu olasılık = {sick_pos}/{sick_pos+well_pos} = {_num(p)} "
                   f"(Bayes: taban oran küçük olduğundan pozitif sonucun bile kesinlik vermediği görülür).")
        else:
            q = (f"In a table of 1000 people, {sick_pos} of the sick test positive and {sick_neg} negative; "
                 f"{well_pos} of the healthy test positive and {well_neg} negative. Given a positive test, "
                 f"what is the probability of being sick?")
            sol = (f"Total positives = {sick_pos}+{well_pos} = {sick_pos+well_pos}, of which {sick_pos} are sick. "
                   f"P(sick|positive) = {sick_pos}/{sick_pos+well_pos} = {_num(p)} (Bayes: a small base rate "
                   f"means even a positive result is far from certain).")
        return _ex(lang, "math", "probability_bayes", variant, 4, _pick_fmt(rng), q, sol, _num(p))
    if variant == "quadratic_vertex":
        a = rng.choice([1, 2, -1, -2]); h = rng.randint(-6, 6); k = rng.randint(-5, 15)
        # f(x)=a(x-h)^2+k expanded check
        x0 = h
        if lang == "tr":
            q = (f"f(x) = {a}(x-({h}))²+{k} parabolasının tepe noktası ve tepe değeri nedir? "
                 f"Parabolanın açıldığı yönü de söyleyin.")
            sol = (f"Tepe biçimi a(x-h)²+k olduğundan tepe noktası ({h}, {k})'dir; a={a} "
                   f"{'pozitif olduğundan parabol yukarı açılır (minimum tepe değerindedir).' if a>0 else 'negatif olduğundan parabol aşağı açılır (maksimum tepe değerindedir).'}")
        else:
            q = f"For f(x) = {a}(x-({h}))²+{k}, what are the vertex and vertex value, and which way does it open?"
            sol = (f"In vertex form a(x-h)²+k the vertex is ({h}, {k}); a={a} means it opens "
                   f"{'upward' if a>0 else 'downward'}.")
        return _ex(lang, "math", "calculus_optimization", variant, 3, _pick_fmt(rng), q, sol,
                   f"({h}, {k})" )
    if variant == "limit_rational":
        # lim_{x->h} (x^2 - h^2)/(x-h) = 2h ; choose h
        h = rng.randint(2, 9)
        if lang == "tr":
            q = f"lim(x→{h}) (x²-{h*h})/(x-{h}) limitini faktörlere ayırarak hesaplayın."
            sol = (f"x²-{h*h} = (x-{h})(x+{h}) olduğundan oran = x+{h} (x≠{h} için); "
                   f"x→{h} iken limit = {h}+{h} = {2*h}. Paydanın sıfır olması limiti tanımsız yapmaz, sadeleşme sonrası değer alınır.")
        else:
            q = f"Compute lim(x→{h}) (x²-{h*h})/(x-{h}) by factoring."
            sol = (f"x²-{h*h} = (x-{h})(x+{h}), so the ratio equals x+{h} for x≠{h}; as x→{h} "
                   f"the limit is {h}+{h} = {2*h}. A zero denominator does not make the limit undefined "
                   f"because we evaluate after cancelling.")
        return _ex(lang, "math", "calculus_limits", variant, 3, _pick_fmt(rng), q, sol, str(2 * h))
    a, x0 = rng.randint(1, 6), rng.randint(1, 6)
    # f(x)=a x^2, tangent at x0: y = 2a x0 (x-x0)+a x0^2
    if lang == "tr":
        q = f"f(x)={a}x² eğrisinin x={x0} noktasındaki teğet doğrusunun denklemini yazın."
        sol = (f"f'({x0}) = {2*a*x0} eğimdir; doğru: y-{a*x0*x0} = {2*a*x0}(x-{x0}), "
               f"y = {2*a*x0}x + ({a*x0*x0 - 2*a*x0*x0}).")
        ans = f"y = {2*a*x0}x - {a*x0*x0}"
    else:
        q = f"Write the tangent line to f(x)={a}x² at x={x0}."
        sol = (f"The slope is f'({x0}) = {2*a*x0}; the line is y-{a*x0*x0} = {2*a*x0}(x-{x0}).")
        ans = f"y = {2*a*x0}x - {a*x0*x0}"
    return _ex(lang, "math", "calculus_tangent", variant, 4, _pick_fmt(rng), q, sol, ans)


def _alg_vectors_geometry2(rng, lang):
    variant = rng.choice(["dot_product", "similar_triangles", "polygon_angles", "circle_circumference"])
    if variant == "dot_product":
        u = [rng.randint(-5, 9), rng.randint(-5, 9)]
        v = [rng.randint(-5, 9), rng.randint(-5, 9)]
        ans = u[0] * v[0] + u[1] * v[1]
        if lang == "tr":
            q = f"u=({u[0]}, {u[1]}) ve v=({v[0]}, {v[1]}) vektörlerinin iç çarpımı kaçtır? Dik olduklarını nasıl anlarsınız?"
            sol = (f"u·v = {u[0]}·{v[0]}+{u[1]}·{v[1]} = {ans}. İç çarpım 0 ise vektörler diktir; burada sonuç {ans} olduğundan dik değildirler (sıfır durumunda dik olurlardı).")
        else:
            q = f"What is the dot product of u=({u[0]}, {u[1]}) and v=({v[0]}, {v[1]})? When would they be perpendicular?"
            sol = (f"u·v = {u[0]}·{v[0]}+{u[1]}·{v[1]} = {ans}. They are perpendicular exactly when the dot product is 0; "
                   f"here it is {ans}, so they are not.")
        return _ex(lang, "math", "linear_algebra_vectors", variant, 2, _pick_fmt(rng), q, sol, str(ans))
    if variant == "similar_triangles":
        k = rng.choice([2, 3, 4])
        small_side = rng.randint(3, 12)
        other_small = rng.randint(3, 12)
        big_side, other_big = small_side * k, other_small * k
        if lang == "tr":
            q = (f"Benzer iki üçgenden küçüğünün bir kenarı {small_side} cm, büyüğünün karşılık gelen kenarı "
                 f"{big_side} cm'dir. Küçüğün başka kenarı {other_small} cm ise büyüğünün karşılık gelen "
                 f"kenarı kaç cm'dir? (Benzerlik oranını bulun.)")
            sol = (f"Oran = {big_side}/{small_side} = {k}; büyüğün kenarı = {other_small}·{k} = {other_big} cm.")
        else:
            q = (f"Two similar triangles: the smaller has a side {small_side} cm, the larger's corresponding "
                 f"side is {big_side} cm. If another side of the smaller is {other_small} cm, what is the "
                 f"corresponding side of the larger?")
            sol = (f"Ratio = {big_side}/{small_side} = {k}; the larger side = {other_small}·{k} = {other_big} cm.")
        return _ex(lang, "math", "geometry_similarity", variant, 3, _pick_fmt(rng), q, sol, str(other_big))
    if variant == "polygon_angles":
        n = rng.randint(5, 9)
        total = (n - 2) * 180
        if lang == "tr":
            q = f"{n} kenarlı bir çokgenin iç açıları toplamı kaç derecedir? Bir kenarının dış açısını da hesaplayın."
            sol = (f"Toplam = (n-2)·180 = {n-2}·180 = {total}°. Düzgün çokgende dış açı = 360/{n} = {_num(Fraction(360,n))}°.")
        else:
            q = f"What is the sum of interior angles of a {n}-gon? Also compute one exterior angle."
            sol = (f"Sum = (n-2)·180 = {n-2}·180 = {total}°. In a regular {n}-gon each exterior angle is 360/{n} = {_num(Fraction(360,n))}°.")
        return _ex(lang, "math", "geometry_polygons", variant, 2, _pick_fmt(rng), q, sol, f"{total}°, dış açı {_num(Fraction(360,n))}°" if lang=="tr" else f"{total}°, exterior {_num(Fraction(360,n))}°")
    r = rng.randint(3, 25)
    if lang == "tr":
        q = f"Yarıçapı {r} cm olan çemberin çevresi kaç cm'dir? (π=3,14 alın.)"
        sol = f"Çevre = 2πr = 2·3,14·{r} = {_num(Fraction(628,100)*r)} cm."
    else:
        q = f"A circle has radius {r} cm. What is its circumference? (Use π=3.14.)"
        sol = f"Circumference = 2πr = 2·3.14·{r} = {_num(Fraction(628,100)*r)} cm."
    return _ex(lang, "math", "geometry_circles", variant, 1, _pick_fmt(rng), q, sol, _num(Fraction(628, 100) * r))


def _science_physics2(rng, lang):
    variant = rng.choice(["acceleration", "work", "power", "pressure"])
    if variant == "acceleration":
        v0, v1, t = rng.randint(0, 20), rng.randint(10, 60), rng.randint(2, 10)
        if v1 <= v0: v1 = v0 + 10
        a = Fraction(v1 - v0, t)
        if lang == "tr":
            q = f"Hızı {v0} m/s'den {v1} m/s'ye {t} saniyede çıkan cismin ivmesi kaç m/s²'dir?"
            sol = f"a = Δv/Δt = ({v1}-{v0})/{t} = {_num(a)} m/s²."
        else:
            q = f"A body speeds up from {v0} m/s to {v1} m/s in {t} seconds. What is its acceleration?"
            sol = f"a = Δv/Δt = ({v1}-{v0})/{t} = {_num(a)} m/s²."
        return _ex(lang, "science", "mechanics2", variant, 2, _pick_fmt(rng), q, sol, _num(a))
    if variant == "work":
        F, d = rng.randint(5, 200), rng.randint(2, 50)
        if lang == "tr":
            q = f"{F} N kuvvet, cismin doğrultusunda {d} m yol aldırıyor. Yapılan iş kaç J'dür?"
            sol = f"W = F·d = {F}·{d} = {F*d} J (kuvvet yol doğrultusundaysa kosinüs çarpanı 1'dir)."
        else:
            q = f"A force of {F} N moves a body {d} m along its direction. How much work is done?"
            sol = f"W = F·d = {F}·{d} = {F*d} J (the cosine factor is 1 when force aligns with displacement)."
        return _ex(lang, "science", "energy2", variant, 2, _pick_fmt(rng), q, sol, str(F * d))
    if variant == "power":
        W, t = rng.choice([100, 200, 300, 600, 1200]), rng.choice([2, 4, 5, 10, 20])
        if lang == "tr":
            q = f"{W} J iş {t} saniyede yapılıyor. Ortalama güç kaç W'dur?"
            sol = f"P = W/t = {W}/{t} = {_num(Fraction(W,t))} W."
        else:
            q = f"{W} J of work is done in {t} seconds. What is the average power?"
            sol = f"P = W/t = {W}/{t} = {_num(Fraction(W,t))} W."
        return _ex(lang, "science", "energy2", variant, 2, _pick_fmt(rng), q, sol, _num(Fraction(W, t)))
    F, A = rng.randint(50, 500), rng.choice([2, 5, 10, 20, 25])
    p = Fraction(F, A)
    if lang == "tr":
        q = f"{A} m² alana {F} N kuvvet dik uygulanıyor. Basınç kaç Pa'dır?"
        sol = f"P = F/A = {F}/{A} = {_num(p)} Pa."
    else:
        q = f"A force of {F} N is applied perpendicularly over {A} m². What is the pressure in Pa?"
        sol = f"P = F/A = {F}/{A} = {_num(p)} Pa."
    return _ex(lang, "science", "mechanics2", variant, 2, _pick_fmt(rng), q, sol, _num(p))


def _science_chemistry(rng, lang):
    variant = rng.choice(["moles", "dilution", "ph", "mass_percent_mix"])
    if variant == "moles":
        # stated molar masses: glucose C6H12O6 = 180 g/mol
        n = rng.randint(1, 5)
        if lang == "tr":
            q = f"Glikozun mol kütlesi 180 g/mol'dür. {n} mol glikoz kaç gramdır? Formülü de yazın (C₆H₁₂O₆)."
            sol = f"m = n·M = {n}·180 = {n*180} g. 1 mol {n} ile çarpılır; birim mol·g/mol = g olur."
        else:
            q = f"Glucose has molar mass 180 g/mol. How many grams is {n} mol of glucose? Also write its formula (C₆H₁₂O₆)."
            sol = f"m = n·M = {n}·180 = {n*180} g (mol × g/mol = g)."
        return _ex(lang, "science", "chemistry_moles", variant, 2, _pick_fmt(rng), q, sol, f"{n*180} g")
    if variant == "dilution":
        M1, V1, M2 = rng.choice([(2, 50, 1), (4, 25, 1), (6, 100, 2), (3, 100, 1), (8, 25, 2)])
        V2 = Fraction(M1 * V1, M2)
        if lang == "tr":
            q = (f"{M1} M derişimli çözeltiden {V1} mL alınarak {M2} M'lik çözelti hazırlanacak. "
                 f"Son hacim kaç mL olmalıdır? (M₁V₁=M₂V₂)")
            sol = f"V₂ = M₁V₁/M₂ = {M1}·{V1}/{M2} = {_num(V2)} mL. Çözünen mol sayısı korunur."
        else:
            q = (f"How much final volume is needed to dilute {V1} mL of {M1} M solution to {M2} M? (M₁V₁=M₂V₂)")
            sol = f"V₂ = M₁V₁/M₂ = {M1}·{V1}/{M2} = {_num(V2)} mL; moles of solute are conserved."
        return _ex(lang, "science", "chemistry_solutions", variant, 3, _pick_fmt(rng), q, sol, f"{_num(V2)} mL")
    if variant == "ph":
        e = rng.randint(1, 7)
        if lang == "tr":
            q = f"[H⁺] = 10^-{e} mol/L ise pH kaçtır? Çözelti asidik mi bazik mi?"
            sol = f"pH = -log₁₀[H⁺] = {e}. pH=-log tanımından; 7'den küçük olduğu için asidiktir (7 nötr, üstü bazik)."
        else:
            q = f"If [H⁺] = 10^-{e} mol/L, what is the pH? Is the solution acidic or basic?"
            sol = f"pH = -log₁₀[H⁺] = {e}. Below 7 means acidic (7 is neutral, above is basic)."
        return _ex(lang, "science", "chemistry_acids", variant, 2, _pick_fmt(rng), q, sol, f"pH {e}, asidik" if lang=="tr" else f"pH {e}, acidic")
    m1 = rng.randint(20, 80); m2 = rng.randint(20, 80)
    if lang == "tr":
        q = (f"%{m1} köklü A çözeltisinden 100 g ile %doğal karışım hazırlanıyor: A'dan {m1} g madde içeren "
             f"çözeltiden alınan örnek... Basitçe: {m1} g tuz {m1+m2} g suda çözülürse kütlece yüzde kaç olur?")
        # duzeltme: soru netlestirildi asagida
        q = f"{m1} g tuz, {m2} g suda çözülüyor. Çözeltinin kütlece tuz yüzdesi kaçtır?"
        sol = f"Toplam kütle = {m1}+{m2} = {m1+m2} g; yüzde = {m1}/{m1+m2}·100 = {_num(Fraction(m1*100, m1+m2))}."
    else:
        q = f"{m1} g salt is dissolved in {m2} g of water. What is the mass percentage of salt in the solution?"
        sol = f"Total mass = {m1}+{m2} = {m1+m2} g; percentage = {m1}/{m1+m2}·100 = {_num(Fraction(m1*100, m1+m2))}%."
    return _ex(lang, "science", "chemistry_solutions", variant, 2, _pick_fmt(rng), q, sol, _num(Fraction(m1 * 100, m1 + m2)))


def _logic_planning(rng, lang):
    tasks = rng.sample(["duyuru", "taslak", "gözden geçirme", "toplantı", "sunum", "rapor"],
                       4) if lang == "tr" else \
        rng.sample(["announcement", "draft", "review", "meeting", "presentation", "report"], 4)
    dur = [rng.randint(1, 5) for _ in range(4)]
    total = sum(dur)
    if lang == "tr":
        q = (f"Sıralı görevler: " + ", ".join(f"{t} ({d} saat)" for t, d in zip(tasks, dur)) +
             f". Hepsi sırayla yapılırsa toplam süre kaç saattir? İlk görev hangisidir ve toplamı adım adım gösterin.")
        sol = (f"Aşamalar toplanır: {'+'.join(map(str, dur))} = {total} saat. Sıra korunduğu için ilk iş "
               f"'{tasks[0]}' (süresi {dur[0]} saat) olur; kısmi toplamlar " +
               ", ".join(str(sum(dur[:i+1])) for i in range(4)) + " biçimindedir.")
    else:
        q = (f"Sequential tasks: " + ", ".join(f"{t} ({d} h)" for t, d in zip(tasks, dur)) +
             f". If done in order, what is the total time? Which task is first? Show cumulative sums.")
        sol = (f"Add the stages: {'+'.join(map(str, dur))} = {total} h. The first task is '{tasks[0]}' "
               f"({dur[0]} h); cumulative totals are " + ", ".join(str(sum(dur[:i+1])) for i in range(4)) + ".")
    return _ex(lang, "logic", "planning", "sequential_tasks", 2, _pick_fmt(rng), q, sol, f"{total} saat, ilk: {tasks[0]}" if lang=="tr" else f"{total} h, first: {tasks[0]}")


def _logic_causal(rng, lang):
    variant = rng.choice(["correlation_not_causation", "controlled_experiment", "reverse_causality"])
    if variant == "correlation_not_causation":
        a, b = ("dondurma satışı", "güneş yanığı") if lang == "tr" else ("ice-cream sales", "sunburn cases")
        if lang == "tr":
            q = (f"Veri: Yaz aylarında {a} arttıkça {b} da artıyor. Buradan '{a} artışı {b}'ye neden olur' "
                 f"sonucu çıkar mı? Alternatif açıklamada hangi gizli değişken vardır?")
            sol = (f"Hayır. İkisini de artıran gizli değişken sıcak hava/eksisiz güneşli günlerdir "
                   f"(üçüncü değişken sorunu). Korelasyon nedensellik göstermez; deneysel/manipülatif kanıt gerekir.")
            sol = sol.replace("hava/eksisiz", "hava")
        else:
            q = (f"Data: In summer, as {a} rise, {b} also rise. Does it follow that '{a} cause {b}'? "
                 f"What hidden variable explains both?")
            sol = (f"No. Hot, sunny weather raises both (a third-variable confound). Correlation is not "
                   f"causation; controlled manipulation would be needed to claim causality.")
        return _ex(lang, "logic", "causal_reasoning", variant, 3, _pick_fmt(rng), q, sol, "çıkmaz; gizli değişken sıcak hava" if lang=="tr" else "does not follow; hidden variable is hot weather")
    if variant == "controlled_experiment":
        if lang == "tr":
            q = ("Araştırmacı, aynı koşullarda iki gruba aynı miktarda su veriyor; tek fark bir gruba "
                 "her gün 30 dakika ek ışık verilmesi. 4 hafta sonra ışıklı grup daha uzun boylu. "
                 "Neden bu, ışık için nedensel kanıt sayılır?")
            sol = ("Diğer tüm koşullar eşit tutulduğundan (kontrol grubu + tek değişken manipülasyonu) "
                   "farkın ışıktan kaynaklandığı çıkarımı güçlenir; rastgele atama yanlılığı azaltır. "
                   "Yine de tekrar ve istatistiksel anlamlılık gerekir.")
        else:
            q = ("A researcher gives two groups identical water and conditions; the only difference is "
                 "30 extra minutes of light daily for one group. After 4 weeks the lit group is taller. "
                 "Why is this causal evidence for light?")
            sol = ("All other conditions are held equal (control group, single manipulated variable), so the "
                   "difference is attributable to light; random assignment reduces bias. Replication and "
                   "statistical significance are still required.")
        return _ex(lang, "logic", "causal_reasoning", variant, 3, _pick_fmt(rng), q, sol, "kontrollü deney" if lang=="tr" else "controlled experiment")
    if lang == "tr":
        q = ("Veri: Şemsiye satışları arttığında ıslak kaldırım bildirimleri de artıyor. "
             "'Şemsiye satışları ıslak kaldırımlara neden olur' çıkarımı neden yanlıştır?")
        sol = ("Neden-sonuç yönü terstir ve ortak neden yağıştır: yağmur hem şemsiye aldırır hem kaldırımı "
               "ıslatır. Satışlar sonucu değil belirtidir; müdahale testi (şemsiye satışını artırıp kaldırımı "
               "izlemek) bu iddiayı çürütür.")
        ans = "ters nedensellik / ortak neden yağmur"
    else:
        q = ("Data: When umbrella sales rise, wet-pavement reports also rise. Why is 'umbrella sales cause "
             "wet pavements' wrong?")
        sol = ("Causality is reversed and confounded by rain: rain both drives umbrella purchases and wets "
               "the pavement. Sales are an effect, not a cause; an intervention test would refute the claim.")
        ans = "reverse causality / common cause rain"
    return _ex(lang, "logic", "causal_reasoning", variant, 3, _pick_fmt(rng), q, sol, ans)


def _logic_calendar(rng, lang):
    months_tr = [("Ocak", 31), ("Şubat", 28), ("Mart", 31), ("Nisan", 30), ("Mayıs", 31), ("Haziran", 30)]
    months_en = [("January", 31), ("February", 28), ("March", 31), ("April", 30), ("May", 31), ("June", 30)]
    months = months_tr if lang == "tr" else months_en
    mi = rng.randint(0, 3)
    day = rng.randint(20, months[mi][1])
    add = rng.randint(3, 40)
    # walk forward (non-leap assumed, stated)
    m_idx, d = mi, day
    remaining = add
    while remaining > 0:
        left_in_month = months[m_idx][1] - d
        if remaining <= left_in_month:
            d += remaining; remaining = 0
        else:
            remaining -= left_in_month + 1
            m_idx = (m_idx + 1) % len(months); d = 1
    if lang == "tr":
        q = (f"Artık yıl olmayan bir yılda {day} {months[mi][0]} tarihine {add} gün eklenirse hangi tarih olur? "
             f"Aydan aya ilerleyin (Şubat 28 gün).")
        sol = (f"Adım adım ay sonları geçilir; {add} günün sonunda {months[m_idx][0]} ayı içinde {d}. gününe "
               f"ulaşılır. Ay günleri: " + ", ".join(f"{n}={g}" for n, g in months[:mi+2]) + " varsayımı kullanılır.")
        ans = f"{d} {months[m_idx][0]}"
    else:
        q = (f"In a non-leap year, what date is {add} days after {months[mi][0]} {day}? "
             f"Walk month by month (February has 28 days).")
        sol = (f"Stepping past month ends: after {add} days we land on day {d} of {months[m_idx][0]}. "
               f"Month lengths used: " + ", ".join(f"{n}={g}" for n, g in months[:mi+2]) + ".")
        ans = f"{months[m_idx][0]} {d}"
    return _ex(lang, "logic", "temporal_calendar", "date_addition", 3, _pick_fmt(rng), q, sol, ans)


def _code_structures(rng, lang):
    variant = rng.choice(["stack_queue", "dict_ops", "bubble_one_pass"])
    if variant == "stack_queue":
        ops = []
        stack = []
        for _ in range(4):
            if stack and rng.random() < 0.35:
                ops.append(("pop", stack.pop()))
            else:
                v = rng.randint(1, 30); ops.append(("push", v)); stack.append(v)
        code = "\n".join(([f"s.append({v})" if k == "push" else "print(s.pop())" for k, v in ops] +
                          ["print(s)"]))
        expected = _exec_expected_stack(ops)
        if lang == "tr":
            q = f"Yığın (stack) kodu:\n{code}\nÇıktı ne olur? LIFO sırasını izleyin."
            sol = (f"push ekler, pop en üsttekini çıkarır (LIFO). İzleme sonunda kalan yığın: {expected[-1]}; "
                   f"ara pop çıktıları sırasıyla: {expected[:-1]}.")
        else:
            q = f"Stack code:\n{code}\nWhat is printed? Trace the LIFO order."
            sol = (f"push adds, pop removes the top (LIFO). Final stack: {expected[-1]}; "
                   f"intermediate pop outputs in order: {expected[:-1]}.")
        ans = "; ".join(str(x) for x in expected)
        return _ex(lang, "code", "data_structures", variant, 3, _pick_fmt(rng, ("qa", "sft"), (0.6, 0.4)), q, sol, ans)
    if variant == "dict_ops":
        keys = rng.sample(["elma", "armut", "kiraz", "üzüm"] if lang == "tr" else
                          ["apple", "pear", "cherry", "grape"], 3)
        vals = [rng.randint(1, 30) for _ in range(3)]
        d = dict(zip(keys, vals))
        code = (f"d = {d}\nd['{keys[0]}'] += {vals[0]}\nprint(d['{keys[0]}'], len(d), max(d.values()))")
        expected = f"{vals[0]*2} 3 {max(vals[0]*2, max(vals[1:]))}"
        if lang == "tr":
            q = f"Bu sözlük kodunun çıktısı nedir?\n{code}"
            sol = (f"'{keys[0]}' değeri {vals[0]}+{vals[0]}={vals[0]*2} olur; anahtar sayısı 3 (yeni anahtar eklenmedi); "
                   f"en büyük değer {max(vals[0]*2, max(vals[1:]))} olur.")
        else:
            q = f"What does this dict code print?\n{code}"
            sol = (f"'{keys[0]}' becomes {vals[0]}+{vals[0]}={vals[0]*2}; there are still 3 keys; "
                   f"the maximum value is {max(vals[0]*2, max(vals[1:]))}.")
        return _ex(lang, "code", "data_structures", variant, 2, _pick_fmt(rng, ("qa", "sft"), (0.6, 0.4)), q, sol, expected)
    nums = rng.sample(range(5, 90), 5)
    a = nums[:]; steps = []
    for i in range(len(a) - 1):
        if a[i] > a[i+1]:
            a[i], a[i+1] = a[i+1], a[i]; steps.append((i, tuple(a)))
    if lang == "tr":
        q = (f"Kabarcık sıralamasında (bubble sort) tek geçiş başlangıcı: {nums}. "
             f"Komşu takaslar bir geçişte diziyi nasıl dönüştürür, sonuç ne olur?")
        after = steps[-1][1] if steps else tuple(nums)
        sol = (f"Her adımda komşu çift karşılaştırılır, büyük olan sağa itilir: takas adımları "
               f"{[s[0] for s in steps]} indekslerinde; geçiş sonunda dizi {list(after)} olur "
               f"(en büyük eleman {max(nums)} sona yerleşir).")
        ans = str(list(after))
    else:
        q = (f"One bubble-sort pass starts from {nums}. How do adjacent swaps transform the list in a single pass?")
        after = steps[-1][1] if steps else tuple(nums)
        sol = (f"Each step compares neighbours and moves the larger right: swaps at indices "
               f"{[s[0] for s in steps]}; after the pass the list is {list(after)} "
               f"(the maximum {max(nums)} has bubbled to the end).")
        ans = str(list(after))
    return _ex(lang, "code", "sorting", variant, 3, _pick_fmt(rng, ("qa", "sft"), (0.6, 0.4)), q, sol, ans)


def _exec_expected_stack(ops):
    st, out = [], []
    for k, v in ops:
        if k == "push":
            st.append(v)
        else:
            out.append(v)
    out.append(list(st))
    return out


EXTRA_GENERATORS = [
    _alg_multistep, _alg_stats, _alg_bayes_vertex_limit, _alg_vectors_geometry2,
    _science_physics2, _science_chemistry, _logic_planning, _logic_causal,
    _logic_calendar, _code_structures,
]
