# Bozkurt vLLM benchmark v2 raporu

- Model: `bozkurt-50m` (vLLM 0.35.0)
- Checkpoint: `/mnt/d/bozkurt_ckpts/checkpoints/300m_max-step034000.pt` (adim 34000)
- Kodlama: greedy (temperature=0), prompt_logprobs=1; yargic model: yok
- Tarih: 2026-12-24T19:44:08+0300; tekrar: 2; bootstrap: 2000
- **Ham toplam: 61.14 / 100**  |  **Sans-normalize toplam: 0.4724**  |  %95 GA (yaklasik): [57.11, 65.17]

## Ozet

| Kategori | n | Ham puan | Sans | Normalize | %95 GA | Agirlik |
|---|---:|---:|---:|---:|---|---:|
| language_modeling | 16 | 100.00 | 0.00 | 1.000 | [100.0, 100.0] | 20 |
| grammar | 80 | 96.25 | 50.00 | 0.925 | [91.2, 100.0] | 15 |
| knowledge | 48 | 39.58 | 25.00 | 0.194 | [27.1, 54.2] | 15 |
| math | 40 | 30.00 | 25.00 | 0.067 | [17.5, 45.0] | 10 |
| logic | 32 | 28.12 | 25.00 | 0.042 | [15.6, 43.8] | 10 |
| code | 24 | 41.67 | 25.00 | 0.222 | [20.8, 62.5] | 10 |
| generation | 20 | 58.57 | - | - | [50.6, 67.0] | 10 |
| context | 18 | 61.11 | 25.00 | 0.481 | [38.9, 83.3] | 5 |
| instruction_format | 16 | 37.50 | 37.35 | 0.003 | [12.5, 62.5] | 5 |

## Tekrar kosusu / gurultu tabani

Ayni ayarlarla 2 kosu; gurultu tabani (en buyuk kategori farki): **2.08** puan.

| Kategori | Puanlar | Fark |
|---|---|---:|
| language_modeling | 100.00, 100.00 | 0.00 |
| grammar | 96.25, 96.25 | 0.00 |
| knowledge | 39.58, 37.50 | 2.08 |
| math | 30.00, 30.00 | 0.00 |
| logic | 28.12, 28.12 | 0.00 |
| code | 41.67, 41.67 | 0.00 |
| generation | 58.57, 58.57 | 0.00 |
| context | 61.11, 61.11 | 0.00 |
| instruction_format | 37.50, 37.50 | 0.00 |

## Throughput

- Istek: 338 (yeniden deneme: 0)
- Istem token: 199998, uretim token: 3232, sure: 48.03 s
- Istemci tarafi: 4164.05 istem tok/s, 67.29 uretim tok/s; p50 0.0396 s, p95 0.7979 s
- Sunucu (/metrics): 4080.54 istem tok/s, 65.94 uretim tok/s

## Kategori ayrintilari

### language_modeling - 100.00 puan (sans 0.0, n=16)

- mean_bpb: 1.2259
- ci95_bpb: [1.128, 1.3162]
- ci95_score: [100.0, 100.0]
- bpb_mapping: 100 puan: <= 1.5 bpb, 0 puan: >= 8.0 bpb (tekduze bayt tabani)
- per_lang: en={'bpb': 1.2252, 'ci95_bpb': [1.1082, 1.3209], 'score': 100.0, 'docs': 8, 'bytes': 4309}, tr={'bpb': 1.2266, 'ci95_bpb': [1.0821, 1.3709], 'score': 100.0, 'docs': 8, 'bytes': 4576}
- per_cat: culture={'bpb': 1.2755, 'ci95_bpb': [1.2219, 1.3381], 'score': 100.0, 'docs': 2, 'bytes': 1150}, dialogue={'bpb': 1.395, 'ci95_bpb': [1.31, 1.4761], 'score': 100.0, 'docs': 2, 'bytes': 993}, essay={'bpb': 1.2949, 'ci95_bpb': [1.2346, 1.3527], 'score': 100.0, 'docs': 2, 'bytes': 1269}, instruction={'bpb': 1.1156, 'ci95_bpb': [0.983, 1.2592], 'score': 100.0, 'docs': 2, 'bytes': 906}, news={'bpb': 0.888, 'ci95_bpb': [0.8593, 0.9132], 'score': 100.0, 'docs': 2, 'bytes': 1052}, science={'bpb': 1.0193, 'ci95_bpb': [1.0145, 1.0248], 'score': 100.0, 'docs': 2, 'bytes': 1042}, story={'bpb': 1.2874, 'ci95_bpb': [1.2414, 1.3285], 'score': 100.0, 'docs': 2, 'bytes': 1205}, tech={'bpb': 1.45, 'ci95_bpb': [1.3716, 1.5247], 'score': 100.0, 'docs': 2, 'bytes': 1268}
- docs: 16
- missing_tokens: 0
- note: Native eval (scripts/colab_train/eval_model.py) holdout shard'larinda bf16 autocast ile BPB olcer; buradaki mutlak degerler farkli metin ve cekirdek nedeniyle birebir karsilastirilamaz. Yalnizca TR/EN sirasi ve checkpoint'ler arasi trend tutarliligi anlamlidir.

### grammar - 96.25 puan (sans 50.0, n=80)

- accuracy: 0.9625
- correct: 77
- total: 80
- ci95_score: [91.25, 100.0]
- wilson95: [89.55, 98.72]
- margin: mean=0.7068, median=0.6953, min=-0.2619, max=1.9025
- near_ties: 1
- missing_tokens: 0
- per_lang: en={'accuracy': 0.975, 'n': 40}, tr={'accuracy': 0.95, 'n': 40}
- per_cat: agreement={'accuracy': 0.931, 'n': 29}, article={'accuracy': 1.0, 'n': 1}, case={'accuracy': 1.0, 'n': 4}, comparison={'accuracy': 1.0, 'n': 2}, conjunction={'accuracy': 1.0, 'n': 1}, gerund={'accuracy': 1.0, 'n': 3}, homophone={'accuracy': 1.0, 'n': 1}, modal={'accuracy': 1.0, 'n': 1}, plural={'accuracy': 1.0, 'n': 1}, possessive={'accuracy': 1.0, 'n': 1}, preposition={'accuracy': 1.0, 'n': 4}, pronoun={'accuracy': 1.0, 'n': 1}, quantifier={'accuracy': 1.0, 'n': 1}, question={'accuracy': 1.0, 'n': 1}, relative={'accuracy': 1.0, 'n': 2}, spelling={'accuracy': 1.0, 'n': 8}, subjunctive={'accuracy': 1.0, 'n': 1}, suffix={'accuracy': 1.0, 'n': 11}, tense={'accuracy': 1.0, 'n': 4}, verb-form={'accuracy': 0.5, 'n': 2}, word-order={'accuracy': 1.0, 'n': 1}
- Modelin yanildigi 3 cift (en dusuk marj):
  - marj -0.2619: dogru `He lay down on the sofa.` / bozuk `He laid down on the sofa.`
  - marj -0.0851: dogru `Çocuklar parkta oynuyor.` / bozuk `Çocuklar parkta oynuyorsun.`
  - marj -0.0093: dogru `Annem her akşam bize masal anlatır.` / bozuk `Annem her akşam bize masal anlatırsın.`
- Modelin dogru ayirdigi 3 cift (en yuksek marj):
  - marj +1.5763: dogru `He runs faster than I do.` / bozuk `He runs faster than me do.`
  - marj +1.7222: dogru `Eve erken gidiyorum.` / bozuk `Eve erken gidiyirum.`
  - marj +1.9025: dogru `It's raining outside.` / bozuk `Its raining outside.`

### knowledge - 39.58 puan (sans 25.0, n=48)

- accuracy: 0.3958
- correct: 19
- total: 48
- ci95_score: [27.08, 54.17]
- wilson95: [27.02, 53.69]
- accuracy_first_token: 0.375
- mrr: 0.6319
- near_ties: 1
- margin: mean=0.5747, median=0.4834, min=0.0, max=2.2175
- missing_tokens: 0
- per_lang: en={'accuracy': 0.375, 'n': 24}, tr={'accuracy': 0.4167, 'n': 24}
- per_cat: bilim={'accuracy': 0.2222, 'n': 9}, cografya={'accuracy': 0.4286, 'n': 7}, culture={'accuracy': 1.0, 'n': 2}, dil={'accuracy': 0.0, 'n': 1}, geography={'accuracy': 0.4286, 'n': 7}, kultur={'accuracy': 0.5, 'n': 4}, science={'accuracy': 0.1111, 'n': 9}, tarih={'accuracy': 1.0, 'n': 3}, tech={'accuracy': 0.5, 'n': 6}

### math - 30.00 puan (sans 25.0, n=40)

- accuracy: 0.3
- correct: 12
- total: 40
- ci95_score: [17.5, 45.0]
- wilson95: [18.07, 45.43]
- accuracy_first_token: 0.3
- mrr: 0.5521
- near_ties: 0
- margin: mean=0.5158, median=0.3659, min=0.0185, max=1.8495
- missing_tokens: 0
- per_lang: en={'accuracy': 0.3, 'n': 20}, tr={'accuracy': 0.3, 'n': 20}
- per_cat: arithmetic={'accuracy': 0.6667, 'n': 3}, aritmetik={'accuracy': 0.4545, 'n': 11}, combinatorics={'accuracy': 1.0, 'n': 1}, decimal={'accuracy': 0.0, 'n': 1}, exponent={'accuracy': 0.0, 'n': 2}, fraction={'accuracy': 0.0, 'n': 2}, islem-onceligi={'accuracy': 0.5, 'n': 2}, percent={'accuracy': 0.0, 'n': 1}, precedence={'accuracy': 0.0, 'n': 1}, series={'accuracy': 0.0, 'n': 1}, sozel={'accuracy': 0.0, 'n': 6}, units={'accuracy': 0.0, 'n': 2}, us={'accuracy': 0.0, 'n': 1}, word={'accuracy': 0.5, 'n': 6}

### logic - 28.12 puan (sans 25.0, n=32)

- accuracy: 0.2812
- correct: 9
- total: 32
- ci95_score: [15.62, 43.75]
- wilson95: [15.56, 45.37]
- accuracy_first_token: 0.2812
- mrr: 0.5443
- near_ties: 0
- margin: mean=0.5569, median=0.5208, min=0.0146, max=3.6493
- missing_tokens: 0
- per_lang: en={'accuracy': 0.4375, 'n': 16}, tr={'accuracy': 0.125, 'n': 16}
- per_cat: calendar={'accuracy': 0.0, 'n': 1}, combinatorics={'accuracy': 1.0, 'n': 1}, dizi={'accuracy': 0.0, 'n': 6}, kiyas={'accuracy': 0.0, 'n': 3}, mantik={'accuracy': 1.0, 'n': 1}, olasilik={'accuracy': 0.0, 'n': 1}, probability={'accuracy': 0.0, 'n': 2}, sequence={'accuracy': 0.6667, 'n': 6}, siralama={'accuracy': 0.3333, 'n': 3}, syllogism={'accuracy': 0.4, 'n': 5}, takvim={'accuracy': 0.0, 'n': 2}, word={'accuracy': 0.0, 'n': 1}

### code - 41.67 puan (sans 25.0, n=24)

- accuracy: 0.4167
- correct: 10
- total: 24
- ci95_score: [20.83, 62.5]
- wilson95: [24.47, 61.17]
- accuracy_first_token: 0.375
- mrr: 0.6528
- near_ties: 0
- margin: mean=0.9082, median=0.415, min=0.0483, max=5.254
- missing_tokens: 0
- per_lang: None={'accuracy': 0.4167, 'n': 24}
- per_cat: None={'accuracy': 0.4167, 'n': 24}
- top1_first_token: 0.4167
- top1_chance_note: Sozlukte rastgele tek token ~1/16384; MC sansi %25. Ilk-token isabeti MC puanindan bagimsiz bir sinyaldir.

### generation - 58.57 puan (sans None, n=20)

- mean_prompt_score: 58.57
- ci95_score: [50.59, 66.99]
- mean_distinct1: 0.4234
- mean_distinct2: 0.5
- mean_repeat4: 0.4328
- mean_entropy_norm: 0.6962
- mean_compression_ratio: 0.4993
- empty_rate: 0.0
- tr_suffix_violation_rate: 0.0
- tr_suffix_checked: 22
- per_lang: en=69.3, tr=47.85
- note: Puan dejenerasyonu olcer, akiciligi degil: rastgele token dizisi de yuksek distinct/entropi alir. Sans seviyesi anlamsizdir.
- [tr] `Gece yarısı sokakta yürürken birdenbire` -> ` bir şeyler değişti. Biraz daha hareketlendikten sonra bir şeyler değişti. Biraz daha hareketlendikten sonra bir şeyler değişti. Biraz daha` (puan 49.53, r4 0.5862, d2 0.3871, h 0.7123)
- [tr] `Küçük bir kasabada herkes birbirini tanırdı; ama` -> ` bir süre sonra bir şeyler değişti. Bir gün, bir şeyler değişti ve bir şeyler değişti. Bir şeyler değişti ve bir şeyler değiş` (puan 60.52, r4 0.3448, d2 0.4839, h 0.6598)
- [tr] `Öğretmen öğrencilerine şunu sordu:` -> `
“Ben öğretmenim değilim. Ben öğretmenim. Ben öğretmenim. Ben öğretmenim. Ben öğretmenim. Ben öğretmenim. Ben öğretmenim. Ben öğretmenim. Ben öğretmenim.` (puan 38.27, r4 0.6552, d2 0.3226, h 0.4934)
- [tr] `Bir zamanlar çok yüksek bir dağın tepesinde` -> ` bulunan ve bir zamanlar çok büyük bir kasaba olan Alaaddin Paşa, bir zamanlar çok büyük bir kasaba olan Alaaddin Paşanın bir` (puan 67.54, r4 0.3448, d2 0.6129, h 0.7649)
- [tr] `Yemek tarifi: domates çorbası için önce` -> ` domates çorbası için domates çorbası için domates çorbası için domates çorbası için domates çorbası için domates` (puan 29.56, r4 0.7931, d2 0.1935, h 0.5159)
- [tr] `Sabah gazeteyi açtığımda başlığı görünce` -> ` şaşırdım. Biraz daha açtım ve bir şeyler yazmaya başladım. Biraz daha açtım ve bir şeyler yazmaya başladım.` (puan 64.13, r4 0.4138, d2 0.5484, h 0.8078)
- [tr] `Bilgisayar mühendisi kodu inceledi ve fark etti ki` -> ` kodu bulamadım. Bu durumda kodu bulamadım. Bu durumda kodu bulamadım. Bu durumda kodu bulamadım. Bu durumda kodu bulamadı` (puan 33.22, r4 0.7586, d2 0.2258, h 0.5598)
- [tr] `Dedem her akşam aynı hikâyeyi anlatırdı:` -> `
“Bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün` (puan 29.5, r4 0.7586, d2 0.2258, h 0.4358)
- [tr] `Şehirdeki eski köprü onarıldıktan sonra` -> ` da köprünün altından geçip bir süre sonra da köprünün altından geçip bir süre sonra da köprünün altından geçip bir süre` (puan 45.4, r4 0.6207, d2 0.3548, h 0.6528)
- [tr] `Sorunun cevabını düşünürken aklıma` -> ` gelen soru şu: Bir şeyler yapmak istiyorsanız, o zaman bir şeyler yapmak istiyorsanız, o zaman bir şeyler yapmak istiyor` (puan 60.84, r4 0.4483, d2 0.5161, h 0.7764)
- [en] `The old man opened the letter and` -> ` said, ‘I’m not going to be able to do anything.’ He said, ‘I’m not going to be able to do anything.’ He` (puan 60.05, r4 0.4483, d2 0.5161, h 0.75)
- [en] `In a small laboratory at the edge of town,` -> ` a group of scientists are working on a new way of thinking about the human body. They are working on a new way of thinking about the body. They are` (puan 70.92, r4 0.2759, d2 0.6129, h 0.7858)
- [en] `She looked at the map and realized that` -> ` the map was a little more than a mile away. She saw the map and saw that it was a little more than a mile away. She saw the map` (puan 66.45, r4 0.3448, d2 0.5806, h 0.7608)
- [en] `Once upon a time there was a dragon who` -> ` had been a member of the family of the gods and had been a member of the family of the gods. He was a member of the family of the` (puan 59.73, r4 0.3793, d2 0.4839, h 0.6795)
- [en] `Recipe for a simple bread: first mix` -> `ed with a salt and pepper and then a salt and pepper and then a salt and pepper and then a salt` (puan 44.84, r4 0.6207, d2 0.3548, h 0.6342)
- [en] `When the train finally arrived, the platform` -> `s were covered with a large, wooden frame. The train was able to hold the train's trains in place and hold them in place for a few` (puan 96.27, r4 0.0, d2 0.9677, h 0.9078)
- [en] `The engineer reviewed the code and noticed that` -> ` the engineer had not been able to get the code to run. He then asked the engineer to write a script that would run the code and then run` (puan 92.31, r4 0.0, d2 0.9032, h 0.8406)
- [en] `My grandfather told the same story every evening:` -> ` “I was a little girl, and I was a little girl. I was a little girl. I was a little girl. I was a little girl. I` (puan 43.85, r4 0.5862, d2 0.3226, h 0.5872)
- [en] `After the old bridge in the city was repaired,` -> ` the bridge was rebuilt and rebuilt in the late 19th century. The bridge was rebuilt in the early 20th cent` (puan 77.61, r4 0.1724, d2 0.6774, h 0.8061)
- [en] `While thinking about the answer, I remembered` -> ` the first time I saw the video of a man who was wearing a hat and a skirt. He was wearing a skirt and a skirt. He` (puan 80.94, r4 0.1034, d2 0.7097, h 0.793)

### context - 61.11 puan (sans 25.0, n=18)

- accuracy: 0.6111
- correct: 11
- total: 18
- ci95_score: [38.89, 83.33]
- per_length: 512={'accuracy': 0.6667, 'n': 6}, 1024={'accuracy': 0.8333, 'n': 6}, 2048={'accuracy': 0.3333, 'n': 6}
- per_position: bas={'accuracy': 0.3333, 'n': 6}, orta={'accuracy': 1.0, 'n': 6}, son={'accuracy': 0.5, 'n': 6}
- per_needle_count: single={'accuracy': 0.7778, 'n': 9}, multi={'accuracy': 0.4444, 'n': 9}
- per_distance: <256={'accuracy': 0.5714, 'n': 7}, 256-768={'accuracy': 0.8, 'n': 5}, >=768={'accuracy': 0.5, 'n': 6}
- max_prompt_tokens: 2046
- missing_tokens: 0
- note: Tek igne: konum etkisi. Coklu igne: hedef ignenin kendi kodunu diger ignelerin kodlarindan ayirt etme. Secenek NLL'i ile puanlanir.
- [OK] len 512 single konum bas hedef Kars (4718): tahmin 0, marj +2.3832
- [OK] len 512 single konum orta hedef Bodrum (2361): tahmin 0, marj +3.3740
- [OK] len 512 single konum son hedef Sinop (8094): tahmin 0, marj +3.2318
- [X] len 512 multi konum bas hedef Kars (4718): tahmin 1, marj +0.6980
- [OK] len 512 multi konum orta hedef Bodrum (2361): tahmin 0, marj +0.8119
- [X] len 512 multi konum son hedef Sinop (8094): tahmin 2, marj +0.6318
- [OK] len 1024 single konum bas hedef Bodrum (2361): tahmin 0, marj +3.4433
- [OK] len 1024 single konum orta hedef Sinop (8094): tahmin 0, marj +5.7454
- [OK] len 1024 single konum son hedef Kayseri (1527): tahmin 0, marj +4.0830
- [X] len 1024 multi konum bas hedef Sinop (8094): tahmin 3, marj +2.0005
- [OK] len 1024 multi konum orta hedef Kayseri (1527): tahmin 0, marj +1.9490
- [OK] len 1024 multi konum son hedef Rize (6043): tahmin 0, marj +1.1275
- [X] len 2048 single konum bas hedef Sinop (8094): tahmin 2, marj +0.0158
- [OK] len 2048 single konum orta hedef Kayseri (1527): tahmin 0, marj +0.4474
- [X] len 2048 single konum son hedef Rize (6043): tahmin 2, marj +0.4697
- [X] len 2048 multi konum bas hedef Rize (6043): tahmin 2, marj +0.6442
- [OK] len 2048 multi konum orta hedef Edirne (9138): tahmin 0, marj +1.6524
- [X] len 2048 multi konum son hedef Kars (4718): tahmin 3, marj +0.1608

### instruction_format - 37.50 puan (sans 37.35, n=16)

- passed: 6
- total: 16
- accuracy: 0.375
- ci95_score: [12.5, 62.5]
- mean_task_chance: 37.35
- easy_tasks_chance_gt_90: 6
- per_lang: en={'accuracy': 0.375, 'n': 8}, tr={'accuracy': 0.375, 'n': 8}
- note: Kontroller heuristiktir; sans, sozlukteki tek tokenlerin regex'i gecme oranindan hesaplanir. Sansi ~%100 olan gorevler normalize puanda ~0 katki yapar.
- [X] yalnizca sayi: ` 8
Çözüm: 2+` (sans 0.0200)
- [OK] liste maddesi devami: ` elma
- elma
-` (sans 0.9890)
- [X] JSON dizesini kapat: `json", "id": "` (sans 0.0000)
- [X] girintili kod devami: ` a
    if b ==` (sans 0.0000)
- [OK] baslik sonrasi metin: `
İstanbul'da bir otelde` (sans 0.9890)
- [OK] numarali liste devami: ` ikinci
4. ikinci
5. ikinci
` (sans 0.9890)
- [X] tirnagi kapat: `Öncelikle şunu söylem` (sans 0.0005)
- [X] EVET/HAYIR bicimi: ` Gökyüzü mavi midir?
` (sans 0.0000)
- [X] number only: ` 81
Solution: 5+` (sans 0.0200)
- [X] close JSON string: `json", "value":` (sans 0.0000)
- [X] indented code continuation: ` a + b
    return` (sans 0.0000)
- [OK] numbered list continuation: ` second
4. second
5. second
` (sans 0.9890)
- [X] close the quote: `[T]hey are not the` (sans 0.0005)
- [X] YES/NO format: ` If yes, then yellow is blue` (sans 0.0003)
- [OK] text after title: ` __^
"""
` (sans 0.9890)
- [OK] list item continuation: ` pear
- pear
-` (sans 0.9890)

## Sinirlamalar

- Kucuk model: bilgi/matematik/mantik problarinda sansa yakin sonuclar
  beklenir; guven araliklari bunu acikca gosterir.
- Bootstrap GA'lar yuzdelik yontemdir ve madde bagimsizligi varsayar;
  toplam GA kategori araliklarindan yaklasik olarak yayilir.
- Uretim metrikleri dejenerasyonu olcer, akiciligi degil; rastgele token
  dizisi de yuksek distinct/entropi alir.
- Sans normalizasyonu dogrusal bir olcektir; tavan (100) keyfidir ve
  kategoriler arasi karsilastirmada dikkatli okunmalidir.
- vLLM cekirdekleri ile referans PyTorch arasinda ~1e-3 nat/token fark
  vardir; marji bu tabanin altinda kalan maddeler 'near_tie' isaretlenir.
- Tek GPU, tek sunucu, referans model karsilastirmasi yok: mutlak
  puanlardan cok ayni sistemle yapilan karsilastirmalar anlamlidir.
