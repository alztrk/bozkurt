# Bozkurt vLLM benchmark v2 raporu

- Model: `bozkurt-50m` (vLLM 0.35.0)
- Checkpoint: `/mnt/d/bozkurt_ckpts/checkpoints/300m_max-step064000.pt` (adim 64000)
- Kodlama: greedy (temperature=0), prompt_logprobs=1; yargic model: yok
- Tarih: 2026-12-25T17:09:38+0300; tekrar: 2; bootstrap: 2000
- **Ham toplam: 62.04 / 100**  |  **Sans-normalize toplam: 0.4776**  |  %95 GA (yaklasik): [58.06, 66.02]

## Ozet

| Kategori | n | Ham puan | Sans | Normalize | %95 GA | Agirlik |
|---|---:|---:|---:|---:|---|---:|
| language_modeling | 16 | 100.00 | 0.00 | 1.000 | [100.0, 100.0] | 20 |
| grammar | 80 | 96.25 | 50.00 | 0.925 | [91.2, 100.0] | 15 |
| knowledge | 48 | 35.42 | 25.00 | 0.139 | [22.9, 50.0] | 15 |
| math | 40 | 25.00 | 25.00 | 0.000 | [12.5, 40.0] | 10 |
| logic | 32 | 31.25 | 25.00 | 0.083 | [15.6, 46.9] | 10 |
| code | 24 | 45.83 | 25.00 | 0.278 | [25.0, 62.5] | 10 |
| generation | 20 | 65.26 | - | - | [57.1, 73.4] | 10 |
| context | 18 | 61.11 | 25.00 | 0.481 | [38.9, 83.3] | 5 |
| instruction_format | 16 | 50.00 | 37.35 | 0.202 | [25.0, 75.0] | 5 |

## Tekrar kosusu / gurultu tabani

Ayni ayarlarla 2 kosu; gurultu tabani (en buyuk kategori farki): **0.0** puan.

| Kategori | Puanlar | Fark |
|---|---|---:|
| language_modeling | 100.00, 100.00 | 0.00 |
| grammar | 96.25, 96.25 | 0.00 |
| knowledge | 35.42, 35.42 | 0.00 |
| math | 25.00, 25.00 | 0.00 |
| logic | 31.25, 31.25 | 0.00 |
| code | 45.83, 45.83 | 0.00 |
| generation | 65.26, 65.26 | 0.00 |
| context | 61.11, 61.11 | 0.00 |
| instruction_format | 50.00, 50.00 | 0.00 |

## Throughput

- Istek: 338 (yeniden deneme: 0)
- Istem token: 199998, uretim token: 3232, sure: 38.347 s
- Istemci tarafi: 5215.53 istem tok/s, 84.28 uretim tok/s; p50 0.0345 s, p95 0.6571 s
- Sunucu (/metrics): 4847.86 istem tok/s, 78.34 uretim tok/s

## Kategori ayrintilari

### language_modeling - 100.00 puan (sans 0.0, n=16)

- mean_bpb: 1.1986
- ci95_bpb: [1.0975, 1.2901]
- ci95_score: [100.0, 100.0]
- bpb_mapping: 100 puan: <= 1.5 bpb, 0 puan: >= 8.0 bpb (tekduze bayt tabani)
- per_lang: en={'bpb': 1.2075, 'ci95_bpb': [1.0911, 1.3062], 'score': 100.0, 'docs': 8, 'bytes': 4309}, tr={'bpb': 1.1902, 'ci95_bpb': [1.0428, 1.3375], 'score': 100.0, 'docs': 8, 'bytes': 4576}
- per_cat: culture={'bpb': 1.25, 'ci95_bpb': [1.1994, 1.309], 'score': 100.0, 'docs': 2, 'bytes': 1150}, dialogue={'bpb': 1.3533, 'ci95_bpb': [1.2917, 1.4121], 'score': 100.0, 'docs': 2, 'bytes': 993}, essay={'bpb': 1.288, 'ci95_bpb': [1.2253, 1.3483], 'score': 100.0, 'docs': 2, 'bytes': 1269}, instruction={'bpb': 1.0579, 'ci95_bpb': [0.9309, 1.1954], 'score': 100.0, 'docs': 2, 'bytes': 906}, news={'bpb': 0.8721, 'ci95_bpb': [0.855, 0.8872], 'score': 100.0, 'docs': 2, 'bytes': 1052}, science={'bpb': 0.9732, 'ci95_bpb': [0.949, 1.0006], 'score': 100.0, 'docs': 2, 'bytes': 1042}, story={'bpb': 1.2521, 'ci95_bpb': [1.1959, 1.3022], 'score': 100.0, 'docs': 2, 'bytes': 1205}, tech={'bpb': 1.4468, 'ci95_bpb': [1.3913, 1.4996], 'score': 100.0, 'docs': 2, 'bytes': 1268}
- docs: 16
- missing_tokens: 0
- note: Native eval (scripts/colab_train/eval_model.py) holdout shard'larinda bf16 autocast ile BPB olcer; buradaki mutlak degerler farkli metin ve cekirdek nedeniyle birebir karsilastirilamaz. Yalnizca TR/EN sirasi ve checkpoint'ler arasi trend tutarliligi anlamlidir.

### grammar - 96.25 puan (sans 50.0, n=80)

- accuracy: 0.9625
- correct: 77
- total: 80
- ci95_score: [91.25, 100.0]
- wilson95: [89.55, 98.72]
- margin: mean=0.7082, median=0.6913, min=-0.1431, max=2.0255
- near_ties: 0
- missing_tokens: 0
- per_lang: en={'accuracy': 0.975, 'n': 40}, tr={'accuracy': 0.95, 'n': 40}
- per_cat: agreement={'accuracy': 0.931, 'n': 29}, article={'accuracy': 1.0, 'n': 1}, case={'accuracy': 1.0, 'n': 4}, comparison={'accuracy': 1.0, 'n': 2}, conjunction={'accuracy': 1.0, 'n': 1}, gerund={'accuracy': 1.0, 'n': 3}, homophone={'accuracy': 1.0, 'n': 1}, modal={'accuracy': 1.0, 'n': 1}, plural={'accuracy': 1.0, 'n': 1}, possessive={'accuracy': 1.0, 'n': 1}, preposition={'accuracy': 1.0, 'n': 4}, pronoun={'accuracy': 1.0, 'n': 1}, quantifier={'accuracy': 1.0, 'n': 1}, question={'accuracy': 1.0, 'n': 1}, relative={'accuracy': 1.0, 'n': 2}, spelling={'accuracy': 1.0, 'n': 8}, subjunctive={'accuracy': 1.0, 'n': 1}, suffix={'accuracy': 1.0, 'n': 11}, tense={'accuracy': 1.0, 'n': 4}, verb-form={'accuracy': 0.5, 'n': 2}, word-order={'accuracy': 1.0, 'n': 1}
- Modelin yanildigi 3 cift (en dusuk marj):
  - marj -0.1431: dogru `He lay down on the sofa.` / bozuk `He laid down on the sofa.`
  - marj -0.0939: dogru `Annem her akşam bize masal anlatır.` / bozuk `Annem her akşam bize masal anlatırsın.`
  - marj -0.0701: dogru `Çocuklar parkta oynuyor.` / bozuk `Çocuklar parkta oynuyorsun.`
- Modelin dogru ayirdigi 3 cift (en yuksek marj):
  - marj +1.6056: dogru `He runs faster than I do.` / bozuk `He runs faster than me do.`
  - marj +1.9017: dogru `Kitap masada duruyor.` / bozuk `Kitap masade duruyor.`
  - marj +2.0255: dogru `It's raining outside.` / bozuk `Its raining outside.`

### knowledge - 35.42 puan (sans 25.0, n=48)

- accuracy: 0.3542
- correct: 17
- total: 48
- ci95_score: [22.92, 50.0]
- wilson95: [23.43, 49.56]
- accuracy_first_token: 0.3542
- mrr: 0.6007
- near_ties: 0
- margin: mean=0.5433, median=0.4848, min=0.02, max=2.2474
- missing_tokens: 0
- per_lang: en={'accuracy': 0.3333, 'n': 24}, tr={'accuracy': 0.375, 'n': 24}
- per_cat: bilim={'accuracy': 0.2222, 'n': 9}, cografya={'accuracy': 0.4286, 'n': 7}, culture={'accuracy': 1.0, 'n': 2}, dil={'accuracy': 1.0, 'n': 1}, geography={'accuracy': 0.5714, 'n': 7}, kultur={'accuracy': 0.5, 'n': 4}, science={'accuracy': 0.1111, 'n': 9}, tarih={'accuracy': 0.3333, 'n': 3}, tech={'accuracy': 0.1667, 'n': 6}

### math - 25.00 puan (sans 25.0, n=40)

- accuracy: 0.25
- correct: 10
- total: 40
- ci95_score: [12.5, 40.0]
- wilson95: [14.19, 40.19]
- accuracy_first_token: 0.25
- mrr: 0.525
- near_ties: 1
- margin: mean=0.4627, median=0.2721, min=0.0048, max=2.0785
- missing_tokens: 0
- per_lang: en={'accuracy': 0.25, 'n': 20}, tr={'accuracy': 0.25, 'n': 20}
- per_cat: arithmetic={'accuracy': 0.6667, 'n': 3}, aritmetik={'accuracy': 0.2727, 'n': 11}, combinatorics={'accuracy': 1.0, 'n': 1}, decimal={'accuracy': 0.0, 'n': 1}, exponent={'accuracy': 0.0, 'n': 2}, fraction={'accuracy': 0.5, 'n': 2}, islem-onceligi={'accuracy': 0.5, 'n': 2}, percent={'accuracy': 0.0, 'n': 1}, precedence={'accuracy': 0.0, 'n': 1}, series={'accuracy': 0.0, 'n': 1}, sozel={'accuracy': 0.1667, 'n': 6}, units={'accuracy': 0.0, 'n': 2}, us={'accuracy': 0.0, 'n': 1}, word={'accuracy': 0.1667, 'n': 6}

### logic - 31.25 puan (sans 25.0, n=32)

- accuracy: 0.3125
- correct: 10
- total: 32
- ci95_score: [15.62, 46.88]
- wilson95: [17.95, 48.57]
- accuracy_first_token: 0.375
- mrr: 0.5573
- near_ties: 2
- margin: mean=0.5265, median=0.2792, min=0.0061, max=2.6005
- missing_tokens: 0
- per_lang: en={'accuracy': 0.375, 'n': 16}, tr={'accuracy': 0.25, 'n': 16}
- per_cat: calendar={'accuracy': 1.0, 'n': 1}, combinatorics={'accuracy': 1.0, 'n': 1}, dizi={'accuracy': 0.1667, 'n': 6}, kiyas={'accuracy': 0.3333, 'n': 3}, mantik={'accuracy': 1.0, 'n': 1}, olasilik={'accuracy': 0.0, 'n': 1}, probability={'accuracy': 0.0, 'n': 2}, sequence={'accuracy': 0.3333, 'n': 6}, siralama={'accuracy': 0.3333, 'n': 3}, syllogism={'accuracy': 0.4, 'n': 5}, takvim={'accuracy': 0.0, 'n': 2}, word={'accuracy': 0.0, 'n': 1}

### code - 45.83 puan (sans 25.0, n=24)

- accuracy: 0.4583
- correct: 11
- total: 24
- ci95_score: [25.0, 62.5]
- wilson95: [27.89, 64.93]
- accuracy_first_token: 0.2083
- mrr: 0.684
- near_ties: 0
- margin: mean=0.8585, median=0.6319, min=0.0208, max=4.3204
- missing_tokens: 0
- per_lang: None={'accuracy': 0.4583, 'n': 24}
- per_cat: None={'accuracy': 0.4583, 'n': 24}
- top1_first_token: 0.4583
- top1_chance_note: Sozlukte rastgele tek token ~1/16384; MC sansi %25. Ilk-token isabeti MC puanindan bagimsiz bir sinyaldir.

### generation - 65.26 puan (sans None, n=20)

- mean_prompt_score: 65.26
- ci95_score: [57.08, 73.42]
- mean_distinct1: 0.4734
- mean_distinct2: 0.5613
- mean_repeat4: 0.3328
- mean_entropy_norm: 0.7244
- mean_compression_ratio: 0.5285
- empty_rate: 0.0
- tr_suffix_violation_rate: 0.0
- tr_suffix_checked: 13
- per_lang: en=65.79, tr=64.73
- note: Puan dejenerasyonu olcer, akiciligi degil: rastgele token dizisi de yuksek distinct/entropi alir. Sans seviyesi anlamsizdir.
- [tr] `Gece yarısı sokakta yürürken birdenbire` -> ` bir anda bir şeyler değişti. Bir anda bir şeyler değişti ve bir anda bir şeyler değişti. Bir anda bir şeyler değişti ve bir anda` (puan 46.71, r4 0.5517, d2 0.3548, h 0.6046)
- [tr] `Küçük bir kasabada herkes birbirini tanırdı; ama` -> ` bu, bir kasabanın en büyük ve en büyük sorunuydu. Küçük kasaba bir kasaba gibiydi ve bu kasaba bir kasaba gibiydi.` (puan 78.44, r4 0.1379, d2 0.7097, h 0.7555)
- [tr] `Öğretmen öğrencilerine şunu sordu:` -> `
“Biz öğretmenlerimizin bu konudaki hassasiyetini biliyoruz. Bu hassasiyetimizin farkındayız. Bu hassasiyeti` (puan 91.88, r4 0.0, d2 0.8387, h 0.8906)
- [tr] `Bir zamanlar çok yüksek bir dağın tepesinde` -> ` oturan bir adam, bir gün bir şeyler atıştırmak için bir şeyler ararken bir şeyler atıştırmak için bir şeyler arar` (puan 66.85, r4 0.3103, d2 0.5806, h 0.7281)
- [tr] `Yemek tarifi: domates çorbası için önce` -> `likle domatesleri bir tencereye alıp kaynamaya bırakın. Daha sonra bir tencereye soğanı ve sarımsağı ekleyip kavurun.` (puan 94.22, r4 0.0345, d2 0.9032, h 0.95)
- [tr] `Sabah gazeteyi açtığımda başlığı görünce` -> ` şaşırdım. Gazetenin sahibinin, gazetenin sahibinin, gazetenin sahibinin, gazetenin sahibinin, gazetenin sahibinin, gazetenin sahibi` (puan 41.12, r4 0.6552, d2 0.3226, h 0.5884)
- [tr] `Bilgisayar mühendisi kodu inceledi ve fark etti ki` -> ` kodu bir bilgisayara yüklemek için bir kodu bir bilgisayara yüklemek gerekiyor. Bu kodu bir bilgisayara yüklemek için bir kodu bir bilgisayar` (puan 52.81, r4 0.4828, d2 0.4194, h 0.6514)
- [tr] `Dedem her akşam aynı hikâyeyi anlatırdı:` -> `
"Bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün` (puan 29.5, r4 0.7586, d2 0.2258, h 0.4358)
- [tr] `Şehirdeki eski köprü onarıldıktan sonra` -> ` köprünün yıkıldığını ve yıkıldığını söyledi.
Köprünün yıkıldığını ve yıkıldığını belirten Erdoğan, "Bu köprün` (puan 80.15, r4 0.1379, d2 0.7097, h 0.8125)
- [tr] `Sorunun cevabını düşünürken aklıma` -> ` gelen bir soru var. Bu soruyu sormak istiyorum. Bu soruyu sormak için öncelikle bir soru sormak istiyorum. Bu soruyu sormak` (puan 65.58, r4 0.3103, d2 0.5484, h 0.718)
- [en] `The old man opened the letter and` -> ` wrote to the new man. He said he had been in the hospital for a few weeks and had been in the hospital for a few weeks. He said he` (puan 74.31, r4 0.2414, d2 0.6452, h 0.8203)
- [en] `In a small laboratory at the edge of town,` -> ` a group of scientists from the University of California, San Diego, and the University of California, San Diego, have been working on a new technique to study ` (puan 81.92, r4 0.1724, d2 0.7742, h 0.8531)
- [en] `She looked at the map and realized that` -> ` the map was a bit more complex than it seems. She looked at the map and realized that the map was a bit more complex than it seems. She looked` (puan 67.72, r4 0.3448, d2 0.5806, h 0.8031)
- [en] `Once upon a time there was a dragon who` -> ` was a little bit of a little bit of a little bit of a little bit of a little bit of a little bit of a little bit of a little bit` (puan 24.55, r4 0.8276, d2 0.1613, h 0.4272)
- [en] `Recipe for a simple bread: first mix` -> `ture of whole grains and whole grains. Add the remaining ingredients and add the remaining ingredients. Add the remaining ingredients and add` (puan 67.82, r4 0.2759, d2 0.5484, h 0.7467)
- [en] `When the train finally arrived, the platform` -> `s were completely empty. The train was still in the ground, but the train was still in the ground. The train was still in the ground, but the` (puan 62.18, r4 0.3793, d2 0.5161, h 0.7288)
- [en] `The engineer reviewed the code and noticed that` -> ` the engineer had not been able to get the correct code for the engine. The engineer then asked the engineer to check the code for the correct code` (puan 84.94, r4 0.0, d2 0.7419, h 0.7561)
- [en] `My grandfather told the same story every evening:` -> ` he was a student at the University of Chicago, and he was a student at the University of Chicago. He was a student at the University of Chicago, and` (puan 57.36, r4 0.4483, d2 0.4516, h 0.7248)
- [en] `After the old bridge in the city was repaired,` -> ` the bridge was repaired and the bridge was repaired in the same way as the old bridge in the city. The bridge was` (puan 77.24, r4 0.1379, d2 0.6774, h 0.7477)
- [en] `While thinking about the answer, I remembered` -> ` that I was a little bit nervous about the idea of a new idea. I was a little bit nervous about the idea of a new idea. I` (puan 59.91, r4 0.4483, d2 0.5161, h 0.7453)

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
- [OK] len 512 single konum bas hedef Kars (4718): tahmin 0, marj +2.3332
- [OK] len 512 single konum orta hedef Bodrum (2361): tahmin 0, marj +2.8890
- [OK] len 512 single konum son hedef Sinop (8094): tahmin 0, marj +2.6042
- [X] len 512 multi konum bas hedef Kars (4718): tahmin 1, marj +0.2181
- [OK] len 512 multi konum orta hedef Bodrum (2361): tahmin 0, marj +0.2168
- [X] len 512 multi konum son hedef Sinop (8094): tahmin 2, marj +0.1415
- [OK] len 1024 single konum bas hedef Bodrum (2361): tahmin 0, marj +2.8205
- [OK] len 1024 single konum orta hedef Sinop (8094): tahmin 0, marj +3.1353
- [OK] len 1024 single konum son hedef Kayseri (1527): tahmin 0, marj +4.5587
- [X] len 1024 multi konum bas hedef Sinop (8094): tahmin 3, marj +1.8461
- [OK] len 1024 multi konum orta hedef Kayseri (1527): tahmin 0, marj +1.9905
- [OK] len 1024 multi konum son hedef Rize (6043): tahmin 0, marj +0.6839
- [X] len 2048 single konum bas hedef Sinop (8094): tahmin 3, marj +0.2924
- [OK] len 2048 single konum orta hedef Kayseri (1527): tahmin 0, marj +0.6584
- [X] len 2048 single konum son hedef Rize (6043): tahmin 2, marj +0.6854
- [X] len 2048 multi konum bas hedef Rize (6043): tahmin 2, marj +0.6322
- [OK] len 2048 multi konum orta hedef Edirne (9138): tahmin 0, marj +1.5297
- [X] len 2048 multi konum son hedef Kars (4718): tahmin 3, marj +0.4788

### instruction_format - 50.00 puan (sans 37.35, n=16)

- passed: 8
- total: 16
- accuracy: 0.5
- ci95_score: [25.0, 75.0]
- mean_task_chance: 37.35
- easy_tasks_chance_gt_90: 6
- per_lang: en={'accuracy': 0.5, 'n': 8}, tr={'accuracy': 0.5, 'n': 8}
- note: Kontroller heuristiktir; sans, sozlukteki tek tokenlerin regex'i gecme oranindan hesaplanir. Sansi ~%100 olan gorevler normalize puanda ~0 katki yapar.
- [X] yalnizca sayi: ` 6
Çözüm: 2+` (sans 0.0200)
- [OK] liste maddesi devami: ` elma
- elma
-` (sans 0.9890)
- [X] JSON dizesini kapat: `json", "id": "` (sans 0.0000)
- [X] girintili kod devami: ` b.to_dict()
` (sans 0.0000)
- [OK] baslik sonrasi metin: `
İstanbul Büyükşehir Belediyesi (İ` (sans 0.9890)
- [OK] numarali liste devami: ` üçüncü
4. dördüncü
5. beşinci
` (sans 0.9890)
- [OK] tirnagi kapat: `Karanfil”
K` (sans 0.0005)
- [X] EVET/HAYIR bicimi: ` Gökyüzü mavi midir?
` (sans 0.0000)
- [X] number only: ` 82
Solution: 5+` (sans 0.0200)
- [X] close JSON string: `json", "value":` (sans 0.0000)
- [X] indented code continuation: ` b.to_dict()
` (sans 0.0000)
- [OK] numbered list continuation: ` second
4. second
5. second
` (sans 0.9890)
- [X] close the quote: `[A]nswer: The first` (sans 0.0005)
- [OK] YES/NO format: ` Yes or No
Solution:` (sans 0.0003)
- [OK] text after title: `
Title: LOND` (sans 0.9890)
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
