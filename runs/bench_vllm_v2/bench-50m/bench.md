# Bozkurt vLLM benchmark v2 raporu

- Model: `bozkurt-50m` (vLLM 0.35.0)
- Checkpoint: `/mnt/c/Users/agnes/AppData/Local/Temp/opencode/remote_ckpt/mirror/50m_mid-step076294.pt` (adim 76294)
- Kodlama: greedy (temperature=0), prompt_logprobs=1; yargic model: yok
- Tarih: 2026-12-22T08:38:54+0300; tekrar: 2; bootstrap: 2000
- **Ham toplam: 51.68 / 100**  |  **Sans-normalize toplam: 0.3773**  |  %95 GA (yaklasik): [47.28, 56.08]

## Ozet

| Kategori | n | Ham puan | Sans | Normalize | %95 GA | Agirlik |
|---|---:|---:|---:|---:|---|---:|
| language_modeling | 16 | 91.59 | 0.00 | 0.916 | [85.8, 97.5] | 20 |
| grammar | 80 | 72.50 | 50.00 | 0.450 | [62.5, 82.5] | 15 |
| knowledge | 48 | 41.67 | 25.00 | 0.222 | [27.1, 56.2] | 15 |
| math | 40 | 20.00 | 25.00 | 0.000 | [7.5, 32.5] | 10 |
| logic | 32 | 12.50 | 25.00 | 0.000 | [3.1, 25.0] | 10 |
| code | 24 | 45.83 | 25.00 | 0.278 | [25.0, 66.7] | 10 |
| generation | 20 | 35.10 | - | - | [23.1, 47.1] | 10 |
| context | 18 | 66.67 | 25.00 | 0.556 | [44.4, 88.9] | 5 |
| instruction_format | 16 | 31.25 | 37.35 | 0.000 | [12.5, 56.2] | 5 |

## Tekrar kosusu / gurultu tabani

Ayni ayarlarla 2 kosu; gurultu tabani (en buyuk kategori farki): **0.0** puan.

| Kategori | Puanlar | Fark |
|---|---|---:|
| language_modeling | 91.59, 91.59 | 0.00 |
| grammar | 72.50, 72.50 | 0.00 |
| knowledge | 41.67, 41.67 | 0.00 |
| math | 20.00, 20.00 | 0.00 |
| logic | 12.50, 12.50 | 0.00 |
| code | 45.83, 45.83 | 0.00 |
| generation | 35.10, 35.10 | 0.00 |
| context | 66.67, 66.67 | 0.00 |
| instruction_format | 31.25, 31.25 | 0.00 |

## Throughput

- Istek: 338 (yeniden deneme: 0)
- Istem token: 199998, uretim token: 3232, sure: 9.734 s
- Istemci tarafi: 20545.86 istem tok/s, 332.02 uretim tok/s; p50 0.0147 s, p95 0.1019 s
- Sunucu (/metrics): 18758.76 istem tok/s, 303.14 uretim tok/s

## Native eval capraz kontrolu

- Kaynak: `data/notes/eval-mid-5b.json` (adim 76294)
- BPB native: {'en': 1.2546, 'tr': 2.5859}
- BPB v2: {'en': 1.2646, 'tr': 2.7832}
- Fark (v2 - native): {'en': 0.01, 'tr': 0.1973}
- Dil sirasi tutarli: **True** (native ['en', 'tr'], v2 ['en', 'tr'])
- Gramer: native 0.561 / v2 0.725 (farkli cift setleri)
- Not: Mutlak BPB karsilastirilamaz: farkli metinler, bf16 autocast (native) ve fp32 vLLM cekirdekleri. Yalnizca dil sirasi (hangi dil daha iyi) ve checkpoint'ler arasi trend tutarliligi yorumlanmali.

## Kategori ayrintilari

### language_modeling - 91.59 puan (sans 0.0, n=16)

- mean_bpb: 2.0468
- ci95_bpb: [1.6649, 2.4212]
- ci95_score: [85.83, 97.46]
- bpb_mapping: 100 puan: <= 1.5 bpb, 0 puan: >= 8.0 bpb (tekduze bayt tabani)
- per_lang: en={'bpb': 1.2646, 'ci95_bpb': [1.1516, 1.3574], 'score': 100.0, 'docs': 8, 'bytes': 4309}, tr={'bpb': 2.7832, 'ci95_bpb': [2.5925, 2.9949], 'score': 80.26, 'docs': 8, 'bytes': 4576}
- per_cat: culture={'bpb': 2.112, 'ci95_bpb': [1.3869, 2.7339], 'score': 90.59, 'docs': 2, 'bytes': 1150}, dialogue={'bpb': 2.2262, 'ci95_bpb': [1.3503, 3.0625], 'score': 88.83, 'docs': 2, 'bytes': 993}, essay={'bpb': 1.9116, 'ci95_bpb': [1.265, 2.5333], 'score': 93.67, 'docs': 2, 'bytes': 1269}, instruction={'bpb': 2.3712, 'ci95_bpb': [1.3032, 3.3576], 'score': 86.6, 'docs': 2, 'bytes': 906}, news={'bpb': 1.6608, 'ci95_bpb': [0.9114, 2.3192], 'score': 97.53, 'docs': 2, 'bytes': 1052}, science={'bpb': 1.9077, 'ci95_bpb': [1.0787, 2.6408], 'score': 93.73, 'docs': 2, 'bytes': 1042}, story={'bpb': 2.1378, 'ci95_bpb': [1.3636, 3.006], 'score': 90.19, 'docs': 2, 'bytes': 1205}, tech={'bpb': 2.0985, 'ci95_bpb': [1.3912, 2.7709], 'score': 90.79, 'docs': 2, 'bytes': 1268}
- docs: 16
- missing_tokens: 0
- note: Native eval (scripts/colab_train/eval_model.py) holdout shard'larinda bf16 autocast ile BPB olcer; buradaki mutlak degerler farkli metin ve cekirdek nedeniyle birebir karsilastirilamaz. Yalnizca TR/EN sirasi ve checkpoint'ler arasi trend tutarliligi anlamlidir.

### grammar - 72.50 puan (sans 50.0, n=80)

- accuracy: 0.725
- correct: 58
- total: 80
- ci95_score: [62.5, 82.5]
- wilson95: [61.86, 81.08]
- margin: mean=0.4207, median=0.4315, min=-1.3499, max=3.107
- near_ties: 1
- missing_tokens: 0
- per_lang: en={'accuracy': 0.975, 'n': 40}, tr={'accuracy': 0.475, 'n': 40}
- per_cat: agreement={'accuracy': 0.6207, 'n': 29}, article={'accuracy': 1.0, 'n': 1}, case={'accuracy': 0.75, 'n': 4}, comparison={'accuracy': 1.0, 'n': 2}, conjunction={'accuracy': 1.0, 'n': 1}, gerund={'accuracy': 1.0, 'n': 3}, homophone={'accuracy': 1.0, 'n': 1}, modal={'accuracy': 1.0, 'n': 1}, plural={'accuracy': 1.0, 'n': 1}, possessive={'accuracy': 1.0, 'n': 1}, preposition={'accuracy': 1.0, 'n': 4}, pronoun={'accuracy': 1.0, 'n': 1}, quantifier={'accuracy': 1.0, 'n': 1}, question={'accuracy': 1.0, 'n': 1}, relative={'accuracy': 1.0, 'n': 2}, spelling={'accuracy': 0.5, 'n': 8}, subjunctive={'accuracy': 1.0, 'n': 1}, suffix={'accuracy': 0.5455, 'n': 11}, tense={'accuracy': 1.0, 'n': 4}, verb-form={'accuracy': 0.5, 'n': 2}, word-order={'accuracy': 1.0, 'n': 1}
- Modelin yanildigi 3 cift (en dusuk marj):
  - marj -1.3499: dogru `Çocuklar parkta oynuyor.` / bozuk `Çocuklar parkta oynuyorsun.`
  - marj -1.3353: dogru `Ben bir öğretmenim.` / bozuk `Ben bir öğretmensin.`
  - marj -1.1660: dogru `Onun arabası kırmızıdır.` / bozuk `Onun arabası kırmızısin.`
- Modelin dogru ayirdigi 3 cift (en yuksek marj):
  - marj +1.7804: dogru `He runs faster than I do.` / bozuk `He runs faster than me do.`
  - marj +2.0046: dogru `It's raining outside.` / bozuk `Its raining outside.`
  - marj +3.1070: dogru `I could have done better.` / bozuk `I could of done better.`

### knowledge - 41.67 puan (sans 25.0, n=48)

- accuracy: 0.4167
- correct: 20
- total: 48
- ci95_score: [27.08, 56.25]
- wilson95: [28.85, 55.72]
- accuracy_first_token: 0.3958
- mrr: 0.625
- near_ties: 1
- margin: mean=0.5812, median=0.4178, min=0.0038, max=1.6804
- missing_tokens: 0
- per_lang: en={'accuracy': 0.4167, 'n': 24}, tr={'accuracy': 0.4167, 'n': 24}
- per_cat: bilim={'accuracy': 0.5556, 'n': 9}, cografya={'accuracy': 0.4286, 'n': 7}, culture={'accuracy': 1.0, 'n': 2}, dil={'accuracy': 1.0, 'n': 1}, geography={'accuracy': 0.7143, 'n': 7}, kultur={'accuracy': 0.0, 'n': 4}, science={'accuracy': 0.0, 'n': 9}, tarih={'accuracy': 0.3333, 'n': 3}, tech={'accuracy': 0.5, 'n': 6}

### math - 20.00 puan (sans 25.0, n=40)

- accuracy: 0.2
- correct: 8
- total: 40
- ci95_score: [7.5, 32.5]
- wilson95: [10.5, 34.76]
- accuracy_first_token: 0.2
- mrr: 0.4833
- near_ties: 0
- margin: mean=0.609, median=0.4528, min=0.0237, max=2.3537
- missing_tokens: 0
- per_lang: en={'accuracy': 0.2, 'n': 20}, tr={'accuracy': 0.2, 'n': 20}
- per_cat: arithmetic={'accuracy': 0.3333, 'n': 3}, aritmetik={'accuracy': 0.1818, 'n': 11}, combinatorics={'accuracy': 1.0, 'n': 1}, decimal={'accuracy': 0.0, 'n': 1}, exponent={'accuracy': 0.0, 'n': 2}, fraction={'accuracy': 0.0, 'n': 2}, islem-onceligi={'accuracy': 0.0, 'n': 2}, percent={'accuracy': 0.0, 'n': 1}, precedence={'accuracy': 0.0, 'n': 1}, series={'accuracy': 0.0, 'n': 1}, sozel={'accuracy': 0.3333, 'n': 6}, units={'accuracy': 0.0, 'n': 2}, us={'accuracy': 0.0, 'n': 1}, word={'accuracy': 0.3333, 'n': 6}

### logic - 12.50 puan (sans 25.0, n=32)

- accuracy: 0.125
- correct: 4
- total: 32
- ci95_score: [3.12, 25.0]
- wilson95: [4.97, 28.07]
- accuracy_first_token: 0.1562
- mrr: 0.4583
- near_ties: 0
- margin: mean=0.822, median=0.478, min=0.0352, max=3.6637
- missing_tokens: 0
- per_lang: en={'accuracy': 0.1875, 'n': 16}, tr={'accuracy': 0.0625, 'n': 16}
- per_cat: calendar={'accuracy': 0.0, 'n': 1}, combinatorics={'accuracy': 0.0, 'n': 1}, dizi={'accuracy': 0.0, 'n': 6}, kiyas={'accuracy': 0.0, 'n': 3}, mantik={'accuracy': 1.0, 'n': 1}, olasilik={'accuracy': 0.0, 'n': 1}, probability={'accuracy': 0.0, 'n': 2}, sequence={'accuracy': 0.1667, 'n': 6}, siralama={'accuracy': 0.0, 'n': 3}, syllogism={'accuracy': 0.4, 'n': 5}, takvim={'accuracy': 0.0, 'n': 2}, word={'accuracy': 0.0, 'n': 1}

### code - 45.83 puan (sans 25.0, n=24)

- accuracy: 0.4583
- correct: 11
- total: 24
- ci95_score: [25.0, 66.67]
- wilson95: [27.89, 64.93]
- accuracy_first_token: 0.375
- mrr: 0.6597
- near_ties: 0
- margin: mean=0.9668, median=0.6247, min=0.0563, max=4.1063
- missing_tokens: 0
- per_lang: None={'accuracy': 0.4583, 'n': 24}
- per_cat: None={'accuracy': 0.4583, 'n': 24}
- top1_first_token: 0.4167
- top1_chance_note: Sozlukte rastgele tek token ~1/16384; MC sansi %25. Ilk-token isabeti MC puanindan bagimsiz bir sinyaldir.

### generation - 35.10 puan (sans None, n=20)

- mean_prompt_score: 35.1
- ci95_score: [23.08, 47.1]
- mean_distinct1: 0.239
- mean_distinct2: 0.2952
- mean_repeat4: 0.6396
- mean_entropy_norm: 0.3944
- mean_compression_ratio: 0.335
- empty_rate: 0.0
- tr_suffix_violation_rate: None
- tr_suffix_checked: 0
- per_lang: en=58.32, tr=11.88
- note: Puan dejenerasyonu olcer, akiciligi degil: rastgele token dizisi de yuksek distinct/entropi alir. Sans seviyesi anlamsizdir.
- [tr] `Gece yarısı sokakta yürürken birdenbire` -> `ße göre göre göre göre göre göre göre göre göre göre göre göre göre göre göre göre göre göre göre göre göre göre göre göre göre göre göre göre göre göre` (puan 9.44, r4 0.8966, d2 0.0968, h 0.08)
- [tr] `Küçük bir kasabada herkes birbirini tanırdı; ama` -> `rukrukrukrukrukrukrukrukrukrukrukrukrukrukrukrukrukrukrukrukrukrukrukrukrukrukrukrukrukrukrukruk` (puan 2.35, r4 0.9655, d2 0.0323, h -0.0)
- [tr] `Öğretmen öğrencilerine şunu sordu:` -> `
"It's a little bit like a little bit of a little bit of a little bit of a little bit of a little bit of a little bit` (puan 45.35, r4 0.5517, d2 0.3548, h 0.559)
- [tr] `Bir zamanlar çok yüksek bir dağın tepesinde` -> ` bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir` (puan 2.35, r4 0.9655, d2 0.0323, h -0.0)
- [tr] `Yemek tarifi: domates çorbası için önce` -> ` önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce` (puan 2.35, r4 0.9655, d2 0.0323, h -0.0)
- [tr] `Sabah gazeteyi açtığımda başlığı görünce` -> `ğimpiisefsefsefsefsefsefsefsefsefsefsefsefsefsefsefsefsefsefsefsefsefsefsefsefsefsefsefsefsef` (puan 12.97, r4 0.8621, d2 0.129, h 0.1195)
- [tr] `Bilgisayar mühendisi kodu inceledi ve fark etti ki` -> `geluëëëëëëëëëëëëëëëëëëëëëëëëëëëëëë` (puan 9.44, r4 0.8966, d2 0.0968, h 0.08)
- [tr] `Dedem her akşam aynı hikâyeyi anlatırdı:` -> `
"Al-Al"
"Al-Al"
"Al-Al"
"Al-Al"
"Al` (puan 29.88, r4 0.7586, d2 0.2258, h 0.4483)
- [tr] `Şehirdeki eski köprü onarıldıktan sonra` -> ` çok çok çok çok çok çok çok çok çok çok çok çok çok çok çok çok çok çok çok çok çok çok çok çok çok çok çok çok çok çok çok çok` (puan 2.35, r4 0.9655, d2 0.0323, h -0.0)
- [tr] `Sorunun cevabını düşünürken aklıma` -> `ğığığığığığığığığığığığığığığığığığığığığığığığığığığığığığığığı` (puan 2.35, r4 0.9655, d2 0.0323, h -0.0)
- [en] `The old man opened the letter and` -> ` the man was a young man. He was a young man, a young man, a young man, a young man, a young man, a young man` (puan 41.81, r4 0.5862, d2 0.3226, h 0.5193)
- [en] `In a small laboratory at the edge of town,` -> ` the researchers found that the particles were not only the most powerful particles in the universe, but also the most powerful particles in the universe` (puan 74.96, r4 0.2069, d2 0.6774, h 0.7639)
- [en] `She looked at the map and realized that` -> ` the map was a part of the map. She looked at the map and realized that the map was a part of the map. She looked at the map and` (puan 58.77, r4 0.4138, d2 0.4839, h 0.6936)
- [en] `Once upon a time there was a dragon who` -> ` was a dragon who was a dragon who was a dragon who was a dragon who was a dragon who was a dragon who was a` (puan 25.64, r4 0.8276, d2 0.1613, h 0.4635)
- [en] `Recipe for a simple bread: first mix` -> ` a small bread with a small amount of water and then mix it with a small amount of water. Then mix it with a small amount of water and then mix` (puan 63.62, r4 0.3448, d2 0.5161, h 0.7311)
- [en] `When the train finally arrived, the platform` -> ` was still in the middle of the train, and the train was still in the middle of the train. The train was still in the middle of the train,` (puan 56.3, r4 0.4138, d2 0.4516, h 0.6435)
- [en] `The engineer reviewed the code and noticed that` -> ` the engineer was not in the position of the engineer to be in the position of the engineer. The engineer then asked the engineer to look at` (puan 75.75, r4 0.1379, d2 0.6452, h 0.7305)
- [en] `My grandfather told the same story every evening:` -> ` I was a little bit older than I was. I was a little bit older than I was. I was a little older than I was. I was a` (puan 44.8, r4 0.5517, d2 0.3226, h 0.573)
- [en] `After the old bridge in the city was repaired,` -> ` the new bridge was built in the early 1900s. The old bridge was built in the early 1900s and was built in the early 1900` (puan 65.06, r4 0.3448, d2 0.5484, h 0.7467)
- [en] `While thinking about the answer, I remembered` -> ` that the first time I saw the first of the two, I was surprised to find that the first time I saw the first was when I was in the middle` (puan 76.47, r4 0.1724, d2 0.7097, h 0.7358)

### context - 66.67 puan (sans 25.0, n=18)

- accuracy: 0.6667
- correct: 12
- total: 18
- ci95_score: [44.44, 88.89]
- per_length: 512={'accuracy': 0.6667, 'n': 6}, 1024={'accuracy': 0.8333, 'n': 6}, 2048={'accuracy': 0.5, 'n': 6}
- per_position: bas={'accuracy': 0.5, 'n': 6}, orta={'accuracy': 0.6667, 'n': 6}, son={'accuracy': 0.8333, 'n': 6}
- per_needle_count: single={'accuracy': 0.8889, 'n': 9}, multi={'accuracy': 0.4444, 'n': 9}
- per_distance: <256={'accuracy': 0.7143, 'n': 7}, 256-768={'accuracy': 1.0, 'n': 5}, >=768={'accuracy': 0.3333, 'n': 6}
- max_prompt_tokens: 2046
- missing_tokens: 0
- note: Tek igne: konum etkisi. Coklu igne: hedef ignenin kendi kodunu diger ignelerin kodlarindan ayirt etme. Secenek NLL'i ile puanlanir.
- [OK] len 512 single konum bas hedef Kars (4718): tahmin 0, marj +1.3896
- [OK] len 512 single konum orta hedef Bodrum (2361): tahmin 0, marj +1.8827
- [OK] len 512 single konum son hedef Sinop (8094): tahmin 0, marj +0.9254
- [OK] len 512 multi konum bas hedef Kars (4718): tahmin 0, marj +0.1149
- [X] len 512 multi konum orta hedef Bodrum (2361): tahmin 1, marj +0.0569
- [X] len 512 multi konum son hedef Sinop (8094): tahmin 1, marj +0.0807
- [OK] len 1024 single konum bas hedef Bodrum (2361): tahmin 0, marj +2.2374
- [OK] len 1024 single konum orta hedef Sinop (8094): tahmin 0, marj +0.6621
- [OK] len 1024 single konum son hedef Kayseri (1527): tahmin 0, marj +0.7630
- [X] len 1024 multi konum bas hedef Sinop (8094): tahmin 3, marj +0.7693
- [OK] len 1024 multi konum orta hedef Kayseri (1527): tahmin 0, marj +0.8058
- [OK] len 1024 multi konum son hedef Rize (6043): tahmin 0, marj +1.0641
- [X] len 2048 single konum bas hedef Sinop (8094): tahmin 2, marj +0.2346
- [OK] len 2048 single konum orta hedef Kayseri (1527): tahmin 0, marj +1.1994
- [OK] len 2048 single konum son hedef Rize (6043): tahmin 0, marj +1.3591
- [X] len 2048 multi konum bas hedef Rize (6043): tahmin 1, marj +1.5215
- [X] len 2048 multi konum orta hedef Edirne (9138): tahmin 1, marj +0.2995
- [OK] len 2048 multi konum son hedef Kars (4718): tahmin 0, marj +1.4887

### instruction_format - 31.25 puan (sans 37.35, n=16)

- passed: 5
- total: 16
- accuracy: 0.3125
- ci95_score: [12.5, 56.25]
- mean_task_chance: 37.35
- easy_tasks_chance_gt_90: 6
- per_lang: en={'accuracy': 0.25, 'n': 8}, tr={'accuracy': 0.375, 'n': 8}
- note: Kontroller heuristiktir; sans, sozlukteki tek tokenlerin regex'i gecme oranindan hesaplanir. Sansi ~%100 olan gorevler normalize puanda ~0 katki yapar.
- [X] yalnizca sayi: ` ḍḍ` (sans 0.0200)
- [OK] liste maddesi devami: ` armut
- armut
-` (sans 0.9890)
- [X] JSON dizesini kapat: `1", "ob": "1` (sans 0.0000)
- [X] girintili kod devami: ` a.get(a, b)
` (sans 0.0000)
- [OK] baslik sonrasi metin: ` İSTANBUL
Metin` (sans 0.9890)
- [OK] numarali liste devami: ` Orta
4. Orta
5. Orta
` (sans 0.9890)
- [X] tirnagi kapat: `Let me tell you that I am` (sans 0.0005)
- [X] EVET/HAYIR bicimi: ` Gök Gök Gök Gök Gök Gök Gök Gök` (sans 0.0000)
- [X] number only: ` The question is: What is 5 +` (sans 0.0200)
- [X] close JSON string: `", "value": ""` (sans 0.0000)
- [X] indented code continuation: ` a.replace(b,` (sans 0.0000)
- [OK] numbered list continuation: ` second
4. second
5. second
` (sans 0.9890)
- [X] close the quote: `Let’s start with the fact` (sans 0.0005)
- [X] YES/NO format: ` Is there a sky blue?
` (sans 0.0003)
- [X] text after title: `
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
