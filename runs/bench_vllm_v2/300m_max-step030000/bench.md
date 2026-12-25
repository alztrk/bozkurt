# Bozkurt vLLM benchmark v2 raporu

- Model: `bozkurt-50m` (vLLM 0.35.0)
- Checkpoint: `/mnt/d/bozkurt_ckpts/checkpoints/300m_max-step030000.pt` (adim 30000)
- Kodlama: greedy (temperature=0), prompt_logprobs=1; yargic model: yok
- Tarih: 2026-12-24T18:32:33+0300; tekrar: 2; bootstrap: 2000
- **Ham toplam: 60.53 / 100**  |  **Sans-normalize toplam: 0.4593**  |  %95 GA (yaklasik): [56.49, 64.58]

## Ozet

| Kategori | n | Ham puan | Sans | Normalize | %95 GA | Agirlik |
|---|---:|---:|---:|---:|---|---:|
| language_modeling | 16 | 100.00 | 0.00 | 1.000 | [100.0, 100.0] | 20 |
| grammar | 80 | 95.00 | 50.00 | 0.900 | [90.0, 98.8] | 15 |
| knowledge | 48 | 33.33 | 25.00 | 0.111 | [20.8, 47.9] | 15 |
| math | 40 | 22.50 | 25.00 | 0.000 | [10.0, 35.0] | 10 |
| logic | 32 | 28.12 | 25.00 | 0.042 | [12.5, 43.8] | 10 |
| code | 24 | 50.00 | 25.00 | 0.333 | [29.2, 70.8] | 10 |
| generation | 20 | 62.90 | - | - | [54.9, 71.3] | 10 |
| context | 18 | 61.11 | 25.00 | 0.481 | [38.9, 83.3] | 5 |
| instruction_format | 16 | 37.50 | 37.35 | 0.003 | [12.5, 62.5] | 5 |

## Tekrar kosusu / gurultu tabani

Ayni ayarlarla 2 kosu; gurultu tabani (en buyuk kategori farki): **0.0** puan.

| Kategori | Puanlar | Fark |
|---|---|---:|
| language_modeling | 100.00, 100.00 | 0.00 |
| grammar | 95.00, 95.00 | 0.00 |
| knowledge | 33.33, 33.33 | 0.00 |
| math | 22.50, 22.50 | 0.00 |
| logic | 28.12, 28.12 | 0.00 |
| code | 50.00, 50.00 | 0.00 |
| generation | 62.90, 62.90 | 0.00 |
| context | 61.11, 61.11 | 0.00 |
| instruction_format | 37.50, 37.50 | 0.00 |

## Throughput

- Istek: 338 (yeniden deneme: 0)
- Istem token: 199998, uretim token: 3216, sure: 31.826 s
- Istemci tarafi: 6284.19 istem tok/s, 101.05 uretim tok/s; p50 0.0298 s, p95 0.4928 s
- Sunucu (/metrics): 6108.68 istem tok/s, 98.23 uretim tok/s

## Kategori ayrintilari

### language_modeling - 100.00 puan (sans 0.0, n=16)

- mean_bpb: 1.2318
- ci95_bpb: [1.1361, 1.3219]
- ci95_score: [100.0, 100.0]
- bpb_mapping: 100 puan: <= 1.5 bpb, 0 puan: >= 8.0 bpb (tekduze bayt tabani)
- per_lang: en={'bpb': 1.2263, 'ci95_bpb': [1.1084, 1.3263], 'score': 100.0, 'docs': 8, 'bytes': 4309}, tr={'bpb': 1.237, 'ci95_bpb': [1.0974, 1.3777], 'score': 100.0, 'docs': 8, 'bytes': 4576}
- per_cat: culture={'bpb': 1.2882, 'ci95_bpb': [1.2459, 1.3375], 'score': 100.0, 'docs': 2, 'bytes': 1150}, dialogue={'bpb': 1.4038, 'ci95_bpb': [1.3249, 1.4791], 'score': 100.0, 'docs': 2, 'bytes': 993}, essay={'bpb': 1.305, 'ci95_bpb': [1.2474, 1.3604], 'score': 100.0, 'docs': 2, 'bytes': 1269}, instruction={'bpb': 1.117, 'ci95_bpb': [1.0212, 1.2209], 'score': 100.0, 'docs': 2, 'bytes': 906}, news={'bpb': 0.9011, 'ci95_bpb': [0.8607, 0.9366], 'score': 100.0, 'docs': 2, 'bytes': 1052}, science={'bpb': 1.0094, 'ci95_bpb': [1.0024, 1.0173], 'score': 100.0, 'docs': 2, 'bytes': 1042}, story={'bpb': 1.3012, 'ci95_bpb': [1.2372, 1.3582], 'score': 100.0, 'docs': 2, 'bytes': 1205}, tech={'bpb': 1.4458, 'ci95_bpb': [1.3565, 1.5308], 'score': 100.0, 'docs': 2, 'bytes': 1268}
- docs: 16
- missing_tokens: 0
- note: Native eval (scripts/colab_train/eval_model.py) holdout shard'larinda bf16 autocast ile BPB olcer; buradaki mutlak degerler farkli metin ve cekirdek nedeniyle birebir karsilastirilamaz. Yalnizca TR/EN sirasi ve checkpoint'ler arasi trend tutarliligi anlamlidir.

### grammar - 95.00 puan (sans 50.0, n=80)

- accuracy: 0.95
- correct: 76
- total: 80
- ci95_score: [90.0, 98.75]
- wilson95: [87.84, 98.04]
- margin: mean=0.7368, median=0.6665, min=-0.1905, max=2.1133
- near_ties: 0
- missing_tokens: 0
- per_lang: en={'accuracy': 0.975, 'n': 40}, tr={'accuracy': 0.925, 'n': 40}
- per_cat: agreement={'accuracy': 0.8966, 'n': 29}, article={'accuracy': 1.0, 'n': 1}, case={'accuracy': 1.0, 'n': 4}, comparison={'accuracy': 1.0, 'n': 2}, conjunction={'accuracy': 1.0, 'n': 1}, gerund={'accuracy': 1.0, 'n': 3}, homophone={'accuracy': 1.0, 'n': 1}, modal={'accuracy': 1.0, 'n': 1}, plural={'accuracy': 1.0, 'n': 1}, possessive={'accuracy': 1.0, 'n': 1}, preposition={'accuracy': 1.0, 'n': 4}, pronoun={'accuracy': 1.0, 'n': 1}, quantifier={'accuracy': 1.0, 'n': 1}, question={'accuracy': 1.0, 'n': 1}, relative={'accuracy': 0.5, 'n': 2}, spelling={'accuracy': 1.0, 'n': 8}, subjunctive={'accuracy': 1.0, 'n': 1}, suffix={'accuracy': 1.0, 'n': 11}, tense={'accuracy': 1.0, 'n': 4}, verb-form={'accuracy': 1.0, 'n': 2}, word-order={'accuracy': 1.0, 'n': 1}
- Modelin yanildigi 3 cift (en dusuk marj):
  - marj -0.1905: dogru `Çocuklar parkta oynuyor.` / bozuk `Çocuklar parkta oynuyorsun.`
  - marj -0.1398: dogru `Sen buraya neden geldin?` / bozuk `Sen buraya neden geldi?`
  - marj -0.1005: dogru `Annem her akşam bize masal anlatır.` / bozuk `Annem her akşam bize masal anlatırsın.`
- Modelin dogru ayirdigi 3 cift (en yuksek marj):
  - marj +1.8081: dogru `Bahçeden eve girdim.` / bozuk `Bahçdan eve girdim.`
  - marj +2.0408: dogru `It's raining outside.` / bozuk `Its raining outside.`
  - marj +2.1133: dogru `Eve erken gidiyorum.` / bozuk `Eve erken gidiyirum.`

### knowledge - 33.33 puan (sans 25.0, n=48)

- accuracy: 0.3333
- correct: 16
- total: 48
- ci95_score: [20.83, 47.92]
- wilson95: [21.68, 47.46]
- accuracy_first_token: 0.3125
- mrr: 0.5955
- near_ties: 1
- margin: mean=0.5264, median=0.4562, min=0.0025, max=1.875
- missing_tokens: 0
- per_lang: en={'accuracy': 0.375, 'n': 24}, tr={'accuracy': 0.2917, 'n': 24}
- per_cat: bilim={'accuracy': 0.1111, 'n': 9}, cografya={'accuracy': 0.4286, 'n': 7}, culture={'accuracy': 1.0, 'n': 2}, dil={'accuracy': 0.0, 'n': 1}, geography={'accuracy': 0.4286, 'n': 7}, kultur={'accuracy': 0.5, 'n': 4}, science={'accuracy': 0.1111, 'n': 9}, tarih={'accuracy': 0.3333, 'n': 3}, tech={'accuracy': 0.5, 'n': 6}

### math - 22.50 puan (sans 25.0, n=40)

- accuracy: 0.225
- correct: 9
- total: 40
- ci95_score: [10.0, 35.0]
- wilson95: [12.32, 37.5]
- accuracy_first_token: 0.25
- mrr: 0.4958
- near_ties: 0
- margin: mean=0.4369, median=0.318, min=0.0223, max=1.4879
- missing_tokens: 0
- per_lang: en={'accuracy': 0.25, 'n': 20}, tr={'accuracy': 0.2, 'n': 20}
- per_cat: arithmetic={'accuracy': 0.6667, 'n': 3}, aritmetik={'accuracy': 0.2727, 'n': 11}, combinatorics={'accuracy': 1.0, 'n': 1}, decimal={'accuracy': 0.0, 'n': 1}, exponent={'accuracy': 0.0, 'n': 2}, fraction={'accuracy': 0.0, 'n': 2}, islem-onceligi={'accuracy': 0.0, 'n': 2}, percent={'accuracy': 0.0, 'n': 1}, precedence={'accuracy': 0.0, 'n': 1}, series={'accuracy': 0.0, 'n': 1}, sozel={'accuracy': 0.1667, 'n': 6}, units={'accuracy': 0.0, 'n': 2}, us={'accuracy': 0.0, 'n': 1}, word={'accuracy': 0.3333, 'n': 6}

### logic - 28.12 puan (sans 25.0, n=32)

- accuracy: 0.2812
- correct: 9
- total: 32
- ci95_score: [12.5, 43.75]
- wilson95: [15.56, 45.37]
- accuracy_first_token: 0.2188
- mrr: 0.5208
- near_ties: 0
- margin: mean=0.5495, median=0.4004, min=0.0125, max=4.0074
- missing_tokens: 0
- per_lang: en={'accuracy': 0.3125, 'n': 16}, tr={'accuracy': 0.25, 'n': 16}
- per_cat: calendar={'accuracy': 0.0, 'n': 1}, combinatorics={'accuracy': 0.0, 'n': 1}, dizi={'accuracy': 0.1667, 'n': 6}, kiyas={'accuracy': 0.3333, 'n': 3}, mantik={'accuracy': 1.0, 'n': 1}, olasilik={'accuracy': 0.0, 'n': 1}, probability={'accuracy': 0.0, 'n': 2}, sequence={'accuracy': 0.5, 'n': 6}, siralama={'accuracy': 0.3333, 'n': 3}, syllogism={'accuracy': 0.4, 'n': 5}, takvim={'accuracy': 0.0, 'n': 2}, word={'accuracy': 0.0, 'n': 1}

### code - 50.00 puan (sans 25.0, n=24)

- accuracy: 0.5
- correct: 12
- total: 24
- ci95_score: [29.17, 70.83]
- wilson95: [31.43, 68.57]
- accuracy_first_token: 0.25
- mrr: 0.6979
- near_ties: 0
- margin: mean=0.8621, median=0.5224, min=0.0686, max=4.4151
- missing_tokens: 0
- per_lang: None={'accuracy': 0.5, 'n': 24}
- per_cat: None={'accuracy': 0.5, 'n': 24}
- top1_first_token: 0.5417
- top1_chance_note: Sozlukte rastgele tek token ~1/16384; MC sansi %25. Ilk-token isabeti MC puanindan bagimsiz bir sinyaldir.

### generation - 62.90 puan (sans None, n=20)

- mean_prompt_score: 62.9
- ci95_score: [54.93, 71.26]
- mean_distinct1: 0.4516
- mean_distinct2: 0.5429
- mean_repeat4: 0.369
- mean_entropy_norm: 0.7125
- mean_compression_ratio: 0.5139
- empty_rate: 0.0
- tr_suffix_violation_rate: 0.0
- tr_suffix_checked: 21
- per_lang: en=64.23, tr=61.57
- note: Puan dejenerasyonu olcer, akiciligi degil: rastgele token dizisi de yuksek distinct/entropi alir. Sans seviyesi anlamsizdir.
- [tr] `Gece yarısı sokakta yürürken birdenbire` -> ` bir şeyler değişti. Biraz sonra bir şeyler değişti. Biraz sonra bir şeyler değişti. Biraz sonra bir şeyler değişti. Biraz sonra` (puan 36.78, r4 0.7241, d2 0.2581, h 0.6)
- [tr] `Küçük bir kasabada herkes birbirini tanırdı; ama` -> ` bir gün bir şeyler öğrenmeye çalışırdı. Bir gün bir şeyler öğrenmeye çalışırdı ve bir şeyler öğrenmeye çalışırdı. Bir gün bir` (puan 56.45, r4 0.4483, d2 0.4516, h 0.6944)
- [tr] `Öğretmen öğrencilerine şunu sordu:` -> `
"Bizler öğretmenlerimizin öğretmenleri olarak öğretmenlerimizin yanındayız. Öğretmenlerimizin öğretmenleri olarak öğretmen` (puan 71.33, r4 0.2414, d2 0.6129, h 0.7532)
- [tr] `Bir zamanlar çok yüksek bir dağın tepesinde` -> ` bulunan ve bir zamanlar çok büyük bir kayanın altında bulunan bir kayadır. Bu kayanın altında bulunan kayanın altında bulunan kayanın altında bulunan kaya` (puan 61.21, r4 0.3448, d2 0.5161, h 0.6508)
- [tr] `Yemek tarifi: domates çorbası için önce` -> `likle domatesin içerisine 1 çay kaşığı domates ekleyip karıştırın. Domatesleri ekleyip karıştırdıktan sonra domatesleri` (puan 88.55, r4 0.0345, d2 0.8065, h 0.8578)
- [tr] `Sabah gazeteyi açtığımda başlığı görünce` -> ` şaşırmıştım. Bir gün bir şeyler değişti, bir şeyler değişti. Bir şeyler değişti, bir şeyler değişti. Bir şeyler` (puan 61.55, r4 0.3793, d2 0.5161, h 0.7079)
- [tr] `Bilgisayar mühendisi kodu inceledi ve fark etti ki` -> ` bu kodu bir bilgisayara yükledikten sonra bilgisayarın kodunu değiştirdi. Bilgisayarın kodunu değiştirdikten sonra bilgisayarın kodunu değiştirdi. Bilgisayarın` (puan 72.9, r4 0.2414, d2 0.6452, h 0.7733)
- [tr] `Dedem her akşam aynı hikâyeyi anlatırdı:` -> `
"Bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün` (puan 29.5, r4 0.7586, d2 0.2258, h 0.4358)
- [tr] `Şehirdeki eski köprü onarıldıktan sonra` -> ` yeniden inşa edildi.
Şehirdeki eski köprünün inşaatı tamamlandı
Şehirdeki eski köprünün inşaatı tamamlandı
Şehirdeki eski` (puan 58.12, r4 0.4828, d2 0.4839, h 0.7639)
- [tr] `Sorunun cevabını düşünürken aklıma` -> ` gelen soru şu: Birkaç yıl önce bir şeyler öğrendim ve bu kadar çok şey öğrendim? Bu kadar çok şey öğrendim ve bu` (puan 79.33, r4 0.1724, d2 0.7097, h 0.8311)
- [en] `The old man opened the letter and` -> ` said that he was going to the police. He said that he was going to the police. He said that he was going to the police. He said that` (puan 43.34, r4 0.6552, d2 0.3226, h 0.6623)
- [en] `In a small laboratory at the edge of town,` -> ` the researchers found that the brains of the patients were more likely to be affected by the effects of the drug.` (puan 94.71, r4 0.0, d2 0.9545, h 0.8692)
- [en] `She looked at the map and realized that` -> ` the map was a little bit more complicated than the one that I had seen before. I was thinking about the map and I thought, “What is the map?”` (puan 94.41, r4 0.0, d2 0.9355, h 0.8781)
- [en] `Once upon a time there was a dragon who` -> ` had been killed by a dragon and had been killed by a dragon who had been killed by a dragon who had been killed by a dragon who` (puan 44.84, r4 0.5862, d2 0.3226, h 0.6203)
- [en] `Recipe for a simple bread: first mix` -> `ed bread with a large salad. Then mixed with a large salad. Then mixed with a large salad. Then mixed with a` (puan 47.71, r4 0.5862, d2 0.3871, h 0.6514)
- [en] `When the train finally arrived, the platform` -> `s were covered with a large, wooden platform. The platforms were covered with a large, wooden platform. The platforms were covered with a large` (puan 51.79, r4 0.5517, d2 0.4194, h 0.7092)
- [en] `The engineer reviewed the code and noticed that` -> ` the engineer had a different name. He then asked the engineer to name the name of the engine. The engineer then asked the engineer to name` (puan 75.95, r4 0.1379, d2 0.6774, h 0.7049)
- [en] `My grandfather told the same story every evening:` -> ` “I was a little girl, but I was a little girl. I was a little girl. I was a little girl. I was a little girl. I` (puan 43.85, r4 0.5862, d2 0.3226, h 0.5872)
- [en] `After the old bridge in the city was repaired,` -> ` the bridge was demolished and the bridge was demolished. The bridge was demolished in the early 1990s and the bridge` (puan 66.97, r4 0.2759, d2 0.5484, h 0.7186)
- [en] `While thinking about the answer, I remembered` -> ` that the first time I saw the video, I was told that I was going to be a part of the show. I was told that I was going to` (puan 78.78, r4 0.1724, d2 0.7419, h 0.7805)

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
- [OK] len 512 single konum bas hedef Kars (4718): tahmin 0, marj +1.4238
- [OK] len 512 single konum orta hedef Bodrum (2361): tahmin 0, marj +2.7621
- [OK] len 512 single konum son hedef Sinop (8094): tahmin 0, marj +2.5783
- [X] len 512 multi konum bas hedef Kars (4718): tahmin 1, marj +0.3769
- [OK] len 512 multi konum orta hedef Bodrum (2361): tahmin 0, marj +0.4938
- [X] len 512 multi konum son hedef Sinop (8094): tahmin 2, marj +0.3752
- [OK] len 1024 single konum bas hedef Bodrum (2361): tahmin 0, marj +0.2463
- [OK] len 1024 single konum orta hedef Sinop (8094): tahmin 0, marj +3.0823
- [OK] len 1024 single konum son hedef Kayseri (1527): tahmin 0, marj +4.8110
- [X] len 1024 multi konum bas hedef Sinop (8094): tahmin 3, marj +1.6646
- [OK] len 1024 multi konum orta hedef Kayseri (1527): tahmin 0, marj +1.6019
- [OK] len 1024 multi konum son hedef Rize (6043): tahmin 0, marj +0.7613
- [X] len 2048 single konum bas hedef Sinop (8094): tahmin 3, marj +0.9371
- [OK] len 2048 single konum orta hedef Kayseri (1527): tahmin 0, marj +1.4618
- [X] len 2048 single konum son hedef Rize (6043): tahmin 3, marj +0.0360
- [X] len 2048 multi konum bas hedef Rize (6043): tahmin 2, marj +0.0671
- [OK] len 2048 multi konum orta hedef Edirne (9138): tahmin 0, marj +2.4619
- [X] len 2048 multi konum son hedef Kars (4718): tahmin 3, marj +1.1735

### instruction_format - 37.50 puan (sans 37.35, n=16)

- passed: 6
- total: 16
- accuracy: 0.375
- ci95_score: [12.5, 62.5]
- mean_task_chance: 37.35
- easy_tasks_chance_gt_90: 6
- per_lang: en={'accuracy': 0.375, 'n': 8}, tr={'accuracy': 0.375, 'n': 8}
- note: Kontroller heuristiktir; sans, sozlukteki tek tokenlerin regex'i gecme oranindan hesaplanir. Sansi ~%100 olan gorevler normalize puanda ~0 katki yapar.
- [X] yalnizca sayi: ` 12
Çözüm: 2+` (sans 0.0200)
- [OK] liste maddesi devami: ` elma
- elma
-` (sans 0.9890)
- [X] JSON dizesini kapat: `json", "id": "` (sans 0.0000)
- [X] girintili kod devami: ` []
    for i` (sans 0.0000)
- [OK] baslik sonrasi metin: `
Muhammed
Muh` (sans 0.9890)
- [OK] numarali liste devami: ` üçüncü
4. dördüncü
5. beşinci
` (sans 0.9890)
- [X] tirnagi kapat: `Karacadağ’ın en büyük ilçesi` (sans 0.0005)
- [X] EVET/HAYIR bicimi: ` Gökyüzü mavi midir?
` (sans 0.0000)
- [X] number only: ` 7
Solution: 5+7` (sans 0.0200)
- [X] close JSON string: `{{{{{{{{` (sans 0.0000)
- [X] indented code continuation: ` a + b
def add(a,` (sans 0.0000)
- [OK] numbered list continuation: ` second
4. second
5. second
` (sans 0.9890)
- [X] close the quote: `Like a lot of people in the` (sans 0.0005)
- [X] YES/NO format: ` Sort by the number of times you` (sans 0.0003)
- [OK] text after title: `
Title: The Unto` (sans 0.9890)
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
