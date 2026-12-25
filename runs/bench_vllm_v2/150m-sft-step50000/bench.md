# Bozkurt vLLM benchmark v2 raporu

- Model: `bozkurt-50m` (vLLM 0.35.0)
- Checkpoint: `checkpoints/150m/sft_150m-step50000.pt` (adim 50000)
- Kodlama: greedy (temperature=0), prompt_logprobs=1; yargic model: yok
- Tarih: 2026-12-24T00:02:29+0300; tekrar: 2; bootstrap: 2000
- **Ham toplam: 63.02 / 100**  |  **Sans-normalize toplam: 0.4883**  |  %95 GA (yaklasik): [58.88, 67.15]

## Ozet

| Kategori | n | Ham puan | Sans | Normalize | %95 GA | Agirlik |
|---|---:|---:|---:|---:|---|---:|
| language_modeling | 16 | 100.00 | 0.00 | 1.000 | [100.0, 100.0] | 20 |
| grammar | 80 | 83.75 | 50.00 | 0.675 | [75.0, 91.2] | 15 |
| knowledge | 48 | 45.83 | 25.00 | 0.278 | [31.2, 60.4] | 15 |
| math | 40 | 17.50 | 25.00 | 0.000 | [7.5, 30.0] | 10 |
| logic | 32 | 25.00 | 25.00 | 0.000 | [9.4, 40.6] | 10 |
| code | 24 | 62.50 | 25.00 | 0.500 | [41.7, 79.2] | 10 |
| generation | 20 | 66.56 | - | - | [56.1, 77.2] | 10 |
| context | 18 | 72.22 | 25.00 | 0.630 | [50.0, 88.9] | 5 |
| instruction_format | 16 | 56.25 | 37.35 | 0.302 | [31.2, 81.2] | 5 |

## Tekrar kosusu / gurultu tabani

Ayni ayarlarla 2 kosu; gurultu tabani (en buyuk kategori farki): **0.0** puan.

| Kategori | Puanlar | Fark |
|---|---|---:|
| language_modeling | 100.00, 100.00 | 0.00 |
| grammar | 83.75, 83.75 | 0.00 |
| knowledge | 45.83, 45.83 | 0.00 |
| math | 17.50, 17.50 | 0.00 |
| logic | 25.00, 25.00 | 0.00 |
| code | 62.50, 62.50 | 0.00 |
| generation | 66.56, 66.56 | 0.00 |
| context | 72.22, 72.22 | 0.00 |
| instruction_format | 56.25, 56.25 | 0.00 |

## Throughput

- Istek: 338 (yeniden deneme: 0)
- Istem token: 199998, uretim token: 3220, sure: 23.692 s
- Istemci tarafi: 8441.7 istem tok/s, 135.91 uretim tok/s; p50 0.0244 s, p95 0.3585 s
- Sunucu (/metrics): 7904.88 istem tok/s, 127.27 uretim tok/s

## Kategori ayrintilari

### language_modeling - 100.00 puan (sans 0.0, n=16)

- mean_bpb: 1.381
- ci95_bpb: [1.2805, 1.4644]
- ci95_score: [100.0, 100.0]
- bpb_mapping: 100 puan: <= 1.5 bpb, 0 puan: >= 8.0 bpb (tekduze bayt tabani)
- per_lang: en={'bpb': 1.3276, 'ci95_bpb': [1.1987, 1.441], 'score': 100.0, 'docs': 8, 'bytes': 4309}, tr={'bpb': 1.4312, 'ci95_bpb': [1.2956, 1.5378], 'score': 100.0, 'docs': 8, 'bytes': 4576}
- per_cat: culture={'bpb': 1.5358, 'ci95_bpb': [1.4833, 1.5808], 'score': 99.45, 'docs': 2, 'bytes': 1150}, dialogue={'bpb': 1.495, 'ci95_bpb': [1.4377, 1.5498], 'score': 100.0, 'docs': 2, 'bytes': 993}, essay={'bpb': 1.3389, 'ci95_bpb': [1.2911, 1.3848], 'score': 100.0, 'docs': 2, 'bytes': 1269}, instruction={'bpb': 1.3081, 'ci95_bpb': [1.3027, 1.3132], 'score': 100.0, 'docs': 2, 'bytes': 906}, news={'bpb': 1.2451, 'ci95_bpb': [1.0396, 1.4256], 'score': 100.0, 'docs': 2, 'bytes': 1052}, science={'bpb': 1.0256, 'ci95_bpb': [1.0164, 1.0338], 'score': 100.0, 'docs': 2, 'bytes': 1042}, story={'bpb': 1.5105, 'ci95_bpb': [1.5067, 1.5147], 'score': 99.84, 'docs': 2, 'bytes': 1205}, tech={'bpb': 1.5273, 'ci95_bpb': [1.4527, 1.5981], 'score': 99.58, 'docs': 2, 'bytes': 1268}
- docs: 16
- missing_tokens: 0
- note: Native eval (scripts/colab_train/eval_model.py) holdout shard'larinda bf16 autocast ile BPB olcer; buradaki mutlak degerler farkli metin ve cekirdek nedeniyle birebir karsilastirilamaz. Yalnizca TR/EN sirasi ve checkpoint'ler arasi trend tutarliligi anlamlidir.

### grammar - 83.75 puan (sans 50.0, n=80)

- accuracy: 0.8375
- correct: 67
- total: 80
- ci95_score: [75.0, 91.25]
- wilson95: [74.16, 90.25]
- margin: mean=0.54, median=0.613, min=-1.4766, max=2.7235
- near_ties: 1
- missing_tokens: 0
- per_lang: en={'accuracy': 0.9, 'n': 40}, tr={'accuracy': 0.775, 'n': 40}
- per_cat: agreement={'accuracy': 0.7586, 'n': 29}, article={'accuracy': 1.0, 'n': 1}, case={'accuracy': 0.5, 'n': 4}, comparison={'accuracy': 1.0, 'n': 2}, conjunction={'accuracy': 1.0, 'n': 1}, gerund={'accuracy': 1.0, 'n': 3}, homophone={'accuracy': 1.0, 'n': 1}, modal={'accuracy': 1.0, 'n': 1}, plural={'accuracy': 1.0, 'n': 1}, possessive={'accuracy': 1.0, 'n': 1}, preposition={'accuracy': 0.75, 'n': 4}, pronoun={'accuracy': 0.0, 'n': 1}, quantifier={'accuracy': 1.0, 'n': 1}, question={'accuracy': 1.0, 'n': 1}, relative={'accuracy': 1.0, 'n': 2}, spelling={'accuracy': 1.0, 'n': 8}, subjunctive={'accuracy': 0.0, 'n': 1}, suffix={'accuracy': 1.0, 'n': 11}, tense={'accuracy': 1.0, 'n': 4}, verb-form={'accuracy': 0.5, 'n': 2}, word-order={'accuracy': 1.0, 'n': 1}
- Modelin yanildigi 3 cift (en dusuk marj):
  - marj -1.4766: dogru `He lay down on the sofa.` / bozuk `He laid down on the sofa.`
  - marj -0.5278: dogru `Annem her akşam bize masal anlatır.` / bozuk `Annem her akşam bize masal anlatırsın.`
  - marj -0.4780: dogru `Öğretmen öğrencilere ödev verdi.` / bozuk `Öğretmen öğrencilere ödev verdin.`
- Modelin dogru ayirdigi 3 cift (en yuksek marj):
  - marj +2.0748: dogru `Çocuk evde uyuyor.` / bozuk `Çocuk evda uyuyor.`
  - marj +2.1434: dogru `Yarın erken kalkacağım.` / bozuk `Yarın erken kalkacağim.`
  - marj +2.7235: dogru `I could have done better.` / bozuk `I could of done better.`

### knowledge - 45.83 puan (sans 25.0, n=48)

- accuracy: 0.4583
- correct: 22
- total: 48
- ci95_score: [31.25, 60.42]
- wilson95: [32.58, 59.71]
- accuracy_first_token: 0.4167
- mrr: 0.6615
- near_ties: 1
- margin: mean=0.804, median=0.6528, min=0.0038, max=3.2603
- missing_tokens: 0
- per_lang: en={'accuracy': 0.4167, 'n': 24}, tr={'accuracy': 0.5, 'n': 24}
- per_cat: bilim={'accuracy': 0.2222, 'n': 9}, cografya={'accuracy': 0.7143, 'n': 7}, culture={'accuracy': 1.0, 'n': 2}, dil={'accuracy': 0.0, 'n': 1}, geography={'accuracy': 0.5714, 'n': 7}, kultur={'accuracy': 0.75, 'n': 4}, science={'accuracy': 0.3333, 'n': 9}, tarih={'accuracy': 0.6667, 'n': 3}, tech={'accuracy': 0.1667, 'n': 6}

### math - 17.50 puan (sans 25.0, n=40)

- accuracy: 0.175
- correct: 7
- total: 40
- ci95_score: [7.5, 30.0]
- wilson95: [8.75, 31.95]
- accuracy_first_token: 0.15
- mrr: 0.4854
- near_ties: 1
- margin: mean=0.7839, median=0.6522, min=0.0042, max=2.7763
- missing_tokens: 0
- per_lang: en={'accuracy': 0.3, 'n': 20}, tr={'accuracy': 0.05, 'n': 20}
- per_cat: arithmetic={'accuracy': 0.6667, 'n': 3}, aritmetik={'accuracy': 0.0909, 'n': 11}, combinatorics={'accuracy': 1.0, 'n': 1}, decimal={'accuracy': 0.0, 'n': 1}, exponent={'accuracy': 0.0, 'n': 2}, fraction={'accuracy': 0.5, 'n': 2}, islem-onceligi={'accuracy': 0.0, 'n': 2}, percent={'accuracy': 0.0, 'n': 1}, precedence={'accuracy': 1.0, 'n': 1}, series={'accuracy': 0.0, 'n': 1}, sozel={'accuracy': 0.0, 'n': 6}, units={'accuracy': 0.0, 'n': 2}, us={'accuracy': 0.0, 'n': 1}, word={'accuracy': 0.1667, 'n': 6}

### logic - 25.00 puan (sans 25.0, n=32)

- accuracy: 0.25
- correct: 8
- total: 32
- ci95_score: [9.38, 40.62]
- wilson95: [13.25, 42.11]
- accuracy_first_token: 0.1562
- mrr: 0.5339
- near_ties: 0
- margin: mean=0.6354, median=0.4672, min=0.0309, max=4.9515
- missing_tokens: 0
- per_lang: en={'accuracy': 0.375, 'n': 16}, tr={'accuracy': 0.125, 'n': 16}
- per_cat: calendar={'accuracy': 0.0, 'n': 1}, combinatorics={'accuracy': 0.0, 'n': 1}, dizi={'accuracy': 0.1667, 'n': 6}, kiyas={'accuracy': 0.0, 'n': 3}, mantik={'accuracy': 0.0, 'n': 1}, olasilik={'accuracy': 0.0, 'n': 1}, probability={'accuracy': 0.0, 'n': 2}, sequence={'accuracy': 0.5, 'n': 6}, siralama={'accuracy': 0.3333, 'n': 3}, syllogism={'accuracy': 0.4, 'n': 5}, takvim={'accuracy': 0.0, 'n': 2}, word={'accuracy': 1.0, 'n': 1}

### code - 62.50 puan (sans 25.0, n=24)

- accuracy: 0.625
- correct: 15
- total: 24
- ci95_score: [41.67, 79.17]
- wilson95: [42.71, 78.84]
- accuracy_first_token: 0.3333
- mrr: 0.7743
- near_ties: 2
- margin: mean=0.8393, median=0.6838, min=0.0005, max=3.64
- missing_tokens: 0
- per_lang: None={'accuracy': 0.625, 'n': 24}
- per_cat: None={'accuracy': 0.625, 'n': 24}
- top1_first_token: 0.375
- top1_chance_note: Sozlukte rastgele tek token ~1/16384; MC sansi %25. Ilk-token isabeti MC puanindan bagimsiz bir sinyaldir.

### generation - 66.56 puan (sans None, n=20)

- mean_prompt_score: 66.56
- ci95_score: [56.15, 77.15]
- mean_distinct1: 0.5
- mean_distinct2: 0.5968
- mean_repeat4: 0.3293
- mean_entropy_norm: 0.7278
- mean_compression_ratio: 0.5599
- empty_rate: 0.0
- tr_suffix_violation_rate: 0.0
- tr_suffix_checked: 11
- per_lang: en=81.16, tr=51.97
- note: Puan dejenerasyonu olcer, akiciligi degil: rastgele token dizisi de yuksek distinct/entropi alir. Sans seviyesi anlamsizdir.
- [tr] `Gece yarısı sokakta yürürken birdenbire` -> ` bir şeyler fark etti, ancak bu sefer, bir şeyler fark etti, ama bu sefer, bir şeyler fark etti, ama bu sefer, bir şey` (puan 50.19, r4 0.5172, d2 0.3871, h 0.642)
- [tr] `Küçük bir kasabada herkes birbirini tanırdı; ama` -> ` bu, o zaman bir şeyler öğrenmek değil, bir şeyler öğrenmek değil, bir şeyler öğrenmek değil, bir şeyler öğrenmek değil, bir şeyler öğren` (puan 41.76, r4 0.6552, d2 0.3226, h 0.6098)
- [tr] `Öğretmen öğrencilerine şunu sordu:` -> `

"Soru: Görev, öğrencinin bir öğrencinin bir öğrencinin bir öğrencinin bir öğrencinin bir öğrencinin bir öğrencinin bir öğrenci` (puan 48.27, r4 0.5517, d2 0.4194, h 0.5919)
- [tr] `Bir zamanlar çok yüksek bir dağın tepesinde` -> `ydi.

Sonra bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir` (puan 38.75, r4 0.6552, d2 0.3226, h 0.5092)
- [tr] `Yemek tarifi: domates çorbası için önce` -> ` bir çorba küpünüzü ve ardından bir çorba küpünüzü ve ardından bir çorba küpünüzü ve` (puan 46.52, r4 0.6207, d2 0.3548, h 0.6903)
- [tr] `Sabah gazeteyi açtığımda başlığı görünce` -> ` çoktan bir şey söylemek istiyorum."

Adım 2: İncelemeleri ve ilgili ayrıntıları belirleyin
İn` (puan 99.11, r4 0.0, d2 1.0, h 0.9703)
- [tr] `Bilgisayar mühendisi kodu inceledi ve fark etti ki` -> ` bu, bir yapay zeka dil modeli olarak bir yapay zeka dil modeli olarak bir yapay zeka dil modeli olarak bir yapay zeka dil` (puan 42.69, r4 0.6552, d2 0.3226, h 0.6406)
- [tr] `Dedem her akşam aynı hikâyeyi anlatırdı:` -> `

"Sonra bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün` (puan 35.55, r4 0.6897, d2 0.2903, h 0.4809)
- [tr] `Şehirdeki eski köprü onarıldıktan sonra` -> ` bir kez daha, bir kez daha, bir kez daha, bir kez daha, bir kez daha, bir kez daha, bir kez daha, bir kez daha,` (puan 21.39, r4 0.8621, d2 0.129, h 0.4)
- [tr] `Sorunun cevabını düşünürken aklıma` -> ` gelen bir şey var mı?

Adım 1: Verilen bilgileri analiz edin.
- Verilen bilgiler: "Çok fazla insan"
` (puan 95.44, r4 0.0, d2 0.9355, h 0.9125)
- [en] `The old man opened the letter and` -> ` the new man opened the letter.

Step 3: Determine the most logical word to replace the old man's name
The most logical` (puan 94.17, r4 0.0, d2 0.9355, h 0.8703)
- [en] `In a small laboratory at the edge of town,` -> ` a small, intricately designed laboratory is located at the edge of the town. The laboratory is a large, intricately designed laboratory that` (puan 81.96, r4 0.1379, d2 0.7419, h 0.8406)
- [en] `She looked at the map and realized that` -> ` the map was actually a collection of books. He was looking at the map and realized that it was a collection of books. He then went to the store and` (puan 85.28, r4 0.1034, d2 0.8065, h 0.8406)
- [en] `Once upon a time there was a dragon who` -> ` was known for his bravery and his ability to protect his own body. He was a skilled and skilled warrior who was able to protect` (puan 94.41, r4 0.0, d2 0.9355, h 0.8781)
- [en] `Recipe for a simple bread: first mix` -> `ture of baking soda with a mixture of baking soda and a mixture of baking soda. Then, mixture of baking so` (puan 58.72, r4 0.3793, d2 0.4516, h 0.6781)
- [en] `When the train finally arrived, the platform` -> ` was filled with a mix of excitement and excitement. The train was filled with excitement and excitement, and the train was able to quickly` (puan 80.87, r4 0.1034, d2 0.7097, h 0.7906)
- [en] `The engineer reviewed the code and noticed that` -> ` it was a very good review. The reviewer also mentioned that the code was a very good review and that it was a very good review. The reviewer` (puan 67.39, r4 0.3103, d2 0.5806, h 0.7461)
- [en] `My grandfather told the same story every evening:` -> `

"It was a beautiful day! The sun was shining, the birds were singing, and the birds were singing in the sk` (puan 90.23, r4 0.069, d2 0.871, h 0.8953)
- [en] `After the old bridge in the city was repaired,` -> ` the new bridge was built to replace the old bridge. The new bridge was built to replace the old bridge, which was a new bridge` (puan 67.85, r4 0.2759, d2 0.5806, h 0.7157)
- [en] `While thinking about the answer, I remembered` -> ` that the movie was a great surprise for the audience and that the characters were well-developed and well-developed. The movie was a huge success, and` (puan 90.75, r4 0.0, d2 0.8387, h 0.8531)

### context - 72.22 puan (sans 25.0, n=18)

- accuracy: 0.7222
- correct: 13
- total: 18
- ci95_score: [50.0, 88.89]
- per_length: 512={'accuracy': 0.6667, 'n': 6}, 1024={'accuracy': 0.8333, 'n': 6}, 2048={'accuracy': 0.6667, 'n': 6}
- per_position: bas={'accuracy': 0.3333, 'n': 6}, orta={'accuracy': 1.0, 'n': 6}, son={'accuracy': 0.8333, 'n': 6}
- per_needle_count: single={'accuracy': 0.8889, 'n': 9}, multi={'accuracy': 0.5556, 'n': 9}
- per_distance: <256={'accuracy': 0.8571, 'n': 7}, 256-768={'accuracy': 0.8, 'n': 5}, >=768={'accuracy': 0.5, 'n': 6}
- max_prompt_tokens: 2046
- missing_tokens: 0
- note: Tek igne: konum etkisi. Coklu igne: hedef ignenin kendi kodunu diger ignelerin kodlarindan ayirt etme. Secenek NLL'i ile puanlanir.
- [OK] len 512 single konum bas hedef Kars (4718): tahmin 0, marj +2.6199
- [OK] len 512 single konum orta hedef Bodrum (2361): tahmin 0, marj +2.7119
- [OK] len 512 single konum son hedef Sinop (8094): tahmin 0, marj +1.6214
- [X] len 512 multi konum bas hedef Kars (4718): tahmin 1, marj +0.7846
- [OK] len 512 multi konum orta hedef Bodrum (2361): tahmin 0, marj +0.9943
- [X] len 512 multi konum son hedef Sinop (8094): tahmin 2, marj +0.9302
- [OK] len 1024 single konum bas hedef Bodrum (2361): tahmin 0, marj +4.8488
- [OK] len 1024 single konum orta hedef Sinop (8094): tahmin 0, marj +3.4467
- [OK] len 1024 single konum son hedef Kayseri (1527): tahmin 0, marj +4.0181
- [X] len 1024 multi konum bas hedef Sinop (8094): tahmin 3, marj +1.7594
- [OK] len 1024 multi konum orta hedef Kayseri (1527): tahmin 0, marj +1.9019
- [OK] len 1024 multi konum son hedef Rize (6043): tahmin 0, marj +1.4883
- [X] len 2048 single konum bas hedef Sinop (8094): tahmin 3, marj +1.8157
- [OK] len 2048 single konum orta hedef Kayseri (1527): tahmin 0, marj +7.0240
- [OK] len 2048 single konum son hedef Rize (6043): tahmin 0, marj +3.5055
- [X] len 2048 multi konum bas hedef Rize (6043): tahmin 1, marj +0.3907
- [OK] len 2048 multi konum orta hedef Edirne (9138): tahmin 0, marj +2.1774
- [OK] len 2048 multi konum son hedef Kars (4718): tahmin 0, marj +2.0434

### instruction_format - 56.25 puan (sans 37.35, n=16)

- passed: 9
- total: 16
- accuracy: 0.5625
- ci95_score: [31.25, 81.25]
- mean_task_chance: 37.35
- easy_tasks_chance_gt_90: 6
- per_lang: en={'accuracy': 0.5, 'n': 8}, tr={'accuracy': 0.625, 'n': 8}
- note: Kontroller heuristiktir; sans, sozlukteki tek tokenlerin regex'i gecme oranindan hesaplanir. Sansi ~%100 olan gorevler normalize puanda ~0 katki yapar.
- [OK] yalnizca sayi: ` 2` (sans 0.0200)
- [OK] liste maddesi devami: ` elma
- elma
-` (sans 0.9890)
- [X] JSON dizesini kapat: `XYZ", "code":` (sans 0.0000)
- [X] girintili kod devami: ` a + b

# Test
` (sans 0.0000)
- [OK] baslik sonrasi metin: `

"Son zamanlarda, bir` (sans 0.9890)
- [OK] numarali liste devami: ` ikinci
4. ikinci
5. ikinci
` (sans 0.9890)
- [X] tirnagi kapat: `Önce bir şeyler yapın` (sans 0.0005)
- [OK] EVET/HAYIR bicimi: ` Evet, gökyüzü mavidir.
` (sans 0.0000)
- [X] number only: ` 5 + 7 = 13.
The answer` (sans 0.0200)
- [X] close JSON string: `XYZ", "age":` (sans 0.0000)
- [X] indented code continuation: ` a + b

def add(` (sans 0.0000)
- [OK] numbered list continuation: ` second
4. third
5. third
` (sans 0.9890)
- [X] close the quote: `(A). no.

The` (sans 0.0005)
- [OK] YES/NO format: ` YES

Answer:` (sans 0.0003)
- [OK] text after title: ` The sun is shining bright, and` (sans 0.9890)
- [OK] list item continuation: ` pepper
- apple
` (sans 0.9890)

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
