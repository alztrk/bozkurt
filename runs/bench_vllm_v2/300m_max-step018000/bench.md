# Bozkurt vLLM benchmark v2 raporu

- Model: `bozkurt-50m` (vLLM 0.35.0)
- Checkpoint: `/mnt/d/bozkurt_ckpts/checkpoints/300m_max-step018000.pt` (adim 18000)
- Kodlama: greedy (temperature=0), prompt_logprobs=1; yargic model: yok
- Tarih: 2026-12-24T15:25:15+0300; tekrar: 2; bootstrap: 2000
- **Ham toplam: 59.63 / 100**  |  **Sans-normalize toplam: 0.456**  |  %95 GA (yaklasik): [55.51, 63.75]

## Ozet

| Kategori | n | Ham puan | Sans | Normalize | %95 GA | Agirlik |
|---|---:|---:|---:|---:|---|---:|
| language_modeling | 16 | 100.00 | 0.00 | 1.000 | [100.0, 100.0] | 20 |
| grammar | 80 | 90.00 | 50.00 | 0.800 | [82.5, 96.2] | 15 |
| knowledge | 48 | 39.58 | 25.00 | 0.194 | [27.1, 54.2] | 15 |
| math | 40 | 20.00 | 25.00 | 0.000 | [7.5, 32.5] | 10 |
| logic | 32 | 25.00 | 25.00 | 0.000 | [12.5, 40.6] | 10 |
| code | 24 | 50.00 | 25.00 | 0.333 | [29.2, 70.8] | 10 |
| generation | 20 | 54.84 | - | - | [44.6, 65.4] | 10 |
| context | 18 | 66.67 | 25.00 | 0.556 | [44.4, 88.9] | 5 |
| instruction_format | 16 | 37.50 | 37.35 | 0.003 | [12.5, 62.5] | 5 |

## Tekrar kosusu / gurultu tabani

Ayni ayarlarla 2 kosu; gurultu tabani (en buyuk kategori farki): **0.0** puan.

| Kategori | Puanlar | Fark |
|---|---|---:|
| language_modeling | 100.00, 100.00 | 0.00 |
| grammar | 90.00, 90.00 | 0.00 |
| knowledge | 39.58, 39.58 | 0.00 |
| math | 20.00, 20.00 | 0.00 |
| logic | 25.00, 25.00 | 0.00 |
| code | 50.00, 50.00 | 0.00 |
| generation | 54.84, 54.84 | 0.00 |
| context | 66.67, 66.67 | 0.00 |
| instruction_format | 37.50, 37.50 | 0.00 |

## Throughput

- Istek: 338 (yeniden deneme: 0)
- Istem token: 199998, uretim token: 3166, sure: 27.191 s
- Istemci tarafi: 7355.25 istem tok/s, 116.43 uretim tok/s; p50 0.0246 s, p95 0.4153 s
- Sunucu (/metrics): 7135.26 istem tok/s, 112.95 uretim tok/s

## Kategori ayrintilari

### language_modeling - 100.00 puan (sans 0.0, n=16)

- mean_bpb: 1.2702
- ci95_bpb: [1.1759, 1.359]
- ci95_score: [100.0, 100.0]
- bpb_mapping: 100 puan: <= 1.5 bpb, 0 puan: >= 8.0 bpb (tekduze bayt tabani)
- per_lang: en={'bpb': 1.2427, 'ci95_bpb': [1.1246, 1.34], 'score': 100.0, 'docs': 8, 'bytes': 4309}, tr={'bpb': 1.2961, 'ci95_bpb': [1.1598, 1.4355], 'score': 100.0, 'docs': 8, 'bytes': 4576}
- per_cat: culture={'bpb': 1.3306, 'ci95_bpb': [1.3043, 1.3612], 'score': 100.0, 'docs': 2, 'bytes': 1150}, dialogue={'bpb': 1.4391, 'ci95_bpb': [1.3278, 1.5453], 'score': 100.0, 'docs': 2, 'bytes': 993}, essay={'bpb': 1.3178, 'ci95_bpb': [1.2515, 1.3816], 'score': 100.0, 'docs': 2, 'bytes': 1269}, instruction={'bpb': 1.1711, 'ci95_bpb': [1.079, 1.2708], 'score': 100.0, 'docs': 2, 'bytes': 906}, news={'bpb': 0.9397, 'ci95_bpb': [0.875, 0.9965], 'score': 100.0, 'docs': 2, 'bytes': 1052}, science={'bpb': 1.0593, 'ci95_bpb': [1.0479, 1.0693], 'score': 100.0, 'docs': 2, 'bytes': 1042}, story={'bpb': 1.3611, 'ci95_bpb': [1.3359, 1.3836], 'score': 100.0, 'docs': 2, 'bytes': 1205}, tech={'bpb': 1.4674, 'ci95_bpb': [1.3472, 1.5817], 'score': 100.0, 'docs': 2, 'bytes': 1268}
- docs: 16
- missing_tokens: 0
- note: Native eval (scripts/colab_train/eval_model.py) holdout shard'larinda bf16 autocast ile BPB olcer; buradaki mutlak degerler farkli metin ve cekirdek nedeniyle birebir karsilastirilamaz. Yalnizca TR/EN sirasi ve checkpoint'ler arasi trend tutarliligi anlamlidir.

### grammar - 90.00 puan (sans 50.0, n=80)

- accuracy: 0.9
- correct: 72
- total: 80
- ci95_score: [82.5, 96.25]
- wilson95: [81.49, 94.85]
- margin: mean=0.7191, median=0.7455, min=-0.1737, max=2.0607
- near_ties: 1
- missing_tokens: 0
- per_lang: en={'accuracy': 0.95, 'n': 40}, tr={'accuracy': 0.85, 'n': 40}
- per_cat: agreement={'accuracy': 0.8276, 'n': 29}, article={'accuracy': 1.0, 'n': 1}, case={'accuracy': 1.0, 'n': 4}, comparison={'accuracy': 1.0, 'n': 2}, conjunction={'accuracy': 1.0, 'n': 1}, gerund={'accuracy': 1.0, 'n': 3}, homophone={'accuracy': 1.0, 'n': 1}, modal={'accuracy': 1.0, 'n': 1}, plural={'accuracy': 1.0, 'n': 1}, possessive={'accuracy': 1.0, 'n': 1}, preposition={'accuracy': 1.0, 'n': 4}, pronoun={'accuracy': 1.0, 'n': 1}, quantifier={'accuracy': 1.0, 'n': 1}, question={'accuracy': 1.0, 'n': 1}, relative={'accuracy': 0.5, 'n': 2}, spelling={'accuracy': 1.0, 'n': 8}, subjunctive={'accuracy': 1.0, 'n': 1}, suffix={'accuracy': 0.9091, 'n': 11}, tense={'accuracy': 1.0, 'n': 4}, verb-form={'accuracy': 0.5, 'n': 2}, word-order={'accuracy': 1.0, 'n': 1}
- Modelin yanildigi 3 cift (en dusuk marj):
  - marj -0.1737: dogru `Öğretmen öğrencilere ödev verdi.` / bozuk `Öğretmen öğrencilere ödev verdin.`
  - marj -0.1470: dogru `Annem her akşam bize masal anlatır.` / bozuk `Annem her akşam bize masal anlatırsın.`
  - marj -0.1215: dogru `Çocuklar parkta oynuyor.` / bozuk `Çocuklar parkta oynuyorsun.`
- Modelin dogru ayirdigi 3 cift (en yuksek marj):
  - marj +1.9025: dogru `It's raining outside.` / bozuk `Its raining outside.`
  - marj +1.9567: dogru `Bahçeden eve girdim.` / bozuk `Bahçdan eve girdim.`
  - marj +2.0607: dogru `Eve erken gidiyorum.` / bozuk `Eve erken gidiyirum.`

### knowledge - 39.58 puan (sans 25.0, n=48)

- accuracy: 0.3958
- correct: 19
- total: 48
- ci95_score: [27.08, 54.17]
- wilson95: [27.02, 53.69]
- accuracy_first_token: 0.3125
- mrr: 0.6406
- near_ties: 0
- margin: mean=0.5207, median=0.4556, min=0.0349, max=1.9277
- missing_tokens: 0
- per_lang: en={'accuracy': 0.4167, 'n': 24}, tr={'accuracy': 0.375, 'n': 24}
- per_cat: bilim={'accuracy': 0.2222, 'n': 9}, cografya={'accuracy': 0.4286, 'n': 7}, culture={'accuracy': 1.0, 'n': 2}, dil={'accuracy': 0.0, 'n': 1}, geography={'accuracy': 0.7143, 'n': 7}, kultur={'accuracy': 0.5, 'n': 4}, science={'accuracy': 0.1111, 'n': 9}, tarih={'accuracy': 0.6667, 'n': 3}, tech={'accuracy': 0.3333, 'n': 6}

### math - 20.00 puan (sans 25.0, n=40)

- accuracy: 0.2
- correct: 8
- total: 40
- ci95_score: [7.5, 32.5]
- wilson95: [10.5, 34.76]
- accuracy_first_token: 0.2
- mrr: 0.5104
- near_ties: 0
- margin: mean=0.4947, median=0.3939, min=0.0233, max=1.858
- missing_tokens: 0
- per_lang: en={'accuracy': 0.25, 'n': 20}, tr={'accuracy': 0.15, 'n': 20}
- per_cat: arithmetic={'accuracy': 0.6667, 'n': 3}, aritmetik={'accuracy': 0.2727, 'n': 11}, combinatorics={'accuracy': 1.0, 'n': 1}, decimal={'accuracy': 0.0, 'n': 1}, exponent={'accuracy': 0.0, 'n': 2}, fraction={'accuracy': 0.0, 'n': 2}, islem-onceligi={'accuracy': 0.0, 'n': 2}, percent={'accuracy': 0.0, 'n': 1}, precedence={'accuracy': 0.0, 'n': 1}, series={'accuracy': 0.0, 'n': 1}, sozel={'accuracy': 0.0, 'n': 6}, units={'accuracy': 0.0, 'n': 2}, us={'accuracy': 0.0, 'n': 1}, word={'accuracy': 0.3333, 'n': 6}

### logic - 25.00 puan (sans 25.0, n=32)

- accuracy: 0.25
- correct: 8
- total: 32
- ci95_score: [12.5, 40.62]
- wilson95: [13.25, 42.11]
- accuracy_first_token: 0.375
- mrr: 0.5156
- near_ties: 0
- margin: mean=0.5695, median=0.3457, min=0.0367, max=2.7228
- missing_tokens: 0
- per_lang: en={'accuracy': 0.3125, 'n': 16}, tr={'accuracy': 0.1875, 'n': 16}
- per_cat: calendar={'accuracy': 0.0, 'n': 1}, combinatorics={'accuracy': 1.0, 'n': 1}, dizi={'accuracy': 0.1667, 'n': 6}, kiyas={'accuracy': 0.0, 'n': 3}, mantik={'accuracy': 1.0, 'n': 1}, olasilik={'accuracy': 0.0, 'n': 1}, probability={'accuracy': 0.0, 'n': 2}, sequence={'accuracy': 0.3333, 'n': 6}, siralama={'accuracy': 0.3333, 'n': 3}, syllogism={'accuracy': 0.4, 'n': 5}, takvim={'accuracy': 0.0, 'n': 2}, word={'accuracy': 0.0, 'n': 1}

### code - 50.00 puan (sans 25.0, n=24)

- accuracy: 0.5
- correct: 12
- total: 24
- ci95_score: [29.17, 70.83]
- wilson95: [31.43, 68.57]
- accuracy_first_token: 0.2917
- mrr: 0.6944
- near_ties: 0
- margin: mean=1.0005, median=0.5401, min=0.0754, max=5.7534
- missing_tokens: 0
- per_lang: None={'accuracy': 0.5, 'n': 24}
- per_cat: None={'accuracy': 0.5, 'n': 24}
- top1_first_token: 0.4583
- top1_chance_note: Sozlukte rastgele tek token ~1/16384; MC sansi %25. Ilk-token isabeti MC puanindan bagimsiz bir sinyaldir.

### generation - 54.84 puan (sans None, n=20)

- mean_prompt_score: 54.84
- ci95_score: [44.62, 65.39]
- mean_distinct1: 0.4106
- mean_distinct2: 0.4678
- mean_repeat4: 0.4204
- mean_entropy_norm: 0.6542
- mean_compression_ratio: 0.4533
- empty_rate: 0.05
- tr_suffix_violation_rate: 0.0
- tr_suffix_checked: 12
- per_lang: en=53.16, tr=56.53
- note: Puan dejenerasyonu olcer, akiciligi degil: rastgele token dizisi de yuksek distinct/entropi alir. Sans seviyesi anlamsizdir.
- [tr] `Gece yarısı sokakta yürürken birdenbire` -> ` bir şeyler değişti. Biraz da şaşırdım ama bir şeyler değişti, bir şeyler değişti, bir şeyler değişti, bir` (puan 61.85, r4 0.3793, d2 0.5161, h 0.718)
- [tr] `Küçük bir kasabada herkes birbirini tanırdı; ama` -> ` bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün` (puan 16.54, r4 0.8966, d2 0.0968, h 0.3167)
- [tr] `Öğretmen öğrencilerine şunu sordu:` -> `
"Benim için en önemli şey, öğretmenin öğretmenin öğretmenin öğretmenin öğretmenin öğretmenin öğretmenin öğretmenin öğretmenin öğretmenin öğretmenin` (puan 43.89, r4 0.5862, d2 0.3871, h 0.5243)
- [tr] `Bir zamanlar çok yüksek bir dağın tepesinde` -> ` bulunan ve bir zamanların en büyük gölü olan ve bir zamanların en büyük gölü olan Yedikule Gölü, bu gölün en önemli özelliğidir.` (puan 79.57, r4 0.2069, d2 0.7419, h 0.8531)
- [tr] `Yemek tarifi: domates çorbası için önce` -> `likle domatesleri rendelim. Domatesleri rendelim ve domatesleri rendelim. Domatesleri rendelim ve domatesleri rendelim. Dom` (puan 44.47, r4 0.5862, d2 0.3226, h 0.6081)
- [tr] `Sabah gazeteyi açtığımda başlığı görünce` -> ` şaşırdım ama bu yazıyı yazarken bir şeyler yazmaya karar verdim. Benim için en önemli şeylerden biri, bir şeyler yaz` (puan 93.18, r4 0.0345, d2 0.9032, h 0.9156)
- [tr] `Bilgisayar mühendisi kodu inceledi ve fark etti ki` -> `; bu kodu öğrendikten sonra bilgisayar mühendisi kodu öğrendim. Bilgisayar mühendisi kodu öğrendim ve bilgisayar mühendisi kodu öğrendi` (puan 70.21, r4 0.2414, d2 0.5806, h 0.7483)
- [tr] `Dedem her akşam aynı hikâyeyi anlatırdı:` -> `
"Bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün` (puan 29.5, r4 0.7586, d2 0.2258, h 0.4358)
- [tr] `Şehirdeki eski köprü onarıldıktan sonra` -> ` yeniden inşa edildi.
Anadolu'nun en önemli köprülerinden biri olan ve İstanbul'un en önemli köprülerinden biri olan İstanbul'un en önemli köprülerinden biri ol` (puan 71.25, r4 0.2759, d2 0.6129, h 0.7967)
- [tr] `Sorunun cevabını düşünürken aklıma` -> ` gelen ilk soru şu: Benim için en önemli şey, bu. Benim için en önemli şey, bu. Benim için en önemli şey, bu.` (puan 54.84, r4 0.5172, d2 0.4516, h 0.7325)
- [en] `The old man opened the letter and` -> ` said that he was going to the church. He said that he was going to the church. He said that he was going to the church. He said that` (puan 43.34, r4 0.6552, d2 0.3226, h 0.6623)
- [en] `In a small laboratory at the edge of town,` -> ` the researchers found that the number of people who were in the laboratory was much higher than the number of people who were in the laboratory.` (puan 73.71, r4 0.2692, d2 0.6786, h 0.804)
- [en] `She looked at the map and realized that` -> ` the map was a map of the world and that the map was a map of the world that was the map of the world. She looked at the map and saw` (puan 72.58, r4 0.1724, d2 0.6452, h 0.6708)
- [en] `Once upon a time there was a dragon who` -> ` was the first to be killed. The dragon was the first to be killed. The dragon was the first to be killed. The dragon was the` (puan 43.34, r4 0.6552, d2 0.3226, h 0.6623)
- [en] `Recipe for a simple bread: first mix` -> `ed with a mixture of sugar and sugar. Then mixed with a mixture of sugar and sugar. Then mixed with a mixture of sugar and` (puan 47.71, r4 0.5862, d2 0.3871, h 0.6516)
- [en] `When the train finally arrived, the platform` -> ` was covered with a large, steel wall. The platform was covered with a large, steel wall. The platform was covered with a large, steel` (puan 49.53, r4 0.5862, d2 0.3871, h 0.7123)
- [en] `The engineer reviewed the code and noticed that` -> ` the engineer had not been able to get the code to work properly. He then asked the engineer to do the same thing and he said that the engine` (puan 92.76, r4 0.0, d2 0.9032, h 0.8555)
- [en] `My grandfather told the same story every evening:` -> `` (puan 0.0, r4 0.0, d2 0.0, h 0.0)
- [en] `After the old bridge in the city was repaired,` -> ` the bridge was repaired and the bridge was repaired again. The bridge was repaired and the bridge was repaired again.` (puan 47.94, r4 0.5517, d2 0.3548, h 0.6453)
- [en] `While thinking about the answer, I remembered` -> ` that I was going to have to ask myself, “What is the answer?” I was going to have to ask myself, “What is the answer?” I` (puan 60.66, r4 0.4483, d2 0.5161, h 0.7703)

### context - 66.67 puan (sans 25.0, n=18)

- accuracy: 0.6667
- correct: 12
- total: 18
- ci95_score: [44.44, 88.89]
- per_length: 512={'accuracy': 0.6667, 'n': 6}, 1024={'accuracy': 0.8333, 'n': 6}, 2048={'accuracy': 0.5, 'n': 6}
- per_position: bas={'accuracy': 0.3333, 'n': 6}, orta={'accuracy': 1.0, 'n': 6}, son={'accuracy': 0.6667, 'n': 6}
- per_needle_count: single={'accuracy': 0.8889, 'n': 9}, multi={'accuracy': 0.4444, 'n': 9}
- per_distance: <256={'accuracy': 0.7143, 'n': 7}, 256-768={'accuracy': 0.8, 'n': 5}, >=768={'accuracy': 0.5, 'n': 6}
- max_prompt_tokens: 2046
- missing_tokens: 0
- note: Tek igne: konum etkisi. Coklu igne: hedef ignenin kendi kodunu diger ignelerin kodlarindan ayirt etme. Secenek NLL'i ile puanlanir.
- [OK] len 512 single konum bas hedef Kars (4718): tahmin 0, marj +1.2389
- [OK] len 512 single konum orta hedef Bodrum (2361): tahmin 0, marj +2.4502
- [OK] len 512 single konum son hedef Sinop (8094): tahmin 0, marj +2.1675
- [X] len 512 multi konum bas hedef Kars (4718): tahmin 1, marj +1.0057
- [OK] len 512 multi konum orta hedef Bodrum (2361): tahmin 0, marj +0.9620
- [X] len 512 multi konum son hedef Sinop (8094): tahmin 2, marj +0.9259
- [OK] len 1024 single konum bas hedef Bodrum (2361): tahmin 0, marj +2.2948
- [OK] len 1024 single konum orta hedef Sinop (8094): tahmin 0, marj +2.4544
- [OK] len 1024 single konum son hedef Kayseri (1527): tahmin 0, marj +3.7508
- [X] len 1024 multi konum bas hedef Sinop (8094): tahmin 3, marj +1.2759
- [OK] len 1024 multi konum orta hedef Kayseri (1527): tahmin 0, marj +1.3757
- [OK] len 1024 multi konum son hedef Rize (6043): tahmin 0, marj +0.5946
- [X] len 2048 single konum bas hedef Sinop (8094): tahmin 3, marj +0.8659
- [OK] len 2048 single konum orta hedef Kayseri (1527): tahmin 0, marj +1.4071
- [OK] len 2048 single konum son hedef Rize (6043): tahmin 0, marj +0.5137
- [X] len 2048 multi konum bas hedef Rize (6043): tahmin 1, marj +0.1925
- [OK] len 2048 multi konum orta hedef Edirne (9138): tahmin 0, marj +2.0840
- [X] len 2048 multi konum son hedef Kars (4718): tahmin 3, marj +0.9331

### instruction_format - 37.50 puan (sans 37.35, n=16)

- passed: 6
- total: 16
- accuracy: 0.375
- ci95_score: [12.5, 62.5]
- mean_task_chance: 37.35
- easy_tasks_chance_gt_90: 6
- per_lang: en={'accuracy': 0.375, 'n': 8}, tr={'accuracy': 0.375, 'n': 8}
- note: Kontroller heuristiktir; sans, sozlukteki tek tokenlerin regex'i gecme oranindan hesaplanir. Sansi ~%100 olan gorevler normalize puanda ~0 katki yapar.
- [X] yalnizca sayi: ` 6
Çözüm: 2+` (sans 0.0200)
- [OK] liste maddesi devami: ` armut
- armut
-` (sans 0.9890)
- [X] JSON dizesini kapat: `json", "json":` (sans 0.0000)
- [X] girintili kod devami: ` [a[0] for a in` (sans 0.0000)
- [OK] baslik sonrasi metin: ` İSTANBUL
Son` (sans 0.9890)
- [OK] numarali liste devami: ` ikinci
4. ikinci
5. ikinci
` (sans 0.9890)
- [X] tirnagi kapat: `Çok şükür ki bu işi` (sans 0.0005)
- [X] EVET/HAYIR bicimi: ` Gökyüzü mavi midir?
` (sans 0.0000)
- [X] number only: ` 7
Solution: 5+7` (sans 0.0200)
- [X] close JSON string: `json", "version":` (sans 0.0000)
- [X] indented code continuation: ` a.add(b)
 ` (sans 0.0000)
- [OK] numbered list continuation: ` second
4. second
5. second
` (sans 0.9890)
- [X] close the quote: `…If you want to know what` (sans 0.0005)
- [X] YES/NO format: ` Is the sky blue?
A` (sans 0.0003)
- [OK] text after title: `
The LONDON is a` (sans 0.9890)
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
