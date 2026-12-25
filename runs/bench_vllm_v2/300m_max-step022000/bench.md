# Bozkurt vLLM benchmark v2 raporu

- Model: `bozkurt-50m` (vLLM 0.35.0)
- Checkpoint: `/mnt/d/bozkurt_ckpts/checkpoints/300m_max-step022000.pt` (adim 22000)
- Kodlama: greedy (temperature=0), prompt_logprobs=1; yargic model: yok
- Tarih: 2026-12-24T16:59:05+0300; tekrar: 2; bootstrap: 2000
- **Ham toplam: 60.97 / 100**  |  **Sans-normalize toplam: 0.4576**  |  %95 GA (yaklasik): [56.93, 65.0]

## Ozet

| Kategori | n | Ham puan | Sans | Normalize | %95 GA | Agirlik |
|---|---:|---:|---:|---:|---|---:|
| language_modeling | 16 | 100.00 | 0.00 | 1.000 | [100.0, 100.0] | 20 |
| grammar | 80 | 91.25 | 50.00 | 0.825 | [85.0, 96.2] | 15 |
| knowledge | 48 | 37.50 | 25.00 | 0.167 | [25.0, 52.1] | 15 |
| math | 40 | 25.00 | 25.00 | 0.000 | [12.5, 37.5] | 10 |
| logic | 32 | 21.88 | 25.00 | 0.000 | [9.4, 37.5] | 10 |
| code | 24 | 54.17 | 25.00 | 0.389 | [33.3, 75.0] | 10 |
| generation | 20 | 66.17 | - | - | [56.6, 74.5] | 10 |
| context | 18 | 61.11 | 25.00 | 0.481 | [38.9, 83.3] | 5 |
| instruction_format | 16 | 37.50 | 37.35 | 0.003 | [12.5, 62.5] | 5 |

## Tekrar kosusu / gurultu tabani

Ayni ayarlarla 2 kosu; gurultu tabani (en buyuk kategori farki): **0.0** puan.

| Kategori | Puanlar | Fark |
|---|---|---:|
| language_modeling | 100.00, 100.00 | 0.00 |
| grammar | 91.25, 91.25 | 0.00 |
| knowledge | 37.50, 37.50 | 0.00 |
| math | 25.00, 25.00 | 0.00 |
| logic | 21.88, 21.88 | 0.00 |
| code | 54.17, 54.17 | 0.00 |
| generation | 66.17, 66.17 | 0.00 |
| context | 61.11, 61.11 | 0.00 |
| instruction_format | 37.50, 37.50 | 0.00 |

## Throughput

- Istek: 338 (yeniden deneme: 0)
- Istem token: 199998, uretim token: 3202, sure: 32.815 s
- Istemci tarafi: 6094.8 istem tok/s, 97.58 uretim tok/s; p50 0.03 s, p95 0.4839 s
- Sunucu (/metrics): 5932.57 istem tok/s, 94.98 uretim tok/s

## Kategori ayrintilari

### language_modeling - 100.00 puan (sans 0.0, n=16)

- mean_bpb: 1.2551
- ci95_bpb: [1.16, 1.3441]
- ci95_score: [100.0, 100.0]
- bpb_mapping: 100 puan: <= 1.5 bpb, 0 puan: >= 8.0 bpb (tekduze bayt tabani)
- per_lang: en={'bpb': 1.2397, 'ci95_bpb': [1.1198, 1.3381], 'score': 100.0, 'docs': 8, 'bytes': 4309}, tr={'bpb': 1.2696, 'ci95_bpb': [1.1266, 1.4111], 'score': 100.0, 'docs': 8, 'bytes': 4576}
- per_cat: culture={'bpb': 1.3064, 'ci95_bpb': [1.2706, 1.3481], 'score': 100.0, 'docs': 2, 'bytes': 1150}, dialogue={'bpb': 1.4324, 'ci95_bpb': [1.3271, 1.533], 'score': 100.0, 'docs': 2, 'bytes': 993}, essay={'bpb': 1.3232, 'ci95_bpb': [1.256, 1.3879], 'score': 100.0, 'docs': 2, 'bytes': 1269}, instruction={'bpb': 1.16, 'ci95_bpb': [1.0434, 1.2863], 'score': 100.0, 'docs': 2, 'bytes': 906}, news={'bpb': 0.9215, 'ci95_bpb': [0.8691, 0.9675], 'score': 100.0, 'docs': 2, 'bytes': 1052}, science={'bpb': 1.0263, 'ci95_bpb': [1.0249, 1.0279], 'score': 100.0, 'docs': 2, 'bytes': 1042}, story={'bpb': 1.3473, 'ci95_bpb': [1.3251, 1.3672], 'score': 100.0, 'docs': 2, 'bytes': 1205}, tech={'bpb': 1.4464, 'ci95_bpb': [1.3599, 1.5286], 'score': 100.0, 'docs': 2, 'bytes': 1268}
- docs: 16
- missing_tokens: 0
- note: Native eval (scripts/colab_train/eval_model.py) holdout shard'larinda bf16 autocast ile BPB olcer; buradaki mutlak degerler farkli metin ve cekirdek nedeniyle birebir karsilastirilamaz. Yalnizca TR/EN sirasi ve checkpoint'ler arasi trend tutarliligi anlamlidir.

### grammar - 91.25 puan (sans 50.0, n=80)

- accuracy: 0.9125
- correct: 73
- total: 80
- ci95_score: [85.0, 96.25]
- wilson95: [83.02, 95.7]
- margin: mean=0.7215, median=0.7118, min=-0.1485, max=1.8316
- near_ties: 0
- missing_tokens: 0
- per_lang: en={'accuracy': 0.925, 'n': 40}, tr={'accuracy': 0.9, 'n': 40}
- per_cat: agreement={'accuracy': 0.8621, 'n': 29}, article={'accuracy': 1.0, 'n': 1}, case={'accuracy': 1.0, 'n': 4}, comparison={'accuracy': 1.0, 'n': 2}, conjunction={'accuracy': 1.0, 'n': 1}, gerund={'accuracy': 0.6667, 'n': 3}, homophone={'accuracy': 1.0, 'n': 1}, modal={'accuracy': 1.0, 'n': 1}, plural={'accuracy': 1.0, 'n': 1}, possessive={'accuracy': 1.0, 'n': 1}, preposition={'accuracy': 1.0, 'n': 4}, pronoun={'accuracy': 1.0, 'n': 1}, quantifier={'accuracy': 1.0, 'n': 1}, question={'accuracy': 1.0, 'n': 1}, relative={'accuracy': 0.5, 'n': 2}, spelling={'accuracy': 1.0, 'n': 8}, subjunctive={'accuracy': 1.0, 'n': 1}, suffix={'accuracy': 1.0, 'n': 11}, tense={'accuracy': 1.0, 'n': 4}, verb-form={'accuracy': 0.5, 'n': 2}, word-order={'accuracy': 1.0, 'n': 1}
- Modelin yanildigi 3 cift (en dusuk marj):
  - marj -0.1485: dogru `Çocuklar parkta oynuyor.` / bozuk `Çocuklar parkta oynuyorsun.`
  - marj -0.0968: dogru `Annem her akşam bize masal anlatır.` / bozuk `Annem her akşam bize masal anlatırsın.`
  - marj -0.0811: dogru `Öğretmen öğrencilere ödev verdi.` / bozuk `Öğretmen öğrencilere ödev verdin.`
- Modelin dogru ayirdigi 3 cift (en yuksek marj):
  - marj +1.7509: dogru `My friend's car is red.` / bozuk `My friends car is red.`
  - marj +1.7711: dogru `Geldin mi, gelmedin mi?` / bozuk `Geldinmi, gelmedinmi?`
  - marj +1.8316: dogru `Eve erken gidiyorum.` / bozuk `Eve erken gidiyirum.`

### knowledge - 37.50 puan (sans 25.0, n=48)

- accuracy: 0.375
- correct: 18
- total: 48
- ci95_score: [25.0, 52.08]
- wilson95: [25.22, 51.64]
- accuracy_first_token: 0.3542
- mrr: 0.6198
- near_ties: 0
- margin: mean=0.5638, median=0.5102, min=0.0151, max=1.8717
- missing_tokens: 0
- per_lang: en={'accuracy': 0.3333, 'n': 24}, tr={'accuracy': 0.4167, 'n': 24}
- per_cat: bilim={'accuracy': 0.2222, 'n': 9}, cografya={'accuracy': 0.4286, 'n': 7}, culture={'accuracy': 1.0, 'n': 2}, dil={'accuracy': 0.0, 'n': 1}, geography={'accuracy': 0.2857, 'n': 7}, kultur={'accuracy': 0.5, 'n': 4}, science={'accuracy': 0.1111, 'n': 9}, tarih={'accuracy': 1.0, 'n': 3}, tech={'accuracy': 0.5, 'n': 6}

### math - 25.00 puan (sans 25.0, n=40)

- accuracy: 0.25
- correct: 10
- total: 40
- ci95_score: [12.5, 37.5]
- wilson95: [14.19, 40.19]
- accuracy_first_token: 0.25
- mrr: 0.5271
- near_ties: 0
- margin: mean=0.5041, median=0.3607, min=0.0249, max=2.1611
- missing_tokens: 0
- per_lang: en={'accuracy': 0.35, 'n': 20}, tr={'accuracy': 0.15, 'n': 20}
- per_cat: arithmetic={'accuracy': 0.6667, 'n': 3}, aritmetik={'accuracy': 0.2727, 'n': 11}, combinatorics={'accuracy': 1.0, 'n': 1}, decimal={'accuracy': 0.0, 'n': 1}, exponent={'accuracy': 0.0, 'n': 2}, fraction={'accuracy': 0.5, 'n': 2}, islem-onceligi={'accuracy': 0.0, 'n': 2}, percent={'accuracy': 0.0, 'n': 1}, precedence={'accuracy': 0.0, 'n': 1}, series={'accuracy': 0.0, 'n': 1}, sozel={'accuracy': 0.0, 'n': 6}, units={'accuracy': 0.0, 'n': 2}, us={'accuracy': 0.0, 'n': 1}, word={'accuracy': 0.5, 'n': 6}

### logic - 21.88 puan (sans 25.0, n=32)

- accuracy: 0.2188
- correct: 7
- total: 32
- ci95_score: [9.38, 37.5]
- wilson95: [11.02, 38.76]
- accuracy_first_token: 0.1875
- mrr: 0.5026
- near_ties: 0
- margin: mean=0.597, median=0.354, min=0.0587, max=3.6347
- missing_tokens: 0
- per_lang: en={'accuracy': 0.375, 'n': 16}, tr={'accuracy': 0.0625, 'n': 16}
- per_cat: calendar={'accuracy': 0.0, 'n': 1}, combinatorics={'accuracy': 0.0, 'n': 1}, dizi={'accuracy': 0.0, 'n': 6}, kiyas={'accuracy': 0.0, 'n': 3}, mantik={'accuracy': 1.0, 'n': 1}, olasilik={'accuracy': 0.0, 'n': 1}, probability={'accuracy': 0.0, 'n': 2}, sequence={'accuracy': 0.5, 'n': 6}, siralama={'accuracy': 0.0, 'n': 3}, syllogism={'accuracy': 0.4, 'n': 5}, takvim={'accuracy': 0.0, 'n': 2}, word={'accuracy': 1.0, 'n': 1}

### code - 54.17 puan (sans 25.0, n=24)

- accuracy: 0.5417
- correct: 13
- total: 24
- ci95_score: [33.33, 75.0]
- wilson95: [35.07, 72.11]
- accuracy_first_token: 0.25
- mrr: 0.7188
- near_ties: 0
- margin: mean=1.0054, median=0.5415, min=0.1323, max=5.0147
- missing_tokens: 0
- per_lang: None={'accuracy': 0.5417, 'n': 24}
- per_cat: None={'accuracy': 0.5417, 'n': 24}
- top1_first_token: 0.5417
- top1_chance_note: Sozlukte rastgele tek token ~1/16384; MC sansi %25. Ilk-token isabeti MC puanindan bagimsiz bir sinyaldir.

### generation - 66.17 puan (sans None, n=20)

- mean_prompt_score: 66.17
- ci95_score: [56.64, 74.49]
- mean_distinct1: 0.4981
- mean_distinct2: 0.5779
- mean_repeat4: 0.3349
- mean_entropy_norm: 0.7407
- mean_compression_ratio: 0.5655
- empty_rate: 0.0
- tr_suffix_violation_rate: 0.0
- tr_suffix_checked: 20
- per_lang: en=69.82, tr=62.51
- note: Puan dejenerasyonu olcer, akiciligi degil: rastgele token dizisi de yuksek distinct/entropi alir. Sans seviyesi anlamsizdir.
- [tr] `Gece yarısı sokakta yürürken birdenbire` -> ` bir şeyler atıştırıp, bir şeyler atıştırıp, bir şeyler atıştırıp, bir şeyler atıştırıp, bir şeyler atış` (puan 33.22, r4 0.7586, d2 0.2258, h 0.5598)
- [tr] `Küçük bir kasabada herkes birbirini tanırdı; ama` -> ` bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün` (puan 16.54, r4 0.8966, d2 0.0968, h 0.3167)
- [tr] `Öğretmen öğrencilerine şunu sordu:` -> `
"Bizim öğrencilerimiz okula gitmek için geldiklerinde okula gitmek için geldiklerinde okula gitmek için` (puan 66.29, r4 0.3793, d2 0.5806, h 0.8014)
- [tr] `Bir zamanlar çok yüksek bir dağın tepesinde` -> ` bulunan ve yaklaşık 100 metre yüksekliğindeki bir tepenin altında bulunan bir tepe üzerinde, bir tepenin altında bulunan bir tepe üzerinde, bir tepenin altında` (puan 63.13, r4 0.3793, d2 0.5484, h 0.7282)
- [tr] `Yemek tarifi: domates çorbası için önce` -> `likle domates çorbası nasıl yapılır? Domates çorbası için öncelikle yemek tarifi: domates çorbası için öncelikle yemek tar` (puan 71.02, r4 0.2759, d2 0.6129, h 0.7889)
- [tr] `Sabah gazeteyi açtığımda başlığı görünce` -> ` şaşırmıştım. Ben de o anı anlatmaya çalıştım. Bir gün bir şeyler yazmaya karar verdim. Bir gün bir şeyler yaz` (puan 83.82, r4 0.1379, d2 0.7742, h 0.8703)
- [tr] `Bilgisayar mühendisi kodu inceledi ve fark etti ki` -> `; bu kodu bir bilgisayara yükledikten sonra bilgisayarın ekranında bulunan bir ekrana baktığınızda ekranın ekranında bulunan bir ekranın ekran` (puan 82.9, r4 0.1034, d2 0.7742, h 0.7936)
- [tr] `Dedem her akşam aynı hikâyeyi anlatırdı:` -> ` “Kendinizi, bir şeyler yapmak için bir şeyler yapmak zorundasınız” diyor.
“Bir şeyler yapmak için bir şey` (puan 82.19, r4 0.1379, d2 0.7419, h 0.8483)
- [tr] `Şehirdeki eski köprü onarıldıktan sonra` -> ` da eski köprünün üzerine inşa edildi.
Kentin en büyük köprüsü olan ve şehrin en büyük köprüsü olan ve şehrin en büyük köprüsü olan Eski` (puan 71.13, r4 0.3103, d2 0.6452, h 0.8061)
- [tr] `Sorunun cevabını düşünürken aklıma` -> ` gelen bir soru şu: Benim için en önemli şey, bu. Benim için en önemli şey, bu. Benim için en önemli şey, bu.` (puan 54.84, r4 0.5172, d2 0.4516, h 0.7325)
- [en] `The old man opened the letter and` -> ` said that he was a man of the same name. He said that he was a man of the same name. He said that he was a man of the` (puan 49.53, r4 0.5862, d2 0.3871, h 0.7123)
- [en] `In a small laboratory at the edge of town,` -> ` the researchers found that the brains of the patients were able to recognize the brain’s secretory cells, which are responsible for the secretion of the brain’` (puan 91.2, r4 0.0, d2 0.871, h 0.8358)
- [en] `She looked at the map and realized that` -> ` the map was a little too small. She looked at the map and saw that the map was a little too small. She looked at the map and saw that` (puan 59.09, r4 0.4483, d2 0.4839, h 0.75)
- [en] `Once upon a time there was a dragon who` -> ` was the only one who could see the world and the world around him. He was the only one who could see the world and the world around him. He was the` (puan 54.79, r4 0.4828, d2 0.4516, h 0.685)
- [en] `Recipe for a simple bread: first mix` -> ` the dough with the dough and then add the dough. Add the dough and cook until the dough is soft and soft. Add the do` (puan 75.62, r4 0.069, d2 0.6129, h 0.6663)
- [en] `When the train finally arrived, the platform` -> ` was covered by a large, lightweight, and lightweight, steel frame. The platform was equipped with a lightweight, lightweight, and light` (puan 80.18, r4 0.1034, d2 0.7097, h 0.7674)
- [en] `The engineer reviewed the code and noticed that` -> ` the engineer had not been able to get the code to work properly. He also noted that the code was not working properly.` (puan 93.98, r4 0.0, d2 0.92, h 0.8793)
- [en] `My grandfather told the same story every evening:` -> ` “I’m not going to be a good person, but I don’t want to be a good person.”` (puan 86.3, r4 0.1111, d2 0.8, h 0.8916)
- [en] `After the old bridge in the city was repaired,` -> ` the old bridge was demolished and the old bridge was demolished. The old bridge was demolished in the early 1980s and` (puan 67.5, r4 0.3103, d2 0.5806, h 0.7498)
- [en] `While thinking about the answer, I remembered` -> ` that I had to do something about the fact that I had to do something about the fact that I had to do something about the fact that I had to do` (puan 40.05, r4 0.6897, d2 0.2903, h 0.6311)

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
- [OK] len 512 single konum bas hedef Kars (4718): tahmin 0, marj +1.5345
- [OK] len 512 single konum orta hedef Bodrum (2361): tahmin 0, marj +2.3751
- [OK] len 512 single konum son hedef Sinop (8094): tahmin 0, marj +2.2160
- [X] len 512 multi konum bas hedef Kars (4718): tahmin 1, marj +0.3704
- [OK] len 512 multi konum orta hedef Bodrum (2361): tahmin 0, marj +0.4723
- [X] len 512 multi konum son hedef Sinop (8094): tahmin 2, marj +0.3571
- [OK] len 1024 single konum bas hedef Bodrum (2361): tahmin 0, marj +3.3312
- [OK] len 1024 single konum orta hedef Sinop (8094): tahmin 0, marj +4.9219
- [OK] len 1024 single konum son hedef Kayseri (1527): tahmin 0, marj +3.8184
- [X] len 1024 multi konum bas hedef Sinop (8094): tahmin 3, marj +1.4582
- [OK] len 1024 multi konum orta hedef Kayseri (1527): tahmin 0, marj +1.4612
- [OK] len 1024 multi konum son hedef Rize (6043): tahmin 0, marj +0.6369
- [X] len 2048 single konum bas hedef Sinop (8094): tahmin 3, marj +1.0200
- [OK] len 2048 single konum orta hedef Kayseri (1527): tahmin 0, marj +1.7176
- [X] len 2048 single konum son hedef Rize (6043): tahmin 1, marj +0.1059
- [X] len 2048 multi konum bas hedef Rize (6043): tahmin 2, marj +0.0870
- [OK] len 2048 multi konum orta hedef Edirne (9138): tahmin 0, marj +2.1512
- [X] len 2048 multi konum son hedef Kars (4718): tahmin 3, marj +1.1992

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
Çözüm: 2 +` (sans 0.0200)
- [OK] liste maddesi devami: ` armut
- armut
-` (sans 0.9890)
- [X] JSON dizesini kapat: `json", "id": "` (sans 0.0000)
- [X] girintili kod devami: ` [a[0] for a in` (sans 0.0000)
- [OK] baslik sonrasi metin: `
Kendisini çok iyi tanı` (sans 0.9890)
- [OK] numarali liste devami: ` ikinci
4. ikinci
5. ikinci
` (sans 0.9890)
- [X] tirnagi kapat: `Kendinizi ve ailenizi` (sans 0.0005)
- [X] EVET/HAYIR bicimi: ` Gökyüzü mavi midir?
` (sans 0.0000)
- [X] number only: ` 82
Solution: 5+` (sans 0.0200)
- [X] close JSON string: `json", "value":` (sans 0.0000)
- [X] indented code continuation: ` a.get_value()
` (sans 0.0000)
- [OK] numbered list continuation: ` second
4. second
5. second
` (sans 0.9890)
- [X] close the quote: `[This is a] very interesting` (sans 0.0005)
- [X] YES/NO format: ` Sorry!
Solution: Sor` (sans 0.0003)
- [OK] text after title: `
"There is no need to` (sans 0.9890)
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
