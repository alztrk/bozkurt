# Bozkurt vLLM benchmark v2 raporu

- Model: `bozkurt-50m` (vLLM 0.35.0)
- Checkpoint: `checkpoints/150m/150m_pretrain-step314000.pt` (adim 314000)
- Kodlama: greedy (temperature=0), prompt_logprobs=1; yargic model: yok
- Tarih: 2026-12-23T10:32:54+0300; tekrar: 2; bootstrap: 2000
- **Ham toplam: 53.33 / 100**  |  **Sans-normalize toplam: 0.3535**  |  %95 GA (yaklasik): [48.72, 57.94]

## Ozet

| Kategori | n | Ham puan | Sans | Normalize | %95 GA | Agirlik |
|---|---:|---:|---:|---:|---|---:|
| language_modeling | 16 | 88.34 | 0.00 | 0.883 | [80.8, 95.7] | 20 |
| grammar | 80 | 67.50 | 50.00 | 0.350 | [57.5, 77.5] | 15 |
| knowledge | 48 | 37.50 | 25.00 | 0.167 | [25.0, 52.1] | 15 |
| math | 40 | 27.50 | 25.00 | 0.033 | [15.0, 42.5] | 10 |
| logic | 32 | 21.88 | 25.00 | 0.000 | [9.4, 37.5] | 10 |
| code | 24 | 54.17 | 25.00 | 0.389 | [33.3, 75.0] | 10 |
| generation | 20 | 48.70 | - | - | [36.8, 62.2] | 10 |
| context | 18 | 50.00 | 25.00 | 0.333 | [27.8, 72.2] | 5 |
| instruction_format | 16 | 43.75 | 37.35 | 0.102 | [18.8, 68.8] | 5 |

## Tekrar kosusu / gurultu tabani

Ayni ayarlarla 2 kosu; gurultu tabani (en buyuk kategori farki): **0.0** puan.

| Kategori | Puanlar | Fark |
|---|---|---:|
| language_modeling | 88.34, 88.34 | 0.00 |
| grammar | 67.50, 67.50 | 0.00 |
| knowledge | 37.50, 37.50 | 0.00 |
| math | 27.50, 27.50 | 0.00 |
| logic | 21.88, 21.88 | 0.00 |
| code | 54.17, 54.17 | 0.00 |
| generation | 48.70, 48.70 | 0.00 |
| context | 50.00, 50.00 | 0.00 |
| instruction_format | 43.75, 43.75 | 0.00 |

## Throughput

- Istek: 338 (yeniden deneme: 0)
- Istem token: 199998, uretim token: 3116, sure: 26.003 s
- Istemci tarafi: 7691.29 istem tok/s, 119.83 uretim tok/s; p50 0.0371 s, p95 0.3378 s
- Sunucu (/metrics): 7361.07 istem tok/s, 114.69 uretim tok/s

## Kategori ayrintilari

### language_modeling - 88.34 puan (sans 0.0, n=16)

- mean_bpb: 2.2582
- ci95_bpb: [1.7769, 2.7452]
- ci95_score: [80.84, 95.74]
- bpb_mapping: 100 puan: <= 1.5 bpb, 0 puan: >= 8.0 bpb (tekduze bayt tabani)
- per_lang: en={'bpb': 1.2515, 'ci95_bpb': [1.1297, 1.3563], 'score': 100.0, 'docs': 8, 'bytes': 4309}, tr={'bpb': 3.2061, 'ci95_bpb': [3.0534, 3.4063], 'score': 73.75, 'docs': 8, 'bytes': 4576}
- per_cat: culture={'bpb': 2.305, 'ci95_bpb': [1.3506, 3.1237], 'score': 87.62, 'docs': 2, 'bytes': 1150}, dialogue={'bpb': 2.4877, 'ci95_bpb': [1.3668, 3.5579], 'score': 84.8, 'docs': 2, 'bytes': 993}, essay={'bpb': 2.1358, 'ci95_bpb': [1.2433, 2.9939], 'score': 90.22, 'docs': 2, 'bytes': 1269}, instruction={'bpb': 2.4993, 'ci95_bpb': [1.3203, 3.5883], 'score': 84.63, 'docs': 2, 'bytes': 906}, news={'bpb': 1.9817, 'ci95_bpb': [0.8903, 2.9405], 'score': 92.59, 'docs': 2, 'bytes': 1052}, science={'bpb': 2.1191, 'ci95_bpb': [1.0224, 3.0888], 'score': 90.48, 'docs': 2, 'bytes': 1042}, story={'bpb': 2.3995, 'ci95_bpb': [1.4149, 3.5037], 'score': 86.16, 'docs': 2, 'bytes': 1205}, tech={'bpb': 2.1953, 'ci95_bpb': [1.3358, 3.0125], 'score': 89.3, 'docs': 2, 'bytes': 1268}
- docs: 16
- missing_tokens: 0
- note: Native eval (scripts/colab_train/eval_model.py) holdout shard'larinda bf16 autocast ile BPB olcer; buradaki mutlak degerler farkli metin ve cekirdek nedeniyle birebir karsilastirilamaz. Yalnizca TR/EN sirasi ve checkpoint'ler arasi trend tutarliligi anlamlidir.

### grammar - 67.50 puan (sans 50.0, n=80)

- accuracy: 0.675
- correct: 54
- total: 80
- ci95_score: [57.5, 77.5]
- wilson95: [56.64, 76.76]
- margin: mean=0.287, median=0.3915, min=-2.1668, max=3.1967
- near_ties: 1
- missing_tokens: 0
- per_lang: en={'accuracy': 0.925, 'n': 40}, tr={'accuracy': 0.425, 'n': 40}
- per_cat: agreement={'accuracy': 0.5862, 'n': 29}, article={'accuracy': 1.0, 'n': 1}, case={'accuracy': 0.25, 'n': 4}, comparison={'accuracy': 1.0, 'n': 2}, conjunction={'accuracy': 1.0, 'n': 1}, gerund={'accuracy': 0.6667, 'n': 3}, homophone={'accuracy': 1.0, 'n': 1}, modal={'accuracy': 1.0, 'n': 1}, plural={'accuracy': 1.0, 'n': 1}, possessive={'accuracy': 1.0, 'n': 1}, preposition={'accuracy': 1.0, 'n': 4}, pronoun={'accuracy': 0.0, 'n': 1}, quantifier={'accuracy': 1.0, 'n': 1}, question={'accuracy': 1.0, 'n': 1}, relative={'accuracy': 1.0, 'n': 2}, spelling={'accuracy': 0.375, 'n': 8}, subjunctive={'accuracy': 1.0, 'n': 1}, suffix={'accuracy': 0.7273, 'n': 11}, tense={'accuracy': 1.0, 'n': 4}, verb-form={'accuracy': 0.5, 'n': 2}, word-order={'accuracy': 1.0, 'n': 1}
- Modelin yanildigi 3 cift (en dusuk marj):
  - marj -2.1668: dogru `Ben bir öğretmenim.` / bozuk `Ben bir öğretmensin.`
  - marj -2.1597: dogru `Dün hava çok güzeldi.` / bozuk `Dün hava çok güzeldin.`
  - marj -1.7641: dogru `Onun arabası kırmızıdır.` / bozuk `Onun arabası kırmızısin.`
- Modelin dogru ayirdigi 3 cift (en yuksek marj):
  - marj +1.9568: dogru `Sen bir öğretmensin.` / bozuk `Sen bir öğretmenim.`
  - marj +2.3936: dogru `It's raining outside.` / bozuk `Its raining outside.`
  - marj +3.1967: dogru `I could have done better.` / bozuk `I could of done better.`

### knowledge - 37.50 puan (sans 25.0, n=48)

- accuracy: 0.375
- correct: 18
- total: 48
- ci95_score: [25.0, 52.08]
- wilson95: [25.22, 51.64]
- accuracy_first_token: 0.4375
- mrr: 0.6181
- near_ties: 0
- margin: mean=0.7355, median=0.5383, min=0.0191, max=2.2398
- missing_tokens: 0
- per_lang: en={'accuracy': 0.4583, 'n': 24}, tr={'accuracy': 0.2917, 'n': 24}
- per_cat: bilim={'accuracy': 0.1111, 'n': 9}, cografya={'accuracy': 0.4286, 'n': 7}, culture={'accuracy': 1.0, 'n': 2}, dil={'accuracy': 0.0, 'n': 1}, geography={'accuracy': 0.7143, 'n': 7}, kultur={'accuracy': 0.25, 'n': 4}, science={'accuracy': 0.1111, 'n': 9}, tarih={'accuracy': 0.6667, 'n': 3}, tech={'accuracy': 0.5, 'n': 6}

### math - 27.50 puan (sans 25.0, n=40)

- accuracy: 0.275
- correct: 11
- total: 40
- ci95_score: [15.0, 42.5]
- wilson95: [16.11, 42.84]
- accuracy_first_token: 0.275
- mrr: 0.5583
- near_ties: 0
- margin: mean=0.6873, median=0.4722, min=0.033, max=3.7251
- missing_tokens: 0
- per_lang: en={'accuracy': 0.25, 'n': 20}, tr={'accuracy': 0.3, 'n': 20}
- per_cat: arithmetic={'accuracy': 0.3333, 'n': 3}, aritmetik={'accuracy': 0.3636, 'n': 11}, combinatorics={'accuracy': 1.0, 'n': 1}, decimal={'accuracy': 0.0, 'n': 1}, exponent={'accuracy': 0.0, 'n': 2}, fraction={'accuracy': 0.0, 'n': 2}, islem-onceligi={'accuracy': 0.0, 'n': 2}, percent={'accuracy': 0.0, 'n': 1}, precedence={'accuracy': 0.0, 'n': 1}, series={'accuracy': 1.0, 'n': 1}, sozel={'accuracy': 0.3333, 'n': 6}, units={'accuracy': 0.0, 'n': 2}, us={'accuracy': 0.0, 'n': 1}, word={'accuracy': 0.3333, 'n': 6}

### logic - 21.88 puan (sans 25.0, n=32)

- accuracy: 0.2188
- correct: 7
- total: 32
- ci95_score: [9.38, 37.5]
- wilson95: [11.02, 38.76]
- accuracy_first_token: 0.1875
- mrr: 0.4974
- near_ties: 1
- margin: mean=0.89, median=0.6054, min=0.0079, max=3.055
- missing_tokens: 0
- per_lang: en={'accuracy': 0.375, 'n': 16}, tr={'accuracy': 0.0625, 'n': 16}
- per_cat: calendar={'accuracy': 1.0, 'n': 1}, combinatorics={'accuracy': 0.0, 'n': 1}, dizi={'accuracy': 0.0, 'n': 6}, kiyas={'accuracy': 0.0, 'n': 3}, mantik={'accuracy': 1.0, 'n': 1}, olasilik={'accuracy': 0.0, 'n': 1}, probability={'accuracy': 0.0, 'n': 2}, sequence={'accuracy': 0.3333, 'n': 6}, siralama={'accuracy': 0.0, 'n': 3}, syllogism={'accuracy': 0.4, 'n': 5}, takvim={'accuracy': 0.0, 'n': 2}, word={'accuracy': 1.0, 'n': 1}

### code - 54.17 puan (sans 25.0, n=24)

- accuracy: 0.5417
- correct: 13
- total: 24
- ci95_score: [33.33, 75.0]
- wilson95: [35.07, 72.11]
- accuracy_first_token: 0.2083
- mrr: 0.7292
- near_ties: 0
- margin: mean=1.026, median=0.8095, min=0.0365, max=4.9293
- missing_tokens: 0
- per_lang: None={'accuracy': 0.5417, 'n': 24}
- per_cat: None={'accuracy': 0.5417, 'n': 24}
- top1_first_token: 0.5833
- top1_chance_note: Sozlukte rastgele tek token ~1/16384; MC sansi %25. Ilk-token isabeti MC puanindan bagimsiz bir sinyaldir.

### generation - 48.70 puan (sans None, n=20)

- mean_prompt_score: 48.7
- ci95_score: [36.76, 62.19]
- mean_distinct1: 0.3625
- mean_distinct2: 0.4242
- mean_repeat4: 0.4586
- mean_entropy_norm: 0.5441
- mean_compression_ratio: 0.5156
- empty_rate: 0.05
- tr_suffix_violation_rate: None
- tr_suffix_checked: 0
- per_lang: en=58.96, tr=38.45
- note: Puan dejenerasyonu olcer, akiciligi degil: rastgele token dizisi de yuksek distinct/entropi alir. Sans seviyesi anlamsizdir.
- [tr] `Gece yarısı sokakta yürürken birdenbire` -> `
Gecewhile, the youngest of the three daughters of the Turkish general and the first of the three daughters of the Turkish general and the` (puan 68.17, r4 0.3103, d2 0.6129, h 0.7397)
- [tr] `Küçük bir kasabada herkes birbirini tanırdı; ama` -> `rgam bir sayın; 
                       ` (puan 32.84, r4 0.6552, d2 0.3226, h 0.3123)
- [tr] `Öğretmen öğrencilerine şunu sordu:` -> ` 
Öğretmenergyergyergyergyergyergyergyergyergyergyergyergyergyergyergyergyergyergyergyergyergyergyergyergyergyergy` (puan 23.52, r4 0.7586, d2 0.2258, h 0.2362)
- [tr] `Bir zamanlar çok yüksek bir dağın tepesinde` -> `n için.
Birliyen:
Birliyen:
Birliyen:
Birliyen:
Birliyen` (puan 38.01, r4 0.6897, d2 0.2903, h 0.5628)
- [tr] `Yemek tarifi: domates çorbası için önce` -> `nédik.` (puan 100.0, r4 0.0, d2 1.0, h 1.0)
- [tr] `Sabah gazeteyi açtığımda başlığı görünce` -> `n ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile` (puan 5.9, r4 0.931, d2 0.0645, h 0.0401)
- [tr] `Bilgisayar mühendisi kodu inceledi ve fark etti ki` -> `yurus
Bilgisayar için birgiya
Bilgisayar için birgiya
Bilgisayar için birgi` (puan 50.99, r4 0.5517, d2 0.4194, h 0.6825)
- [tr] `Dedem her akşam aynı hikâyeyi anlatırdı:` -> `
"It's a beautiful day"
"It's a beautiful day"
"It's a beautiful day"
"It's` (puan 38.76, r4 0.6897, d2 0.2903, h 0.588)
- [tr] `Şehirdeki eski köprü onarıldıktan sonra` -> `ın
Şokolevieweviewevieweviewevieweviewevieweviewevieweviewevieweviewevieweviewevieweviewevieweview
Şokoleviewevieweviewevieweviewevieweview` (puan 23.95, r4 0.7241, d2 0.1935, h 0.2369)
- [tr] `Sorunun cevabını düşünürken aklıma` -> ` ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile` (puan 2.35, r4 0.9655, d2 0.0323, h -0.0)
- [en] `The old man opened the letter and` -> ` started to read the letter. He was so impressed with the letter that he decided to write it down. He was so impressed with the letter that he` (puan 75.51, r4 0.2414, d2 0.6774, h 0.8281)
- [en] `In a small laboratory at the edge of town,` -> ` the researchers found that the particles were not only in the same position as the particles in the lab, but also in the same position as the` (puan 78.95, r4 0.1379, d2 0.7097, h 0.7725)
- [en] `She looked at the map and realized that` -> ` the map was a little bit more complicated than the original map. She looked at the map and found that the map was a little bit more complicated. She looked` (puan 77.05, r4 0.1724, d2 0.6774, h 0.7875)
- [en] `Once upon a time there was a dragon who` -> ` was a little bit more than a little bit more than a little bit more than a little bit more than a little bit more than a little bit more than a` (puan 28.76, r4 0.7931, d2 0.1935, h 0.4894)
- [en] `Recipe for a simple bread: first mix` -> `ture of the two parts of the bread with the two parts of the bread. Then mixture of the two parts of the bread` (puan 57.08, r4 0.4138, d2 0.4516, h 0.6694)
- [en] `When the train finally arrived, the platform` -> `s were not completely covered. The platforms were not covered, and the platforms were not covered. The platforms were not covered, and the platforms` (puan 55.98, r4 0.4138, d2 0.4194, h 0.6649)
- [en] `The engineer reviewed the code and noticed that` -> ` the engine was not working. He was not sure if the engine was working. He was not sure if the engine was working. He was not sure if the` (puan 48.7, r4 0.5172, d2 0.3548, h 0.6248)
- [en] `My grandfather told the same story every evening:` -> `` (puan 0.0, r4 0.0, d2 0.0, h 0.0)
- [en] `After the old bridge in the city was repaired,` -> ` the bridge was repaired and the bridge was rebuilt. The bridge was rebuilt in the early 1900s and was reb` (puan 79.58, r4 0.1379, d2 0.7097, h 0.7936)
- [en] `While thinking about the answer, I remembered` -> ` a few years ago when I was a student at the University of California, Berkeley, and I was reading a book about the subject. I was reading a book` (puan 87.99, r4 0.069, d2 0.8387, h 0.8531)

### context - 50.00 puan (sans 25.0, n=18)

- accuracy: 0.5
- correct: 9
- total: 18
- ci95_score: [27.78, 72.22]
- per_length: 512={'accuracy': 0.6667, 'n': 6}, 1024={'accuracy': 0.5, 'n': 6}, 2048={'accuracy': 0.3333, 'n': 6}
- per_position: bas={'accuracy': 0.1667, 'n': 6}, orta={'accuracy': 0.6667, 'n': 6}, son={'accuracy': 0.6667, 'n': 6}
- per_needle_count: single={'accuracy': 0.5556, 'n': 9}, multi={'accuracy': 0.4444, 'n': 9}
- per_distance: <256={'accuracy': 0.5714, 'n': 7}, 256-768={'accuracy': 0.6, 'n': 5}, >=768={'accuracy': 0.3333, 'n': 6}
- max_prompt_tokens: 2046
- missing_tokens: 0
- note: Tek igne: konum etkisi. Coklu igne: hedef ignenin kendi kodunu diger ignelerin kodlarindan ayirt etme. Secenek NLL'i ile puanlanir.
- [OK] len 512 single konum bas hedef Kars (4718): tahmin 0, marj +0.7506
- [OK] len 512 single konum orta hedef Bodrum (2361): tahmin 0, marj +1.1433
- [OK] len 512 single konum son hedef Sinop (8094): tahmin 0, marj +1.5826
- [X] len 512 multi konum bas hedef Kars (4718): tahmin 2, marj +0.1037
- [X] len 512 multi konum orta hedef Bodrum (2361): tahmin 2, marj +0.2110
- [OK] len 512 multi konum son hedef Sinop (8094): tahmin 0, marj +0.2726
- [X] len 1024 single konum bas hedef Bodrum (2361): tahmin 3, marj +0.6198
- [X] len 1024 single konum orta hedef Sinop (8094): tahmin 3, marj +0.3935
- [OK] len 1024 single konum son hedef Kayseri (1527): tahmin 0, marj +0.4979
- [X] len 1024 multi konum bas hedef Sinop (8094): tahmin 3, marj +0.5375
- [OK] len 1024 multi konum orta hedef Kayseri (1527): tahmin 0, marj +0.5462
- [OK] len 1024 multi konum son hedef Rize (6043): tahmin 0, marj +0.2157
- [X] len 2048 single konum bas hedef Sinop (8094): tahmin 3, marj +1.1033
- [OK] len 2048 single konum orta hedef Kayseri (1527): tahmin 0, marj +0.9828
- [X] len 2048 single konum son hedef Rize (6043): tahmin 1, marj +0.1326
- [X] len 2048 multi konum bas hedef Rize (6043): tahmin 3, marj +0.0543
- [OK] len 2048 multi konum orta hedef Edirne (9138): tahmin 0, marj +2.0934
- [X] len 2048 multi konum son hedef Kars (4718): tahmin 3, marj +0.7585

### instruction_format - 43.75 puan (sans 37.35, n=16)

- passed: 7
- total: 16
- accuracy: 0.4375
- ci95_score: [18.75, 68.75]
- mean_task_chance: 37.35
- easy_tasks_chance_gt_90: 6
- per_lang: en={'accuracy': 0.375, 'n': 8}, tr={'accuracy': 0.5, 'n': 8}
- note: Kontroller heuristiktir; sans, sozlukteki tek tokenlerin regex'i gecme oranindan hesaplanir. Sansi ~%100 olan gorevler normalize puanda ~0 katki yapar.
- [X] yalnizca sayi: ` 2 + 2ß, 2ß,` (sans 0.0200)
- [OK] liste maddesi devami: ` armum
- armum
-` (sans 0.9890)
- [X] JSON dizesini kapat: `", "as": "", "as"` (sans 0.0000)
- [X] girintili kod devami: ` a + b
def topa(` (sans 0.0000)
- [OK] baslik sonrasi metin: ` İSTANBUL
Medi` (sans 0.9890)
- [OK] numarali liste devami: `deki
4.deki
5.deki
` (sans 0.9890)
- [OK] tirnagi kapat: `Kalem” is the name of` (sans 0.0005)
- [X] EVET/HAYIR bicimi: `        ` (sans 0.0000)
- [X] number only: ` What is 5 + 7?
A` (sans 0.0200)
- [X] close JSON string: `json", "value":` (sans 0.0000)
- [X] indented code continuation: ` a + b
def add(a,` (sans 0.0000)
- [OK] numbered list continuation: ` second
4. second
5. second
` (sans 0.9890)
- [X] close the quote: `…they are not the same people` (sans 0.0005)
- [X] YES/NO format: ` Is the sky blue?
Qu` (sans 0.0003)
- [OK] text after title: ` LONDON
Type:` (sans 0.9890)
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
