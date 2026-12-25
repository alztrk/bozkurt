# Bozkurt vLLM benchmark v2 raporu

- Model: `bozkurt-50m` (vLLM 0.35.0)
- Checkpoint: `/mnt/d/bozkurt_ckpts/checkpoints/300m_max-step020000.pt` (adim 20000)
- Kodlama: greedy (temperature=0), prompt_logprobs=1; yargic model: yok
- Tarih: 2026-12-24T16:56:29+0300; tekrar: 2; bootstrap: 2000
- **Ham toplam: 60.65 / 100**  |  **Sans-normalize toplam: 0.4639**  |  %95 GA (yaklasik): [56.65, 64.65]

## Ozet

| Kategori | n | Ham puan | Sans | Normalize | %95 GA | Agirlik |
|---|---:|---:|---:|---:|---|---:|
| language_modeling | 16 | 100.00 | 0.00 | 1.000 | [100.0, 100.0] | 20 |
| grammar | 80 | 95.00 | 50.00 | 0.900 | [90.0, 98.8] | 15 |
| knowledge | 48 | 37.50 | 25.00 | 0.167 | [25.0, 52.1] | 15 |
| math | 40 | 25.00 | 25.00 | 0.000 | [12.5, 37.5] | 10 |
| logic | 32 | 25.00 | 25.00 | 0.000 | [12.5, 40.6] | 10 |
| code | 24 | 50.00 | 25.00 | 0.333 | [29.2, 70.8] | 10 |
| generation | 20 | 58.47 | - | - | [49.2, 66.8] | 10 |
| context | 18 | 61.11 | 25.00 | 0.481 | [38.9, 83.3] | 5 |
| instruction_format | 16 | 37.50 | 37.35 | 0.003 | [12.5, 62.5] | 5 |

## Tekrar kosusu / gurultu tabani

Ayni ayarlarla 2 kosu; gurultu tabani (en buyuk kategori farki): **0.0** puan.

| Kategori | Puanlar | Fark |
|---|---|---:|
| language_modeling | 100.00, 100.00 | 0.00 |
| grammar | 95.00, 95.00 | 0.00 |
| knowledge | 37.50, 37.50 | 0.00 |
| math | 25.00, 25.00 | 0.00 |
| logic | 25.00, 25.00 | 0.00 |
| code | 50.00, 50.00 | 0.00 |
| generation | 58.47, 58.47 | 0.00 |
| context | 61.11, 61.11 | 0.00 |
| instruction_format | 37.50, 37.50 | 0.00 |

## Throughput

- Istek: 338 (yeniden deneme: 0)
- Istem token: 199998, uretim token: 3158, sure: 30.119 s
- Istemci tarafi: 6640.24 istem tok/s, 104.85 uretim tok/s; p50 0.0291 s, p95 0.4323 s
- Sunucu (/metrics): 6451.2 istem tok/s, 101.87 uretim tok/s

## Kategori ayrintilari

### language_modeling - 100.00 puan (sans 0.0, n=16)

- mean_bpb: 1.2623
- ci95_bpb: [1.1682, 1.3512]
- ci95_score: [100.0, 100.0]
- bpb_mapping: 100 puan: <= 1.5 bpb, 0 puan: >= 8.0 bpb (tekduze bayt tabani)
- per_lang: en={'bpb': 1.2456, 'ci95_bpb': [1.1262, 1.3437], 'score': 100.0, 'docs': 8, 'bytes': 4309}, tr={'bpb': 1.278, 'ci95_bpb': [1.1405, 1.4185], 'score': 100.0, 'docs': 8, 'bytes': 4576}
- per_cat: culture={'bpb': 1.3077, 'ci95_bpb': [1.2644, 1.3583], 'score': 100.0, 'docs': 2, 'bytes': 1150}, dialogue={'bpb': 1.4338, 'ci95_bpb': [1.3377, 1.5256], 'score': 100.0, 'docs': 2, 'bytes': 993}, essay={'bpb': 1.3148, 'ci95_bpb': [1.2525, 1.3747], 'score': 100.0, 'docs': 2, 'bytes': 1269}, instruction={'bpb': 1.1807, 'ci95_bpb': [1.0733, 1.2969], 'score': 100.0, 'docs': 2, 'bytes': 906}, news={'bpb': 0.9354, 'ci95_bpb': [0.8853, 0.9794], 'score': 100.0, 'docs': 2, 'bytes': 1052}, science={'bpb': 1.0381, 'ci95_bpb': [1.0269, 1.0479], 'score': 100.0, 'docs': 2, 'bytes': 1042}, story={'bpb': 1.3446, 'ci95_bpb': [1.3181, 1.3683], 'score': 100.0, 'docs': 2, 'bytes': 1205}, tech={'bpb': 1.4698, 'ci95_bpb': [1.3669, 1.5677], 'score': 100.0, 'docs': 2, 'bytes': 1268}
- docs: 16
- missing_tokens: 0
- note: Native eval (scripts/colab_train/eval_model.py) holdout shard'larinda bf16 autocast ile BPB olcer; buradaki mutlak degerler farkli metin ve cekirdek nedeniyle birebir karsilastirilamaz. Yalnizca TR/EN sirasi ve checkpoint'ler arasi trend tutarliligi anlamlidir.

### grammar - 95.00 puan (sans 50.0, n=80)

- accuracy: 0.95
- correct: 76
- total: 80
- ci95_score: [90.0, 98.75]
- wilson95: [87.84, 98.04]
- margin: mean=0.7014, median=0.6901, min=-0.1571, max=1.8884
- near_ties: 1
- missing_tokens: 0
- per_lang: en={'accuracy': 0.975, 'n': 40}, tr={'accuracy': 0.925, 'n': 40}
- per_cat: agreement={'accuracy': 0.8966, 'n': 29}, article={'accuracy': 1.0, 'n': 1}, case={'accuracy': 1.0, 'n': 4}, comparison={'accuracy': 1.0, 'n': 2}, conjunction={'accuracy': 1.0, 'n': 1}, gerund={'accuracy': 1.0, 'n': 3}, homophone={'accuracy': 1.0, 'n': 1}, modal={'accuracy': 1.0, 'n': 1}, plural={'accuracy': 1.0, 'n': 1}, possessive={'accuracy': 1.0, 'n': 1}, preposition={'accuracy': 1.0, 'n': 4}, pronoun={'accuracy': 1.0, 'n': 1}, quantifier={'accuracy': 1.0, 'n': 1}, question={'accuracy': 1.0, 'n': 1}, relative={'accuracy': 1.0, 'n': 2}, spelling={'accuracy': 1.0, 'n': 8}, subjunctive={'accuracy': 1.0, 'n': 1}, suffix={'accuracy': 1.0, 'n': 11}, tense={'accuracy': 1.0, 'n': 4}, verb-form={'accuracy': 0.5, 'n': 2}, word-order={'accuracy': 1.0, 'n': 1}
- Modelin yanildigi 3 cift (en dusuk marj):
  - marj -0.1571: dogru `He lay down on the sofa.` / bozuk `He laid down on the sofa.`
  - marj -0.0922: dogru `Annem her akşam bize masal anlatır.` / bozuk `Annem her akşam bize masal anlatırsın.`
  - marj -0.0514: dogru `Çocuklar parkta oynuyor.` / bozuk `Çocuklar parkta oynuyorsun.`
- Modelin dogru ayirdigi 3 cift (en yuksek marj):
  - marj +1.7906: dogru `Bahçeden eve girdim.` / bozuk `Bahçdan eve girdim.`
  - marj +1.8720: dogru `Eve erken gidiyorum.` / bozuk `Eve erken gidiyirum.`
  - marj +1.8884: dogru `It's raining outside.` / bozuk `Its raining outside.`

### knowledge - 37.50 puan (sans 25.0, n=48)

- accuracy: 0.375
- correct: 18
- total: 48
- ci95_score: [25.0, 52.08]
- wilson95: [25.22, 51.64]
- accuracy_first_token: 0.3542
- mrr: 0.6198
- near_ties: 1
- margin: mean=0.5407, median=0.381, min=0.0087, max=1.6447
- missing_tokens: 0
- per_lang: en={'accuracy': 0.4167, 'n': 24}, tr={'accuracy': 0.3333, 'n': 24}
- per_cat: bilim={'accuracy': 0.3333, 'n': 9}, cografya={'accuracy': 0.4286, 'n': 7}, culture={'accuracy': 1.0, 'n': 2}, dil={'accuracy': 0.0, 'n': 1}, geography={'accuracy': 0.5714, 'n': 7}, kultur={'accuracy': 0.25, 'n': 4}, science={'accuracy': 0.1111, 'n': 9}, tarih={'accuracy': 0.3333, 'n': 3}, tech={'accuracy': 0.5, 'n': 6}

### math - 25.00 puan (sans 25.0, n=40)

- accuracy: 0.25
- correct: 10
- total: 40
- ci95_score: [12.5, 37.5]
- wilson95: [14.19, 40.19]
- accuracy_first_token: 0.25
- mrr: 0.5167
- near_ties: 0
- margin: mean=0.5159, median=0.3531, min=0.0407, max=2.6862
- missing_tokens: 0
- per_lang: en={'accuracy': 0.2, 'n': 20}, tr={'accuracy': 0.3, 'n': 20}
- per_cat: arithmetic={'accuracy': 0.3333, 'n': 3}, aritmetik={'accuracy': 0.4545, 'n': 11}, combinatorics={'accuracy': 1.0, 'n': 1}, decimal={'accuracy': 0.0, 'n': 1}, exponent={'accuracy': 0.0, 'n': 2}, fraction={'accuracy': 0.0, 'n': 2}, islem-onceligi={'accuracy': 0.5, 'n': 2}, percent={'accuracy': 0.0, 'n': 1}, precedence={'accuracy': 0.0, 'n': 1}, series={'accuracy': 0.0, 'n': 1}, sozel={'accuracy': 0.0, 'n': 6}, units={'accuracy': 0.0, 'n': 2}, us={'accuracy': 0.0, 'n': 1}, word={'accuracy': 0.3333, 'n': 6}

### logic - 25.00 puan (sans 25.0, n=32)

- accuracy: 0.25
- correct: 8
- total: 32
- ci95_score: [12.5, 40.62]
- wilson95: [13.25, 42.11]
- accuracy_first_token: 0.3125
- mrr: 0.5026
- near_ties: 2
- margin: mean=0.5705, median=0.4126, min=0.006, max=3.4355
- missing_tokens: 0
- per_lang: en={'accuracy': 0.375, 'n': 16}, tr={'accuracy': 0.125, 'n': 16}
- per_cat: calendar={'accuracy': 0.0, 'n': 1}, combinatorics={'accuracy': 1.0, 'n': 1}, dizi={'accuracy': 0.1667, 'n': 6}, kiyas={'accuracy': 0.0, 'n': 3}, mantik={'accuracy': 1.0, 'n': 1}, olasilik={'accuracy': 0.0, 'n': 1}, probability={'accuracy': 0.0, 'n': 2}, sequence={'accuracy': 0.3333, 'n': 6}, siralama={'accuracy': 0.0, 'n': 3}, syllogism={'accuracy': 0.4, 'n': 5}, takvim={'accuracy': 0.0, 'n': 2}, word={'accuracy': 1.0, 'n': 1}

### code - 50.00 puan (sans 25.0, n=24)

- accuracy: 0.5
- correct: 12
- total: 24
- ci95_score: [29.17, 70.83]
- wilson95: [31.43, 68.57]
- accuracy_first_token: 0.3333
- mrr: 0.6944
- near_ties: 1
- margin: mean=0.9978, median=0.6784, min=0.0043, max=4.7773
- missing_tokens: 0
- per_lang: None={'accuracy': 0.5, 'n': 24}
- per_cat: None={'accuracy': 0.5, 'n': 24}
- top1_first_token: 0.4583
- top1_chance_note: Sozlukte rastgele tek token ~1/16384; MC sansi %25. Ilk-token isabeti MC puanindan bagimsiz bir sinyaldir.

### generation - 58.47 puan (sans None, n=20)

- mean_prompt_score: 58.47
- ci95_score: [49.17, 66.77]
- mean_distinct1: 0.4139
- mean_distinct2: 0.4983
- mean_repeat4: 0.3637
- mean_entropy_norm: 0.669
- mean_compression_ratio: 0.4819
- empty_rate: 0.05
- tr_suffix_violation_rate: 0.0
- tr_suffix_checked: 27
- per_lang: en=60.36, tr=56.58
- note: Puan dejenerasyonu olcer, akiciligi degil: rastgele token dizisi de yuksek distinct/entropi alir. Sans seviyesi anlamsizdir.
- [tr] `Gece yarısı sokakta yürürken birdenbire` -> ` bir şeyler değişti. Biraz daha durup, bir daha bir şeyler değişti. Biraz daha durup, bir daha bir şeyler değişti. Bir` (puan 50.88, r4 0.5517, d2 0.4194, h 0.6788)
- [tr] `Küçük bir kasabada herkes birbirini tanırdı; ama` -> ` bir süre sonra bir şeyler değişti. Bir süre sonra bir şeyler değişti. Bir süre sonra bir şeyler değişti. Bir süre sonra bir şeyler değişti.` (puan 39.05, r4 0.6897, d2 0.2903, h 0.5977)
- [tr] `Öğretmen öğrencilerine şunu sordu:` -> `
"Bizim okulumuzda öğretmenimizin yaptığı bir şey var, öğretmenimizin yaptığı bir şey var, öğretmenimizin yaptığı bir şey var` (puan 63.29, r4 0.4138, d2 0.5484, h 0.7795)
- [tr] `Bir zamanlar çok yüksek bir dağın tepesinde` -> ` bulunan ve bir süre sonra da bir ağaçlık alandan oluşan bir ağaç. Bu ağaç, ağaçların arasında bir ağaç olan bir ağaç. Bu ağaç, ağaçların` (puan 76.22, r4 0.1724, d2 0.7097, h 0.7274)
- [tr] `Yemek tarifi: domates çorbası için önce` -> `likle domates çorbası nasıl yapılır? Domates çorbası nasıl yapılır? Domates çorbası nasıl yapılır? Domates çorb` (puan 45.97, r4 0.6207, d2 0.3548, h 0.6717)
- [tr] `Sabah gazeteyi açtığımda başlığı görünce` -> ` şaşırdım ama bir süre sonra bir şeyler yazdım ve bir şeyler yazdım. Biraz daha yazıldığı için bir şeyler` (puan 85.54, r4 0.069, d2 0.7742, h 0.8358)
- [tr] `Bilgisayar mühendisi kodu inceledi ve fark etti ki` -> `; bilgisayar mühendisi kodu ile bilgisayar mühendisi kodu arasındaki farka bakıldığında, bilgisayar mühendisi kodu ile bilgisayar mühendisi kodu arasındaki fark` (puan 56.62, r4 0.4483, d2 0.4516, h 0.7)
- [tr] `Dedem her akşam aynı hikâyeyi anlatırdı:` -> ` “Kızımla evde kaldım ve bir gün evde kaldım. Kızımla evde kaldım ve bir gün evde kal` (puan 62.67, r4 0.3793, d2 0.5161, h 0.7453)
- [tr] `Şehirdeki eski köprü onarıldıktan sonra` -> ` köprünün altından geçen bir başka köprünün altından geçen bir başka köprünün altından geçen bir başka köprünün altından geçen bir başka` (puan 35.28, r4 0.7241, d2 0.2581, h 0.55)
- [tr] `Sorunun cevabını düşünürken aklıma` -> ` gelen ilk soru şu: Benim için bir şeyler yapmak, bir şeyler yapmak, bir şeyler yapmak, bir şeyler yapmak, bir şeyler yapmak` (puan 50.31, r4 0.5517, d2 0.4194, h 0.6598)
- [en] `The old man opened the letter and` -> ` told him to go to the police station. He told him to go to the police station and go to the police station. He told him to go to the` (puan 49.92, r4 0.5172, d2 0.3871, h 0.6333)
- [en] `In a small laboratory at the edge of town,` -> ` the researchers found that the brains of the brains of the people who were most likely to be in the same position were more likely to be in the same` (puan 78.11, r4 0.1724, d2 0.7097, h 0.7906)
- [en] `She looked at the map and realized that` -> ` the map was a little too small. She was looking at the map and she was looking at the map. She was looking at the map and she was looking` (puan 62.62, r4 0.3448, d2 0.5161, h 0.6977)
- [en] `Once upon a time there was a dragon who` -> ` was a little bit of a dragon and a little bit of a dragon who was a little bit of a dragon. He was a little bit of a` (puan 57.22, r4 0.3793, d2 0.4516, h 0.6281)
- [en] `Recipe for a simple bread: first mix` -> ` the bread with the salt and then add the salt and the salt and add the salt and the salt and add the salt and` (puan 50.38, r4 0.4483, d2 0.3871, h 0.5567)
- [en] `When the train finally arrived, the platform` -> ` was covered with a large, steeply sloped platform. The platform was covered with a large, steeply sloped platform. The platform` (puan 60.8, r4 0.4483, d2 0.5161, h 0.775)
- [en] `The engineer reviewed the code and noticed that` -> ` the engineer had not been able to get the code to work properly. He then went to the office to look for the code and found the code to work` (puan 89.13, r4 0.0345, d2 0.871, h 0.8127)
- [en] `My grandfather told the same story every evening:` -> `` (puan 0.0, r4 0.0, d2 0.0, h 0.0)
- [en] `After the old bridge in the city was repaired,` -> ` the bridge was removed and the bridge was removed. The bridge was removed from the city in the early 1980s.` (puan 78.81, r4 0.1364, d2 0.7083, h 0.7673)
- [en] `While thinking about the answer, I remembered` -> ` that I was a little bit surprised by the fact that I was a little bit more interested in the subject. I was surprised to see that I was a little` (puan 76.62, r4 0.1724, d2 0.6774, h 0.7733)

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
- [OK] len 512 single konum bas hedef Kars (4718): tahmin 0, marj +1.0218
- [OK] len 512 single konum orta hedef Bodrum (2361): tahmin 0, marj +2.0153
- [OK] len 512 single konum son hedef Sinop (8094): tahmin 0, marj +1.2906
- [X] len 512 multi konum bas hedef Kars (4718): tahmin 1, marj +0.4165
- [OK] len 512 multi konum orta hedef Bodrum (2361): tahmin 0, marj +0.5168
- [X] len 512 multi konum son hedef Sinop (8094): tahmin 2, marj +0.4430
- [OK] len 1024 single konum bas hedef Bodrum (2361): tahmin 0, marj +0.3154
- [OK] len 1024 single konum orta hedef Sinop (8094): tahmin 0, marj +1.2419
- [OK] len 1024 single konum son hedef Kayseri (1527): tahmin 0, marj +4.1507
- [X] len 1024 multi konum bas hedef Sinop (8094): tahmin 3, marj +1.8541
- [OK] len 1024 multi konum orta hedef Kayseri (1527): tahmin 0, marj +1.9768
- [OK] len 1024 multi konum son hedef Rize (6043): tahmin 0, marj +0.9086
- [X] len 2048 single konum bas hedef Sinop (8094): tahmin 3, marj +1.0376
- [OK] len 2048 single konum orta hedef Kayseri (1527): tahmin 0, marj +1.7704
- [X] len 2048 single konum son hedef Rize (6043): tahmin 1, marj +0.2093
- [X] len 2048 multi konum bas hedef Rize (6043): tahmin 1, marj +0.2419
- [OK] len 2048 multi konum orta hedef Edirne (9138): tahmin 0, marj +1.7081
- [X] len 2048 multi konum son hedef Kars (4718): tahmin 3, marj +1.0973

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
- [OK] liste maddesi devami: ` armuta
- armuta` (sans 0.9890)
- [X] JSON dizesini kapat: `1.0", "id": "` (sans 0.0000)
- [X] girintili kod devami: ` [a[0] for a in` (sans 0.0000)
- [OK] baslik sonrasi metin: ` İSTANBUL
İstanbul` (sans 0.9890)
- [OK] numarali liste devami: ` ikinci
4. ikinci
5. ikinci
` (sans 0.9890)
- [X] tirnagi kapat: `Kızımla birlikte bir şeyler` (sans 0.0005)
- [X] EVET/HAYIR bicimi: ` Gökyüzü mavi midir?
` (sans 0.0000)
- [X] number only: ` 6
Solution: 5+7` (sans 0.0200)
- [X] close JSON string: `json", "version":` (sans 0.0000)
- [X] indented code continuation: ` a + b
    return` (sans 0.0000)
- [OK] numbered list continuation: ` second
4. second
5. second
` (sans 0.9890)
- [X] close the quote: `Really? I don’t know how to` (sans 0.0005)
- [X] YES/NO format: ` Sorry, but I am not sure.` (sans 0.0003)
- [OK] text after title: `
Answer:
"A` (sans 0.9890)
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
