# Bozkurt vLLM benchmark v2 raporu

- Model: `bozkurt-50m` (vLLM 0.35.0)
- Checkpoint: `checkpoints/150m/merged-a0.50.pt` (adim 50000)
- Kodlama: greedy (temperature=0), prompt_logprobs=1; yargic model: yok
- Tarih: 2026-12-24T00:46:32+0300; tekrar: 1; bootstrap: 2000
- **Ham toplam: 44.45 / 100**  |  **Sans-normalize toplam: 0.2347**  |  %95 GA (yaklasik): [40.3, 48.6]

## Ozet

| Kategori | n | Ham puan | Sans | Normalize | %95 GA | Agirlik |
|---|---:|---:|---:|---:|---|---:|
| language_modeling | 16 | 83.40 | 0.00 | 0.834 | [80.0, 86.9] | 20 |
| grammar | 80 | 47.50 | 50.00 | 0.000 | [37.5, 57.5] | 15 |
| knowledge | 48 | 39.58 | 25.00 | 0.194 | [27.1, 54.2] | 15 |
| math | 40 | 17.50 | 25.00 | 0.000 | [7.5, 30.0] | 10 |
| logic | 32 | 28.12 | 25.00 | 0.042 | [12.5, 43.8] | 10 |
| code | 24 | 33.33 | 25.00 | 0.111 | [16.7, 54.2] | 10 |
| generation | 20 | 41.41 | - | - | [31.9, 51.8] | 10 |
| context | 18 | 22.22 | 25.00 | 0.000 | [5.6, 44.4] | 5 |
| instruction_format | 16 | 31.25 | 37.35 | 0.000 | [12.5, 56.2] | 5 |

## Throughput

- Istek: 169 (yeniden deneme: 0)
- Istem token: 99999, uretim token: 1591, sure: 9.865 s
- Istemci tarafi: 10136.47 istem tok/s, 161.27 uretim tok/s; p50 0.0197 s, p95 0.2777 s
- Sunucu (/metrics): 9653.55 istem tok/s, 153.59 uretim tok/s

## Kategori ayrintilari

### language_modeling - 83.40 puan (sans 0.0, n=16)

- mean_bpb: 2.5789
- ci95_bpb: [2.3507, 2.8019]
- ci95_score: [79.97, 86.91]
- bpb_mapping: 100 puan: <= 1.5 bpb, 0 puan: >= 8.0 bpb (tekduze bayt tabani)
- per_lang: en={'bpb': 2.1505, 'ci95_bpb': [2.0086, 2.2939], 'score': 89.99, 'docs': 8, 'bytes': 4309}, tr={'bpb': 2.9823, 'ci95_bpb': [2.8136, 3.1859], 'score': 77.19, 'docs': 8, 'bytes': 4576}
- per_cat: culture={'bpb': 2.5443, 'ci95_bpb': [2.1475, 2.8848], 'score': 83.93, 'docs': 2, 'bytes': 1150}, dialogue={'bpb': 2.8047, 'ci95_bpb': [2.2833, 3.3025], 'score': 79.93, 'docs': 2, 'bytes': 993}, essay={'bpb': 2.3163, 'ci95_bpb': [1.8408, 2.7735], 'score': 87.44, 'docs': 2, 'bytes': 1269}, instruction={'bpb': 2.9411, 'ci95_bpb': [2.4045, 3.4366], 'score': 77.83, 'docs': 2, 'bytes': 906}, news={'bpb': 2.5464, 'ci95_bpb': [2.3294, 2.737], 'score': 83.9, 'docs': 2, 'bytes': 1052}, science={'bpb': 2.3678, 'ci95_bpb': [2.0432, 2.6548], 'score': 86.65, 'docs': 2, 'bytes': 1042}, story={'bpb': 2.7938, 'ci95_bpb': [2.34, 3.3028], 'score': 80.1, 'docs': 2, 'bytes': 1205}, tech={'bpb': 2.4338, 'ci95_bpb': [1.929, 2.9138], 'score': 85.63, 'docs': 2, 'bytes': 1268}
- docs: 16
- missing_tokens: 0
- note: Native eval (scripts/colab_train/eval_model.py) holdout shard'larinda bf16 autocast ile BPB olcer; buradaki mutlak degerler farkli metin ve cekirdek nedeniyle birebir karsilastirilamaz. Yalnizca TR/EN sirasi ve checkpoint'ler arasi trend tutarliligi anlamlidir.

### grammar - 47.50 puan (sans 50.0, n=80)

- accuracy: 0.475
- correct: 38
- total: 80
- ci95_score: [37.5, 57.5]
- wilson95: [36.92, 58.3]
- margin: mean=-0.1439, median=-0.0383, min=-1.8634, max=1.5911
- near_ties: 2
- missing_tokens: 0
- per_lang: en={'accuracy': 0.55, 'n': 40}, tr={'accuracy': 0.4, 'n': 40}
- per_cat: agreement={'accuracy': 0.4483, 'n': 29}, article={'accuracy': 1.0, 'n': 1}, case={'accuracy': 0.75, 'n': 4}, comparison={'accuracy': 0.5, 'n': 2}, conjunction={'accuracy': 1.0, 'n': 1}, gerund={'accuracy': 0.0, 'n': 3}, homophone={'accuracy': 0.0, 'n': 1}, modal={'accuracy': 1.0, 'n': 1}, plural={'accuracy': 0.0, 'n': 1}, possessive={'accuracy': 0.0, 'n': 1}, preposition={'accuracy': 0.5, 'n': 4}, pronoun={'accuracy': 0.0, 'n': 1}, quantifier={'accuracy': 1.0, 'n': 1}, question={'accuracy': 1.0, 'n': 1}, relative={'accuracy': 0.5, 'n': 2}, spelling={'accuracy': 0.375, 'n': 8}, subjunctive={'accuracy': 0.0, 'n': 1}, suffix={'accuracy': 0.5455, 'n': 11}, tense={'accuracy': 0.5, 'n': 4}, verb-form={'accuracy': 1.0, 'n': 2}, word-order={'accuracy': 0.0, 'n': 1}
- Modelin yanildigi 3 cift (en dusuk marj):
  - marj -1.8634: dogru `Onun arabası kırmızıdır.` / bozuk `Onun arabası kırmızısin.`
  - marj -1.8404: dogru `Akşam eve döneceğim.` / bozuk `Akşam evi döneceğim.`
  - marj -1.7369: dogru `Ben bir öğretmenim.` / bozuk `Ben bir öğretmensin.`
- Modelin dogru ayirdigi 3 cift (en yuksek marj):
  - marj +0.7734: dogru `Geldin mi, gelmedin mi?` / bozuk `Geldinmi, gelmedinmi?`
  - marj +1.0170: dogru `I could have done better.` / bozuk `I could of done better.`
  - marj +1.5911: dogru `Sen bir öğretmensin.` / bozuk `Sen bir öğretmenim.`

### knowledge - 39.58 puan (sans 25.0, n=48)

- accuracy: 0.3958
- correct: 19
- total: 48
- ci95_score: [27.08, 54.17]
- wilson95: [27.02, 53.69]
- accuracy_first_token: 0.3958
- mrr: 0.6198
- near_ties: 0
- margin: mean=0.5658, median=0.3901, min=0.0304, max=2.3586
- missing_tokens: 0
- per_lang: en={'accuracy': 0.3333, 'n': 24}, tr={'accuracy': 0.4583, 'n': 24}
- per_cat: bilim={'accuracy': 0.4444, 'n': 9}, cografya={'accuracy': 0.4286, 'n': 7}, culture={'accuracy': 1.0, 'n': 2}, dil={'accuracy': 1.0, 'n': 1}, geography={'accuracy': 0.5714, 'n': 7}, kultur={'accuracy': 0.25, 'n': 4}, science={'accuracy': 0.2222, 'n': 9}, tarih={'accuracy': 0.6667, 'n': 3}, tech={'accuracy': 0.0, 'n': 6}

### math - 17.50 puan (sans 25.0, n=40)

- accuracy: 0.175
- correct: 7
- total: 40
- ci95_score: [7.5, 30.0]
- wilson95: [8.75, 31.95]
- accuracy_first_token: 0.175
- mrr: 0.5062
- near_ties: 0
- margin: mean=0.4613, median=0.2979, min=0.0134, max=2.682
- missing_tokens: 0
- per_lang: en={'accuracy': 0.25, 'n': 20}, tr={'accuracy': 0.1, 'n': 20}
- per_cat: arithmetic={'accuracy': 0.3333, 'n': 3}, aritmetik={'accuracy': 0.1818, 'n': 11}, combinatorics={'accuracy': 1.0, 'n': 1}, decimal={'accuracy': 0.0, 'n': 1}, exponent={'accuracy': 0.0, 'n': 2}, fraction={'accuracy': 0.0, 'n': 2}, islem-onceligi={'accuracy': 0.0, 'n': 2}, percent={'accuracy': 0.0, 'n': 1}, precedence={'accuracy': 0.0, 'n': 1}, series={'accuracy': 0.0, 'n': 1}, sozel={'accuracy': 0.0, 'n': 6}, units={'accuracy': 0.0, 'n': 2}, us={'accuracy': 0.0, 'n': 1}, word={'accuracy': 0.5, 'n': 6}

### logic - 28.12 puan (sans 25.0, n=32)

- accuracy: 0.2812
- correct: 9
- total: 32
- ci95_score: [12.5, 43.75]
- wilson95: [15.56, 45.37]
- accuracy_first_token: 0.2188
- mrr: 0.5391
- near_ties: 0
- margin: mean=0.5106, median=0.3402, min=0.0334, max=2.2194
- missing_tokens: 0
- per_lang: en={'accuracy': 0.25, 'n': 16}, tr={'accuracy': 0.3125, 'n': 16}
- per_cat: calendar={'accuracy': 0.0, 'n': 1}, combinatorics={'accuracy': 0.0, 'n': 1}, dizi={'accuracy': 0.3333, 'n': 6}, kiyas={'accuracy': 0.3333, 'n': 3}, mantik={'accuracy': 0.0, 'n': 1}, olasilik={'accuracy': 0.0, 'n': 1}, probability={'accuracy': 0.0, 'n': 2}, sequence={'accuracy': 0.5, 'n': 6}, siralama={'accuracy': 0.3333, 'n': 3}, syllogism={'accuracy': 0.2, 'n': 5}, takvim={'accuracy': 0.5, 'n': 2}, word={'accuracy': 0.0, 'n': 1}

### code - 33.33 puan (sans 25.0, n=24)

- accuracy: 0.3333
- correct: 8
- total: 24
- ci95_score: [16.67, 54.17]
- wilson95: [17.97, 53.29]
- accuracy_first_token: 0.25
- mrr: 0.5938
- near_ties: 0
- margin: mean=0.7076, median=0.4341, min=0.0358, max=2.654
- missing_tokens: 0
- per_lang: None={'accuracy': 0.3333, 'n': 24}
- per_cat: None={'accuracy': 0.3333, 'n': 24}
- top1_first_token: 0.0417
- top1_chance_note: Sozlukte rastgele tek token ~1/16384; MC sansi %25. Ilk-token isabeti MC puanindan bagimsiz bir sinyaldir.

### generation - 41.41 puan (sans None, n=20)

- mean_prompt_score: 41.41
- ci95_score: [31.85, 51.76]
- mean_distinct1: 0.2339
- mean_distinct2: 0.3452
- mean_repeat4: 0.5448
- mean_entropy_norm: 0.4284
- mean_compression_ratio: 0.4758
- empty_rate: 0.0
- tr_suffix_violation_rate: None
- tr_suffix_checked: 0
- per_lang: en=53.21, tr=29.62
- note: Puan dejenerasyonu olcer, akiciligi degil: rastgele token dizisi de yuksek distinct/entropi alir. Sans seviyesi anlamsizdir.
- [tr] `Gece yarısı sokakta yürürken birdenbire` -> ` in the rear of the rear of the rear of the rear of the rear of the rear of the rear of the rear` (puan 24.55, r4 0.8276, d2 0.1613, h 0.4272)
- [tr] `Küçük bir kasabada herkes birbirini tanırdı; ama` -> `t og og og og og og og og og og og og og og og o` (puan 14.05, r4 0.8966, d2 0.0968, h 0.2337)
- [tr] `Öğretmen öğrencilerine şunu sordu:` -> `



  
                         ` (puan 18.66, r4 0.7241, d2 0.129, h 0.1251)
- [tr] `Bir zamanlar çok yüksek bir dağın tepesinde` -> `, the bir was the bir, the bir was the bir, and the the bir was the bir.

The bir was, the bir was, the` (puan 57.94, r4 0.2759, d2 0.4516, h 0.5141)
- [tr] `Yemek tarifi: domates çorbası için önce` -> `.


                            ` (puan 14.64, r4 0.8276, d2 0.129, h 0.129)
- [tr] `Sabah gazeteyi açtığımda başlığı görünce` -> `.

Ann: the two, the two, the two, the two, the two, the two, the two, the two, the` (puan 38.37, r4 0.6552, d2 0.3226, h 0.4967)
- [tr] `Bilgisayar mühendisi kodu inceledi ve fark etti ki` -> `, oi oi oi oi oi oi oi oi oi oi oi oi oi oi oi o` (puan 14.05, r4 0.8966, d2 0.0968, h 0.2337)
- [tr] `Dedem her akşam aynı hikâyeyi anlatırdı:` -> ` the two of the two, the two, the two, the two, the two, the two, the two, the two, the two, the,` (puan 25.87, r4 0.7586, d2 0.1935, h 0.3469)
- [tr] `Şehirdeki eski köprü onarıldıktan sonra` -> `, the bird is a part of the bird and the the bird is a part of the bir.

Some a. The bir a` (puan 73.43, r4 0.2069, d2 0.6774, h 0.7127)
- [tr] `Sorunun cevabını düşünürken aklıma` -> `.


                            ` (puan 14.64, r4 0.8276, d2 0.129, h 0.129)
- [en] `The old man opened the letter and` -> ` the thermg.` (puan 96.13, r4 0.0, d2 1.0, h 0.871)
- [en] `In a small laboratory at the edge of town,` -> ` the more and more effective, and the the more, and the the more, and the the more, and the the, and the the, and, and` (puan 43.84, r4 0.4828, d2 0.3548, h 0.4168)
- [en] `She looked at the map and realized that` -> ` the new, and the the more, the, and the the, and the, and the, and, and, and, and, a, and the` (puan 51.37, r4 0.3103, d2 0.3871, h 0.4055)
- [en] `Once upon a time there was a dragon who` -> ` the person of the other, and the the two the other, and the the two the other, and the the the the the the the the the the the` (puan 38.05, r4 0.5862, d2 0.3226, h 0.3939)
- [en] `Recipe for a simple bread: first mix` -> ` of the energy, and the the more energy, and the the more energy, and the the more energy, and the the more, and the the more,` (puan 37.98, r4 0.6207, d2 0.2903, h 0.4701)
- [en] `When the train finally arrived, the platform` -> ` is a good, and the is the best to be a good of of the best to the best to the best to the other, and the the goal is` (puan 73.57, r4 0.1379, d2 0.6452, h 0.6578)
- [en] `The engineer reviewed the code and noticed that` -> ` the process is the result of the process of the process.



   

           ` (puan 54.5, r4 0.3103, d2 0.4194, h 0.4777)
- [en] `My grandfather told the same story every evening:` -> `.













  

  

  
  
  
` (puan 23.73, r4 0.6897, d2 0.1613, h 0.2159)
- [en] `After the old bridge in the city was repaired,` -> ` and the ther is a way of a new, and the ther is a way of a new, and Ther is a way of a new,` (puan 52.62, r4 0.4828, d2 0.4194, h 0.645)
- [en] `While thinking about the answer, I remembered` -> ` the first.




There is a good to be, but the the to be, but the the to be, but the the to` (puan 60.28, r4 0.3793, d2 0.5161, h 0.6655)

### context - 22.22 puan (sans 25.0, n=18)

- accuracy: 0.2222
- correct: 4
- total: 18
- ci95_score: [5.56, 44.44]
- per_length: 512={'accuracy': 0.0, 'n': 6}, 1024={'accuracy': 0.3333, 'n': 6}, 2048={'accuracy': 0.3333, 'n': 6}
- per_position: bas={'accuracy': 0.0, 'n': 6}, orta={'accuracy': 0.5, 'n': 6}, son={'accuracy': 0.1667, 'n': 6}
- per_needle_count: single={'accuracy': 0.2222, 'n': 9}, multi={'accuracy': 0.2222, 'n': 9}
- per_distance: <256={'accuracy': 0.1429, 'n': 7}, 256-768={'accuracy': 0.2, 'n': 5}, >=768={'accuracy': 0.3333, 'n': 6}
- max_prompt_tokens: 2046
- missing_tokens: 0
- note: Tek igne: konum etkisi. Coklu igne: hedef ignenin kendi kodunu diger ignelerin kodlarindan ayirt etme. Secenek NLL'i ile puanlanir.
- [X] len 512 single konum bas hedef Kars (4718): tahmin 3, marj +1.0887
- [X] len 512 single konum orta hedef Bodrum (2361): tahmin 3, marj +0.4769
- [X] len 512 single konum son hedef Sinop (8094): tahmin 3, marj +0.9691
- [X] len 512 multi konum bas hedef Kars (4718): tahmin 3, marj +0.6768
- [X] len 512 multi konum orta hedef Bodrum (2361): tahmin 3, marj +0.9374
- [X] len 512 multi konum son hedef Sinop (8094): tahmin 3, marj +0.6243
- [X] len 1024 single konum bas hedef Bodrum (2361): tahmin 3, marj +1.2148
- [X] len 1024 single konum orta hedef Sinop (8094): tahmin 3, marj +0.6759
- [OK] len 1024 single konum son hedef Kayseri (1527): tahmin 0, marj +1.9126
- [X] len 1024 multi konum bas hedef Sinop (8094): tahmin 3, marj +1.2774
- [OK] len 1024 multi konum orta hedef Kayseri (1527): tahmin 0, marj +1.4252
- [X] len 1024 multi konum son hedef Rize (6043): tahmin 2, marj +0.0311
- [X] len 2048 single konum bas hedef Sinop (8094): tahmin 3, marj +1.9596
- [OK] len 2048 single konum orta hedef Kayseri (1527): tahmin 0, marj +2.2071
- [X] len 2048 single konum son hedef Rize (6043): tahmin 3, marj +1.0258
- [X] len 2048 multi konum bas hedef Rize (6043): tahmin 3, marj +0.6708
- [OK] len 2048 multi konum orta hedef Edirne (9138): tahmin 0, marj +0.6056
- [X] len 2048 multi konum son hedef Kars (4718): tahmin 3, marj +2.1727

### instruction_format - 31.25 puan (sans 37.35, n=16)

- passed: 5
- total: 16
- accuracy: 0.3125
- ci95_score: [12.5, 56.25]
- mean_task_chance: 37.35
- easy_tasks_chance_gt_90: 6
- per_lang: en={'accuracy': 0.25, 'n': 8}, tr={'accuracy': 0.375, 'n': 8}
- note: Kontroller heuristiktir; sans, sozlukteki tek tokenlerin regex'i gecme oranindan hesaplanir. Sansi ~%100 olan gorevler normalize puanda ~0 katki yapar.
- [X] yalnizca sayi: ` the number of the number of the number` (sans 0.0200)
- [OK] liste maddesi devami: ` armut
- armut
-` (sans 0.9890)
- [X] JSON dizesini kapat: `


     ` (sans 0.0000)
- [X] girintili kod devami: `        ` (sans 0.0000)
- [OK] baslik sonrasi metin: ` a.


   ` (sans 0.9890)
- [OK] numarali liste devami: `

:     ` (sans 0.9890)
- [X] tirnagi kapat: `





  ` (sans 0.0005)
- [X] EVET/HAYIR bicimi: `
Seuz os o` (sans 0.0000)
- [X] number only: `

      ` (sans 0.0200)
- [X] close JSON string: `"


    ` (sans 0.0000)
- [X] indented code continuation: `        ` (sans 0.0000)
- [X] numbered list continuation: `


     ` (sans 0.9890)
- [X] close the quote: `






 ` (sans 0.0005)
- [X] YES/NO format: `

There the beer be` (sans 0.0003)
- [OK] text after title: ` the sent of is the "extreme` (sans 0.9890)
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
