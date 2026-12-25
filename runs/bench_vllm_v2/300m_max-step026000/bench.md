# Bozkurt vLLM benchmark v2 raporu

- Model: `bozkurt-50m` (vLLM 0.35.0)
- Checkpoint: `/mnt/d/bozkurt_ckpts/checkpoints/300m_max-step026000.pt` (adim 26000)
- Kodlama: greedy (temperature=0), prompt_logprobs=1; yargic model: yok
- Tarih: 2026-12-24T17:31:46+0300; tekrar: 2; bootstrap: 2000
- **Ham toplam: 61.08 / 100**  |  **Sans-normalize toplam: 0.4727**  |  %95 GA (yaklasik): [56.95, 65.21]

## Ozet

| Kategori | n | Ham puan | Sans | Normalize | %95 GA | Agirlik |
|---|---:|---:|---:|---:|---|---:|
| language_modeling | 16 | 100.00 | 0.00 | 1.000 | [100.0, 100.0] | 20 |
| grammar | 80 | 93.75 | 50.00 | 0.875 | [88.8, 98.8] | 15 |
| knowledge | 48 | 41.67 | 25.00 | 0.222 | [29.2, 56.2] | 15 |
| math | 40 | 27.50 | 25.00 | 0.033 | [15.0, 42.5] | 10 |
| logic | 32 | 21.88 | 25.00 | 0.000 | [9.4, 37.5] | 10 |
| code | 24 | 50.00 | 25.00 | 0.333 | [29.2, 70.8] | 10 |
| generation | 20 | 59.00 | - | - | [47.2, 70.6] | 10 |
| context | 18 | 61.11 | 25.00 | 0.481 | [38.9, 83.3] | 5 |
| instruction_format | 16 | 37.50 | 37.35 | 0.003 | [12.5, 62.5] | 5 |

## Tekrar kosusu / gurultu tabani

Ayni ayarlarla 2 kosu; gurultu tabani (en buyuk kategori farki): **0.0** puan.

| Kategori | Puanlar | Fark |
|---|---|---:|
| language_modeling | 100.00, 100.00 | 0.00 |
| grammar | 93.75, 93.75 | 0.00 |
| knowledge | 41.67, 41.67 | 0.00 |
| math | 27.50, 27.50 | 0.00 |
| logic | 21.88, 21.88 | 0.00 |
| code | 50.00, 50.00 | 0.00 |
| generation | 59.00, 59.00 | 0.00 |
| context | 61.11, 61.11 | 0.00 |
| instruction_format | 37.50, 37.50 | 0.00 |

## Throughput

- Istek: 338 (yeniden deneme: 0)
- Istem token: 199998, uretim token: 3170, sure: 31.458 s
- Istemci tarafi: 6357.54 istem tok/s, 100.77 uretim tok/s; p50 0.0289 s, p95 0.4697 s
- Sunucu (/metrics): 6186.54 istem tok/s, 98.06 uretim tok/s

## Kategori ayrintilari

### language_modeling - 100.00 puan (sans 0.0, n=16)

- mean_bpb: 1.2467
- ci95_bpb: [1.1496, 1.3392]
- ci95_score: [100.0, 100.0]
- bpb_mapping: 100 puan: <= 1.5 bpb, 0 puan: >= 8.0 bpb (tekduze bayt tabani)
- per_lang: en={'bpb': 1.2348, 'ci95_bpb': [1.1105, 1.3378], 'score': 100.0, 'docs': 8, 'bytes': 4309}, tr={'bpb': 1.2579, 'ci95_bpb': [1.1141, 1.4018], 'score': 100.0, 'docs': 8, 'bytes': 4576}
- per_cat: culture={'bpb': 1.2919, 'ci95_bpb': [1.2531, 1.337], 'score': 100.0, 'docs': 2, 'bytes': 1150}, dialogue={'bpb': 1.4342, 'ci95_bpb': [1.3524, 1.5122], 'score': 100.0, 'docs': 2, 'bytes': 993}, essay={'bpb': 1.3183, 'ci95_bpb': [1.2537, 1.3804], 'score': 100.0, 'docs': 2, 'bytes': 1269}, instruction={'bpb': 1.1362, 'ci95_bpb': [1.013, 1.2695], 'score': 100.0, 'docs': 2, 'bytes': 906}, news={'bpb': 0.9041, 'ci95_bpb': [0.8481, 0.9533], 'score': 100.0, 'docs': 2, 'bytes': 1052}, science={'bpb': 1.024, 'ci95_bpb': [1.0135, 1.0334], 'score': 100.0, 'docs': 2, 'bytes': 1042}, story={'bpb': 1.3284, 'ci95_bpb': [1.2924, 1.3605], 'score': 100.0, 'docs': 2, 'bytes': 1205}, tech={'bpb': 1.456, 'ci95_bpb': [1.3645, 1.5429], 'score': 100.0, 'docs': 2, 'bytes': 1268}
- docs: 16
- missing_tokens: 0
- note: Native eval (scripts/colab_train/eval_model.py) holdout shard'larinda bf16 autocast ile BPB olcer; buradaki mutlak degerler farkli metin ve cekirdek nedeniyle birebir karsilastirilamaz. Yalnizca TR/EN sirasi ve checkpoint'ler arasi trend tutarliligi anlamlidir.

### grammar - 93.75 puan (sans 50.0, n=80)

- accuracy: 0.9375
- correct: 75
- total: 80
- ci95_score: [88.75, 98.75]
- wilson95: [86.19, 97.3]
- margin: mean=0.7007, median=0.7017, min=-0.1982, max=2.1421
- near_ties: 0
- missing_tokens: 0
- per_lang: en={'accuracy': 0.975, 'n': 40}, tr={'accuracy': 0.9, 'n': 40}
- per_cat: agreement={'accuracy': 0.8966, 'n': 29}, article={'accuracy': 1.0, 'n': 1}, case={'accuracy': 1.0, 'n': 4}, comparison={'accuracy': 1.0, 'n': 2}, conjunction={'accuracy': 1.0, 'n': 1}, gerund={'accuracy': 1.0, 'n': 3}, homophone={'accuracy': 1.0, 'n': 1}, modal={'accuracy': 1.0, 'n': 1}, plural={'accuracy': 1.0, 'n': 1}, possessive={'accuracy': 1.0, 'n': 1}, preposition={'accuracy': 1.0, 'n': 4}, pronoun={'accuracy': 1.0, 'n': 1}, quantifier={'accuracy': 1.0, 'n': 1}, question={'accuracy': 1.0, 'n': 1}, relative={'accuracy': 1.0, 'n': 2}, spelling={'accuracy': 1.0, 'n': 8}, subjunctive={'accuracy': 1.0, 'n': 1}, suffix={'accuracy': 0.9091, 'n': 11}, tense={'accuracy': 1.0, 'n': 4}, verb-form={'accuracy': 0.5, 'n': 2}, word-order={'accuracy': 1.0, 'n': 1}
- Modelin yanildigi 3 cift (en dusuk marj):
  - marj -0.1982: dogru `Sen buraya neden geldin?` / bozuk `Sen buraya neden geldi?`
  - marj -0.1924: dogru `Evler çok güzeldi.` / bozuk `Evlar çok güzeldi.`
  - marj -0.1496: dogru `Annem her akşam bize masal anlatır.` / bozuk `Annem her akşam bize masal anlatırsın.`
- Modelin dogru ayirdigi 3 cift (en yuksek marj):
  - marj +1.6981: dogru `He runs faster than I do.` / bozuk `He runs faster than me do.`
  - marj +1.7053: dogru `Yarın erken kalkacağım.` / bozuk `Yarın erken kalkacağim.`
  - marj +2.1421: dogru `It's raining outside.` / bozuk `Its raining outside.`

### knowledge - 41.67 puan (sans 25.0, n=48)

- accuracy: 0.4167
- correct: 20
- total: 48
- ci95_score: [29.17, 56.25]
- wilson95: [28.85, 55.72]
- accuracy_first_token: 0.375
- mrr: 0.6493
- near_ties: 0
- margin: mean=0.5615, median=0.4657, min=0.0388, max=1.7807
- missing_tokens: 0
- per_lang: en={'accuracy': 0.4583, 'n': 24}, tr={'accuracy': 0.375, 'n': 24}
- per_cat: bilim={'accuracy': 0.3333, 'n': 9}, cografya={'accuracy': 0.4286, 'n': 7}, culture={'accuracy': 1.0, 'n': 2}, dil={'accuracy': 0.0, 'n': 1}, geography={'accuracy': 0.5714, 'n': 7}, kultur={'accuracy': 0.5, 'n': 4}, science={'accuracy': 0.1111, 'n': 9}, tarih={'accuracy': 0.3333, 'n': 3}, tech={'accuracy': 0.6667, 'n': 6}

### math - 27.50 puan (sans 25.0, n=40)

- accuracy: 0.275
- correct: 11
- total: 40
- ci95_score: [15.0, 42.5]
- wilson95: [16.11, 42.84]
- accuracy_first_token: 0.275
- mrr: 0.5417
- near_ties: 1
- margin: mean=0.5151, median=0.4, min=0.0062, max=2.1537
- missing_tokens: 0
- per_lang: en={'accuracy': 0.25, 'n': 20}, tr={'accuracy': 0.3, 'n': 20}
- per_cat: arithmetic={'accuracy': 0.6667, 'n': 3}, aritmetik={'accuracy': 0.4545, 'n': 11}, combinatorics={'accuracy': 1.0, 'n': 1}, decimal={'accuracy': 0.0, 'n': 1}, exponent={'accuracy': 0.0, 'n': 2}, fraction={'accuracy': 0.0, 'n': 2}, islem-onceligi={'accuracy': 0.5, 'n': 2}, percent={'accuracy': 0.0, 'n': 1}, precedence={'accuracy': 0.0, 'n': 1}, series={'accuracy': 0.0, 'n': 1}, sozel={'accuracy': 0.0, 'n': 6}, units={'accuracy': 0.0, 'n': 2}, us={'accuracy': 0.0, 'n': 1}, word={'accuracy': 0.3333, 'n': 6}

### logic - 21.88 puan (sans 25.0, n=32)

- accuracy: 0.2188
- correct: 7
- total: 32
- ci95_score: [9.38, 37.5]
- wilson95: [11.02, 38.76]
- accuracy_first_token: 0.25
- mrr: 0.5
- near_ties: 1
- margin: mean=0.5714, median=0.3991, min=0.0078, max=3.8453
- missing_tokens: 0
- per_lang: en={'accuracy': 0.3125, 'n': 16}, tr={'accuracy': 0.125, 'n': 16}
- per_cat: calendar={'accuracy': 0.0, 'n': 1}, combinatorics={'accuracy': 1.0, 'n': 1}, dizi={'accuracy': 0.0, 'n': 6}, kiyas={'accuracy': 0.0, 'n': 3}, mantik={'accuracy': 1.0, 'n': 1}, olasilik={'accuracy': 0.0, 'n': 1}, probability={'accuracy': 0.0, 'n': 2}, sequence={'accuracy': 0.3333, 'n': 6}, siralama={'accuracy': 0.3333, 'n': 3}, syllogism={'accuracy': 0.4, 'n': 5}, takvim={'accuracy': 0.0, 'n': 2}, word={'accuracy': 0.0, 'n': 1}

### code - 50.00 puan (sans 25.0, n=24)

- accuracy: 0.5
- correct: 12
- total: 24
- ci95_score: [29.17, 70.83]
- wilson95: [31.43, 68.57]
- accuracy_first_token: 0.2083
- mrr: 0.691
- near_ties: 0
- margin: mean=0.9097, median=0.5015, min=0.0967, max=5.3341
- missing_tokens: 0
- per_lang: None={'accuracy': 0.5, 'n': 24}
- per_cat: None={'accuracy': 0.5, 'n': 24}
- top1_first_token: 0.4167
- top1_chance_note: Sozlukte rastgele tek token ~1/16384; MC sansi %25. Ilk-token isabeti MC puanindan bagimsiz bir sinyaldir.

### generation - 59.00 puan (sans None, n=20)

- mean_prompt_score: 59.0
- ci95_score: [47.24, 70.62]
- mean_distinct1: 0.4422
- mean_distinct2: 0.5226
- mean_repeat4: 0.369
- mean_entropy_norm: 0.6695
- mean_compression_ratio: 0.4959
- empty_rate: 0.05
- tr_suffix_violation_rate: 0.0
- tr_suffix_checked: 19
- per_lang: en=62.79, tr=55.22
- note: Puan dejenerasyonu olcer, akiciligi degil: rastgele token dizisi de yuksek distinct/entropi alir. Sans seviyesi anlamsizdir.
- [tr] `Gece yarısı sokakta yürürken birdenbire` -> ` bir şeyler atıştırıp, bir şeyler atıştırıp, bir şeyler atıştırıp, bir şeyler atıştırıp, bir şeyler atış` (puan 33.22, r4 0.7586, d2 0.2258, h 0.5598)
- [tr] `Küçük bir kasabada herkes birbirini tanırdı; ama` -> ` bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün` (puan 16.54, r4 0.8966, d2 0.0968, h 0.3167)
- [tr] `Öğretmen öğrencilerine şunu sordu:` -> `
"Ben öğretmenim ve öğrencilerimden biriyim. Ben öğretmenim ve öğrencilerimden biriyim. Ben öğretmenim ve öğrencilerim` (puan 57.98, r4 0.4828, d2 0.4839, h 0.7592)
- [tr] `Bir zamanlar çok yüksek bir dağın tepesinde` -> ` bulunan bir kasabada yaşayan bir kadın, bir gün sonra bir kadının yanına gelerek bir kadını öldürdü. Kadının elinden kurtulan kadın, kadının` (puan 90.51, r4 0.0, d2 0.871, h 0.8127)
- [tr] `Yemek tarifi: domates çorbası için önce` -> ` domatesleri rendeleyin. Domatesleri bir tencereye koyun ve ocaktan alın. Domatesleri bir tencereye koyun ve o` (puan 73.16, r4 0.2759, d2 0.6452, h 0.8281)
- [tr] `Sabah gazeteyi açtığımda başlığı görünce` -> ` şaşırdım ama bir şeyler anlatmak için çok uğraştım. Bir gün bir şeyler anlatmak için bir şeyler anlatmak için bir şeyler` (puan 67.83, r4 0.3103, d2 0.5806, h 0.7608)
- [tr] `Bilgisayar mühendisi kodu inceledi ve fark etti ki` -> `; bilgisayar mühendisi kodu ile bilgisayar mühendisi kodu arasında fark var. Bilgisayar mühendisi kodu ile bilgisayar mühendisi kodu arasında fark var. Bilgisay` (puan 50.81, r4 0.5172, d2 0.3871, h 0.6627)
- [tr] `Dedem her akşam aynı hikâyeyi anlatırdı:` -> `
"Bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün` (puan 29.5, r4 0.7586, d2 0.2258, h 0.4358)
- [tr] `Şehirdeki eski köprü onarıldıktan sonra` -> ` köprünün yıkımının ardından, eski köprünün yıkımının ardından, eski köprünün yıkımının ardından, eski köprün` (puan 42.05, r4 0.6552, d2 0.3226, h 0.6192)
- [tr] `Sorunun cevabını düşünürken aklıma` -> ` gelen soru şu: Birkaç gün önce bir arkadaşımın söylediği gibi bir şeyler söylüyordu. Ben de o gün bir arkadaşımın söyled` (puan 90.6, r4 0.069, d2 0.871, h 0.9078)
- [en] `The old man opened the letter and` -> ` wrote a letter to the editor of the newspaper. The letter was sent to the editor of the newspaper, who was then in charge of the paper. The letter` (puan 81.91, r4 0.1034, d2 0.7419, h 0.793)
- [en] `In a small laboratory at the edge of town,` -> ` the researchers found that the brains of the brains of the brains of the brains of the brains of the brains of the brains of` (puan 33.22, r4 0.7241, d2 0.2581, h 0.4815)
- [en] `She looked at the map and realized that` -> ` the map was a little bit more than a few hundred yards away. She looked at the map and saw that the map was a little bit more than a hundred` (puan 77.48, r4 0.2069, d2 0.7097, h 0.8156)
- [en] `Once upon a time there was a dragon who` -> ` was a little boy. He was a little boy, and he was a little boy. He was a little boy. He was a little boy. He was` (puan 43.79, r4 0.5862, d2 0.3226, h 0.5854)
- [en] `Recipe for a simple bread: first mix` -> `ed with a mix of fresh fruit and vegetables. Add the tomato and garlic, and cook until the fruit is soft and soft.` (puan 95.66, r4 0.0, d2 0.9677, h 0.8875)
- [en] `When the train finally arrived, the platform` -> `s were covered with a small, lightweight, and lightweight structure. The platforms were covered with a small, lightweight, and lightweight structure.` (puan 61.06, r4 0.4138, d2 0.5161, h 0.7375)
- [en] `The engineer reviewed the code and noticed that` -> ` the engineer had been using the code to check the code and the code was not correct. The code was not correct. The code was not correct. The` (puan 66.87, r4 0.3103, d2 0.5806, h 0.7288)
- [en] `My grandfather told the same story every evening:` -> `` (puan 0.0, r4 0.0, d2 0.0, h 0.0)
- [en] `After the old bridge in the city was repaired,` -> ` the bridge was reopened to the public in the early 1990s. The bridge was reopened to the public in the early 2000s and was` (puan 70.5, r4 0.3103, d2 0.6452, h 0.7852)
- [en] `While thinking about the answer, I remembered` -> ` the first time I heard the words “Let’s go to the next level” and then I thought, “What’s the best way to do this?”` (puan 97.37, r4 0.0, d2 1.0, h 0.9125)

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
- [OK] len 512 single konum bas hedef Kars (4718): tahmin 0, marj +1.8019
- [OK] len 512 single konum orta hedef Bodrum (2361): tahmin 0, marj +2.7696
- [OK] len 512 single konum son hedef Sinop (8094): tahmin 0, marj +2.1393
- [X] len 512 multi konum bas hedef Kars (4718): tahmin 1, marj +0.8057
- [OK] len 512 multi konum orta hedef Bodrum (2361): tahmin 0, marj +0.9201
- [X] len 512 multi konum son hedef Sinop (8094): tahmin 2, marj +0.7627
- [OK] len 1024 single konum bas hedef Bodrum (2361): tahmin 0, marj +3.0234
- [OK] len 1024 single konum orta hedef Sinop (8094): tahmin 0, marj +4.6460
- [OK] len 1024 single konum son hedef Kayseri (1527): tahmin 0, marj +4.1806
- [X] len 1024 multi konum bas hedef Sinop (8094): tahmin 3, marj +1.5203
- [OK] len 1024 multi konum orta hedef Kayseri (1527): tahmin 0, marj +1.5792
- [OK] len 1024 multi konum son hedef Rize (6043): tahmin 0, marj +0.6365
- [X] len 2048 single konum bas hedef Sinop (8094): tahmin 3, marj +0.4755
- [OK] len 2048 single konum orta hedef Kayseri (1527): tahmin 0, marj +1.2275
- [X] len 2048 single konum son hedef Rize (6043): tahmin 2, marj +0.4636
- [X] len 2048 multi konum bas hedef Rize (6043): tahmin 2, marj +0.3151
- [OK] len 2048 multi konum orta hedef Edirne (9138): tahmin 0, marj +1.7724
- [X] len 2048 multi konum son hedef Kars (4718): tahmin 3, marj +0.5925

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
- [X] JSON dizesini kapat: `1", "p": "2",` (sans 0.0000)
- [X] girintili kod devami: ` [
      ` (sans 0.0000)
- [OK] baslik sonrasi metin: `
-
İstanbul
-
` (sans 0.9890)
- [OK] numarali liste devami: ` üçüncü
4. üçüncü
5. dördüncü
` (sans 0.9890)
- [X] tirnagi kapat: `Kadınlar için bir şeyler yapmak` (sans 0.0005)
- [X] EVET/HAYIR bicimi: ` Gökyüzü mavi midir?
` (sans 0.0000)
- [X] number only: ` 10
Solution: 5+7` (sans 0.0200)
- [X] close JSON string: `json", "type": "` (sans 0.0000)
- [X] indented code continuation: ` a + b
    return` (sans 0.0000)
- [OK] numbered list continuation: ` second
4. second
5. second
` (sans 0.9890)
- [X] close the quote: `…It is a very important question` (sans 0.0005)
- [X] YES/NO format: ` Sorry, but I am not sure what` (sans 0.0003)
- [OK] text after title: `
The LONDON is a` (sans 0.9890)
- [OK] list item continuation: ` peanut
- peanut` (sans 0.9890)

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
