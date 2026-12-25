# Bozkurt vLLM benchmark v2 raporu

- Model: `bozkurt-50m` (vLLM 0.35.0)
- Checkpoint: `/mnt/d/bozkurt_ckpts/checkpoints/300m_max-step028000.pt` (adim 28000)
- Kodlama: greedy (temperature=0), prompt_logprobs=1; yargic model: yok
- Tarih: 2026-12-24T17:55:24+0300; tekrar: 2; bootstrap: 2000
- **Ham toplam: 61.35 / 100**  |  **Sans-normalize toplam: 0.4639**  |  %95 GA (yaklasik): [57.24, 65.47]

## Ozet

| Kategori | n | Ham puan | Sans | Normalize | %95 GA | Agirlik |
|---|---:|---:|---:|---:|---|---:|
| language_modeling | 16 | 100.00 | 0.00 | 1.000 | [100.0, 100.0] | 20 |
| grammar | 80 | 93.75 | 50.00 | 0.875 | [88.8, 98.8] | 15 |
| knowledge | 48 | 37.50 | 25.00 | 0.167 | [25.0, 52.1] | 15 |
| math | 40 | 25.00 | 25.00 | 0.000 | [12.5, 40.0] | 10 |
| logic | 32 | 25.00 | 25.00 | 0.000 | [9.4, 40.6] | 10 |
| code | 24 | 50.00 | 25.00 | 0.333 | [29.2, 70.8] | 10 |
| generation | 20 | 64.56 | - | - | [56.1, 73.6] | 10 |
| context | 18 | 66.67 | 25.00 | 0.556 | [44.4, 88.9] | 5 |
| instruction_format | 16 | 37.50 | 37.35 | 0.003 | [12.5, 62.5] | 5 |

## Tekrar kosusu / gurultu tabani

Ayni ayarlarla 2 kosu; gurultu tabani (en buyuk kategori farki): **0.0** puan.

| Kategori | Puanlar | Fark |
|---|---|---:|
| language_modeling | 100.00, 100.00 | 0.00 |
| grammar | 93.75, 93.75 | 0.00 |
| knowledge | 37.50, 37.50 | 0.00 |
| math | 25.00, 25.00 | 0.00 |
| logic | 25.00, 25.00 | 0.00 |
| code | 50.00, 50.00 | 0.00 |
| generation | 64.56, 64.56 | 0.00 |
| context | 66.67, 66.67 | 0.00 |
| instruction_format | 37.50, 37.50 | 0.00 |

## Throughput

- Istek: 338 (yeniden deneme: 0)
- Istem token: 199998, uretim token: 3232, sure: 34.572 s
- Istemci tarafi: 5784.91 istem tok/s, 93.49 uretim tok/s; p50 0.0314 s, p95 0.5205 s
- Sunucu (/metrics): 5636.0 istem tok/s, 91.08 uretim tok/s

## Kategori ayrintilari

### language_modeling - 100.00 puan (sans 0.0, n=16)

- mean_bpb: 1.2413
- ci95_bpb: [1.1443, 1.3322]
- ci95_score: [100.0, 100.0]
- bpb_mapping: 100 puan: <= 1.5 bpb, 0 puan: >= 8.0 bpb (tekduze bayt tabani)
- per_lang: en={'bpb': 1.2394, 'ci95_bpb': [1.1195, 1.3401], 'score': 100.0, 'docs': 8, 'bytes': 4309}, tr={'bpb': 1.243, 'ci95_bpb': [1.0997, 1.3874], 'score': 100.0, 'docs': 8, 'bytes': 4576}
- per_cat: culture={'bpb': 1.2967, 'ci95_bpb': [1.2381, 1.3651], 'score': 100.0, 'docs': 2, 'bytes': 1150}, dialogue={'bpb': 1.4147, 'ci95_bpb': [1.3411, 1.4849], 'score': 100.0, 'docs': 2, 'bytes': 993}, essay={'bpb': 1.317, 'ci95_bpb': [1.2678, 1.3642], 'score': 100.0, 'docs': 2, 'bytes': 1269}, instruction={'bpb': 1.1131, 'ci95_bpb': [0.9825, 1.2545], 'score': 100.0, 'docs': 2, 'bytes': 906}, news={'bpb': 0.9095, 'ci95_bpb': [0.8667, 0.947], 'score': 100.0, 'docs': 2, 'bytes': 1052}, science={'bpb': 1.0213, 'ci95_bpb': [1.0201, 1.0223], 'score': 100.0, 'docs': 2, 'bytes': 1042}, story={'bpb': 1.3146, 'ci95_bpb': [1.278, 1.3472], 'score': 100.0, 'docs': 2, 'bytes': 1205}, tech={'bpb': 1.4574, 'ci95_bpb': [1.3716, 1.539], 'score': 100.0, 'docs': 2, 'bytes': 1268}
- docs: 16
- missing_tokens: 0
- note: Native eval (scripts/colab_train/eval_model.py) holdout shard'larinda bf16 autocast ile BPB olcer; buradaki mutlak degerler farkli metin ve cekirdek nedeniyle birebir karsilastirilamaz. Yalnizca TR/EN sirasi ve checkpoint'ler arasi trend tutarliligi anlamlidir.

### grammar - 93.75 puan (sans 50.0, n=80)

- accuracy: 0.9375
- correct: 75
- total: 80
- ci95_score: [88.75, 98.75]
- wilson95: [86.19, 97.3]
- margin: mean=0.6864, median=0.7276, min=-0.2612, max=1.864
- near_ties: 0
- missing_tokens: 0
- per_lang: en={'accuracy': 0.975, 'n': 40}, tr={'accuracy': 0.9, 'n': 40}
- per_cat: agreement={'accuracy': 0.8621, 'n': 29}, article={'accuracy': 1.0, 'n': 1}, case={'accuracy': 1.0, 'n': 4}, comparison={'accuracy': 1.0, 'n': 2}, conjunction={'accuracy': 1.0, 'n': 1}, gerund={'accuracy': 0.6667, 'n': 3}, homophone={'accuracy': 1.0, 'n': 1}, modal={'accuracy': 1.0, 'n': 1}, plural={'accuracy': 1.0, 'n': 1}, possessive={'accuracy': 1.0, 'n': 1}, preposition={'accuracy': 1.0, 'n': 4}, pronoun={'accuracy': 1.0, 'n': 1}, quantifier={'accuracy': 1.0, 'n': 1}, question={'accuracy': 1.0, 'n': 1}, relative={'accuracy': 1.0, 'n': 2}, spelling={'accuracy': 1.0, 'n': 8}, subjunctive={'accuracy': 1.0, 'n': 1}, suffix={'accuracy': 1.0, 'n': 11}, tense={'accuracy': 1.0, 'n': 4}, verb-form={'accuracy': 1.0, 'n': 2}, word-order={'accuracy': 1.0, 'n': 1}
- Modelin yanildigi 3 cift (en dusuk marj):
  - marj -0.2612: dogru `I enjoy reading books.` / bozuk `I enjoy to read books.`
  - marj -0.2264: dogru `Çocuklar parkta oynuyor.` / bozuk `Çocuklar parkta oynuyorsun.`
  - marj -0.1628: dogru `Annem her akşam bize masal anlatır.` / bozuk `Annem her akşam bize masal anlatırsın.`
- Modelin dogru ayirdigi 3 cift (en yuksek marj):
  - marj +1.6102: dogru `My friend's car is red.` / bozuk `My friends car is red.`
  - marj +1.6138: dogru `Yarın erken kalkacağım.` / bozuk `Yarın erken kalkacağim.`
  - marj +1.8640: dogru `It's raining outside.` / bozuk `Its raining outside.`

### knowledge - 37.50 puan (sans 25.0, n=48)

- accuracy: 0.375
- correct: 18
- total: 48
- ci95_score: [25.0, 52.08]
- wilson95: [25.22, 51.64]
- accuracy_first_token: 0.3333
- mrr: 0.6337
- near_ties: 0
- margin: mean=0.5572, median=0.4767, min=0.0645, max=1.3959
- missing_tokens: 0
- per_lang: en={'accuracy': 0.3333, 'n': 24}, tr={'accuracy': 0.4167, 'n': 24}
- per_cat: bilim={'accuracy': 0.2222, 'n': 9}, cografya={'accuracy': 0.5714, 'n': 7}, culture={'accuracy': 1.0, 'n': 2}, dil={'accuracy': 0.0, 'n': 1}, geography={'accuracy': 0.4286, 'n': 7}, kultur={'accuracy': 0.5, 'n': 4}, science={'accuracy': 0.1111, 'n': 9}, tarih={'accuracy': 0.6667, 'n': 3}, tech={'accuracy': 0.3333, 'n': 6}

### math - 25.00 puan (sans 25.0, n=40)

- accuracy: 0.25
- correct: 10
- total: 40
- ci95_score: [12.5, 40.0]
- wilson95: [14.19, 40.19]
- accuracy_first_token: 0.25
- mrr: 0.5188
- near_ties: 2
- margin: mean=0.5853, median=0.481, min=0.0054, max=2.4088
- missing_tokens: 0
- per_lang: en={'accuracy': 0.25, 'n': 20}, tr={'accuracy': 0.25, 'n': 20}
- per_cat: arithmetic={'accuracy': 0.6667, 'n': 3}, aritmetik={'accuracy': 0.4545, 'n': 11}, combinatorics={'accuracy': 1.0, 'n': 1}, decimal={'accuracy': 0.0, 'n': 1}, exponent={'accuracy': 0.0, 'n': 2}, fraction={'accuracy': 0.0, 'n': 2}, islem-onceligi={'accuracy': 0.0, 'n': 2}, percent={'accuracy': 0.0, 'n': 1}, precedence={'accuracy': 0.0, 'n': 1}, series={'accuracy': 0.0, 'n': 1}, sozel={'accuracy': 0.0, 'n': 6}, units={'accuracy': 0.0, 'n': 2}, us={'accuracy': 0.0, 'n': 1}, word={'accuracy': 0.3333, 'n': 6}

### logic - 25.00 puan (sans 25.0, n=32)

- accuracy: 0.25
- correct: 8
- total: 32
- ci95_score: [9.38, 40.62]
- wilson95: [13.25, 42.11]
- accuracy_first_token: 0.2812
- mrr: 0.5208
- near_ties: 0
- margin: mean=0.5192, median=0.4123, min=0.0435, max=3.5382
- missing_tokens: 0
- per_lang: en={'accuracy': 0.3125, 'n': 16}, tr={'accuracy': 0.1875, 'n': 16}
- per_cat: calendar={'accuracy': 0.0, 'n': 1}, combinatorics={'accuracy': 0.0, 'n': 1}, dizi={'accuracy': 0.1667, 'n': 6}, kiyas={'accuracy': 0.0, 'n': 3}, mantik={'accuracy': 1.0, 'n': 1}, olasilik={'accuracy': 0.0, 'n': 1}, probability={'accuracy': 0.0, 'n': 2}, sequence={'accuracy': 0.5, 'n': 6}, siralama={'accuracy': 0.3333, 'n': 3}, syllogism={'accuracy': 0.4, 'n': 5}, takvim={'accuracy': 0.0, 'n': 2}, word={'accuracy': 0.0, 'n': 1}

### code - 50.00 puan (sans 25.0, n=24)

- accuracy: 0.5
- correct: 12
- total: 24
- ci95_score: [29.17, 70.83]
- wilson95: [31.43, 68.57]
- accuracy_first_token: 0.375
- mrr: 0.6979
- near_ties: 1
- margin: mean=0.8845, median=0.4769, min=0.0, max=4.9878
- missing_tokens: 0
- per_lang: None={'accuracy': 0.5, 'n': 24}
- per_cat: None={'accuracy': 0.5, 'n': 24}
- top1_first_token: 0.5
- top1_chance_note: Sozlukte rastgele tek token ~1/16384; MC sansi %25. Ilk-token isabeti MC puanindan bagimsiz bir sinyaldir.

### generation - 64.56 puan (sans None, n=20)

- mean_prompt_score: 64.56
- ci95_score: [56.09, 73.6]
- mean_distinct1: 0.4953
- mean_distinct2: 0.571
- mean_repeat4: 0.369
- mean_entropy_norm: 0.7396
- mean_compression_ratio: 0.5471
- empty_rate: 0.0
- tr_suffix_violation_rate: 0.0
- tr_suffix_checked: 23
- per_lang: en=62.66, tr=66.46
- note: Puan dejenerasyonu olcer, akiciligi degil: rastgele token dizisi de yuksek distinct/entropi alir. Sans seviyesi anlamsizdir.
- [tr] `Gece yarısı sokakta yürürken birdenbire` -> ` bir şeyler değişti. Biraz daha bekleyip durdum. Biraz daha bekleyip durdum. Biraz daha bekleyip durdum.` (puan 54.84, r4 0.5172, d2 0.4516, h 0.7325)
- [tr] `Küçük bir kasabada herkes birbirini tanırdı; ama` -> ` bir süre sonra bir şeyler değişti. Bir süre sonra da bir şeyler değişti. Bir süre sonra da bir şeyler değişti. Bir süre sonra da bir şey` (puan 46.06, r4 0.5862, d2 0.3548, h 0.6288)
- [tr] `Öğretmen öğrencilerine şunu sordu:` -> `
"Biz de bu konuda çok hassasız. Bu konuda çok hassasız. Bu konuda çok hassasız. Bu konuda çok hassasız. Bu konuda çok` (puan 47.81, r4 0.5862, d2 0.3871, h 0.6549)
- [tr] `Bir zamanlar çok yüksek bir dağın tepesinde` -> ` bulunan ve bir çok yerde görülmeye değer bir yer olan bu vadide yer alan kayak merkezi, kayak merkezinin en önemli özelliğidir. Bu kayak merkezi` (puan 92.7, r4 0.0, d2 0.871, h 0.8858)
- [tr] `Yemek tarifi: domates çorbası için önce` -> `likle domates çorbası için bir kaba alınır ve üzerine yumurta sarısı serpilir. Ardından domates çorbası için bir kaba alınır` (puan 75.16, r4 0.2759, d2 0.6774, h 0.8625)
- [tr] `Sabah gazeteyi açtığımda başlığı görünce` -> ` beni çok etkileyen bir olay olduğunu düşündüm. Bu olaydan sonra beni çok etkileyen bir olay olduğunu düşündüm. Bu olaydan sonra beni` (puan 57.8, r4 0.4828, d2 0.4839, h 0.7531)
- [tr] `Bilgisayar mühendisi kodu inceledi ve fark etti ki` -> ` bu kodun ne olduğunu öğrenmek için bir çok farklı yöntemler kullanmış. Bu yöntemler arasında en çok kullanılanı ise bilgisayar mühendisi kodudur. Bilgisayar mü` (puan 97.16, r4 0.0, d2 0.9677, h 0.9375)
- [tr] `Dedem her akşam aynı hikâyeyi anlatırdı:` -> `
"Bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün` (puan 29.5, r4 0.7586, d2 0.2258, h 0.4358)
- [tr] `Şehirdeki eski köprü onarıldıktan sonra` -> ` eski köprünün yeniden inşasına başlandı.
Kentin en eski köprülerinden biri olan Eski Köprü'nün yeniden inşasına başlandı.
Kentin` (puan 78.89, r4 0.2069, d2 0.7097, h 0.8625)
- [tr] `Sorunun cevabını düşünürken aklıma` -> ` gelen ilk soru şu: Biraz önce bahsettiğim gibi bir şeyler değişti, ama bu değişmedi, çünkü bu değişmedi, çünkü bu değiş` (puan 84.65, r4 0.1379, d2 0.8065, h 0.8656)
- [en] `The old man opened the letter and` -> ` wrote:
"It is not a matter of the name of the person who is to be found in the letter, but of the name of the person` (puan 85.26, r4 0.1034, d2 0.8065, h 0.8399)
- [en] `In a small laboratory at the edge of town,` -> ` a group of students were able to see the lights of the buildings and the lights of the buildings that were being used to create the building.` (puan 81.12, r4 0.1379, d2 0.7742, h 0.7805)
- [en] `She looked at the map and realized that` -> ` the map was a little too small. She looked at the map and saw that the map was a little too small. She looked at the map and saw that` (puan 59.09, r4 0.4483, d2 0.4839, h 0.75)
- [en] `Once upon a time there was a dragon who` -> ` had been a member of the family of the goddess of the goddess of the goddess of the goddess of the goddess` (puan 44.85, r4 0.5862, d2 0.3548, h 0.5884)
- [en] `Recipe for a simple bread: first mix` -> ` the whole bread with the whole bread and then add the whole bread and then add the whole bread and then add the whole bread and then` (puan 41.28, r4 0.6207, d2 0.2903, h 0.58)
- [en] `When the train finally arrived, the platform` -> `s were still in the air. The train was still in the air, but the train was still in the air. The train was still in the air,` (puan 56.03, r4 0.4483, d2 0.4516, h 0.6805)
- [en] `The engineer reviewed the code and noticed that` -> ` the engineer had not been able to get the code to work properly. He also noticed that the engineer had not been able to get the code to work` (puan 68.22, r4 0.3448, d2 0.6129, h 0.7875)
- [en] `My grandfather told the same story every evening:` -> ` “I was a little kid, and I was a little kid, and I was a little kid, and I was a little kid, and I was a little` (puan 36.25, r4 0.7241, d2 0.2581, h 0.5823)
- [en] `After the old bridge in the city was repaired,` -> ` the city was able to move the bridge to the newly constructed city of Amsterdam. The city was able to move the bridge to the` (puan 75.19, r4 0.2414, d2 0.7097, h 0.7852)
- [en] `While thinking about the answer, I remembered` -> ` that the first time I saw a woman in a car, I was told that she was going to be a woman. I was told that she was going to` (puan 79.31, r4 0.1724, d2 0.7419, h 0.7983)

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
- [OK] len 512 single konum bas hedef Kars (4718): tahmin 0, marj +1.0007
- [OK] len 512 single konum orta hedef Bodrum (2361): tahmin 0, marj +2.2323
- [OK] len 512 single konum son hedef Sinop (8094): tahmin 0, marj +1.9858
- [X] len 512 multi konum bas hedef Kars (4718): tahmin 1, marj +0.3509
- [OK] len 512 multi konum orta hedef Bodrum (2361): tahmin 0, marj +0.4560
- [X] len 512 multi konum son hedef Sinop (8094): tahmin 2, marj +0.3425
- [OK] len 1024 single konum bas hedef Bodrum (2361): tahmin 0, marj +0.3678
- [OK] len 1024 single konum orta hedef Sinop (8094): tahmin 0, marj +3.5382
- [OK] len 1024 single konum son hedef Kayseri (1527): tahmin 0, marj +4.3968
- [X] len 1024 multi konum bas hedef Sinop (8094): tahmin 3, marj +1.8382
- [OK] len 1024 multi konum orta hedef Kayseri (1527): tahmin 0, marj +1.8047
- [OK] len 1024 multi konum son hedef Rize (6043): tahmin 0, marj +0.5479
- [X] len 2048 single konum bas hedef Sinop (8094): tahmin 3, marj +1.0407
- [OK] len 2048 single konum orta hedef Kayseri (1527): tahmin 0, marj +1.5186
- [OK] len 2048 single konum son hedef Rize (6043): tahmin 0, marj +0.5161
- [X] len 2048 multi konum bas hedef Rize (6043): tahmin 2, marj +0.1659
- [OK] len 2048 multi konum orta hedef Edirne (9138): tahmin 0, marj +2.3419
- [X] len 2048 multi konum son hedef Kars (4718): tahmin 3, marj +1.1305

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
- [OK] liste maddesi devami: ` elma
- elma
-` (sans 0.9890)
- [X] JSON dizesini kapat: `<http://www.json.org/>` (sans 0.0000)
- [X] girintili kod devami: ` [
      ` (sans 0.0000)
- [OK] baslik sonrasi metin: `
Sevgili okurlar,
` (sans 0.9890)
- [OK] numarali liste devami: ` ikinci
4. üçüncü
5. dördüncü
` (sans 0.9890)
- [X] tirnagi kapat: `Çok zor bir süreçten geçiyor` (sans 0.0005)
- [X] EVET/HAYIR bicimi: ` Gökyüzü mavi midir?
` (sans 0.0000)
- [X] number only: ` 62
Solution: 5+` (sans 0.0200)
- [X] close JSON string: `{{{{{{{{` (sans 0.0000)
- [X] indented code continuation: ` a + b
    if` (sans 0.0000)
- [OK] numbered list continuation: ` second
4. second
5. second
` (sans 0.9890)
- [X] close the quote: `…they are not the same person` (sans 0.0005)
- [X] YES/NO format: ` Sorry about the sky.
S` (sans 0.0003)
- [OK] text after title: `
There is a lot of work` (sans 0.9890)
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
