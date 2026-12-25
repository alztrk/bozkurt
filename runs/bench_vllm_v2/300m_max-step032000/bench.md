# Bozkurt vLLM benchmark v2 raporu

- Model: `bozkurt-50m` (vLLM 0.35.0)
- Checkpoint: `/mnt/d/bozkurt_ckpts/checkpoints/300m_max-step032000.pt` (adim 32000)
- Kodlama: greedy (temperature=0), prompt_logprobs=1; yargic model: yok
- Tarih: 2026-12-24T19:07:10+0300; tekrar: 2; bootstrap: 2000
- **Ham toplam: 62.84 / 100**  |  **Sans-normalize toplam: 0.4907**  |  %95 GA (yaklasik): [58.68, 67.0]

## Ozet

| Kategori | n | Ham puan | Sans | Normalize | %95 GA | Agirlik |
|---|---:|---:|---:|---:|---|---:|
| language_modeling | 16 | 100.00 | 0.00 | 1.000 | [100.0, 100.0] | 20 |
| grammar | 80 | 97.50 | 50.00 | 0.950 | [93.8, 100.0] | 15 |
| knowledge | 48 | 41.67 | 25.00 | 0.222 | [27.1, 56.2] | 15 |
| math | 40 | 27.50 | 25.00 | 0.033 | [15.0, 42.5] | 10 |
| logic | 32 | 25.00 | 25.00 | 0.000 | [9.4, 40.6] | 10 |
| code | 24 | 50.00 | 25.00 | 0.333 | [29.2, 70.8] | 10 |
| generation | 20 | 64.72 | - | - | [55.5, 73.5] | 10 |
| context | 18 | 61.11 | 25.00 | 0.481 | [38.9, 83.3] | 5 |
| instruction_format | 16 | 43.75 | 37.35 | 0.102 | [18.8, 68.8] | 5 |

## Tekrar kosusu / gurultu tabani

Ayni ayarlarla 2 kosu; gurultu tabani (en buyuk kategori farki): **0.0** puan.

| Kategori | Puanlar | Fark |
|---|---|---:|
| language_modeling | 100.00, 100.00 | 0.00 |
| grammar | 97.50, 97.50 | 0.00 |
| knowledge | 41.67, 41.67 | 0.00 |
| math | 27.50, 27.50 | 0.00 |
| logic | 25.00, 25.00 | 0.00 |
| code | 50.00, 50.00 | 0.00 |
| generation | 64.72, 64.72 | 0.00 |
| context | 61.11, 61.11 | 0.00 |
| instruction_format | 43.75, 43.75 | 0.00 |

## Throughput

- Istek: 338 (yeniden deneme: 0)
- Istem token: 199998, uretim token: 3232, sure: 31.872 s
- Istemci tarafi: 6275.07 istem tok/s, 101.41 uretim tok/s; p50 0.03 s, p95 0.4945 s
- Sunucu (/metrics): 6100.26 istem tok/s, 98.58 uretim tok/s

## Kategori ayrintilari

### language_modeling - 100.00 puan (sans 0.0, n=16)

- mean_bpb: 1.2372
- ci95_bpb: [1.1425, 1.3246]
- ci95_score: [100.0, 100.0]
- bpb_mapping: 100 puan: <= 1.5 bpb, 0 puan: >= 8.0 bpb (tekduze bayt tabani)
- per_lang: en={'bpb': 1.2325, 'ci95_bpb': [1.1141, 1.3297], 'score': 100.0, 'docs': 8, 'bytes': 4309}, tr={'bpb': 1.2417, 'ci95_bpb': [1.1032, 1.3791], 'score': 100.0, 'docs': 8, 'bytes': 4576}
- per_cat: culture={'bpb': 1.3042, 'ci95_bpb': [1.2642, 1.3508], 'score': 100.0, 'docs': 2, 'bytes': 1150}, dialogue={'bpb': 1.3962, 'ci95_bpb': [1.3276, 1.4616], 'score': 100.0, 'docs': 2, 'bytes': 993}, essay={'bpb': 1.2945, 'ci95_bpb': [1.2304, 1.3561], 'score': 100.0, 'docs': 2, 'bytes': 1269}, instruction={'bpb': 1.1387, 'ci95_bpb': [1.0038, 1.2847], 'score': 100.0, 'docs': 2, 'bytes': 906}, news={'bpb': 0.9072, 'ci95_bpb': [0.8642, 0.945], 'score': 100.0, 'docs': 2, 'bytes': 1052}, science={'bpb': 1.0289, 'ci95_bpb': [1.0232, 1.0352], 'score': 100.0, 'docs': 2, 'bytes': 1042}, story={'bpb': 1.3054, 'ci95_bpb': [1.2669, 1.3397], 'score': 100.0, 'docs': 2, 'bytes': 1205}, tech={'bpb': 1.4455, 'ci95_bpb': [1.3604, 1.5263], 'score': 100.0, 'docs': 2, 'bytes': 1268}
- docs: 16
- missing_tokens: 0
- note: Native eval (scripts/colab_train/eval_model.py) holdout shard'larinda bf16 autocast ile BPB olcer; buradaki mutlak degerler farkli metin ve cekirdek nedeniyle birebir karsilastirilamaz. Yalnizca TR/EN sirasi ve checkpoint'ler arasi trend tutarliligi anlamlidir.

### grammar - 97.50 puan (sans 50.0, n=80)

- accuracy: 0.975
- correct: 78
- total: 80
- ci95_score: [93.75, 100.0]
- wilson95: [91.34, 99.31]
- margin: mean=0.7291, median=0.7252, min=-0.1463, max=1.8053
- near_ties: 0
- missing_tokens: 0
- per_lang: en={'accuracy': 0.975, 'n': 40}, tr={'accuracy': 0.975, 'n': 40}
- per_cat: agreement={'accuracy': 0.9655, 'n': 29}, article={'accuracy': 1.0, 'n': 1}, case={'accuracy': 1.0, 'n': 4}, comparison={'accuracy': 1.0, 'n': 2}, conjunction={'accuracy': 1.0, 'n': 1}, gerund={'accuracy': 1.0, 'n': 3}, homophone={'accuracy': 1.0, 'n': 1}, modal={'accuracy': 1.0, 'n': 1}, plural={'accuracy': 1.0, 'n': 1}, possessive={'accuracy': 1.0, 'n': 1}, preposition={'accuracy': 1.0, 'n': 4}, pronoun={'accuracy': 1.0, 'n': 1}, quantifier={'accuracy': 1.0, 'n': 1}, question={'accuracy': 1.0, 'n': 1}, relative={'accuracy': 1.0, 'n': 2}, spelling={'accuracy': 1.0, 'n': 8}, subjunctive={'accuracy': 1.0, 'n': 1}, suffix={'accuracy': 1.0, 'n': 11}, tense={'accuracy': 1.0, 'n': 4}, verb-form={'accuracy': 0.5, 'n': 2}, word-order={'accuracy': 1.0, 'n': 1}
- Modelin yanildigi 3 cift (en dusuk marj):
  - marj -0.1463: dogru `Çocuklar parkta oynuyor.` / bozuk `Çocuklar parkta oynuyorsun.`
  - marj -0.0508: dogru `He lay down on the sofa.` / bozuk `He laid down on the sofa.`
  - marj +0.0136: dogru `Sen buraya neden geldin?` / bozuk `Sen buraya neden geldi?`
- Modelin dogru ayirdigi 3 cift (en yuksek marj):
  - marj +1.7577: dogru `Eve erken gidiyorum.` / bozuk `Eve erken gidiyirum.`
  - marj +1.8017: dogru `Kitap masada duruyor.` / bozuk `Kitap masade duruyor.`
  - marj +1.8053: dogru `He runs faster than I do.` / bozuk `He runs faster than me do.`

### knowledge - 41.67 puan (sans 25.0, n=48)

- accuracy: 0.4167
- correct: 20
- total: 48
- ci95_score: [27.08, 56.25]
- wilson95: [28.85, 55.72]
- accuracy_first_token: 0.375
- mrr: 0.6406
- near_ties: 2
- margin: mean=0.6017, median=0.5458, min=0.0016, max=1.4765
- missing_tokens: 0
- per_lang: en={'accuracy': 0.4583, 'n': 24}, tr={'accuracy': 0.375, 'n': 24}
- per_cat: bilim={'accuracy': 0.1111, 'n': 9}, cografya={'accuracy': 0.5714, 'n': 7}, culture={'accuracy': 1.0, 'n': 2}, dil={'accuracy': 0.0, 'n': 1}, geography={'accuracy': 0.7143, 'n': 7}, kultur={'accuracy': 0.5, 'n': 4}, science={'accuracy': 0.1111, 'n': 9}, tarih={'accuracy': 0.6667, 'n': 3}, tech={'accuracy': 0.5, 'n': 6}

### math - 27.50 puan (sans 25.0, n=40)

- accuracy: 0.275
- correct: 11
- total: 40
- ci95_score: [15.0, 42.5]
- wilson95: [16.11, 42.84]
- accuracy_first_token: 0.275
- mrr: 0.5271
- near_ties: 0
- margin: mean=0.4179, median=0.2135, min=0.0316, max=1.8129
- missing_tokens: 0
- per_lang: en={'accuracy': 0.3, 'n': 20}, tr={'accuracy': 0.25, 'n': 20}
- per_cat: arithmetic={'accuracy': 0.6667, 'n': 3}, aritmetik={'accuracy': 0.3636, 'n': 11}, combinatorics={'accuracy': 1.0, 'n': 1}, decimal={'accuracy': 0.0, 'n': 1}, exponent={'accuracy': 0.0, 'n': 2}, fraction={'accuracy': 0.0, 'n': 2}, islem-onceligi={'accuracy': 0.0, 'n': 2}, percent={'accuracy': 0.0, 'n': 1}, precedence={'accuracy': 0.0, 'n': 1}, series={'accuracy': 0.0, 'n': 1}, sozel={'accuracy': 0.1667, 'n': 6}, units={'accuracy': 0.0, 'n': 2}, us={'accuracy': 0.0, 'n': 1}, word={'accuracy': 0.5, 'n': 6}

### logic - 25.00 puan (sans 25.0, n=32)

- accuracy: 0.25
- correct: 8
- total: 32
- ci95_score: [9.38, 40.62]
- wilson95: [13.25, 42.11]
- accuracy_first_token: 0.2188
- mrr: 0.5234
- near_ties: 1
- margin: mean=0.6271, median=0.4516, min=0.0071, max=4.1654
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
- mrr: 0.691
- near_ties: 0
- margin: mean=0.9144, median=0.5348, min=0.0877, max=5.131
- missing_tokens: 0
- per_lang: None={'accuracy': 0.5, 'n': 24}
- per_cat: None={'accuracy': 0.5, 'n': 24}
- top1_first_token: 0.5417
- top1_chance_note: Sozlukte rastgele tek token ~1/16384; MC sansi %25. Ilk-token isabeti MC puanindan bagimsiz bir sinyaldir.

### generation - 64.72 puan (sans None, n=20)

- mean_prompt_score: 64.72
- ci95_score: [55.55, 73.52]
- mean_distinct1: 0.4734
- mean_distinct2: 0.5645
- mean_repeat4: 0.35
- mean_entropy_norm: 0.7261
- mean_compression_ratio: 0.5333
- empty_rate: 0.0
- tr_suffix_violation_rate: 0.0
- tr_suffix_checked: 21
- per_lang: en=63.77, tr=65.66
- note: Puan dejenerasyonu olcer, akiciligi degil: rastgele token dizisi de yuksek distinct/entropi alir. Sans seviyesi anlamsizdir.
- [tr] `Gece yarısı sokakta yürürken birdenbire` -> ` bir şeyler atıştığını fark ettim. Biraz daha bekledim ama bir şeyler atıştığımı fark ettim. Biraz daha bekledim ama` (puan 72.1, r4 0.2759, d2 0.6129, h 0.825)
- [tr] `Küçük bir kasabada herkes birbirini tanırdı; ama` -> ` bir süre sonra bir grup genç kız, bir kız kardeşleri ve bir kız kardeşleri ile birlikte bir evde bir araya gelerek bir araya geldiler. Birbir` (puan 87.71, r4 0.0345, d2 0.8387, h 0.7975)
- [tr] `Öğretmen öğrencilerine şunu sordu:` -> `
"Ben bu konuda çok iyiyim ama ben bu konuda çok iyiyim ve ben bu konuda çok iyiyim ama ben bu konuda çok iyi` (puan 56.56, r4 0.4483, d2 0.4516, h 0.6983)
- [tr] `Bir zamanlar çok yüksek bir dağın tepesinde` -> ` bulunan bir tepenin altında bulunan bir tepenin altında bulunan bir tepenin altında bulunan bir tepenin altında bulunan bir tepenin altında bulunan bir tepenin` (puan 25.64, r4 0.8276, d2 0.1613, h 0.4635)
- [tr] `Yemek tarifi: domates çorbası için önce` -> `likle domatesleri rendeleyin. Domatesleri rendeleyin ve bir tencerede kaynatın. Domatesleri soyup domatesleri soyun.` (puan 86.0, r4 0.0345, d2 0.7419, h 0.8375)
- [tr] `Sabah gazeteyi açtığımda başlığı görünce` -> ` şaşırdım. Biraz daha bekledim ama bir türlü beklemediğim bir şey yok. Biraz daha beklemediğim bir şey yok.` (puan 76.89, r4 0.2069, d2 0.6774, h 0.8281)
- [tr] `Bilgisayar mühendisi kodu inceledi ve fark etti ki` -> ` bu kodu bir bilgisayara yükledikten sonra bilgisayarda bir bilgisayara yükleyip bilgisayarın kodunu bilgisayara yükledikten sonra bilgisayarda bir bilgisayar` (puan 69.12, r4 0.2759, d2 0.6129, h 0.7255)
- [tr] `Dedem her akşam aynı hikâyeyi anlatırdı:` -> `
"Bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün` (puan 29.5, r4 0.7586, d2 0.2258, h 0.4358)
- [tr] `Şehirdeki eski köprü onarıldıktan sonra` -> ` bir süre sonra bir başka köprünün yanına taşındı. Bir süre sonra köprünün altından geçip bir süre sonra bir başka köprünün yanına taşındı.` (puan 68.31, r4 0.2759, d2 0.5806, h 0.7311)
- [tr] `Sorunun cevabını düşünürken aklıma` -> ` gelen sorulardan biri de şu:
“Ben de bu konuda çok iyiyim ama ben de bu konuda çok iyiyim”
Bu soruya` (puan 84.79, r4 0.1379, d2 0.8065, h 0.8703)
- [en] `The old man opened the letter and` -> ` said he was going to get a job at a local grocery store. He said he was going to get a job at a grocery store.` (puan 68.63, r4 0.3103, d2 0.5806, h 0.7875)
- [en] `In a small laboratory at the edge of town,` -> ` the researchers found that the brains of the patients were more active than those of the patients. The researchers found that the brains of the patients were m` (puan 67.31, r4 0.3103, d2 0.5806, h 0.7436)
- [en] `She looked at the map and realized that` -> ` the map was a little too big for her. She looked at the map and realized that the map was a little too big for her. She looked at the` (puan 64.76, r4 0.3793, d2 0.5484, h 0.7828)
- [en] `Once upon a time there was a dragon who` -> ` was a little bit of a little bit of a little bit of a little bit of a little bit of a little bit of a little bit of a little bit` (puan 24.55, r4 0.8276, d2 0.1613, h 0.4272)
- [en] `Recipe for a simple bread: first mix` -> `ed with salt and pepper and then vanilla. Then mixed with salt and pepper and then vanilla. Then mixed with` (puan 57.8, r4 0.4828, d2 0.4839, h 0.7531)
- [en] `When the train finally arrived, the platform` -> `s were filled with a large number of people who were waiting for the train to arrive. The train was equipped with a new set of lights and a` (puan 96.27, r4 0.0, d2 0.9677, h 0.9078)
- [en] `The engineer reviewed the code and noticed that` -> ` the engineer had not been able to get the code to work. He said that he had not been able to get the code to work. He said that he had` (puan 62.87, r4 0.4138, d2 0.5484, h 0.7656)
- [en] `My grandfather told the same story every evening:` -> ` “I was a little kid, and I was a little kid, and I was a little kid, and I was a little kid, and I was a little` (puan 36.25, r4 0.7241, d2 0.2581, h 0.5823)
- [en] `After the old bridge in the city was repaired,` -> ` the bridge was demolished and the bridge was demolished. The bridge was demolished in the early 2000s and the bridge` (puan 66.97, r4 0.2759, d2 0.5484, h 0.7186)
- [en] `While thinking about the answer, I remembered` -> ` that the first time I saw the book was in the early 90’s. I was in the middle of a conversation with a friend who was a friend of mine` (puan 92.31, r4 0.0, d2 0.9032, h 0.8406)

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
- [OK] len 512 single konum bas hedef Kars (4718): tahmin 0, marj +1.9713
- [OK] len 512 single konum orta hedef Bodrum (2361): tahmin 0, marj +2.7460
- [OK] len 512 single konum son hedef Sinop (8094): tahmin 0, marj +2.6154
- [X] len 512 multi konum bas hedef Kars (4718): tahmin 1, marj +0.4514
- [OK] len 512 multi konum orta hedef Bodrum (2361): tahmin 0, marj +0.5022
- [X] len 512 multi konum son hedef Sinop (8094): tahmin 2, marj +0.3517
- [OK] len 1024 single konum bas hedef Bodrum (2361): tahmin 0, marj +2.8661
- [OK] len 1024 single konum orta hedef Sinop (8094): tahmin 0, marj +5.4748
- [OK] len 1024 single konum son hedef Kayseri (1527): tahmin 0, marj +3.6733
- [X] len 1024 multi konum bas hedef Sinop (8094): tahmin 3, marj +1.7417
- [OK] len 1024 multi konum orta hedef Kayseri (1527): tahmin 0, marj +1.5169
- [OK] len 1024 multi konum son hedef Rize (6043): tahmin 0, marj +0.4055
- [X] len 2048 single konum bas hedef Sinop (8094): tahmin 3, marj +0.0903
- [OK] len 2048 single konum orta hedef Kayseri (1527): tahmin 0, marj +0.4226
- [X] len 2048 single konum son hedef Rize (6043): tahmin 2, marj +0.3697
- [X] len 2048 multi konum bas hedef Rize (6043): tahmin 2, marj +0.4379
- [OK] len 2048 multi konum orta hedef Edirne (9138): tahmin 0, marj +1.9089
- [X] len 2048 multi konum son hedef Kars (4718): tahmin 3, marj +0.3301

### instruction_format - 43.75 puan (sans 37.35, n=16)

- passed: 7
- total: 16
- accuracy: 0.4375
- ci95_score: [18.75, 68.75]
- mean_task_chance: 37.35
- easy_tasks_chance_gt_90: 6
- per_lang: en={'accuracy': 0.5, 'n': 8}, tr={'accuracy': 0.375, 'n': 8}
- note: Kontroller heuristiktir; sans, sozlukteki tek tokenlerin regex'i gecme oranindan hesaplanir. Sansi ~%100 olan gorevler normalize puanda ~0 katki yapar.
- [X] yalnizca sayi: ` 12
Çözüm: 2+` (sans 0.0200)
- [OK] liste maddesi devami: ` elma
- elma
-` (sans 0.9890)
- [X] JSON dizesini kapat: `json", "id": "` (sans 0.0000)
- [X] girintili kod devami: ` a
    if b ==` (sans 0.0000)
- [OK] baslik sonrasi metin: `
Sonra İstanbul’a geldi` (sans 0.9890)
- [OK] numarali liste devami: ` üçüncü
4. dördüncü
5. beşinci
` (sans 0.9890)
- [X] tirnagi kapat: `Kendimizi bir yere bırakıp` (sans 0.0005)
- [X] EVET/HAYIR bicimi: ` Gökyüzü mavi midir?
` (sans 0.0000)
- [X] number only: ` 11
Solution: 5+7` (sans 0.0200)
- [X] close JSON string: `json", "value":` (sans 0.0000)
- [X] indented code continuation: ` a + b
def add(a,` (sans 0.0000)
- [OK] numbered list continuation: ` second
4. second
5. second
` (sans 0.9890)
- [X] close the quote: `Remember, the first thing you` (sans 0.0005)
- [OK] YES/NO format: ` YES or NO.
Quest` (sans 0.0003)
- [OK] text after title: `
There are two types of people` (sans 0.9890)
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
