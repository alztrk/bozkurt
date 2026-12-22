# Bozkurt vLLM benchmark v2 raporu

- Model: `bozkurt-50m` (vLLM 0.35.0)
- Checkpoint: `/mnt/c/Users/agnes/AppData/Local/Temp/opencode/remote_ckpt/mirror/150m_pretrain-step014000.pt` (adim 14000)
- Kodlama: greedy (temperature=0), prompt_logprobs=1; yargic model: yok
- Tarih: 2026-12-22T17:48:27+0300; tekrar: 2; bootstrap: 2000
- **Ham toplam: 55.71 / 100**  |  **Sans-normalize toplam: 0.4123**  |  %95 GA (yaklasik): [51.81, 59.6]

## Ozet

| Kategori | n | Ham puan | Sans | Normalize | %95 GA | Agirlik |
|---|---:|---:|---:|---:|---|---:|
| language_modeling | 16 | 100.00 | 0.00 | 1.000 | [100.0, 100.0] | 20 |
| grammar | 80 | 92.50 | 50.00 | 0.850 | [86.2, 97.5] | 15 |
| knowledge | 48 | 31.25 | 25.00 | 0.083 | [18.8, 45.8] | 15 |
| math | 40 | 15.00 | 25.00 | 0.000 | [5.0, 27.5] | 10 |
| logic | 32 | 21.88 | 25.00 | 0.000 | [9.4, 37.5] | 10 |
| code | 24 | 37.50 | 25.00 | 0.167 | [20.8, 58.3] | 10 |
| generation | 20 | 55.75 | - | - | [46.7, 64.2] | 10 |
| context | 18 | 38.89 | 25.00 | 0.185 | [16.7, 61.1] | 5 |
| instruction_format | 16 | 43.75 | 37.35 | 0.102 | [18.8, 68.8] | 5 |

## Tekrar kosusu / gurultu tabani

Ayni ayarlarla 2 kosu; gurultu tabani (en buyuk kategori farki): **0.0** puan.

| Kategori | Puanlar | Fark |
|---|---|---:|
| language_modeling | 100.00, 100.00 | 0.00 |
| grammar | 92.50, 92.50 | 0.00 |
| knowledge | 31.25, 31.25 | 0.00 |
| math | 15.00, 15.00 | 0.00 |
| logic | 21.88, 21.88 | 0.00 |
| code | 37.50, 37.50 | 0.00 |
| generation | 55.75, 55.75 | 0.00 |
| context | 38.89, 38.89 | 0.00 |
| instruction_format | 43.75, 43.75 | 0.00 |

## Throughput

- Istek: 338 (yeniden deneme: 0)
- Istem token: 199998, uretim token: 3224, sure: 19.614 s
- Istemci tarafi: 10196.95 istem tok/s, 164.38 uretim tok/s; p50 0.0194 s, p95 0.2544 s
- Sunucu (/metrics): 9751.2 istem tok/s, 157.19 uretim tok/s

## Kategori ayrintilari

### language_modeling - 100.00 puan (sans 0.0, n=16)

- mean_bpb: 1.3733
- ci95_bpb: [1.2748, 1.4637]
- ci95_score: [100.0, 100.0]
- bpb_mapping: 100 puan: <= 1.5 bpb, 0 puan: >= 8.0 bpb (tekduze bayt tabani)
- per_lang: en={'bpb': 1.4141, 'ci95_bpb': [1.3007, 1.5091], 'score': 100.0, 'docs': 8, 'bytes': 4309}, tr={'bpb': 1.3349, 'ci95_bpb': [1.1894, 1.4837], 'score': 100.0, 'docs': 8, 'bytes': 4576}
- per_cat: culture={'bpb': 1.4258, 'ci95_bpb': [1.3583, 1.5044], 'score': 100.0, 'docs': 2, 'bytes': 1150}, dialogue={'bpb': 1.5387, 'ci95_bpb': [1.4882, 1.587], 'score': 99.4, 'docs': 2, 'bytes': 993}, essay={'bpb': 1.3922, 'ci95_bpb': [1.3716, 1.412], 'score': 100.0, 'docs': 2, 'bytes': 1269}, instruction={'bpb': 1.3374, 'ci95_bpb': [1.1447, 1.5461], 'score': 100.0, 'docs': 2, 'bytes': 906}, news={'bpb': 1.0373, 'ci95_bpb': [1.0026, 1.0768], 'score': 100.0, 'docs': 2, 'bytes': 1052}, science={'bpb': 1.1532, 'ci95_bpb': [1.0883, 1.2265], 'score': 100.0, 'docs': 2, 'bytes': 1042}, story={'bpb': 1.4464, 'ci95_bpb': [1.3537, 1.529], 'score': 100.0, 'docs': 2, 'bytes': 1205}, tech={'bpb': 1.5931, 'ci95_bpb': [1.5266, 1.6562], 'score': 98.57, 'docs': 2, 'bytes': 1268}
- docs: 16
- missing_tokens: 0
- note: Native eval (scripts/colab_train/eval_model.py) holdout shard'larinda bf16 autocast ile BPB olcer; buradaki mutlak degerler farkli metin ve cekirdek nedeniyle birebir karsilastirilamaz. Yalnizca TR/EN sirasi ve checkpoint'ler arasi trend tutarliligi anlamlidir.

### grammar - 92.50 puan (sans 50.0, n=80)

- accuracy: 0.925
- correct: 74
- total: 80
- ci95_score: [86.25, 97.5]
- wilson95: [84.59, 96.52]
- margin: mean=0.7192, median=0.676, min=-0.2786, max=2.5898
- near_ties: 0
- missing_tokens: 0
- per_lang: en={'accuracy': 0.95, 'n': 40}, tr={'accuracy': 0.9, 'n': 40}
- per_cat: agreement={'accuracy': 0.8621, 'n': 29}, article={'accuracy': 1.0, 'n': 1}, case={'accuracy': 1.0, 'n': 4}, comparison={'accuracy': 1.0, 'n': 2}, conjunction={'accuracy': 1.0, 'n': 1}, gerund={'accuracy': 1.0, 'n': 3}, homophone={'accuracy': 1.0, 'n': 1}, modal={'accuracy': 1.0, 'n': 1}, plural={'accuracy': 1.0, 'n': 1}, possessive={'accuracy': 1.0, 'n': 1}, preposition={'accuracy': 1.0, 'n': 4}, pronoun={'accuracy': 1.0, 'n': 1}, quantifier={'accuracy': 1.0, 'n': 1}, question={'accuracy': 1.0, 'n': 1}, relative={'accuracy': 1.0, 'n': 2}, spelling={'accuracy': 1.0, 'n': 8}, subjunctive={'accuracy': 0.0, 'n': 1}, suffix={'accuracy': 1.0, 'n': 11}, tense={'accuracy': 1.0, 'n': 4}, verb-form={'accuracy': 0.5, 'n': 2}, word-order={'accuracy': 1.0, 'n': 1}
- Modelin yanildigi 3 cift (en dusuk marj):
  - marj -0.2786: dogru `Sen buraya neden geldin?` / bozuk `Sen buraya neden geldi?`
  - marj -0.2709: dogru `He lay down on the sofa.` / bozuk `He laid down on the sofa.`
  - marj -0.1520: dogru `Bu soruyu kimse çözemedi.` / bozuk `Bu soruyu kimse çözemedik.`
- Modelin dogru ayirdigi 3 cift (en yuksek marj):
  - marj +1.8743: dogru `It's raining outside.` / bozuk `Its raining outside.`
  - marj +2.4497: dogru `Bahçeden eve girdim.` / bozuk `Bahçdan eve girdim.`
  - marj +2.5898: dogru `I could have done better.` / bozuk `I could of done better.`

### knowledge - 31.25 puan (sans 25.0, n=48)

- accuracy: 0.3125
- correct: 15
- total: 48
- ci95_score: [18.75, 45.83]
- wilson95: [19.95, 45.33]
- accuracy_first_token: 0.3333
- mrr: 0.5799
- near_ties: 0
- margin: mean=0.649, median=0.5927, min=0.0435, max=1.7368
- missing_tokens: 0
- per_lang: en={'accuracy': 0.3333, 'n': 24}, tr={'accuracy': 0.2917, 'n': 24}
- per_cat: bilim={'accuracy': 0.1111, 'n': 9}, cografya={'accuracy': 0.2857, 'n': 7}, culture={'accuracy': 1.0, 'n': 2}, dil={'accuracy': 0.0, 'n': 1}, geography={'accuracy': 0.5714, 'n': 7}, kultur={'accuracy': 0.5, 'n': 4}, science={'accuracy': 0.1111, 'n': 9}, tarih={'accuracy': 0.6667, 'n': 3}, tech={'accuracy': 0.1667, 'n': 6}

### math - 15.00 puan (sans 25.0, n=40)

- accuracy: 0.15
- correct: 6
- total: 40
- ci95_score: [5.0, 27.5]
- wilson95: [7.06, 29.07]
- accuracy_first_token: 0.125
- mrr: 0.4688
- near_ties: 0
- margin: mean=0.6708, median=0.5907, min=0.0431, max=2.8915
- missing_tokens: 0
- per_lang: en={'accuracy': 0.2, 'n': 20}, tr={'accuracy': 0.1, 'n': 20}
- per_cat: arithmetic={'accuracy': 0.0, 'n': 3}, aritmetik={'accuracy': 0.1818, 'n': 11}, combinatorics={'accuracy': 1.0, 'n': 1}, decimal={'accuracy': 0.0, 'n': 1}, exponent={'accuracy': 0.0, 'n': 2}, fraction={'accuracy': 0.0, 'n': 2}, islem-onceligi={'accuracy': 0.0, 'n': 2}, percent={'accuracy': 0.0, 'n': 1}, precedence={'accuracy': 0.0, 'n': 1}, series={'accuracy': 0.0, 'n': 1}, sozel={'accuracy': 0.0, 'n': 6}, units={'accuracy': 0.0, 'n': 2}, us={'accuracy': 0.0, 'n': 1}, word={'accuracy': 0.5, 'n': 6}

### logic - 21.88 puan (sans 25.0, n=32)

- accuracy: 0.2188
- correct: 7
- total: 32
- ci95_score: [9.38, 37.5]
- wilson95: [11.02, 38.76]
- accuracy_first_token: 0.2812
- mrr: 0.5078
- near_ties: 0
- margin: mean=0.7482, median=0.4386, min=0.0228, max=3.9273
- missing_tokens: 0
- per_lang: en={'accuracy': 0.3125, 'n': 16}, tr={'accuracy': 0.125, 'n': 16}
- per_cat: calendar={'accuracy': 0.0, 'n': 1}, combinatorics={'accuracy': 0.0, 'n': 1}, dizi={'accuracy': 0.0, 'n': 6}, kiyas={'accuracy': 0.0, 'n': 3}, mantik={'accuracy': 1.0, 'n': 1}, olasilik={'accuracy': 0.0, 'n': 1}, probability={'accuracy': 0.0, 'n': 2}, sequence={'accuracy': 0.3333, 'n': 6}, siralama={'accuracy': 0.3333, 'n': 3}, syllogism={'accuracy': 0.6, 'n': 5}, takvim={'accuracy': 0.0, 'n': 2}, word={'accuracy': 0.0, 'n': 1}

### code - 37.50 puan (sans 25.0, n=24)

- accuracy: 0.375
- correct: 9
- total: 24
- ci95_score: [20.83, 58.33]
- wilson95: [21.16, 57.29]
- accuracy_first_token: 0.2917
- mrr: 0.6285
- near_ties: 2
- margin: mean=0.7844, median=0.5276, min=0.0012, max=4.3088
- missing_tokens: 0
- per_lang: None={'accuracy': 0.375, 'n': 24}
- per_cat: None={'accuracy': 0.375, 'n': 24}
- top1_first_token: 0.125
- top1_chance_note: Sozlukte rastgele tek token ~1/16384; MC sansi %25. Ilk-token isabeti MC puanindan bagimsiz bir sinyaldir.

### generation - 55.75 puan (sans None, n=20)

- mean_prompt_score: 55.75
- ci95_score: [46.67, 64.21]
- mean_distinct1: 0.3927
- mean_distinct2: 0.4644
- mean_repeat4: 0.4455
- mean_entropy_norm: 0.6544
- mean_compression_ratio: 0.478
- empty_rate: 0.0
- tr_suffix_violation_rate: 0.0
- tr_suffix_checked: 14
- per_lang: en=60.64, tr=50.85
- note: Puan dejenerasyonu olcer, akiciligi degil: rastgele token dizisi de yuksek distinct/entropi alir. Sans seviyesi anlamsizdir.
- [tr] `Gece yarısı sokakta yürürken birdenbire` -> ` bire bire bire bire bire bire bire bire bire bire bire bire bire bire bire bire` (puan 10.69, r4 0.931, d2 0.0645, h 0.2)
- [tr] `Küçük bir kasabada herkes birbirini tanırdı; ama` -> ` bir de bir de bir de bir de bir de bir de bir de bir de bir de bir de bir de bir de bir de bir de bir de bir de` (puan 10.69, r4 0.931, d2 0.0645, h 0.2)
- [tr] `Öğretmen öğrencilerine şunu sordu:` -> `
"Öğretmenler öğretmene ne derse ne derse ne derse ne derse ne derse ne derse ne derse ne ders` (puan 42.32, r4 0.6207, d2 0.3548, h 0.55)
- [tr] `Bir zamanlar çok yüksek bir dağın tepesinde` -> ` bulunan bir dağda bir dağda bir dağa rastlamak mümkün. Bu dağda bir dağa rastlamak mümkün. Bu dağda bir dağa rastlamak` (puan 47.42, r4 0.5517, d2 0.3548, h 0.628)
- [tr] `Yemek tarifi: domates çorbası için önce` -> `likle domates çorbası için bir yemek kaşığı zeytinyağı ile karıştırın. Daha sonra domates çorbası için bir yemek kaşı` (puan 77.51, r4 0.2414, d2 0.7097, h 0.8625)
- [tr] `Sabah gazeteyi açtığımda başlığı görünce` -> ` şaşırdım. Bir gün gazeteyi kapattım ve gazeteyi kapattım. Gazeteyi kapattım ve gazeteyi kapattım. Gazeteyi kapattı` (puan 58.53, r4 0.4138, d2 0.4839, h 0.6854)
- [tr] `Bilgisayar mühendisi kodu inceledi ve fark etti ki` -> ` bu kodu kullanmaya devam ediyoruz. Bu kodu kullanmaya devam ediyoruz. Bu kodu kullanmaya devam ediyoruz. Bu kod` (puan 46.29, r4 0.6207, d2 0.3548, h 0.6825)
- [tr] `Dedem her akşam aynı hikâyeyi anlatırdı:` -> `
"Bir gün bir şeyler anlatırdım"
"Bir gün bir şeyler anlatırdım"
"Bir gün bir` (puan 51.63, r4 0.5517, d2 0.4194, h 0.7038)
- [tr] `Şehirdeki eski köprü onarıldıktan sonra` -> ` yeniden inşa edilen köprü, bir süre sonra yeniden inşa edildi.
Şehirdeki eski köprünün yeniden inşası için çalışmalara başlayan köprü, bir süre sonra yeniden` (puan 84.31, r4 0.1034, d2 0.7742, h 0.8406)
- [tr] `Sorunun cevabını düşünürken aklıma` -> ` gelen sorular arasında yer alıyor. Bu soruların cevabını bulamadığım için cevaplar bulamadım. Bu soruların cevabını bulamadım.` (puan 79.09, r4 0.1724, d2 0.7097, h 0.8233)
- [en] `The old man opened the letter and` -> ` said he was not sure what to do with the new man. He said he was not sure what to do with the new man. He said he was not` (puan 55.54, r4 0.5172, d2 0.4516, h 0.7561)
- [en] `In a small laboratory at the edge of town,` -> ` the researchers found that the number of people who were in the area was more than doubled by the number of people who were in the area.` (puan 76.74, r4 0.2308, d2 0.7143, h 0.8182)
- [en] `She looked at the map and realized that` -> ` the map was not a good idea. She was a good friend, and she was a good friend. She was a good friend, and she was a good` (puan 62.39, r4 0.3448, d2 0.5161, h 0.6901)
- [en] `Once upon a time there was a dragon who` -> ` had been in the forest and had been in the forest and had been in the forest and had been in the forest and had been in the` (puan 33.22, r4 0.7586, d2 0.2258, h 0.5598)
- [en] `Recipe for a simple bread: first mix` -> `ed with a mixed mixture, then mixed with a mixed mixture, then mixed with a mixture of a mixture of a mix` (puan 48.11, r4 0.4828, d2 0.3548, h 0.5594)
- [en] `When the train finally arrived, the platform` -> ` was still in the middle of the train, and the platform was still in the middle of the train. The platform was still in the middle of the train,` (puan 58.18, r4 0.4138, d2 0.4839, h 0.6739)
- [en] `The engineer reviewed the code and noticed that` -> ` the engineer was not interested in the design of the engine. The engineer was not interested in the design of the engineer but was interested in the design` (puan 63.46, r4 0.3103, d2 0.5161, h 0.6795)
- [en] `My grandfather told the same story every evening:` -> ` “I’m not sure what the story is about, but I don’t know what the story is about, and I don’t know what the story is about, but` (puan 65.81, r4 0.3448, d2 0.5484, h 0.7717)
- [en] `After the old bridge in the city was repaired,` -> ` the new bridge was built in the early 1930s. The bridge was built in the early 1930s and was built in the late 1930s.` (puan 71.52, r4 0.2308, d2 0.6071, h 0.7514)
- [en] `While thinking about the answer, I remembered` -> ` the fact that the answer was not the answer, but the answer was the answer. I was not sure what the answer was. I was not sure what the` (puan 71.47, r4 0.1379, d2 0.5806, h 0.6523)

### context - 38.89 puan (sans 25.0, n=18)

- accuracy: 0.3889
- correct: 7
- total: 18
- ci95_score: [16.67, 61.11]
- per_length: 512={'accuracy': 0.5, 'n': 6}, 1024={'accuracy': 0.3333, 'n': 6}, 2048={'accuracy': 0.3333, 'n': 6}
- per_position: bas={'accuracy': 0.1667, 'n': 6}, orta={'accuracy': 0.5, 'n': 6}, son={'accuracy': 0.5, 'n': 6}
- per_needle_count: single={'accuracy': 0.4444, 'n': 9}, multi={'accuracy': 0.3333, 'n': 9}
- per_distance: <256={'accuracy': 0.4286, 'n': 7}, 256-768={'accuracy': 0.4, 'n': 5}, >=768={'accuracy': 0.3333, 'n': 6}
- max_prompt_tokens: 2046
- missing_tokens: 0
- note: Tek igne: konum etkisi. Coklu igne: hedef ignenin kendi kodunu diger ignelerin kodlarindan ayirt etme. Secenek NLL'i ile puanlanir.
- [OK] len 512 single konum bas hedef Kars (4718): tahmin 0, marj +0.7084
- [X] len 512 single konum orta hedef Bodrum (2361): tahmin 3, marj +0.1081
- [OK] len 512 single konum son hedef Sinop (8094): tahmin 0, marj +1.3994
- [X] len 512 multi konum bas hedef Kars (4718): tahmin 2, marj +0.3260
- [X] len 512 multi konum orta hedef Bodrum (2361): tahmin 1, marj +0.0223
- [OK] len 512 multi konum son hedef Sinop (8094): tahmin 0, marj +0.1040
- [X] len 1024 single konum bas hedef Bodrum (2361): tahmin 3, marj +1.9421
- [X] len 1024 single konum orta hedef Sinop (8094): tahmin 3, marj +1.2575
- [OK] len 1024 single konum son hedef Kayseri (1527): tahmin 0, marj +2.4241
- [X] len 1024 multi konum bas hedef Sinop (8094): tahmin 3, marj +2.0689
- [OK] len 1024 multi konum orta hedef Kayseri (1527): tahmin 0, marj +1.7829
- [X] len 1024 multi konum son hedef Rize (6043): tahmin 3, marj +0.7873
- [X] len 2048 single konum bas hedef Sinop (8094): tahmin 3, marj +1.8476
- [OK] len 2048 single konum orta hedef Kayseri (1527): tahmin 0, marj +1.7053
- [X] len 2048 single konum son hedef Rize (6043): tahmin 1, marj +0.3214
- [X] len 2048 multi konum bas hedef Rize (6043): tahmin 1, marj +0.0706
- [OK] len 2048 multi konum orta hedef Edirne (9138): tahmin 0, marj +2.4588
- [X] len 2048 multi konum son hedef Kars (4718): tahmin 3, marj +1.5717

### instruction_format - 43.75 puan (sans 37.35, n=16)

- passed: 7
- total: 16
- accuracy: 0.4375
- ci95_score: [18.75, 68.75]
- mean_task_chance: 37.35
- easy_tasks_chance_gt_90: 6
- per_lang: en={'accuracy': 0.375, 'n': 8}, tr={'accuracy': 0.5, 'n': 8}
- note: Kontroller heuristiktir; sans, sozlukteki tek tokenlerin regex'i gecme oranindan hesaplanir. Sansi ~%100 olan gorevler normalize puanda ~0 katki yapar.
- [X] yalnizca sayi: ` 142
Çözüm: 2` (sans 0.0200)
- [OK] liste maddesi devami: ` elma
- armut
-` (sans 0.9890)
- [X] JSON dizesini kapat: `""""""""` (sans 0.0000)
- [OK] girintili kod devami: `
    if not isins` (sans 0.0000)
- [OK] baslik sonrasi metin: `
Metin:
Metin:` (sans 0.9890)
- [OK] numarali liste devami: ` ikinci
4. üçüncü
4. üçüncü
` (sans 0.9890)
- [X] tirnagi kapat: `Kendinizin güvenini kazan` (sans 0.0005)
- [X] EVET/HAYIR bicimi: ` Gökyüzü mavi midir?
` (sans 0.0000)
- [X] number only: ` 6
Solution: 5+7` (sans 0.0200)
- [X] close JSON string: `""}, {"name"` (sans 0.0000)
- [X] indented code continuation: ` b
    return b
` (sans 0.0000)
- [OK] numbered list continuation: ` second
3. second
3. second
` (sans 0.9890)
- [X] close the quote: `Quote: What is the number of` (sans 0.0005)
- [X] YES/NO format: ` The sky blue?
An` (sans 0.0003)
- [OK] text after title: ` LONDON
Text:` (sans 0.9890)
- [OK] list item continuation: `
-
-
-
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
