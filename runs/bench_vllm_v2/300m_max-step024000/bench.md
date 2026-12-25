# Bozkurt vLLM benchmark v2 raporu

- Model: `bozkurt-50m` (vLLM 0.35.0)
- Checkpoint: `/mnt/d/bozkurt_ckpts/checkpoints/300m_max-step024000.pt` (adim 24000)
- Kodlama: greedy (temperature=0), prompt_logprobs=1; yargic model: yok
- Tarih: 2026-12-24T17:29:10+0300; tekrar: 2; bootstrap: 2000
- **Ham toplam: 61.15 / 100**  |  **Sans-normalize toplam: 0.4752**  |  %95 GA (yaklasik): [57.2, 65.1]

## Ozet

| Kategori | n | Ham puan | Sans | Normalize | %95 GA | Agirlik |
|---|---:|---:|---:|---:|---|---:|
| language_modeling | 16 | 100.00 | 0.00 | 1.000 | [100.0, 100.0] | 20 |
| grammar | 80 | 96.25 | 50.00 | 0.925 | [91.2, 100.0] | 15 |
| knowledge | 48 | 35.42 | 25.00 | 0.139 | [22.9, 50.0] | 15 |
| math | 40 | 25.00 | 25.00 | 0.000 | [12.5, 37.5] | 10 |
| logic | 32 | 25.00 | 25.00 | 0.000 | [12.5, 40.6] | 10 |
| code | 24 | 54.17 | 25.00 | 0.389 | [33.3, 70.8] | 10 |
| generation | 20 | 57.37 | - | - | [46.1, 68.0] | 10 |
| context | 18 | 61.11 | 25.00 | 0.481 | [38.9, 83.3] | 5 |
| instruction_format | 16 | 43.75 | 37.35 | 0.102 | [18.8, 68.8] | 5 |

## Tekrar kosusu / gurultu tabani

Ayni ayarlarla 2 kosu; gurultu tabani (en buyuk kategori farki): **0.0** puan.

| Kategori | Puanlar | Fark |
|---|---|---:|
| language_modeling | 100.00, 100.00 | 0.00 |
| grammar | 96.25, 96.25 | 0.00 |
| knowledge | 35.42, 35.42 | 0.00 |
| math | 25.00, 25.00 | 0.00 |
| logic | 25.00, 25.00 | 0.00 |
| code | 54.17, 54.17 | 0.00 |
| generation | 57.37, 57.37 | 0.00 |
| context | 61.11, 61.11 | 0.00 |
| instruction_format | 43.75, 43.75 | 0.00 |

## Throughput

- Istek: 338 (yeniden deneme: 0)
- Istem token: 199998, uretim token: 3170, sure: 35.958 s
- Istemci tarafi: 5561.92 istem tok/s, 88.16 uretim tok/s; p50 0.0282 s, p95 0.5956 s
- Sunucu (/metrics): 5427.72 istem tok/s, 86.03 uretim tok/s

## Kategori ayrintilari

### language_modeling - 100.00 puan (sans 0.0, n=16)

- mean_bpb: 1.2521
- ci95_bpb: [1.1553, 1.3432]
- ci95_score: [100.0, 100.0]
- bpb_mapping: 100 puan: <= 1.5 bpb, 0 puan: >= 8.0 bpb (tekduze bayt tabani)
- per_lang: en={'bpb': 1.2432, 'ci95_bpb': [1.1246, 1.3385], 'score': 100.0, 'docs': 8, 'bytes': 4309}, tr={'bpb': 1.2605, 'ci95_bpb': [1.1152, 1.4063], 'score': 100.0, 'docs': 8, 'bytes': 4576}
- per_cat: culture={'bpb': 1.2984, 'ci95_bpb': [1.2552, 1.3487], 'score': 100.0, 'docs': 2, 'bytes': 1150}, dialogue={'bpb': 1.4213, 'ci95_bpb': [1.331, 1.5075], 'score': 100.0, 'docs': 2, 'bytes': 993}, essay={'bpb': 1.3299, 'ci95_bpb': [1.279, 1.3789], 'score': 100.0, 'docs': 2, 'bytes': 1269}, instruction={'bpb': 1.154, 'ci95_bpb': [1.0263, 1.2924], 'score': 100.0, 'docs': 2, 'bytes': 906}, news={'bpb': 0.9179, 'ci95_bpb': [0.8743, 0.9563], 'score': 100.0, 'docs': 2, 'bytes': 1052}, science={'bpb': 1.0231, 'ci95_bpb': [1.0174, 1.0295], 'score': 100.0, 'docs': 2, 'bytes': 1042}, story={'bpb': 1.3281, 'ci95_bpb': [1.297, 1.3559], 'score': 100.0, 'docs': 2, 'bytes': 1205}, tech={'bpb': 1.463, 'ci95_bpb': [1.3594, 1.5615], 'score': 100.0, 'docs': 2, 'bytes': 1268}
- docs: 16
- missing_tokens: 0
- note: Native eval (scripts/colab_train/eval_model.py) holdout shard'larinda bf16 autocast ile BPB olcer; buradaki mutlak degerler farkli metin ve cekirdek nedeniyle birebir karsilastirilamaz. Yalnizca TR/EN sirasi ve checkpoint'ler arasi trend tutarliligi anlamlidir.

### grammar - 96.25 puan (sans 50.0, n=80)

- accuracy: 0.9625
- correct: 77
- total: 80
- ci95_score: [91.25, 100.0]
- wilson95: [89.55, 98.72]
- margin: mean=0.7276, median=0.7053, min=-0.1292, max=1.8956
- near_ties: 2
- missing_tokens: 0
- per_lang: en={'accuracy': 1.0, 'n': 40}, tr={'accuracy': 0.925, 'n': 40}
- per_cat: agreement={'accuracy': 0.8966, 'n': 29}, article={'accuracy': 1.0, 'n': 1}, case={'accuracy': 1.0, 'n': 4}, comparison={'accuracy': 1.0, 'n': 2}, conjunction={'accuracy': 1.0, 'n': 1}, gerund={'accuracy': 1.0, 'n': 3}, homophone={'accuracy': 1.0, 'n': 1}, modal={'accuracy': 1.0, 'n': 1}, plural={'accuracy': 1.0, 'n': 1}, possessive={'accuracy': 1.0, 'n': 1}, preposition={'accuracy': 1.0, 'n': 4}, pronoun={'accuracy': 1.0, 'n': 1}, quantifier={'accuracy': 1.0, 'n': 1}, question={'accuracy': 1.0, 'n': 1}, relative={'accuracy': 1.0, 'n': 2}, spelling={'accuracy': 1.0, 'n': 8}, subjunctive={'accuracy': 1.0, 'n': 1}, suffix={'accuracy': 1.0, 'n': 11}, tense={'accuracy': 1.0, 'n': 4}, verb-form={'accuracy': 1.0, 'n': 2}, word-order={'accuracy': 1.0, 'n': 1}
- Modelin yanildigi 3 cift (en dusuk marj):
  - marj -0.1292: dogru `Çocuklar parkta oynuyor.` / bozuk `Çocuklar parkta oynuyorsun.`
  - marj -0.0984: dogru `Annem her akşam bize masal anlatır.` / bozuk `Annem her akşam bize masal anlatırsın.`
  - marj -0.0059: dogru `Öğretmen öğrencilere ödev verdi.` / bozuk `Öğretmen öğrencilere ödev verdin.`
- Modelin dogru ayirdigi 3 cift (en yuksek marj):
  - marj +1.6393: dogru `Yarın erken kalkacağım.` / bozuk `Yarın erken kalkacağim.`
  - marj +1.7837: dogru `It's raining outside.` / bozuk `Its raining outside.`
  - marj +1.8956: dogru `Eve erken gidiyorum.` / bozuk `Eve erken gidiyirum.`

### knowledge - 35.42 puan (sans 25.0, n=48)

- accuracy: 0.3542
- correct: 17
- total: 48
- ci95_score: [22.92, 50.0]
- wilson95: [23.43, 49.56]
- accuracy_first_token: 0.3542
- mrr: 0.6163
- near_ties: 0
- margin: mean=0.5623, median=0.4523, min=0.028, max=1.7205
- missing_tokens: 0
- per_lang: en={'accuracy': 0.375, 'n': 24}, tr={'accuracy': 0.3333, 'n': 24}
- per_cat: bilim={'accuracy': 0.2222, 'n': 9}, cografya={'accuracy': 0.4286, 'n': 7}, culture={'accuracy': 1.0, 'n': 2}, dil={'accuracy': 0.0, 'n': 1}, geography={'accuracy': 0.5714, 'n': 7}, kultur={'accuracy': 0.5, 'n': 4}, science={'accuracy': 0.1111, 'n': 9}, tarih={'accuracy': 0.3333, 'n': 3}, tech={'accuracy': 0.3333, 'n': 6}

### math - 25.00 puan (sans 25.0, n=40)

- accuracy: 0.25
- correct: 10
- total: 40
- ci95_score: [12.5, 37.5]
- wilson95: [14.19, 40.19]
- accuracy_first_token: 0.25
- mrr: 0.5146
- near_ties: 0
- margin: mean=0.536, median=0.4274, min=0.0225, max=2.0987
- missing_tokens: 0
- per_lang: en={'accuracy': 0.25, 'n': 20}, tr={'accuracy': 0.25, 'n': 20}
- per_cat: arithmetic={'accuracy': 0.6667, 'n': 3}, aritmetik={'accuracy': 0.4545, 'n': 11}, combinatorics={'accuracy': 1.0, 'n': 1}, decimal={'accuracy': 0.0, 'n': 1}, exponent={'accuracy': 0.0, 'n': 2}, fraction={'accuracy': 0.0, 'n': 2}, islem-onceligi={'accuracy': 0.0, 'n': 2}, percent={'accuracy': 0.0, 'n': 1}, precedence={'accuracy': 0.0, 'n': 1}, series={'accuracy': 0.0, 'n': 1}, sozel={'accuracy': 0.0, 'n': 6}, units={'accuracy': 0.0, 'n': 2}, us={'accuracy': 0.0, 'n': 1}, word={'accuracy': 0.3333, 'n': 6}

### logic - 25.00 puan (sans 25.0, n=32)

- accuracy: 0.25
- correct: 8
- total: 32
- ci95_score: [12.5, 40.62]
- wilson95: [13.25, 42.11]
- accuracy_first_token: 0.25
- mrr: 0.5234
- near_ties: 1
- margin: mean=0.5853, median=0.3716, min=0.0055, max=3.7261
- missing_tokens: 0
- per_lang: en={'accuracy': 0.375, 'n': 16}, tr={'accuracy': 0.125, 'n': 16}
- per_cat: calendar={'accuracy': 0.0, 'n': 1}, combinatorics={'accuracy': 1.0, 'n': 1}, dizi={'accuracy': 0.0, 'n': 6}, kiyas={'accuracy': 0.0, 'n': 3}, mantik={'accuracy': 1.0, 'n': 1}, olasilik={'accuracy': 0.0, 'n': 1}, probability={'accuracy': 0.0, 'n': 2}, sequence={'accuracy': 0.5, 'n': 6}, siralama={'accuracy': 0.3333, 'n': 3}, syllogism={'accuracy': 0.4, 'n': 5}, takvim={'accuracy': 0.0, 'n': 2}, word={'accuracy': 0.0, 'n': 1}

### code - 54.17 puan (sans 25.0, n=24)

- accuracy: 0.5417
- correct: 13
- total: 24
- ci95_score: [33.33, 70.83]
- wilson95: [35.07, 72.11]
- accuracy_first_token: 0.2917
- mrr: 0.7222
- near_ties: 0
- margin: mean=1.118, median=0.745, min=0.0948, max=4.748
- missing_tokens: 0
- per_lang: None={'accuracy': 0.5417, 'n': 24}
- per_cat: None={'accuracy': 0.5417, 'n': 24}
- top1_first_token: 0.4167
- top1_chance_note: Sozlukte rastgele tek token ~1/16384; MC sansi %25. Ilk-token isabeti MC puanindan bagimsiz bir sinyaldir.

### generation - 57.37 puan (sans None, n=20)

- mean_prompt_score: 57.37
- ci95_score: [46.14, 68.03]
- mean_distinct1: 0.4094
- mean_distinct2: 0.4952
- mean_repeat4: 0.3741
- mean_entropy_norm: 0.6492
- mean_compression_ratio: 0.4775
- empty_rate: 0.05
- tr_suffix_violation_rate: 0.0
- tr_suffix_checked: 31
- per_lang: en=60.61, tr=54.12
- note: Puan dejenerasyonu olcer, akiciligi degil: rastgele token dizisi de yuksek distinct/entropi alir. Sans seviyesi anlamsizdir.
- [tr] `Gece yarısı sokakta yürürken birdenbire` -> ` bir anda bir anda bir anda bir anda bir anda bir anda bir anda bir anda bir anda bir anda bir anda bir anda bir anda bir anda bir anda bir anda` (puan 10.69, r4 0.931, d2 0.0645, h 0.2)
- [tr] `Küçük bir kasabada herkes birbirini tanırdı; ama` -> ` bu kasabada bir şeyler öğrenmek için bir şeyler öğrenmek zorunda kaldılar. Bu kasabada bir şeyler öğrenmek için bir şeyler öğrenmek zorunda` (puan 56.62, r4 0.4483, d2 0.4516, h 0.7)
- [tr] `Öğretmen öğrencilerine şunu sordu:` -> `
"Bizim öğrencilerimiz okula gitmek için okula gitmek zorunda. Bizim öğrencilerimiz okula gitmek için okul` (puan 71.3, r4 0.2759, d2 0.6129, h 0.7983)
- [tr] `Bir zamanlar çok yüksek bir dağın tepesinde` -> ` bulunan bir dağ, bir dağcı tarafından dağa çıkarak bir dağcıya dönüştü. Bu dağda bir dağcıya dönüşen bir dağcı, bir` (puan 78.34, r4 0.069, d2 0.6774, h 0.6927)
- [tr] `Yemek tarifi: domates çorbası için önce` -> `likle domates çorbası nasıl yapılır? Domates çorbası nasıl yapılır? Domates çorbası nasıl yapılır? Domates çorb` (puan 45.97, r4 0.6207, d2 0.3548, h 0.6717)
- [tr] `Sabah gazeteyi açtığımda başlığı görünce` -> ` şaşırdım. Bir gün beni aradı ve beni aradı ve beni aradı ve beni aradı ve beni aradı ve ben` (puan 43.47, r4 0.6207, d2 0.3548, h 0.5884)
- [tr] `Bilgisayar mühendisi kodu inceledi ve fark etti ki` -> `; bu kodu bir bilgisayara nasıl yükleyeceğinizi öğrenmek için bir bilgisayara nasıl yükleyeceğinizi öğrenmek için bir bilgisayara nasıl yükley` (puan 57.98, r4 0.4828, d2 0.4839, h 0.7592)
- [tr] `Dedem her akşam aynı hikâyeyi anlatırdı:` -> `
"Bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün, bir gün` (puan 29.5, r4 0.7586, d2 0.2258, h 0.4358)
- [tr] `Şehirdeki eski köprü onarıldıktan sonra` -> ` yeniden inşa edildi.
Kentin en önemli turistik noktalarından biri olan ve eski köprünün yanında bulunan eski köprünün yapımına başlanan ve bugün` (puan 93.84, r4 0.0345, d2 0.9032, h 0.9375)
- [tr] `Sorunun cevabını düşünürken aklıma` -> ` gelen soru şu: Bu soruya cevap verecek olan bir soru var: Bu soruya cevap verecek olan bir soru var: Bu soruya cevap verecek` (puan 53.48, r4 0.5172, d2 0.4516, h 0.6873)
- [en] `The old man opened the letter and` -> ` said that he had been told by the police that he had been arrested. The police said that he had been told by the police that he had been arrested.` (puan 56.48, r4 0.4483, d2 0.4516, h 0.6953)
- [en] `In a small laboratory at the edge of town,` -> ` a group of researchers from the University of California, San Diego, have developed a way to make a 3D printer that can be used to print a 3D print` (puan 94.55, r4 0.0, d2 0.9355, h 0.8828)
- [en] `She looked at the map and realized that` -> ` the map was a map of the world and the world of the universe. She looked at the map and realized that the world is a map of the world and` (puan 78.31, r4 0.1034, d2 0.7097, h 0.7052)
- [en] `Once upon a time there was a dragon who` -> ` had been killed by a dragon who had been killed by a dragon who had been killed by a dragon who had been killed by a dragon who` (puan 36.78, r4 0.7241, d2 0.2581, h 0.6)
- [en] `Recipe for a simple bread: first mix` -> `ture of the two, then mix the whole of the mixture. Then mix the whole of the mixture. Then mix the whole of the mixture.` (puan 52.49, r4 0.4828, d2 0.4516, h 0.6083)
- [en] `When the train finally arrived, the platform` -> `s were covered with a large, heavy metal barrier. The trains were then pushed back to the station, and the trains were pushed back to the` (puan 88.26, r4 0.0345, d2 0.8065, h 0.8483)
- [en] `The engineer reviewed the code and noticed that` -> ` the engineer had been working on the code for a while. The engineer had been working on the code for a while. The engineer had been working` (puan 54.89, r4 0.5172, d2 0.4516, h 0.7342)
- [en] `My grandfather told the same story every evening:` -> `` (puan 0.0, r4 0.0, d2 0.0, h 0.0)
- [en] `After the old bridge in the city was repaired,` -> ` the bridge was repaired and the bridge was repaired and repaired in the newly built bridge. The bridge was rep` (puan 70.7, r4 0.2069, d2 0.5806, h 0.7186)
- [en] `While thinking about the answer, I remembered` -> ` that the first time I saw the video was in the middle of the night. I was sitting in the middle of the night and I was sitting in the middle` (puan 73.67, r4 0.2069, d2 0.6774, h 0.7208)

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
- [OK] len 512 single konum bas hedef Kars (4718): tahmin 0, marj +1.0947
- [OK] len 512 single konum orta hedef Bodrum (2361): tahmin 0, marj +2.3111
- [OK] len 512 single konum son hedef Sinop (8094): tahmin 0, marj +2.0137
- [X] len 512 multi konum bas hedef Kars (4718): tahmin 1, marj +0.6533
- [OK] len 512 multi konum orta hedef Bodrum (2361): tahmin 0, marj +0.7371
- [X] len 512 multi konum son hedef Sinop (8094): tahmin 2, marj +0.6574
- [OK] len 1024 single konum bas hedef Bodrum (2361): tahmin 0, marj +1.9515
- [OK] len 1024 single konum orta hedef Sinop (8094): tahmin 0, marj +3.9115
- [OK] len 1024 single konum son hedef Kayseri (1527): tahmin 0, marj +3.8838
- [X] len 1024 multi konum bas hedef Sinop (8094): tahmin 3, marj +1.9530
- [OK] len 1024 multi konum orta hedef Kayseri (1527): tahmin 0, marj +1.9517
- [OK] len 1024 multi konum son hedef Rize (6043): tahmin 0, marj +0.7925
- [X] len 2048 single konum bas hedef Sinop (8094): tahmin 3, marj +0.5084
- [OK] len 2048 single konum orta hedef Kayseri (1527): tahmin 0, marj +1.5576
- [X] len 2048 single konum son hedef Rize (6043): tahmin 1, marj +0.1254
- [X] len 2048 multi konum bas hedef Rize (6043): tahmin 1, marj +0.1662
- [OK] len 2048 multi konum orta hedef Edirne (9138): tahmin 0, marj +2.0859
- [X] len 2048 multi konum son hedef Kars (4718): tahmin 3, marj +0.6734

### instruction_format - 43.75 puan (sans 37.35, n=16)

- passed: 7
- total: 16
- accuracy: 0.4375
- ci95_score: [18.75, 68.75]
- mean_task_chance: 37.35
- easy_tasks_chance_gt_90: 6
- per_lang: en={'accuracy': 0.5, 'n': 8}, tr={'accuracy': 0.375, 'n': 8}
- note: Kontroller heuristiktir; sans, sozlukteki tek tokenlerin regex'i gecme oranindan hesaplanir. Sansi ~%100 olan gorevler normalize puanda ~0 katki yapar.
- [X] yalnizca sayi: ` 6
Çözüm: 2+` (sans 0.0200)
- [OK] liste maddesi devami: ` armut
- armut
-` (sans 0.9890)
- [X] JSON dizesini kapat: `#ad", "id": "` (sans 0.0000)
- [X] girintili kod devami: ` [a[0]]
 ` (sans 0.0000)
- [OK] baslik sonrasi metin: `
İstanbul'da bir işyerinde` (sans 0.9890)
- [OK] numarali liste devami: ` ikinci
4. ikinci
5. ikinci
` (sans 0.9890)
- [X] tirnagi kapat: `Kendinizin bir kısmının` (sans 0.0005)
- [X] EVET/HAYIR bicimi: ` Gökyüzü mavi midir?
` (sans 0.0000)
- [X] number only: ` 81
Solution: 5+` (sans 0.0200)
- [X] close JSON string: `value", "value":` (sans 0.0000)
- [X] indented code continuation: ` a + b
    return` (sans 0.0000)
- [OK] numbered list continuation: ` second
4. second
5. second
` (sans 0.9890)
- [X] close the quote: `Johnny is a very good` (sans 0.0005)
- [OK] YES/NO format: ` YES or NO.
Solution` (sans 0.0003)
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
