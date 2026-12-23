# Bozkurt 50M - vLLM benchmark raporu

- Model: `bozkurt-50m` (vLLM 0.35.0)
- Checkpoint: `checkpoints/bench_vllm/150m/incoming/150m-step015000.safetensors`
- Kodlama: greedy (temperature=0), prompt_logprobs=1; yargic model: yok
- Tarih: 2026-12-22T18:43:47+0300
- **Toplam agirlikli puan: 54.08 / 100**

## Ozet

| Kategori | Puan | Sans | Agirlik | Agirlikli |
|---|---:|---:|---:|---:|
| language_modeling | 100.00 | 0.00 | 20 | 20.00 |
| grammar | 86.92 | 50.00 | 15 | 13.04 |
| knowledge | 28.00 | 25.00 | 15 | 4.20 |
| math | 10.00 | 25.00 | 10 | 1.00 |
| logic | 13.33 | 25.00 | 10 | 1.33 |
| code | 41.67 | 25.00 | 10 | 4.17 |
| generation | 40.96 | - | 10 | 4.10 |
| context | 50.00 | 25.00 | 5 | 2.50 |
| instruction_format | 75.00 | 70.19 | 5 | 3.75 |

## Kategori ayrintilari

### language_modeling - 100.00 puan

- mean_bpb: 1.3675
- bpb_mapping: 100 puan: <= 1.5 bpb, 0 puan: >= 8.0 bpb
- tr: bpb 1.3058 (ppl/token 59.049, 494 token, 2226 bayt)
- en: bpb 1.4293 (ppl/token 54.999, 581 token, 2350 bayt)

### grammar - 86.92 puan

- accuracy: 0.8692
- correct: 93
- total: 107
- mean_margin: 0.6049
- median_margin: 0.5639
- ties_abs_lt_0.01: 0
- Modelin yanildigi 3 cift (en dusuk marj):
  - marj -0.672: dogru `Biz dün arkadaşı gördük.` / bozuk `Biz dün arkadaşı gördünüz.`
  - marj -0.570: dogru `Biz her sabah erken geliriz.` / bozuk `Biz her sabah erken gelirsiniz.`
  - marj -0.500: dogru `Senin araban çok hızlı.` / bozuk `Senin arabam çok hızlı.`
- Modelin dogru ayirdigi 3 cift (en yuksek marj):
  - marj +1.926: dogru `Ben dün arkadaşı gördüm.` / bozuk `Ben dün arkadaşı gördü.`
  - marj +2.154: dogru `Bahçeden eve girdim.` / bozuk `Bahçdan eve girdim.`
  - marj +2.332: dogru `Okula mı gidiyorsun?` / bozuk `Okulamı gidiyorsun?`

### knowledge - 28.00 puan

- accuracy: 0.28
- correct: 7
- total: 25

### math - 10.00 puan

- accuracy: 0.1
- correct: 2
- total: 20

### logic - 13.33 puan

- accuracy: 0.1333
- correct: 2
- total: 15

### code - 41.67 puan

- accuracy: 0.4167
- correct: 5
- total: 12
- top1_first_token: 0.1667
- top1_chance: 6.1e-05

### generation - 40.96 puan

- mean_distinct1: 0.3063
- mean_distinct2: 0.371
- mean_repeat4: 0.5517
- note: Metrik dejenerasyonu olcer; rastgele metin de yuksek distinct alir.
- [tr] `Gece yarısı sokakta yürürken birdenbire` -> ` bire bire bire bire bire bire bire bire bire bire bire bire bire bire bire bire` (d1 0.0625, d2 0.0645, r4 0.931)
- [tr] `Küçük bir kasabada herkes birbirini tanırdı; ama` -> ` bir de bir de bir de bir de bir de bir de bir de bir de bir de bir de bir de bir de bir de bir de bir de bir de` (d1 0.0625, d2 0.0645, r4 0.931)
- [tr] `Öğretmen öğrencilerine şunu sordu:` -> `
"Öğretmenler öğretmen öğretmen öğretmeni olarak öğretmen öğretmen öğretmeni olarak öğretmen öğretmen öğretmeni olarak öğretmen öğretmen öğretmen öğretmen öğret` (d1 0.3125, d2 0.3548, r4 0.5517)
- [tr] `Bir zamanlar çok yüksek bir dağın tepesinde` -> ` bulunan bir dağda yaşayan bir dağda yaşayan bir dağda yaşayan bir dağda yaşayan bir dağda yaşayan bir dağda yaşayan bir dağda yaşayan bir dağda` (d1 0.1562, d2 0.1613, r4 0.8276)
- [tr] `Yemek tarifi: domates çorbası için önce` -> `likle domates çorbası için bir yemek kaşığı zeytinyağı ile karıştırın. Ardından domates çorbası için bir yemek kaşığı` (d1 0.625, d2 0.6774, r4 0.2759)
- [en] `The old man opened the letter and` -> ` said he was not sure what he was doing. He said he was not sure what he was doing. He said he was not sure what he was doing.` (d1 0.2812, d2 0.3226, r4 0.6207)
- [en] `In a small laboratory at the edge of town,` -> ` the researchers found that the number of people who were in the area was more than half the size of the population. The number of people who were in the area` (d1 0.5938, d2 0.7742, r4 0.1724)
- [en] `She looked at the map and realized that` -> ` she was a little bit too young. She was a little bit too young, and she was a bit too young. She was a bit too young, and` (d1 0.3438, d2 0.4194, r4 0.3793)
- [en] `Once upon a time there was a dragon who` -> ` had been in the forest for the first time in the past, and the first time he had been in the forest for the first time in the past` (d1 0.375, d2 0.5161, r4 0.3448)
- [en] `Recipe for a simple bread: first mix` -> `ed with a mixed mixture, then mixed with a mixed mixture, then mixed with a mixture of a mixture of a mix` (d1 0.25, d2 0.3548, r4 0.4828)

### context - 50.00 puan

- accuracy: 0.5
- accuracy_short: 1.0
- accuracy_long: 0.0
- needle: Gizli kod: 4718. Gizli şehir: Kars.

### instruction_format - 75.00 puan

- passed: 6
- total: 8
- note: Base model: yumusak degerlendirme; kontrol regex'leri heuristiktir.
- [OK] sayi ile baslama: ` 4
Çözüm: 2+` (sans 0.0256)
- [OK] liste maddesi devami: ` armut
- armut
-` (sans 0.9890)
- [X] JSON dize devami: `""""""""` (sans 0.9834)
- [OK] girintili kod devami: `
    return
  ` (sans 0.6497)
- [OK] baslik sonrasi metin: `
Metin:
Metin:` (sans 0.9890)
- [OK] numarali liste devami: ` ikinci
4. üçüncü
4. üçüncü
` (sans 0.9890)
- [OK] tirnakli alinti: `Kendinizin ve aileni` (sans 0.9895)
- [X] EVET/HAYIR bicimi: ` Gökyüzü mavi midir?
` (sans 0.0000)

## Sinirlamalar

- 50M parametre / 1B token: bilgi, matematik ve mantik problarinda
  sansa yakin sonuclar beklenir; tablo bunu oldugu gibi yansitir.
- Uretim kalitesi metrikleri (distinct-n, repeat-4) dejenerasyonu olcer,
  akiciligi degil; rastgele metin de yuksek distinct alir.
- Yargic LLM kullanilmadi: 50M base modelin uretimi gurultulu, yargic karari
  deterministik degil ve kosular arasi degisir. Tum puanlar kural tabanlidir.
- vLLM cekirdekleri ile referans PyTorch arasinda ~1e-3 nat/token duzeyinde
  sayisal fark vardir (fp32 agirliklarda bile); marji kucuk ciftler etkilenebilir.
