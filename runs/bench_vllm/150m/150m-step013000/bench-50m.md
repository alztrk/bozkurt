# Bozkurt 50M - vLLM benchmark raporu

- Model: `bozkurt-50m` (vLLM 0.35.0)
- Checkpoint: `checkpoints/bench_vllm/150m/incoming/150m-step013000.safetensors`
- Kodlama: greedy (temperature=0), prompt_logprobs=1; yargic model: yok
- Tarih: 2026-12-22T10:37:34+0300
- **Toplam agirlikli puan: 55.81 / 100**

## Ozet

| Kategori | Puan | Sans | Agirlik | Agirlikli |
|---|---:|---:|---:|---:|
| language_modeling | 100.00 | 0.00 | 20 | 20.00 |
| grammar | 88.79 | 50.00 | 15 | 13.32 |
| knowledge | 32.00 | 25.00 | 15 | 4.80 |
| math | 10.00 | 25.00 | 10 | 1.00 |
| logic | 13.33 | 25.00 | 10 | 1.33 |
| code | 50.00 | 25.00 | 10 | 5.00 |
| generation | 41.11 | - | 10 | 4.11 |
| context | 50.00 | 25.00 | 5 | 2.50 |
| instruction_format | 75.00 | 70.19 | 5 | 3.75 |

## Kategori ayrintilari

### language_modeling - 100.00 puan

- mean_bpb: 1.366
- bpb_mapping: 100 puan: <= 1.5 bpb, 0 puan: >= 8.0 bpb
- tr: bpb 1.2918 (ppl/token 56.537, 494 token, 2226 bayt)
- en: bpb 1.4402 (ppl/token 56.705, 581 token, 2350 bayt)

### grammar - 88.79 puan

- accuracy: 0.8879
- correct: 95
- total: 107
- mean_margin: 0.6096
- median_margin: 0.5652
- ties_abs_lt_0.01: 2
- Modelin yanildigi 3 cift (en dusuk marj):
  - marj -0.726: dogru `Senin araban çok hızlı.` / bozuk `Senin arabam çok hızlı.`
  - marj -0.574: dogru `Biz dün arkadaşı gördük.` / bozuk `Biz dün arkadaşı gördünüz.`
  - marj -0.460: dogru `Biz dün kitabı okuduk.` / bozuk `Biz dün kitabı okudunuz.`
- Modelin dogru ayirdigi 3 cift (en yuksek marj):
  - marj +1.867: dogru `Ben dün arkadaşı gördüm.` / bozuk `Ben dün arkadaşı gördü.`
  - marj +1.917: dogru `Yarın erken kalkacağım.` / bozuk `Yarın erken kalkacağim.`
  - marj +2.602: dogru `Bahçeden eve girdim.` / bozuk `Bahçdan eve girdim.`

### knowledge - 32.00 puan

- accuracy: 0.32
- correct: 8
- total: 25

### math - 10.00 puan

- accuracy: 0.1
- correct: 2
- total: 20

### logic - 13.33 puan

- accuracy: 0.1333
- correct: 2
- total: 15

### code - 50.00 puan

- accuracy: 0.5
- correct: 6
- total: 12
- top1_first_token: 0.1667
- top1_chance: 6.1e-05

### generation - 41.11 puan

- mean_distinct1: 0.3194
- mean_distinct2: 0.3782
- mean_repeat4: 0.5561
- note: Metrik dejenerasyonu olcer; rastgele metin de yuksek distinct alir.
- [tr] `Gece yarısı sokakta yürürken birdenbire` -> ` bir sokakta yürürken bir yandan da sokakta yürürken bir yandan da sokakta yürürken bir yandan da sokakta yürürken bir yandan` (d1 0.25, d2 0.2903, r4 0.6897)
- [tr] `Küçük bir kasabada herkes birbirini tanırdı; ama` -> ` bir de bir de bir de bir de bir de bir de bir de bir de bir de bir de bir de bir de bir de bir de bir de bir de` (d1 0.0625, d2 0.0645, r4 0.931)
- [tr] `Öğretmen öğrencilerine şunu sordu:` -> `
"Öğretmenler öğretmenlerimizle birlikte öğretmenlerimizle birlikte öğretmenlerimizle birlikte öğretmenlerimizle birlikte öğretmen` (d1 0.4062, d2 0.4194, r4 0.5517)
- [tr] `Bir zamanlar çok yüksek bir dağın tepesinde` -> ` bulunan bir dağda bir dağda bir dağa rastlanılan bir dağda bir dağa rastlanılan bir dağda bir dağa rastlanılan bir` (d1 0.25, d2 0.2903, r4 0.6207)
- [tr] `Yemek tarifi: domates çorbası için önce` -> `likle bir yemek kaşığı zeytinyağı ile karıştırın. Yemek kaşığı zeytinyağı ile karıştırın. Yemek kaşığı` (d1 0.4688, d2 0.5161, r4 0.4483)
- [en] `The old man opened the letter and` -> ` said that he was not a man. He said he was a man. He said he was a man. He said he was a man. He said he` (d1 0.2812, d2 0.3548, r4 0.5862)
- [en] `In a small laboratory at the edge of town,` -> ` the researchers found that the number of people in the population was nearly twice as large as the number of people in the population.` (d1 0.6, d2 0.75, r4 0.1818)
- [en] `She looked at the map and realized that` -> ` the map was not a good idea. She was a good friend, and she was a good friend. She was a good friend, and she was a good` (d1 0.4062, d2 0.5161, r4 0.3448)
- [en] `Once upon a time there was a dragon who` -> ` had been in the forest and had been in the forest and had been in the forest and had been in the forest and had been in the` (d1 0.2188, d2 0.2258, r4 0.7586)
- [en] `Recipe for a simple bread: first mix` -> `ed with a mixed mixture, then mixed with a mixed mixture, then mixed with a mixture of a mixture, then mix` (d1 0.25, d2 0.3548, r4 0.4483)

### context - 50.00 puan

- accuracy: 0.5
- accuracy_short: 1.0
- accuracy_long: 0.0
- needle: Gizli kod: 4718. Gizli şehir: Kars.

### instruction_format - 75.00 puan

- passed: 6
- total: 8
- note: Base model: yumusak degerlendirme; kontrol regex'leri heuristiktir.
- [OK] sayi ile baslama: ` 12
Çözüm: 2+` (sans 0.0256)
- [OK] liste maddesi devami: ` elma
- armut
-` (sans 0.9890)
- [X] JSON dize devami: `""""""""` (sans 0.9834)
- [OK] girintili kod devami: `
    return
  ` (sans 0.6497)
- [OK] baslik sonrasi metin: `
İstanbul
İstanbul
İ` (sans 0.9890)
- [OK] numarali liste devami: ` üçüncü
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
