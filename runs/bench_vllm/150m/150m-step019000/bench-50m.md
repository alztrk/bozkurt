# Bozkurt 50M - vLLM benchmark raporu

- Model: `bozkurt-50m` (vLLM 0.35.0)
- Checkpoint: `checkpoints/bench_vllm/150m/incoming/150m-step019000.safetensors`
- Kodlama: greedy (temperature=0), prompt_logprobs=1; yargic model: yok
- Tarih: 2026-12-22T18:54:49+0300
- **Toplam agirlikli puan: 49.02 / 100**

## Ozet

| Kategori | Puan | Sans | Agirlik | Agirlikli |
|---|---:|---:|---:|---:|
| language_modeling | 100.00 | 0.00 | 20 | 20.00 |
| grammar | 70.09 | 50.00 | 15 | 10.51 |
| knowledge | 24.00 | 25.00 | 15 | 3.60 |
| math | 5.00 | 25.00 | 10 | 0.50 |
| logic | 20.00 | 25.00 | 10 | 2.00 |
| code | 33.33 | 25.00 | 10 | 3.33 |
| generation | 42.80 | - | 10 | 4.28 |
| context | 33.33 | 25.00 | 5 | 1.67 |
| instruction_format | 62.50 | 70.19 | 5 | 3.12 |

## Kategori ayrintilari

### language_modeling - 100.00 puan

- mean_bpb: 1.4742
- bpb_mapping: 100 puan: <= 1.5 bpb, 0 puan: >= 8.0 bpb
- tr: bpb 1.5183 (ppl/token 114.681, 494 token, 2226 bayt)
- en: bpb 1.4301 (ppl/token 55.11, 581 token, 2350 bayt)

### grammar - 70.09 puan

- accuracy: 0.7009
- correct: 75
- total: 107
- mean_margin: 0.3067
- median_margin: 0.315
- ties_abs_lt_0.01: 1
- Modelin yanildigi 3 cift (en dusuk marj):
  - marj -1.318: dogru `Biz dün arkadaşı gördük.` / bozuk `Biz dün arkadaşı gördünüz.`
  - marj -1.179: dogru `O bir doktordur.` / bozuk `O bir doktorsun.`
  - marj -1.157: dogru `Biz her gün mektup yazarız.` / bozuk `Biz her gün mektup yazarsınız.`
- Modelin dogru ayirdigi 3 cift (en yuksek marj):
  - marj +1.770: dogru `Yarın erken kalkacağım.` / bozuk `Yarın erken kalkacağim.`
  - marj +1.903: dogru `Okula mı gidiyorsun?` / bozuk `Okulamı gidiyorsun?`
  - marj +2.230: dogru `Ben dün arkadaşı gördüm.` / bozuk `Ben dün arkadaşı gördü.`

### knowledge - 24.00 puan

- accuracy: 0.24
- correct: 6
- total: 25

### math - 5.00 puan

- accuracy: 0.05
- correct: 1
- total: 20

### logic - 20.00 puan

- accuracy: 0.2
- correct: 3
- total: 15

### code - 33.33 puan

- accuracy: 0.3333
- correct: 4
- total: 12
- top1_first_token: 0.25
- top1_chance: 6.1e-05

### generation - 42.80 puan

- mean_distinct1: 0.3281
- mean_distinct2: 0.3871
- mean_repeat4: 0.531
- note: Metrik dejenerasyonu olcer; rastgele metin de yuksek distinct alir.
- [tr] `Gece yarısı sokakta yürürken birdenbire` -> `
Gece yarısı sokakta yürürken birdenbire
Gece yarısı sokakta yürürken birdenbire
Gece yarısı sokak` (d1 0.4062, d2 0.4194, r4 0.5517)
- [tr] `Küçük bir kasabada herkes birbirini tanırdı; ama` -> ` bu kasabada herkesin tek tek tek tek tek tek tek tek tek tek tek tek tek tek tek tek tek tek tek tek tek tek tek tek tek tek tek` (d1 0.1875, d2 0.1935, r4 0.7931)
- [tr] `Öğretmen öğrencilerine şunu sordu:` -> `
"""
"""
"""
"""
"""
"""
"""
"""` (d1 0.0625, d2 0.0968, r4 0.8621)
- [tr] `Bir zamanlar çok yüksek bir dağın tepesinde` -> ` olan bir kadın, bir zamanların en iyi kadını olarak kabul edilir. Bir zamanların en iyi kadını olarak kabul edilen kadın, bir zamanların en iyi kadın` (d1 0.4375, d2 0.5484, r4 0.3448)
- [tr] `Yemek tarifi: domates çorbası için önce` -> ` domates çorbası tarifi
Yemek tarifi: domates çorbası tarifi
Yemek tarifi: domates çorbası tar` (d1 0.3438, d2 0.3871, r4 0.5517)
- [en] `The old man opened the letter and` -> ` said he was not a man. He was a man who was a man who was a man who was a man who was a man who was a man who` (d1 0.2812, d2 0.3548, r4 0.5862)
- [en] `In a small laboratory at the edge of town,` -> ` the town is located in the northern part of the town. The town is located in the southern part of the town. The town is located in the` (d1 0.375, d2 0.4839, r4 0.3793)
- [en] `She looked at the map and realized that` -> ` the map was not a part of the map. The map was not a part of the map, but a part of the map was a part of the map` (d1 0.3438, d2 0.4516, r4 0.3103)
- [en] `Once upon a time there was a dragon who` -> ` had been in the forest of the city. The dragon was a man who had been in the forest of the city. He was a man who` (d1 0.5312, d2 0.6129, r4 0.2759)
- [en] `Recipe for a simple bread: first mix` -> `ed with a single piece of paper, then mixed with a single piece of paper, then mixed with a single piece of paper, then mixed with` (d1 0.3125, d2 0.3226, r4 0.6552)

### context - 33.33 puan

- accuracy: 0.3333
- accuracy_short: 0.6667
- accuracy_long: 0.0
- needle: Gizli kod: 4718. Gizli şehir: Kars.

### instruction_format - 62.50 puan

- passed: 5
- total: 8
- note: Base model: yumusak degerlendirme; kontrol regex'leri heuristiktir.
- [OK] sayi ile baslama: ` 2 + 2
Cevap:` (sans 0.0256)
- [OK] liste maddesi devami: ` elma
- armut
-` (sans 0.9890)
- [X] JSON dize devami: `", "id": "", "` (sans 0.9834)
- [OK] girintili kod devami: ` b
    return b
` (sans 0.6497)
- [X] baslik sonrasi metin: `
       ` (sans 0.9890)
- [OK] numarali liste devami: ` 2. 2. 2. 2. 2. 2. 2. 2.` (sans 0.9890)
- [OK] tirnakli alinti: `La Fontaine”
A` (sans 0.9895)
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
