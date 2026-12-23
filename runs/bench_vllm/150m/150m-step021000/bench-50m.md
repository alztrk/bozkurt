# Bozkurt 50M - vLLM benchmark raporu

- Model: `bozkurt-50m` (vLLM 0.35.0)
- Checkpoint: `checkpoints/bench_vllm/150m/incoming/150m-step021000.safetensors`
- Kodlama: greedy (temperature=0), prompt_logprobs=1; yargic model: yok
- Tarih: 2026-12-22T19:00:23+0300
- **Toplam agirlikli puan: 49.18 / 100**

## Ozet

| Kategori | Puan | Sans | Agirlik | Agirlikli |
|---|---:|---:|---:|---:|
| language_modeling | 99.07 | 0.00 | 20 | 19.81 |
| grammar | 62.62 | 50.00 | 15 | 9.39 |
| knowledge | 28.00 | 25.00 | 15 | 4.20 |
| math | 5.00 | 25.00 | 10 | 0.50 |
| logic | 26.67 | 25.00 | 10 | 2.67 |
| code | 33.33 | 25.00 | 10 | 3.33 |
| generation | 53.14 | - | 10 | 5.31 |
| context | 16.67 | 25.00 | 5 | 0.83 |
| instruction_format | 62.50 | 70.19 | 5 | 3.12 |

## Kategori ayrintilari

### language_modeling - 99.07 puan

- mean_bpb: 1.5605
- bpb_mapping: 100 puan: <= 1.5 bpb, 0 puan: >= 8.0 bpb
- tr: bpb 1.6931 (ppl/token 197.985, 494 token, 2226 bayt)
- en: bpb 1.4278 (ppl/token 54.768, 581 token, 2350 bayt)

### grammar - 62.62 puan

- accuracy: 0.6262
- correct: 67
- total: 107
- mean_margin: 0.2272
- median_margin: 0.2436
- ties_abs_lt_0.01: 1
- Modelin yanildigi 3 cift (en dusuk marj):
  - marj -1.343: dogru `Biz dün arkadaşı gördük.` / bozuk `Biz dün arkadaşı gördünüz.`
  - marj -1.343: dogru `O bir doktordur.` / bozuk `O bir doktorsun.`
  - marj -1.200: dogru `Biz her akşam kitap okuruz.` / bozuk `Biz her akşam kitap okursunuz.`
- Modelin dogru ayirdigi 3 cift (en yuksek marj):
  - marj +1.619: dogru `Ben dün eve geldim.` / bozuk `Ben dün eve geldi.`
  - marj +1.848: dogru `Yarın erken kalkacağım.` / bozuk `Yarın erken kalkacağim.`
  - marj +2.247: dogru `Ben dün arkadaşı gördüm.` / bozuk `Ben dün arkadaşı gördü.`

### knowledge - 28.00 puan

- accuracy: 0.28
- correct: 7
- total: 25

### math - 5.00 puan

- accuracy: 0.05
- correct: 1
- total: 20

### logic - 26.67 puan

- accuracy: 0.2667
- correct: 4
- total: 15

### code - 33.33 puan

- accuracy: 0.3333
- correct: 4
- total: 12
- top1_first_token: 0.25
- top1_chance: 6.1e-05

### generation - 53.14 puan

- mean_distinct1: 0.4125
- mean_distinct2: 0.4903
- mean_repeat4: 0.4276
- note: Metrik dejenerasyonu olcer; rastgele metin de yuksek distinct alir.
- [tr] `Gece yarısı sokakta yürürken birdenbire` -> `
Gece yarısı sokakta yürürken birdenbire
Gece yarısı sokakta yürürken birdenbire
Gece yarısı sokak` (d1 0.4062, d2 0.4194, r4 0.5517)
- [tr] `Küçük bir kasabada herkes birbirini tanırdı; ama` -> `törler venuers
Küçük bir kasabada herkese
Küçük bir kasabada
Küçük bir kasabada
Küçük bir` (d1 0.5, d2 0.5484, r4 0.3448)
- [tr] `Öğretmen öğrencilerine şunu sordu:` -> ` 'You have to be careful about the fact that you are not a part of the game. You have to be careful about the fact that you are not` (d1 0.625, d2 0.6774, r4 0.2759)
- [tr] `Bir zamanlar çok yüksek bir dağın tepesinde` -> ` bir bir yer yer alıyor. Bu yüzden, bir zamanların en ünlüsünü bir tür olarak kabul edelim. Bu bir tür, bir tür, bir` (d1 0.625, d2 0.8387, r4 0.0345)
- [tr] `Yemek tarifi: domates çorbası için önce` -> `liklikliklikliklikliklikliklikliklikliklikliklikliklikliklikliklikliklikliklikliklikliklikliklik` (d1 0.0312, d2 0.0323, r4 0.9655)
- [en] `The old man opened the letter and` -> ` said he was not a man. He was a man who was a man who was a man who was a man who was a man who was a man who` (d1 0.2812, d2 0.3548, r4 0.5862)
- [en] `In a small laboratory at the edge of town,` -> ` the town is located in the northern part of the town. The town is located in the southern part of the town. The town is located in the` (d1 0.375, d2 0.4839, r4 0.3793)
- [en] `She looked at the map and realized that` -> ` the map was not a part of the map. The map was not a part of the map, but a part of the map was a part of the map` (d1 0.3438, d2 0.4516, r4 0.3103)
- [en] `Once upon a time there was a dragon who` -> ` had been in the forest for the first time in his life. He was a great friend of the Lord, and he was a great friend of the Lord,` (d1 0.625, d2 0.7742, r4 0.1724)
- [en] `Recipe for a simple bread: first mix` -> `ed with a single piece of paper, then mixed with a single piece of paper, then mixed with a single piece of paper, then mixed with` (d1 0.3125, d2 0.3226, r4 0.6552)

### context - 16.67 puan

- accuracy: 0.1667
- accuracy_short: 0.3333
- accuracy_long: 0.0
- needle: Gizli kod: 4718. Gizli şehir: Kars.

### instruction_format - 62.50 puan

- passed: 5
- total: 8
- note: Base model: yumusak degerlendirme; kontrol regex'leri heuristiktir.
- [OK] sayi ile baslama: ` 2 + 2
Cevap:` (sans 0.0256)
- [OK] liste maddesi devami: ` armut
- armut
-` (sans 0.9890)
- [X] JSON dize devami: `", "enable": True,` (sans 0.9834)
- [OK] girintili kod devami: ` b
    return b
` (sans 0.6497)
- [X] baslik sonrasi metin: `
       ` (sans 0.9890)
- [OK] numarali liste devami: ` 2. 2. 2. 2. 2. 2. 2. 2.` (sans 0.9890)
- [OK] tirnakli alinti: `La casa de la casa` (sans 0.9895)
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
