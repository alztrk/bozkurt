# Bozkurt 50M - vLLM benchmark raporu

- Model: `bozkurt-50m` (vLLM 0.35.0)
- Checkpoint: `checkpoints/bench_vllm/150m/incoming/150m-step022000.safetensors`
- Kodlama: greedy (temperature=0), prompt_logprobs=1; yargic model: yok
- Tarih: 2026-12-22T19:02:07+0300
- **Toplam agirlikli puan: 48.46 / 100**

## Ozet

| Kategori | Puan | Sans | Agirlik | Agirlikli |
|---|---:|---:|---:|---:|
| language_modeling | 98.41 | 0.00 | 20 | 19.68 |
| grammar | 61.68 | 50.00 | 15 | 9.25 |
| knowledge | 32.00 | 25.00 | 15 | 4.80 |
| math | 5.00 | 25.00 | 10 | 0.50 |
| logic | 26.67 | 25.00 | 10 | 2.67 |
| code | 41.67 | 25.00 | 10 | 4.17 |
| generation | 42.63 | - | 10 | 4.26 |
| context | 0.00 | 25.00 | 5 | 0.00 |
| instruction_format | 62.50 | 70.19 | 5 | 3.12 |

## Kategori ayrintilari

### language_modeling - 98.41 puan

- mean_bpb: 1.6032
- bpb_mapping: 100 puan: <= 1.5 bpb, 0 puan: >= 8.0 bpb
- tr: bpb 1.7777 (ppl/token 257.879, 494 token, 2226 bayt)
- en: bpb 1.4288 (ppl/token 54.909, 581 token, 2350 bayt)

### grammar - 61.68 puan

- accuracy: 0.6168
- correct: 66
- total: 107
- mean_margin: 0.2075
- median_margin: 0.2336
- ties_abs_lt_0.01: 1
- Modelin yanildigi 3 cift (en dusuk marj):
  - marj -1.342: dogru `Biz dün arkadaşı gördük.` / bozuk `Biz dün arkadaşı gördünüz.`
  - marj -1.306: dogru `O bir doktordur.` / bozuk `O bir doktorsun.`
  - marj -1.258: dogru `Akşam eve döneceğim.` / bozuk `Akşam evi döneceğim.`
- Modelin dogru ayirdigi 3 cift (en yuksek marj):
  - marj +1.675: dogru `Ben dün eve geldim.` / bozuk `Ben dün eve geldi.`
  - marj +1.960: dogru `Yarın erken kalkacağım.` / bozuk `Yarın erken kalkacağim.`
  - marj +2.259: dogru `Ben dün arkadaşı gördüm.` / bozuk `Ben dün arkadaşı gördü.`

### knowledge - 32.00 puan

- accuracy: 0.32
- correct: 8
- total: 25

### math - 5.00 puan

- accuracy: 0.05
- correct: 1
- total: 20

### logic - 26.67 puan

- accuracy: 0.2667
- correct: 4
- total: 15

### code - 41.67 puan

- accuracy: 0.4167
- correct: 5
- total: 12
- top1_first_token: 0.25
- top1_chance: 6.1e-05

### generation - 42.63 puan

- mean_distinct1: 0.3312
- mean_distinct2: 0.3871
- mean_repeat4: 0.5345
- note: Metrik dejenerasyonu olcer; rastgele metin de yuksek distinct alir.
- [tr] `Gece yarısı sokakta yürürken birdenbire` -> `
Gecenburgh City Council
Gecenburgh City Council
Gecenburgh City Council
Gecenburgh City Council` (d1 0.25, d2 0.2581, r4 0.7241)
- [tr] `Küçük bir kasabada herkes birbirini tanırdı; ama` -> `törler venuers
Küçük bir kasabada herkese
Küçük bir kasabada
Küçük bir kasabada
Küçük bir` (d1 0.5, d2 0.5484, r4 0.3448)
- [tr] `Öğretmen öğrencilerine şunu sordu:` -> ` 'Development of the newly created Cybermen, the newly created Cybermen, the newly created Cybermen` (d1 0.4688, d2 0.4839, r4 0.4828)
- [tr] `Bir zamanlar çok yüksek bir dağın tepesinde` -> ` bir bir bir bir bir bir bir bir bir bir bir bir bir bird bird bird bird bird bird bird bird bird bir` (d1 0.0625, d2 0.0968, r4 0.8276)
- [tr] `Yemek tarifi: domates çorbası için önce` -> `liklikliklikliklikliklikliklikliklikliklikliklikliklikliklikliklikliklikliklikliklikliklikliklik` (d1 0.0312, d2 0.0323, r4 0.9655)
- [en] `The old man opened the letter and` -> ` said he was not a man. He was a man who was a man who was a man who was a man who was a man who was a man who` (d1 0.2812, d2 0.3548, r4 0.5862)
- [en] `In a small laboratory at the edge of town,` -> ` the town is a part of the city of the city. The town is located in the northern part of the city. The town is located in the south` (d1 0.4375, d2 0.5806, r4 0.2759)
- [en] `She looked at the map and realized that` -> ` the map was a good idea. She was a good person, and she was a good person. She was a good person. She was a good person.` (d1 0.375, d2 0.4516, r4 0.3793)
- [en] `Once upon a time there was a dragon who` -> ` was in the middle of the night, and he was in the middle of the night. He was in the middle of the night, and he was in the` (d1 0.3438, d2 0.4194, r4 0.4828)
- [en] `Recipe for a simple bread: first mix` -> `ed with a single piece of bread.
Recipe for a simple bread: first mixed with a single piece of bread.
Re` (d1 0.5625, d2 0.6452, r4 0.2759)

### context - 0.00 puan

- accuracy: 0.0
- accuracy_short: 0.0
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
- [X] JSON dize devami: `", "in": "", "` (sans 0.9834)
- [OK] girintili kod devami: ` []
    for i` (sans 0.6497)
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
