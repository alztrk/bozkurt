# Bozkurt 50M - vLLM benchmark raporu

- Model: `bozkurt-50m` (vLLM 0.35.0)
- Checkpoint: `checkpoints/bench_vllm/150m/incoming/150m-step016000.safetensors`
- Kodlama: greedy (temperature=0), prompt_logprobs=1; yargic model: yok
- Tarih: 2026-12-22T18:47:33+0300
- **Toplam agirlikli puan: 55.84 / 100**

## Ozet

| Kategori | Puan | Sans | Agirlik | Agirlikli |
|---|---:|---:|---:|---:|
| language_modeling | 100.00 | 0.00 | 20 | 20.00 |
| grammar | 83.18 | 50.00 | 15 | 12.48 |
| knowledge | 32.00 | 25.00 | 15 | 4.80 |
| math | 10.00 | 25.00 | 10 | 1.00 |
| logic | 20.00 | 25.00 | 10 | 2.00 |
| code | 50.00 | 25.00 | 10 | 5.00 |
| generation | 43.12 | - | 10 | 4.31 |
| context | 50.00 | 25.00 | 5 | 2.50 |
| instruction_format | 75.00 | 70.19 | 5 | 3.75 |

## Kategori ayrintilari

### language_modeling - 100.00 puan

- mean_bpb: 1.3831
- bpb_mapping: 100 puan: <= 1.5 bpb, 0 puan: >= 8.0 bpb
- tr: bpb 1.3384 (ppl/token 65.392, 494 token, 2226 bayt)
- en: bpb 1.4279 (ppl/token 54.773, 581 token, 2350 bayt)

### grammar - 83.18 puan

- accuracy: 0.8318
- correct: 89
- total: 107
- mean_margin: 0.5469
- median_margin: 0.53
- ties_abs_lt_0.01: 0
- Modelin yanildigi 3 cift (en dusuk marj):
  - marj -0.850: dogru `Biz dün arkadaşı gördük.` / bozuk `Biz dün arkadaşı gördünüz.`
  - marj -0.690: dogru `Biz her sabah erken geliriz.` / bozuk `Biz her sabah erken gelirsiniz.`
  - marj -0.657: dogru `Biz dün kitabı okuduk.` / bozuk `Biz dün kitabı okudunuz.`
- Modelin dogru ayirdigi 3 cift (en yuksek marj):
  - marj +1.831: dogru `Bahçeden eve girdim.` / bozuk `Bahçdan eve girdim.`
  - marj +2.082: dogru `Ben dün arkadaşı gördüm.` / bozuk `Ben dün arkadaşı gördü.`
  - marj +2.321: dogru `Okula mı gidiyorsun?` / bozuk `Okulamı gidiyorsun?`

### knowledge - 32.00 puan

- accuracy: 0.32
- correct: 8
- total: 25

### math - 10.00 puan

- accuracy: 0.1
- correct: 2
- total: 20

### logic - 20.00 puan

- accuracy: 0.2
- correct: 3
- total: 15

### code - 50.00 puan

- accuracy: 0.5
- correct: 6
- total: 12
- top1_first_token: 0.1667
- top1_chance: 6.1e-05

### generation - 43.12 puan

- mean_distinct1: 0.3375
- mean_distinct2: 0.3935
- mean_repeat4: 0.531
- note: Metrik dejenerasyonu olcer; rastgele metin de yuksek distinct alir.
- [tr] `Gece yarısı sokakta yürürken birdenbire` -> ` bire bire bire bire bire bire bire bire bire bire bire bire bire bire bire bire` (d1 0.0625, d2 0.0645, r4 0.931)
- [tr] `Küçük bir kasabada herkes birbirini tanırdı; ama` -> ` aynı zamanda bir kasabada da bir kasabada da bir kasabada da bir kasabada da bir kasabada da bir kasabada da bir kasabada da bir kasab` (d1 0.1875, d2 0.1935, r4 0.7931)
- [tr] `Öğretmen öğrencilerine şunu sordu:` -> `
"Annemizin de bu konudaki görüşlerini sorgulamaları gerekiyor. Biz de bu konudaki görüşlerini sorgulamaları gerek` (d1 0.625, d2 0.6774, r4 0.2759)
- [tr] `Bir zamanlar çok yüksek bir dağın tepesinde` -> ` yer alan bir dağda bir dağda bir dağda bir dağda bir dağda bir dağda bir dağda bir dağda bir dağda bir dağda` (d1 0.1562, d2 0.1613, r4 0.8276)
- [tr] `Yemek tarifi: domates çorbası için önce` -> `likle domates çorbası için bir yemek kaşığı zeytinyağı ile karıştırın. Ardından domates çorbası için bir yemek kaşığı` (d1 0.625, d2 0.6774, r4 0.2759)
- [en] `The old man opened the letter and` -> ` said he was not surprised when he was asked to leave the house. He said he was surprised when he was asked to leave the house. He said he was` (d1 0.4062, d2 0.4839, r4 0.3793)
- [en] `In a small laboratory at the edge of town,` -> ` the building was built in the middle of the building. The building was built in the middle of the building, and the building was built in the middle of the` (d1 0.3438, d2 0.4516, r4 0.4138)
- [en] `She looked at the map and realized that` -> ` the map was not a good idea. She was a good idea, but she was a good idea. She was a good idea, and she was a good` (d1 0.4062, d2 0.5161, r4 0.3103)
- [en] `Once upon a time there was a dragon who` -> ` had been in the forest for a few years and had been in the forest for a few years and had been in the forest for a few years` (d1 0.3125, d2 0.3548, r4 0.6207)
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
- [OK] sayi ile baslama: ` 2
Çözüm: 2+` (sans 0.0256)
- [OK] liste maddesi devami: ` armut
- armut
-` (sans 0.9890)
- [X] JSON dize devami: `""""""""` (sans 0.9834)
- [OK] girintili kod devami: ` b
    return b
` (sans 0.6497)
- [OK] baslik sonrasi metin: `
"Başlık: İST` (sans 0.9890)
- [OK] numarali liste devami: ` 2. 2. 2. 2. 2. 2. 2. 2.` (sans 0.9890)
- [OK] tirnakli alinti: `Kazan”
Alınt` (sans 0.9895)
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
