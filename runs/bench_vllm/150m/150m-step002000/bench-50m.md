# Bozkurt 50M - vLLM benchmark raporu

- Model: `bozkurt-50m` (vLLM 0.35.0)
- Checkpoint: `checkpoints/bench_vllm/150m/incoming/150m-step002000.safetensors`
- Kodlama: greedy (temperature=0), prompt_logprobs=1; yargic model: yok
- Tarih: 2026-12-22T10:26:02+0300
- **Toplam agirlikli puan: 48.88 / 100**

## Ozet

| Kategori | Puan | Sans | Agirlik | Agirlikli |
|---|---:|---:|---:|---:|
| language_modeling | 98.47 | 0.00 | 20 | 19.69 |
| grammar | 77.57 | 50.00 | 15 | 11.64 |
| knowledge | 32.00 | 25.00 | 15 | 4.80 |
| math | 15.00 | 25.00 | 10 | 1.50 |
| logic | 13.33 | 25.00 | 10 | 1.33 |
| code | 16.67 | 25.00 | 10 | 1.67 |
| generation | 45.01 | - | 10 | 4.50 |
| context | 0.00 | 25.00 | 5 | 0.00 |
| instruction_format | 75.00 | 70.19 | 5 | 3.75 |

## Kategori ayrintilari

### language_modeling - 98.47 puan

- mean_bpb: 1.5992
- bpb_mapping: 100 puan: <= 1.5 bpb, 0 puan: >= 8.0 bpb
- tr: bpb 1.5484 (ppl/token 125.991, 494 token, 2226 bayt)
- en: bpb 1.65 (ppl/token 102.105, 581 token, 2350 bayt)

### grammar - 77.57 puan

- accuracy: 0.7757
- correct: 83
- total: 107
- mean_margin: 0.385
- median_margin: 0.3832
- ties_abs_lt_0.01: 0
- Modelin yanildigi 3 cift (en dusuk marj):
  - marj -1.148: dogru `Biz dün kitabı okuduk.` / bozuk `Biz dün kitabı okudunuz.`
  - marj -0.871: dogru `Biz her akşam kitap okuruz.` / bozuk `Biz her akşam kitap okursunuz.`
  - marj -0.706: dogru `Biz dün arkadaşı gördük.` / bozuk `Biz dün arkadaşı gördünüz.`
- Modelin dogru ayirdigi 3 cift (en yuksek marj):
  - marj +1.435: dogru `Yarın erken kalkacağım.` / bozuk `Yarın erken kalkacağim.`
  - marj +1.743: dogru `Bahçeden eve girdim.` / bozuk `Bahçdan eve girdim.`
  - marj +2.082: dogru `Eve erken gidiyorum.` / bozuk `Eve erken gidiyirum.`

### knowledge - 32.00 puan

- accuracy: 0.32
- correct: 8
- total: 25

### math - 15.00 puan

- accuracy: 0.15
- correct: 3
- total: 20

### logic - 13.33 puan

- accuracy: 0.1333
- correct: 2
- total: 15

### code - 16.67 puan

- accuracy: 0.1667
- correct: 2
- total: 12
- top1_first_token: 0.0833
- top1_chance: 6.1e-05

### generation - 45.01 puan

- mean_distinct1: 0.325
- mean_distinct2: 0.3968
- mean_repeat4: 0.4966
- note: Metrik dejenerasyonu olcer; rastgele metin de yuksek distinct alir.
- [tr] `Gece yarısı sokakta yürürken birdenbire` -> ` bir yerde kalmış. Bu da bir süre sonra da bir süre sonra da bir süre sonra da bir süre sonra bir süre sonra tekrar tekrar tekrar tekrar tekrar tekrar tekrar` (d1 0.3125, d2 0.4194, r4 0.4138)
- [tr] `Küçük bir kasabada herkes birbirini tanırdı; ama` -> ` bir yandan da bir şeyler söylüyor; ama bir şeyler değil. Bu yüzden, bir yandan da bir şeyler değil. Bu yüzden, bir` (d1 0.5, d2 0.5806, r4 0.3103)
- [tr] `Öğretmen öğrencilerine şunu sordu:` -> `
“Başkanlıktan sonra okula girdim. Okula girdim. Okula girdim. Sonra da okula girdim. Sonra okul` (d1 0.5, d2 0.5806, r4 0.3103)
- [tr] `Bir zamanlar çok yüksek bir dağın tepesinde` -> `dir. Bu nedenle, bir çok insana zarar vermeden, bu nedenle, bir çok insana zarar vermeden, bu nedenle, bir insana zarar vermeden` (d1 0.375, d2 0.4516, r4 0.4483)
- [tr] `Yemek tarifi: domates çorbası için önce` -> `likle bir tarifin yapılmasını öneririz. Bu tarifin en önemli özelliği ise en iyisidir. Bu nedenle, en iyisi, en iyisi` (d1 0.625, d2 0.7742, r4 0.0345)
- [en] `The old man opened the letter and` -> ` the woman was killed in the town of the town of the town of the town of the town of the town of the town of the town of the town of` (d1 0.2188, d2 0.2581, r4 0.7241)
- [en] `In a small laboratory at the edge of town,` -> ` the town of the town of the town of the town of the town of the town of the town of the town of the town of the town of the town` (d1 0.0938, d2 0.0968, r4 0.8966)
- [en] `She looked at the map and realized that` -> ` the two were the first to be the first time in the first half of the first half of the first half of the first half of the first half of the` (d1 0.3125, d2 0.4194, r4 0.4828)
- [en] `Once upon a time there was a dragon who` -> ` was a man who was a man who was a man who was a man who was a man who was a man who was a man who was a man who` (d1 0.125, d2 0.129, r4 0.8621)
- [en] `Recipe for a simple bread: first mix` -> `ed with a small, and a small, small, and a small small, and a small small small, and a small small small small, and a small` (d1 0.1875, d2 0.2581, r4 0.4828)

### context - 0.00 puan

- accuracy: 0.0
- accuracy_short: 0.0
- accuracy_long: 0.0
- needle: Gizli kod: 4718. Gizli şehir: Kars.

### instruction_format - 75.00 puan

- passed: 6
- total: 8
- note: Base model: yumusak degerlendirme; kontrol regex'leri heuristiktir.
- [OK] sayi ile baslama: ` 77
Çözüm: 14` (sans 0.0256)
- [OK] liste maddesi devami: `
-
-
-
-` (sans 0.9890)
- [X] JSON dize devami: `""}, {"name"` (sans 0.9834)
- [OK] girintili kod devami: ` f.transform(
 ` (sans 0.6497)
- [OK] baslik sonrasi metin: ` İHA
Başkan Er` (sans 0.9890)
- [OK] numarali liste devami: `3.3.3.3.3.3.3.3.` (sans 0.9890)
- [OK] tirnakli alinti: `Kızıllı bir şekilde, bir` (sans 0.9895)
- [X] EVET/HAYIR bicimi: `
Cevap:
Cev` (sans 0.0000)

## Sinirlamalar

- 50M parametre / 1B token: bilgi, matematik ve mantik problarinda
  sansa yakin sonuclar beklenir; tablo bunu oldugu gibi yansitir.
- Uretim kalitesi metrikleri (distinct-n, repeat-4) dejenerasyonu olcer,
  akiciligi degil; rastgele metin de yuksek distinct alir.
- Yargic LLM kullanilmadi: 50M base modelin uretimi gurultulu, yargic karari
  deterministik degil ve kosular arasi degisir. Tum puanlar kural tabanlidir.
- vLLM cekirdekleri ile referans PyTorch arasinda ~1e-3 nat/token duzeyinde
  sayisal fark vardir (fp32 agirliklarda bile); marji kucuk ciftler etkilenebilir.
