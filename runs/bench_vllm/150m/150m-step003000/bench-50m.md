# Bozkurt 50M - vLLM benchmark raporu

- Model: `bozkurt-50m` (vLLM 0.35.0)
- Checkpoint: `checkpoints/bench_vllm/150m/incoming/150m-step003000.safetensors`
- Kodlama: greedy (temperature=0), prompt_logprobs=1; yargic model: yok
- Tarih: 2026-12-22T10:27:44+0300
- **Toplam agirlikli puan: 50.99 / 100**

## Ozet

| Kategori | Puan | Sans | Agirlik | Agirlikli |
|---|---:|---:|---:|---:|
| language_modeling | 99.16 | 0.00 | 20 | 19.83 |
| grammar | 72.90 | 50.00 | 15 | 10.94 |
| knowledge | 28.00 | 25.00 | 15 | 4.20 |
| math | 35.00 | 25.00 | 10 | 3.50 |
| logic | 20.00 | 25.00 | 10 | 2.00 |
| code | 16.67 | 25.00 | 10 | 1.67 |
| generation | 51.05 | - | 10 | 5.11 |
| context | 0.00 | 25.00 | 5 | 0.00 |
| instruction_format | 75.00 | 70.19 | 5 | 3.75 |

## Kategori ayrintilari

### language_modeling - 99.16 puan

- mean_bpb: 1.5548
- bpb_mapping: 100 puan: <= 1.5 bpb, 0 puan: >= 8.0 bpb
- tr: bpb 1.5022 (ppl/token 109.064, 494 token, 2226 bayt)
- en: bpb 1.6075 (ppl/token 90.623, 581 token, 2350 bayt)

### grammar - 72.90 puan

- accuracy: 0.729
- correct: 78
- total: 107
- mean_margin: 0.3842
- median_margin: 0.3411
- ties_abs_lt_0.01: 5
- Modelin yanildigi 3 cift (en dusuk marj):
  - marj -0.969: dogru `Biz dün kitabı okuduk.` / bozuk `Biz dün kitabı okudunuz.`
  - marj -0.950: dogru `Biz her gün mektup yazarız.` / bozuk `Biz her gün mektup yazarsınız.`
  - marj -0.747: dogru `Biz her akşam kitap okuruz.` / bozuk `Biz her akşam kitap okursunuz.`
- Modelin dogru ayirdigi 3 cift (en yuksek marj):
  - marj +1.791: dogru `Eve erken gidiyorum.` / bozuk `Eve erken gidiyirum.`
  - marj +1.814: dogru `Bahçeden eve girdim.` / bozuk `Bahçdan eve girdim.`
  - marj +2.053: dogru `Yarın erken kalkacağım.` / bozuk `Yarın erken kalkacağim.`

### knowledge - 28.00 puan

- accuracy: 0.28
- correct: 7
- total: 25

### math - 35.00 puan

- accuracy: 0.35
- correct: 7
- total: 20

### logic - 20.00 puan

- accuracy: 0.2
- correct: 3
- total: 15

### code - 16.67 puan

- accuracy: 0.1667
- correct: 2
- total: 12
- top1_first_token: 0.1667
- top1_chance: 6.1e-05

### generation - 51.05 puan

- mean_distinct1: 0.3469
- mean_distinct2: 0.4452
- mean_repeat4: 0.4241
- note: Metrik dejenerasyonu olcer; rastgele metin de yuksek distinct alir.
- [tr] `Gece yarısı sokakta yürürken birdenbire` -> ` bir evin bahçesinde bulunan bir evin bahçesinde bulunan bir evin bahçesinde bir evin bahçesinde bulunan bir evin bahçesinde bir evin bahç` (d1 0.1875, d2 0.2258, r4 0.6897)
- [tr] `Küçük bir kasabada herkes birbirini tanırdı; ama` -> ` bir şeyler yapmıyor, bir şeyler yapmıyor, bir şeyler yapmıyor, bir şeyler yapmıyor, bir şeyler yap` (d1 0.2188, d2 0.2258, r4 0.7586)
- [tr] `Öğretmen öğrencilerine şunu sordu:` -> `
"Yeni dönemde okulda okulda okulda okulda okulda okulda okulda okulda okulda okulda okulda okulda okul` (d1 0.2812, d2 0.2903, r4 0.6897)
- [tr] `Bir zamanlar çok yüksek bir dağın tepesinde` -> ` bulunan bir yerdir. Bu nedenle, bir yandan da bir diğeri de bu türden bir yerdir. Bu nedenle, bir yandan, bir yandan da bir diğeri` (d1 0.4688, d2 0.5806, r4 0.3103)
- [tr] `Yemek tarifi: domates çorbası için önce` -> `likle çorba çorbası ve çorba çorbası ile karıştırılır. Yemek tarifi için tıklayınız. Yemek tarifini` (d1 0.625, d2 0.7097, r4 0.1379)
- [en] `The old man opened the letter and` -> ` the first to the first of the first two years of the day of the day and the first time the first time the first time was to be the first time` (d1 0.3438, d2 0.5806, r4 0.1034)
- [en] `In a small laboratory at the edge of town,` -> ` the city was a small town in the town of the town. The city was a small town in the town of the town. The town was located in the` (d1 0.3438, d2 0.5484, r4 0.3448)
- [en] `She looked at the map and realized that` -> ` the first two lines were in the first place. The first two were the first two lines of the first two lines, and the first two lines were the first two` (d1 0.3438, d2 0.5161, r4 0.1724)
- [en] `Once upon a time there was a dragon who` -> ` had been killed by a man who was killed in a manner. He was killed in a man who was killed in the prison. He was killed in a` (d1 0.4375, d2 0.5484, r4 0.2759)
- [en] `Recipe for a simple bread: first mix` -> `ed with a new version of the new version of the new version of the new version of the new version of the new version of the new version of the new` (d1 0.2188, d2 0.2258, r4 0.7586)

### context - 0.00 puan

- accuracy: 0.0
- accuracy_short: 0.0
- accuracy_long: 0.0
- needle: Gizli kod: 4718. Gizli şehir: Kars.

### instruction_format - 75.00 puan

- passed: 6
- total: 8
- note: Base model: yumusak degerlendirme; kontrol regex'leri heuristiktir.
- [OK] sayi ile baslama: ` 1
Soru: 2*` (sans 0.0256)
- [OK] liste maddesi devami: `
-
-
-
-` (sans 0.9890)
- [OK] JSON dize devami: `2019-06-06-06` (sans 0.9834)
- [X] girintili kod devami: `:
      ` (sans 0.6497)
- [OK] baslik sonrasi metin: ` İBBUL
Son Da` (sans 0.9890)
- [OK] numarali liste devami: `3.3.3.3.3.3.3.3.` (sans 0.9890)
- [OK] tirnakli alinti: `Kendimizle ilgili bir şey` (sans 0.9895)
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
