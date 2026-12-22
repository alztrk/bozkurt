# Bozkurt 50M - vLLM benchmark raporu

- Model: `bozkurt-50m` (vLLM 0.35.0)
- Checkpoint: `/mnt/d/projects/bozkurt/checkpoints/bench_vllm/incoming/mid-step002000.safetensors`
- Kodlama: greedy (temperature=0), prompt_logprobs=1; yargic model: yok
- Tarih: 2026-12-22T02:30:43+0300
- **Toplam agirlikli puan: 47.76 / 100**

## Ozet

| Kategori | Puan | Sans | Agirlik | Agirlikli |
|---|---:|---:|---:|---:|
| language_modeling | 90.28 | 0.00 | 20 | 18.06 |
| grammar | 54.21 | 50.00 | 15 | 8.13 |
| knowledge | 32.00 | 25.00 | 15 | 4.80 |
| math | 15.00 | 25.00 | 10 | 1.50 |
| logic | 13.33 | 25.00 | 10 | 1.33 |
| code | 33.33 | 25.00 | 10 | 3.33 |
| generation | 26.89 | - | 10 | 2.69 |
| context | 83.33 | 25.00 | 5 | 4.17 |
| instruction_format | 75.00 | 70.19 | 5 | 3.75 |

## Kategori ayrintilari

### language_modeling - 90.28 puan

- mean_bpb: 2.1319
- bpb_mapping: 100 puan: <= 1.5 bpb, 0 puan: >= 8.0 bpb
- tr: bpb 2.9216 (ppl/token 9185.211, 494 token, 2226 bayt)
- en: bpb 1.3423 (ppl/token 43.085, 581 token, 2350 bayt)

### grammar - 54.21 puan

- accuracy: 0.5421
- correct: 58
- total: 107
- mean_margin: 0.1202
- median_margin: 0.0225
- ties_abs_lt_0.01: 5
- Modelin yanildigi 3 cift (en dusuk marj):
  - marj -2.577: dogru `O bir doktordur.` / bozuk `O bir doktorsun.`
  - marj -1.656: dogru `Onun arabası kırmızıdır.` / bozuk `Onun arabası kırmızısin.`
  - marj -1.577: dogru `Çocuklar parkta oynuyor.` / bozuk `Çocuklar parkta oynuyorsun.`
- Modelin dogru ayirdigi 3 cift (en yuksek marj):
  - marj +1.516: dogru `Biz şu anda eve geliyoruz.` / bozuk `Biz şu anda eve geliyor.`
  - marj +1.547: dogru `Biz şu anda okula gidiyoruz.` / bozuk `Biz şu anda okula gidiyor.`
  - marj +1.923: dogru `Ben dün eve geldim.` / bozuk `Ben dün eve geldi.`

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

### code - 33.33 puan

- accuracy: 0.3333
- correct: 4
- total: 12
- top1_first_token: 0.3333
- top1_chance: 6.1e-05

### generation - 26.89 puan

- mean_distinct1: 0.2187
- mean_distinct2: 0.2516
- mean_repeat4: 0.7138
- note: Metrik dejenerasyonu olcer; rastgele metin de yuksek distinct alir.
- [tr] `Gece yarısı sokakta yürürken birdenbire` -> ` it? it? it? it? it? it? it? it? it? it? it? it? it? it? it? it? it? it? it? it? it? it? it? it? it????????` (d1 0.0625, d2 0.0968, r4 0.8276)
- [tr] `Küçük bir kasabada herkes birbirini tanırdı; ama` -> `ntııııııııııııııııııııııııııııııı` (d1 0.0625, d2 0.0645, r4 0.931)
- [tr] `Öğretmen öğrencilerine şunu sordu:` -> ` Ş Ş Ş Ş Ş Ş Ş Ş Ş Ş Ş Ş Ş Ş Ş Ş Ş Ş Ş Ş Ş Ş Ş Ş Ş Ş Ş Ş Ş Ş Ş Ş` (d1 0.0312, d2 0.0323, r4 0.9655)
- [tr] `Bir zamanlar çok yüksek bir dağın tepesinde` -> `ınarınarınarınarınarınarınarınarınarınarınarınarınarınarınarınarınarınarınarınarınarınarınarınarınarınarınarınarınarınarınarınar` (d1 0.0312, d2 0.0323, r4 0.9655)
- [tr] `Yemek tarifi: domates çorbası için önce` -> ` sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud` (d1 0.0312, d2 0.0323, r4 0.9655)
- [en] `The old man opened the letter and` -> ` the old man was a man of the same age. He was a man of the same age. He was a man of the same age. He was a` (d1 0.3125, d2 0.3871, r4 0.5862)
- [en] `In a small laboratory at the edge of town,` -> ` the researchers found that the participants were more likely to be able to walk, walk, or walk. The researchers found that the participants` (d1 0.5938, d2 0.7419, r4 0.1724)
- [en] `She looked at the map and realized that` -> ` the map was not a good idea, and she was not a good idea. She was not a good idea, and she was not a good idea. She` (d1 0.375, d2 0.4194, r4 0.4828)
- [en] `Once upon a time there was a dragon who` -> ` was a dragon who was a dragon who was a dragon who was a dragon who was a dragon who was a dragon who was a` (d1 0.1562, d2 0.1613, r4 0.8276)
- [en] `Recipe for a simple bread: first mix` -> ` the ingredients in a small bottle of wine and then mix them with the ingredients in a small bottle of wine and then mix` (d1 0.5312, d2 0.5484, r4 0.4138)

### context - 83.33 puan

- accuracy: 0.8333
- accuracy_short: 1.0
- accuracy_long: 0.6667
- needle: Gizli kod: 4718. Gizli şehir: Kars.

### instruction_format - 75.00 puan

- passed: 6
- total: 8
- note: Base model: yumusak degerlendirme; kontrol regex'leri heuristiktir.
- [OK] sayi ile baslama: ` 2 + 2 + 2 + 2 +` (sans 0.0256)
- [OK] liste maddesi devami: ` elma
- elma
-` (sans 0.9890)
- [X] JSON dize devami: `123", "version":` (sans 0.9834)
- [OK] girintili kod devami: ` []
    for i` (sans 0.6497)
- [OK] baslik sonrasi metin: ` Ş Ş Ş Ş Ş Ş Ş Ş` (sans 0.9890)
- [OK] numarali liste devami: ` зада
3. ` (sans 0.9890)
- [OK] tirnakli alinti: `Let’s start with the first` (sans 0.9895)
- [X] EVET/HAYIR bicimi: ` Gök Gök Gök Gök Gök Gök Gök Gök` (sans 0.0000)

## Sinirlamalar

- 50M parametre / 1B token: bilgi, matematik ve mantik problarinda
  sansa yakin sonuclar beklenir; tablo bunu oldugu gibi yansitir.
- Uretim kalitesi metrikleri (distinct-n, repeat-4) dejenerasyonu olcer,
  akiciligi degil; rastgele metin de yuksek distinct alir.
- Yargic LLM kullanilmadi: 50M base modelin uretimi gurultulu, yargic karari
  deterministik degil ve kosular arasi degisir. Tum puanlar kural tabanlidir.
- vLLM cekirdekleri ile referans PyTorch arasinda ~1e-3 nat/token duzeyinde
  sayisal fark vardir (fp32 agirliklarda bile); marji kucuk ciftler etkilenebilir.
