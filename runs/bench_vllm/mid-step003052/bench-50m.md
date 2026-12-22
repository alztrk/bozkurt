# Bozkurt 50M - vLLM benchmark raporu

- Model: `bozkurt-50m` (vLLM 0.35.0)
- Checkpoint: `/mnt/d/projects/bozkurt/checkpoints/bench_vllm/incoming/mid-step003052.safetensors`
- Kodlama: greedy (temperature=0), prompt_logprobs=1; yargic model: yok
- Tarih: 2026-12-22T02:33:06+0300
- **Toplam agirlikli puan: 48.4 / 100**

## Ozet

| Kategori | Puan | Sans | Agirlik | Agirlikli |
|---|---:|---:|---:|---:|
| language_modeling | 90.40 | 0.00 | 20 | 18.08 |
| grammar | 53.27 | 50.00 | 15 | 7.99 |
| knowledge | 36.00 | 25.00 | 15 | 5.40 |
| math | 20.00 | 25.00 | 10 | 2.00 |
| logic | 6.67 | 25.00 | 10 | 0.67 |
| code | 33.33 | 25.00 | 10 | 3.33 |
| generation | 30.08 | - | 10 | 3.01 |
| context | 83.33 | 25.00 | 5 | 4.17 |
| instruction_format | 75.00 | 70.19 | 5 | 3.75 |

## Kategori ayrintilari

### language_modeling - 90.40 puan

- mean_bpb: 2.1242
- bpb_mapping: 100 puan: <= 1.5 bpb, 0 puan: >= 8.0 bpb
- tr: bpb 2.9037 (ppl/token 8685.492, 494 token, 2226 bayt)
- en: bpb 1.3447 (ppl/token 43.381, 581 token, 2350 bayt)

### grammar - 53.27 puan

- accuracy: 0.5327
- correct: 57
- total: 107
- mean_margin: 0.1258
- median_margin: 0.0563
- ties_abs_lt_0.01: 0
- Modelin yanildigi 3 cift (en dusuk marj):
  - marj -2.450: dogru `O bir doktordur.` / bozuk `O bir doktorsun.`
  - marj -1.527: dogru `Onun arabası kırmızıdır.` / bozuk `Onun arabası kırmızısin.`
  - marj -1.448: dogru `Çocuklar parkta oynuyor.` / bozuk `Çocuklar parkta oynuyorsun.`
- Modelin dogru ayirdigi 3 cift (en yuksek marj):
  - marj +1.530: dogru `Biz şu anda okula gidiyoruz.` / bozuk `Biz şu anda okula gidiyor.`
  - marj +1.554: dogru `Ben dün arkadaşı gördüm.` / bozuk `Ben dün arkadaşı gördü.`
  - marj +1.951: dogru `Ben dün eve geldim.` / bozuk `Ben dün eve geldi.`

### knowledge - 36.00 puan

- accuracy: 0.36
- correct: 9
- total: 25

### math - 20.00 puan

- accuracy: 0.2
- correct: 4
- total: 20

### logic - 6.67 puan

- accuracy: 0.0667
- correct: 1
- total: 15

### code - 33.33 puan

- accuracy: 0.3333
- correct: 4
- total: 12
- top1_first_token: 0.3333
- top1_chance: 6.1e-05

### generation - 30.08 puan

- mean_distinct1: 0.2281
- mean_distinct2: 0.2774
- mean_repeat4: 0.6759
- note: Metrik dejenerasyonu olcer; rastgele metin de yuksek distinct alir.
- [tr] `Gece yarısı sokakta yürürken birdenbire` -> ` ayrıl ayrıl ayrıl ayrıl ayrıl ayrıl ayrıl ayrıl ayrıl ayrıl ayrıl ayrıl ayrıl ayrıl ayrıl ayrıl ayrıl ayrıl ayrıl ayrıl ayrıl ayrıl ayrıl ayrıl ayrıl ayrıl ayr` (d1 0.0312, d2 0.0323, r4 0.9655)
- [tr] `Küçük bir kasabada herkes birbirini tanırdı; ama` -> `ntı bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir` (d1 0.0938, d2 0.0968, r4 0.8966)
- [tr] `Öğretmen öğrencilerine şunu sordu:` -> `
Öğretmengügügügügügügügügügügügügügügügügügügügügügügügügügügü` (d1 0.1875, d2 0.1935, r4 0.7931)
- [tr] `Bir zamanlar çok yüksek bir dağın tepesinde` -> `ınarınarınarınarınarınarınarınarınarınarınarınarınarınarınarınarınarınarınarınarınarınarınarınarınarınarınarınarınarınarınarınar` (d1 0.0312, d2 0.0323, r4 0.9655)
- [tr] `Yemek tarifi: domates çorbası için önce` -> ` önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce` (d1 0.0312, d2 0.0323, r4 0.9655)
- [en] `The old man opened the letter and` -> ` the new man was a man of the same age. He was a man of the same age. He was a man of the same age. He was a` (d1 0.3125, d2 0.3871, r4 0.5862)
- [en] `In a small laboratory at the edge of town,` -> ` the researchers found that the particles in the brain were more likely to be involved in the development of the brain than the brain. They found that the brain` (d1 0.625, d2 0.8065, r4 0.0)
- [en] `She looked at the map and realized that` -> ` the map was not a map, but a map that was not a map. She looked at the map and realized that it was a map that was not a` (d1 0.4688, d2 0.6774, r4 0.1379)
- [en] `Once upon a time there was a dragon who` -> ` was a dragon who was a dragon who was a dragon who was a dragon who was a dragon who was a dragon who was a` (d1 0.1562, d2 0.1613, r4 0.8276)
- [en] `Recipe for a simple bread: first mix` -> ` the ingredients in a small bowl of a small bowl of a small bowl of a small bowl of a small bo` (d1 0.3438, d2 0.3548, r4 0.6207)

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
- [X] JSON dize devami: `123", "id": "` (sans 0.9834)
- [OK] girintili kod devami: ` a.join(a)
 ` (sans 0.6497)
- [OK] baslik sonrasi metin: ` İSTANBUL
Metin` (sans 0.9890)
- [OK] numarali liste devami: ` Çiçek
4. Çiçek
5.` (sans 0.9890)
- [OK] tirnakli alinti: `Let me tell you that the Turk` (sans 0.9895)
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
