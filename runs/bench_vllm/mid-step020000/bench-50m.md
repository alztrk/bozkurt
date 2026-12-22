# Bozkurt 50M - vLLM benchmark raporu

- Model: `bozkurt-50m` (vLLM 0.35.0)
- Checkpoint: `/mnt/d/projects/bozkurt/checkpoints/bench_vllm/incoming/mid-step020000.safetensors`
- Kodlama: greedy (temperature=0), prompt_logprobs=1; yargic model: yok
- Tarih: 2026-12-22T02:46:01+0300
- **Toplam agirlikli puan: 50.93 / 100**

## Ozet

| Kategori | Puan | Sans | Agirlik | Agirlikli |
|---|---:|---:|---:|---:|
| language_modeling | 91.79 | 0.00 | 20 | 18.36 |
| grammar | 52.34 | 50.00 | 15 | 7.85 |
| knowledge | 40.00 | 25.00 | 15 | 6.00 |
| math | 25.00 | 25.00 | 10 | 2.50 |
| logic | 13.33 | 25.00 | 10 | 1.33 |
| code | 41.67 | 25.00 | 10 | 4.17 |
| generation | 28.05 | - | 10 | 2.81 |
| context | 83.33 | 25.00 | 5 | 4.17 |
| instruction_format | 75.00 | 70.19 | 5 | 3.75 |

## Kategori ayrintilari

### language_modeling - 91.79 puan

- mean_bpb: 2.0336
- bpb_mapping: 100 puan: <= 1.5 bpb, 0 puan: >= 8.0 bpb
- tr: bpb 2.7493 (ppl/token 5361.934, 494 token, 2226 bayt)
- en: bpb 1.3179 (ppl/token 40.241, 581 token, 2350 bayt)

### grammar - 52.34 puan

- accuracy: 0.5234
- correct: 56
- total: 107
- mean_margin: 0.1125
- median_margin: 0.0488
- ties_abs_lt_0.01: 2
- Modelin yanildigi 3 cift (en dusuk marj):
  - marj -2.020: dogru `O bir doktordur.` / bozuk `O bir doktorsun.`
  - marj -1.776: dogru `Çocuklar parkta oynuyor.` / bozuk `Çocuklar parkta oynuyorsun.`
  - marj -1.508: dogru `Onun arabası kırmızıdır.` / bozuk `Onun arabası kırmızısin.`
- Modelin dogru ayirdigi 3 cift (en yuksek marj):
  - marj +1.483: dogru `Biz şu anda eve geliyoruz.` / bozuk `Biz şu anda eve geliyor.`
  - marj +1.497: dogru `Biz şu anda okula gidiyoruz.` / bozuk `Biz şu anda okula gidiyor.`
  - marj +1.575: dogru `Ben dün eve geldim.` / bozuk `Ben dün eve geldi.`

### knowledge - 40.00 puan

- accuracy: 0.4
- correct: 10
- total: 25

### math - 25.00 puan

- accuracy: 0.25
- correct: 5
- total: 20

### logic - 13.33 puan

- accuracy: 0.1333
- correct: 2
- total: 15

### code - 41.67 puan

- accuracy: 0.4167
- correct: 5
- total: 12
- top1_first_token: 0.3333
- top1_chance: 6.1e-05

### generation - 28.05 puan

- mean_distinct1: 0.2219
- mean_distinct2: 0.2645
- mean_repeat4: 0.7035
- note: Metrik dejenerasyonu olcer; rastgele metin de yuksek distinct alir.
- [tr] `Gece yarısı sokakta yürürken birdenbire` -> ` ağ ağ ağ ağ ağ ağ ağ ağ ağ ağ ağ ağ ağ ağ ağ ağ ağ ağ ağ ağ ağ ağ ağ ağ ağ ağ ağ ağ ağ ağ ağ ağ` (d1 0.0312, d2 0.0323, r4 0.9655)
- [tr] `Küçük bir kasabada herkes birbirini tanırdı; ama` -> `nte mekiʻiʻiʻiʻiʻiʻiʻiʻiʻi` (d1 0.1875, d2 0.1935, r4 0.7931)
- [tr] `Öğretmen öğrencilerine şunu sordu:` -> `
Öğretmen Şen Şen Şen Şen Şen Şen Şen Şen Şen Şen Şen Şen Şen Şen Şen Şen Şen Şen Şen Şen Şen Şen Şen Şen Şen Şen Şen` (d1 0.1875, d2 0.1935, r4 0.7931)
- [tr] `Bir zamanlar çok yüksek bir dağın tepesinde` -> ` bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir` (d1 0.0312, d2 0.0323, r4 0.9655)
- [tr] `Yemek tarifi: domates çorbası için önce` -> ` önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce` (d1 0.0312, d2 0.0323, r4 0.9655)
- [en] `The old man opened the letter and` -> ` the new man was a man of the heart. He was a man of the heart. He was a man of the heart. He was a man of the` (d1 0.2812, d2 0.3548, r4 0.6207)
- [en] `In a small laboratory at the edge of town,` -> ` the researchers found that the particles were not only the same, but also the same. The researchers found that the particles were also the same.` (d1 0.5, d2 0.6452, r4 0.2069)
- [en] `She looked at the map and realized that` -> ` the map was not a good idea. She looked at the map and realized that the map was not a good idea. She looked at the map and realized that` (d1 0.4375, d2 0.4839, r4 0.4483)
- [en] `Once upon a time there was a dragon who` -> ` was a dragon who was a dragon who was a dragon who was a dragon who was a dragon who was a dragon who was a` (d1 0.1562, d2 0.1613, r4 0.8276)
- [en] `Recipe for a simple bread: first mix` -> ` the bread with a mix of the two. Then mix the mixture into a mix of the two. Then mix the mixture into a mix of the` (d1 0.375, d2 0.5161, r4 0.4483)

### context - 83.33 puan

- accuracy: 0.8333
- accuracy_short: 1.0
- accuracy_long: 0.6667
- needle: Gizli kod: 4718. Gizli şehir: Kars.

### instruction_format - 75.00 puan

- passed: 6
- total: 8
- note: Base model: yumusak degerlendirme; kontrol regex'leri heuristiktir.
- [OK] sayi ile baslama: ` 2 + 2 
Cevap` (sans 0.0256)
- [OK] liste maddesi devami: ` elma
- elma
-` (sans 0.9890)
- [X] JSON dize devami: `{}"}
JSON` (sans 0.9834)
- [OK] girintili kod devami: ` b
def topla(a, b` (sans 0.6497)
- [OK] baslik sonrasi metin: ` İSTANBUL
Metin` (sans 0.9890)
- [OK] numarali liste devami: ` Orta
4. Orta
5. Orta
` (sans 0.9890)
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
