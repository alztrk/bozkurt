# Bozkurt 50M - vLLM benchmark raporu

- Model: `bozkurt-50m` (vLLM 0.35.0)
- Checkpoint: `/mnt/d/projects/bozkurt/checkpoints/bench_vllm/incoming/mid-step015000.safetensors`
- Kodlama: greedy (temperature=0), prompt_logprobs=1; yargic model: yok
- Tarih: 2026-12-22T02:36:47+0300
- **Toplam agirlikli puan: 52.1 / 100**

## Ozet

| Kategori | Puan | Sans | Agirlik | Agirlikli |
|---|---:|---:|---:|---:|
| language_modeling | 91.53 | 0.00 | 20 | 18.31 |
| grammar | 53.27 | 50.00 | 15 | 7.99 |
| knowledge | 40.00 | 25.00 | 15 | 6.00 |
| math | 35.00 | 25.00 | 10 | 3.50 |
| logic | 13.33 | 25.00 | 10 | 1.33 |
| code | 41.67 | 25.00 | 10 | 4.17 |
| generation | 28.89 | - | 10 | 2.89 |
| context | 83.33 | 25.00 | 5 | 4.17 |
| instruction_format | 75.00 | 70.19 | 5 | 3.75 |

## Kategori ayrintilari

### language_modeling - 91.53 puan

- mean_bpb: 2.0508
- bpb_mapping: 100 puan: <= 1.5 bpb, 0 puan: >= 8.0 bpb
- tr: bpb 2.7767 (ppl/token 5840.672, 494 token, 2226 bayt)
- en: bpb 1.3249 (ppl/token 41.043, 581 token, 2350 bayt)

### grammar - 53.27 puan

- accuracy: 0.5327
- correct: 57
- total: 107
- mean_margin: 0.1032
- median_margin: 0.0944
- ties_abs_lt_0.01: 1
- Modelin yanildigi 3 cift (en dusuk marj):
  - marj -2.161: dogru `O bir doktordur.` / bozuk `O bir doktorsun.`
  - marj -1.518: dogru `Onun arabası kırmızıdır.` / bozuk `Onun arabası kırmızısin.`
  - marj -1.483: dogru `Çocuklar parkta oynuyor.` / bozuk `Çocuklar parkta oynuyorsun.`
- Modelin dogru ayirdigi 3 cift (en yuksek marj):
  - marj +1.388: dogru `Yarın erken kalkacağım.` / bozuk `Yarın erken kalkacağim.`
  - marj +1.389: dogru `Biz şu anda okula gidiyoruz.` / bozuk `Biz şu anda okula gidiyor.`
  - marj +1.633: dogru `Ben dün arkadaşı gördüm.` / bozuk `Ben dün arkadaşı gördü.`

### knowledge - 40.00 puan

- accuracy: 0.4
- correct: 10
- total: 25

### math - 35.00 puan

- accuracy: 0.35
- correct: 7
- total: 20

### logic - 13.33 puan

- accuracy: 0.1333
- correct: 2
- total: 15

### code - 41.67 puan

- accuracy: 0.4167
- correct: 5
- total: 12
- top1_first_token: 0.25
- top1_chance: 6.1e-05

### generation - 28.89 puan

- mean_distinct1: 0.225
- mean_distinct2: 0.271
- mean_repeat4: 0.6931
- note: Metrik dejenerasyonu olcer; rastgele metin de yuksek distinct alir.
- [tr] `Gece yarısı sokakta yürürken birdenbire` -> ` ihtiyacıacıacıacıacıacıacıacıacıacıacıacıacıacıacıacıacıacıacıacıacıacıacıacıacıacıacıacıacıacıacı` (d1 0.0625, d2 0.0645, r4 0.931)
- [tr] `Küçük bir kasabada herkes birbirini tanırdı; ama` -> `nte renk renk renk renk renk renk renk renk renk renk renk renk renk renk renk renk renk renk renk renk renk renk renk renk renk renk renk renk renk renk` (d1 0.0938, d2 0.0968, r4 0.8966)
- [tr] `Öğretmen öğrencilerine şunu sordu:` -> `
Öğretmenülülülülülülülülülülülülülülülülülülülülülülülülülülül` (d1 0.1875, d2 0.1935, r4 0.7931)
- [tr] `Bir zamanlar çok yüksek bir dağın tepesinde` -> ` bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir` (d1 0.0312, d2 0.0323, r4 0.9655)
- [tr] `Yemek tarifi: domates çorbası için önce` -> ` önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce` (d1 0.0312, d2 0.0323, r4 0.9655)
- [en] `The old man opened the letter and` -> ` the new man was a man of the same age. He was a man of the same age. He was a man of the same age. He was a` (d1 0.3125, d2 0.3871, r4 0.5862)
- [en] `In a small laboratory at the edge of town,` -> ` the researchers found that the particles were not particularly large, but were not particularly large. The researchers found that the particles were` (d1 0.5, d2 0.6129, r4 0.2759)
- [en] `She looked at the map and realized that` -> ` the map was not a map. She looked at the map and realized that the map was not a map. She looked at the map and realized that the map` (d1 0.375, d2 0.4516, r4 0.4828)
- [en] `Once upon a time there was a dragon who` -> ` was a dragon who was a dragon who was a dragon who was a dragon who was a dragon who was a dragon who was a` (d1 0.1562, d2 0.1613, r4 0.8276)
- [en] `Recipe for a simple bread: first mix` -> ` the bread with a small amount of water and then mix it with the mixture. Then mix it with the mixture and mix it with the mixture` (d1 0.5, d2 0.6774, r4 0.2069)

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
- [X] JSON dize devami: `{": "{": "` (sans 0.9834)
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
