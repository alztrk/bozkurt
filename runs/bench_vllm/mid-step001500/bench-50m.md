# Bozkurt 50M - vLLM benchmark raporu

- Model: `bozkurt-50m` (vLLM 0.35.0)
- Checkpoint: `/mnt/d/projects/bozkurt/checkpoints/bench_vllm/incoming/mid-step001500.safetensors`
- Kodlama: greedy (temperature=0), prompt_logprobs=1; yargic model: yok
- Tarih: 2026-12-22T02:29:32+0300
- **Toplam agirlikli puan: 47.8 / 100**

## Ozet

| Kategori | Puan | Sans | Agirlik | Agirlikli |
|---|---:|---:|---:|---:|
| language_modeling | 90.22 | 0.00 | 20 | 18.04 |
| grammar | 51.40 | 50.00 | 15 | 7.71 |
| knowledge | 28.00 | 25.00 | 15 | 4.20 |
| math | 20.00 | 25.00 | 10 | 2.00 |
| logic | 13.33 | 25.00 | 10 | 1.33 |
| code | 33.33 | 25.00 | 10 | 3.33 |
| generation | 32.60 | - | 10 | 3.26 |
| context | 83.33 | 25.00 | 5 | 4.17 |
| instruction_format | 75.00 | 70.19 | 5 | 3.75 |

## Kategori ayrintilari

### language_modeling - 90.22 puan

- mean_bpb: 2.1356
- bpb_mapping: 100 puan: <= 1.5 bpb, 0 puan: >= 8.0 bpb
- tr: bpb 2.925 (ppl/token 9282.213, 494 token, 2226 bayt)
- en: bpb 1.3462 (ppl/token 43.559, 581 token, 2350 bayt)

### grammar - 51.40 puan

- accuracy: 0.514
- correct: 55
- total: 107
- mean_margin: 0.1129
- median_margin: 0.007
- ties_abs_lt_0.01: 3
- Modelin yanildigi 3 cift (en dusuk marj):
  - marj -2.557: dogru `O bir doktordur.` / bozuk `O bir doktorsun.`
  - marj -1.635: dogru `Onun arabası kırmızıdır.` / bozuk `Onun arabası kırmızısin.`
  - marj -1.563: dogru `Çocuklar parkta oynuyor.` / bozuk `Çocuklar parkta oynuyorsun.`
- Modelin dogru ayirdigi 3 cift (en yuksek marj):
  - marj +1.488: dogru `Biz şu anda eve geliyoruz.` / bozuk `Biz şu anda eve geliyor.`
  - marj +1.497: dogru `Biz şu anda okula gidiyoruz.` / bozuk `Biz şu anda okula gidiyor.`
  - marj +1.855: dogru `Ben dün eve geldim.` / bozuk `Ben dün eve geldi.`

### knowledge - 28.00 puan

- accuracy: 0.28
- correct: 7
- total: 25

### math - 20.00 puan

- accuracy: 0.2
- correct: 4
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

### generation - 32.60 puan

- mean_distinct1: 0.2437
- mean_distinct2: 0.2968
- mean_repeat4: 0.6448
- note: Metrik dejenerasyonu olcer; rastgele metin de yuksek distinct alir.
- [tr] `Gece yarısı sokakta yürürken birdenbire` -> ` it? it? it? it? it? it? it? it? it? it? it? it? it? it? it? it? it? it? it? it? it? it? it? it?????????` (d1 0.0625, d2 0.0968, r4 0.8276)
- [tr] `Küçük bir kasabada herkes birbirini tanırdı; ama` -> `ntııııııııııııııııııııııııııııııı` (d1 0.0625, d2 0.0645, r4 0.931)
- [tr] `Öğretmen öğrencilerine şunu sordu:` -> `
Öğretmengüenzenzenzenzenzenzenzenzenzenzenzenzenzenzenzenzenzenzenzenzenzenzenzenzenzenz` (d1 0.2188, d2 0.2258, r4 0.7586)
- [tr] `Bir zamanlar çok yüksek bir dağın tepesinde` -> `esindeesindeesindeesindeesindeesindeesindeesindeesindeesindeesindeesindeesindeesindeesindeesindeesindeesindeesindeesindeesindeesindeesindeesindeesindeesindeesin` (d1 0.0312, d2 0.0323, r4 0.9655)
- [tr] `Yemek tarifi: domates çorbası için önce` -> ` sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud` (d1 0.0312, d2 0.0323, r4 0.9655)
- [en] `The old man opened the letter and` -> ` the old man was a man of the same age. He was a man of the same age. He was a man of the same age. He was a` (d1 0.3125, d2 0.3871, r4 0.5862)
- [en] `In a small laboratory at the edge of town,` -> ` the researchers found that the particles in the brain were more likely to be particles than the particles in the brain. The researchers found that` (d1 0.5312, d2 0.6774, r4 0.1379)
- [en] `She looked at the map and realized that` -> ` the map was not a good idea, but it was a good idea. She looked at the map and realized that it was a good idea. She looked at` (d1 0.5312, d2 0.6452, r4 0.2069)
- [en] `Once upon a time there was a dragon who` -> ` was a dragon who was a dragon who was a dragon who was a dragon who was a dragon who was a dragon who was a` (d1 0.1562, d2 0.1613, r4 0.8276)
- [en] `Recipe for a simple bread: first mix` -> ` the bread with a small amount of water and then mix it with the mixture. Then mix it with the mixture and then mix it with the mix` (d1 0.5, d2 0.6452, r4 0.2414)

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
- [OK] girintili kod devami: ` b
def topla(a, b` (sans 0.6497)
- [OK] baslik sonrasi metin: ` İSTANBUL
Metin` (sans 0.9890)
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
