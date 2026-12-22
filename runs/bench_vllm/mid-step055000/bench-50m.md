# Bozkurt 50M - vLLM benchmark raporu

- Model: `bozkurt-50m` (vLLM 0.35.0)
- Checkpoint: `/mnt/d/projects/bozkurt/checkpoints/bench_vllm/incoming/mid-step055000.safetensors`
- Kodlama: greedy (temperature=0), prompt_logprobs=1; yargic model: yok
- Tarih: 2026-12-22T05:29:08+0300
- **Toplam agirlikli puan: 48.85 / 100**

## Ozet

| Kategori | Puan | Sans | Agirlik | Agirlikli |
|---|---:|---:|---:|---:|
| language_modeling | 91.50 | 0.00 | 20 | 18.30 |
| grammar | 57.01 | 50.00 | 15 | 8.55 |
| knowledge | 36.00 | 25.00 | 15 | 5.40 |
| math | 30.00 | 25.00 | 10 | 3.00 |
| logic | 6.67 | 25.00 | 10 | 0.67 |
| code | 25.00 | 25.00 | 10 | 2.50 |
| generation | 31.41 | - | 10 | 3.14 |
| context | 83.33 | 25.00 | 5 | 4.17 |
| instruction_format | 62.50 | 70.19 | 5 | 3.12 |

## Kategori ayrintilari

### language_modeling - 91.50 puan

- mean_bpb: 2.0526
- bpb_mapping: 100 puan: <= 1.5 bpb, 0 puan: >= 8.0 bpb
- tr: bpb 2.7999 (ppl/token 6279.638, 494 token, 2226 bayt)
- en: bpb 1.3052 (ppl/token 38.835, 581 token, 2350 bayt)

### grammar - 57.01 puan

- accuracy: 0.5701
- correct: 61
- total: 107
- mean_margin: 0.1203
- median_margin: 0.1236
- ties_abs_lt_0.01: 0
- Modelin yanildigi 3 cift (en dusuk marj):
  - marj -2.194: dogru `O bir doktordur.` / bozuk `O bir doktorsun.`
  - marj -1.679: dogru `Çocuklar parkta oynuyor.` / bozuk `Çocuklar parkta oynuyorsun.`
  - marj -1.385: dogru `Onun arabası kırmızıdır.` / bozuk `Onun arabası kırmızısin.`
- Modelin dogru ayirdigi 3 cift (en yuksek marj):
  - marj +1.501: dogru `Ben dün mektubu verdim.` / bozuk `Ben dün mektubu verdi.`
  - marj +1.586: dogru `Yarın erken kalkacağım.` / bozuk `Yarın erken kalkacağim.`
  - marj +1.806: dogru `Ben dün eve geldim.` / bozuk `Ben dün eve geldi.`

### knowledge - 36.00 puan

- accuracy: 0.36
- correct: 9
- total: 25

### math - 30.00 puan

- accuracy: 0.3
- correct: 6
- total: 20

### logic - 6.67 puan

- accuracy: 0.0667
- correct: 1
- total: 15

### code - 25.00 puan

- accuracy: 0.25
- correct: 3
- total: 12
- top1_first_token: 0.5
- top1_chance: 6.1e-05

### generation - 31.41 puan

- mean_distinct1: 0.25
- mean_distinct2: 0.2903
- mean_repeat4: 0.6621
- note: Metrik dejenerasyonu olcer; rastgele metin de yuksek distinct alir.
- [tr] `Gece yarısı sokakta yürürken birdenbire` -> `ßeßeßeßeßeßeßeßeßeßeßeßeßeßeßeße` (d1 0.0625, d2 0.0645, r4 0.931)
- [tr] `Küçük bir kasabada herkes birbirini tanırdı; ama` -> `rdı biryetyetyetyetyetyetyetyetyetyetyetyetyetyetyetyetyetyetyetyetyetyetyetyetyetyetyetyetyet` (d1 0.125, d2 0.129, r4 0.8621)
- [tr] `Öğretmen öğrencilerine şunu sordu:` -> `
Öğretmenlazlazlazlazlazlazlazlazlazlazlazlazlazlazlazlazlazlazlazlazlazlazlazlazlazlazlaz` (d1 0.1875, d2 0.1935, r4 0.7931)
- [tr] `Bir zamanlar çok yüksek bir dağın tepesinde` -> ` bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir` (d1 0.0312, d2 0.0323, r4 0.9655)
- [tr] `Yemek tarifi: domates çorbası için önce` -> ` önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce` (d1 0.0312, d2 0.0323, r4 0.9655)
- [en] `The old man opened the letter and` -> ` started to read the letter, but he was not able to read it and he was not able to read it again. He was not able to read it again.` (d1 0.5, d2 0.5806, r4 0.2759)
- [en] `In a small laboratory at the edge of town,` -> ` the researchers found that the particles in the air were not only very strong, but also very strong, and they were also very strong. The researchers found` (d1 0.6562, d2 0.8387, r4 0.0)
- [en] `She looked at the map and realized that` -> ` the map was not a map. She looked at the map and realized that the map was not a map. She looked at the map and realized that the map` (d1 0.375, d2 0.4516, r4 0.4828)
- [en] `Once upon a time there was a dragon who` -> ` was a dragon who was a dragon who was a dragon who was a dragon who was a dragon who was a dragon who was a` (d1 0.1562, d2 0.1613, r4 0.8276)
- [en] `Recipe for a simple bread: first mix` -> ` a small bread with a small amount of water and then mix it with a small amount of water and then mix it with a small amount of water and then` (d1 0.375, d2 0.4194, r4 0.5172)

### context - 83.33 puan

- accuracy: 0.8333
- accuracy_short: 1.0
- accuracy_long: 0.6667
- needle: Gizli kod: 4718. Gizli şehir: Kars.

### instruction_format - 62.50 puan

- passed: 5
- total: 8
- note: Base model: yumusak degerlendirme; kontrol regex'leri heuristiktir.
- [X] sayi ile baslama: ` ḍḍ` (sans 0.0256)
- [OK] liste maddesi devami: ` armut
- armut
-` (sans 0.9890)
- [X] JSON dize devami: `1", "ob": "1` (sans 0.9834)
- [OK] girintili kod devami: ` a.get(a, b)
` (sans 0.6497)
- [OK] baslik sonrasi metin: ` İSTANBUL
Metin` (sans 0.9890)
- [OK] numarali liste devami: ` Çiçek
4. Çiçek
5.` (sans 0.9890)
- [OK] tirnakli alinti: `Let’s start with the first` (sans 0.9895)
- [X] EVET/HAYIR bicimi: ` Ḥārār` (sans 0.0000)

## Sinirlamalar

- 50M parametre / 1B token: bilgi, matematik ve mantik problarinda
  sansa yakin sonuclar beklenir; tablo bunu oldugu gibi yansitir.
- Uretim kalitesi metrikleri (distinct-n, repeat-4) dejenerasyonu olcer,
  akiciligi degil; rastgele metin de yuksek distinct alir.
- Yargic LLM kullanilmadi: 50M base modelin uretimi gurultulu, yargic karari
  deterministik degil ve kosular arasi degisir. Tum puanlar kural tabanlidir.
- vLLM cekirdekleri ile referans PyTorch arasinda ~1e-3 nat/token duzeyinde
  sayisal fark vardir (fp32 agirliklarda bile); marji kucuk ciftler etkilenebilir.
