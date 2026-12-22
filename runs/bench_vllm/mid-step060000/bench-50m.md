# Bozkurt 50M - vLLM benchmark raporu

- Model: `bozkurt-50m` (vLLM 0.35.0)
- Checkpoint: `/mnt/d/projects/bozkurt/checkpoints/bench_vllm/incoming/mid-step060000.safetensors`
- Kodlama: greedy (temperature=0), prompt_logprobs=1; yargic model: yok
- Tarih: 2026-12-22T05:48:25+0300
- **Toplam agirlikli puan: 49.87 / 100**

## Ozet

| Kategori | Puan | Sans | Agirlik | Agirlikli |
|---|---:|---:|---:|---:|
| language_modeling | 91.61 | 0.00 | 20 | 18.32 |
| grammar | 57.01 | 50.00 | 15 | 8.55 |
| knowledge | 36.00 | 25.00 | 15 | 5.40 |
| math | 30.00 | 25.00 | 10 | 3.00 |
| logic | 6.67 | 25.00 | 10 | 0.67 |
| code | 25.00 | 25.00 | 10 | 2.50 |
| generation | 33.08 | - | 10 | 3.31 |
| context | 100.00 | 25.00 | 5 | 5.00 |
| instruction_format | 62.50 | 70.19 | 5 | 3.12 |

## Kategori ayrintilari

### language_modeling - 91.61 puan

- mean_bpb: 2.0455
- bpb_mapping: 100 puan: <= 1.5 bpb, 0 puan: >= 8.0 bpb
- tr: bpb 2.7873 (ppl/token 6036.789, 494 token, 2226 bayt)
- en: bpb 1.3038 (ppl/token 38.682, 581 token, 2350 bayt)

### grammar - 57.01 puan

- accuracy: 0.5701
- correct: 61
- total: 107
- mean_margin: 0.1246
- median_margin: 0.1235
- ties_abs_lt_0.01: 1
- Modelin yanildigi 3 cift (en dusuk marj):
  - marj -2.154: dogru `O bir doktordur.` / bozuk `O bir doktorsun.`
  - marj -1.535: dogru `Çocuklar parkta oynuyor.` / bozuk `Çocuklar parkta oynuyorsun.`
  - marj -1.431: dogru `Biz eve gelmişiz.` / bozuk `Biz eve gelmiş.`
- Modelin dogru ayirdigi 3 cift (en yuksek marj):
  - marj +1.483: dogru `Ben dün mektubu verdim.` / bozuk `Ben dün mektubu verdi.`
  - marj +1.559: dogru `Yarın erken kalkacağım.` / bozuk `Yarın erken kalkacağim.`
  - marj +1.768: dogru `Ben dün eve geldim.` / bozuk `Ben dün eve geldi.`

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
- top1_first_token: 0.4167
- top1_chance: 6.1e-05

### generation - 33.08 puan

- mean_distinct1: 0.2625
- mean_distinct2: 0.3065
- mean_repeat4: 0.6448
- note: Metrik dejenerasyonu olcer; rastgele metin de yuksek distinct alir.
- [tr] `Gece yarısı sokakta yürürken birdenbire` -> `ßeßeßeßeßeßeßeßeßeßeßeßeßeßeßeße` (d1 0.0625, d2 0.0645, r4 0.931)
- [tr] `Küçük bir kasabada herkes birbirini tanırdı; ama` -> `ntı biryetyetyetyetyetyetyetyetyetyetyetyetyetyetyetyetyetyetyetyetyetyetyetyetyetyetyetyetyet` (d1 0.125, d2 0.129, r4 0.8621)
- [tr] `Öğretmen öğrencilerine şunu sordu:` -> `
"It's a little bit like a little bit of a little bit of a little bit of a little bit of a little bit of a little bit` (d1 0.3125, d2 0.3548, r4 0.5517)
- [tr] `Bir zamanlar çok yüksek bir dağın tepesinde` -> ` bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir` (d1 0.0312, d2 0.0323, r4 0.9655)
- [tr] `Yemek tarifi: domates çorbası için önce` -> ` önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce` (d1 0.0312, d2 0.0323, r4 0.9655)
- [en] `The old man opened the letter and` -> ` started to read the letter, and he was told that he had to leave the house. He was told that he had to leave the house. He was` (d1 0.5312, d2 0.6452, r4 0.3103)
- [en] `In a small laboratory at the edge of town,` -> ` the researchers found that the particles in the air were not only small, but also small, but also small. The researchers found that the particles` (d1 0.5625, d2 0.6774, r4 0.2069)
- [en] `She looked at the map and realized that` -> ` the map was not a map. She looked at the map and realized that the map was not a map. She looked at the map and realized that the map` (d1 0.375, d2 0.4516, r4 0.4828)
- [en] `Once upon a time there was a dragon who` -> ` was a dragon who was a dragon who was a dragon who was a dragon who was a dragon who was a dragon who was a` (d1 0.1562, d2 0.1613, r4 0.8276)
- [en] `Recipe for a simple bread: first mix` -> ` a small bread with a small amount of water and then mix it with a small amount of water. Then mix it with a small amount of water and then mix` (d1 0.4375, d2 0.5161, r4 0.3448)

### context - 100.00 puan

- accuracy: 1.0
- accuracy_short: 1.0
- accuracy_long: 1.0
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
- [X] EVET/HAYIR bicimi: ` Ḥārān` (sans 0.0000)

## Sinirlamalar

- 50M parametre / 1B token: bilgi, matematik ve mantik problarinda
  sansa yakin sonuclar beklenir; tablo bunu oldugu gibi yansitir.
- Uretim kalitesi metrikleri (distinct-n, repeat-4) dejenerasyonu olcer,
  akiciligi degil; rastgele metin de yuksek distinct alir.
- Yargic LLM kullanilmadi: 50M base modelin uretimi gurultulu, yargic karari
  deterministik degil ve kosular arasi degisir. Tum puanlar kural tabanlidir.
- vLLM cekirdekleri ile referans PyTorch arasinda ~1e-3 nat/token duzeyinde
  sayisal fark vardir (fp32 agirliklarda bile); marji kucuk ciftler etkilenebilir.
