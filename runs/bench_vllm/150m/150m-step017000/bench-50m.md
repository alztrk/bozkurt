# Bozkurt 50M - vLLM benchmark raporu

- Model: `bozkurt-50m` (vLLM 0.35.0)
- Checkpoint: `checkpoints/bench_vllm/150m/incoming/150m-step017000.safetensors`
- Kodlama: greedy (temperature=0), prompt_logprobs=1; yargic model: yok
- Tarih: 2026-12-22T18:49:18+0300
- **Toplam agirlikli puan: 52.58 / 100**

## Ozet

| Kategori | Puan | Sans | Agirlik | Agirlikli |
|---|---:|---:|---:|---:|
| language_modeling | 100.00 | 0.00 | 20 | 20.00 |
| grammar | 75.70 | 50.00 | 15 | 11.36 |
| knowledge | 28.00 | 25.00 | 15 | 4.20 |
| math | 10.00 | 25.00 | 10 | 1.00 |
| logic | 20.00 | 25.00 | 10 | 2.00 |
| code | 41.67 | 25.00 | 10 | 4.17 |
| generation | 42.32 | - | 10 | 4.23 |
| context | 50.00 | 25.00 | 5 | 2.50 |
| instruction_format | 62.50 | 70.19 | 5 | 3.12 |

## Kategori ayrintilari

### language_modeling - 100.00 puan

- mean_bpb: 1.4066
- bpb_mapping: 100 puan: <= 1.5 bpb, 0 puan: >= 8.0 bpb
- tr: bpb 1.3854 (ppl/token 75.727, 494 token, 2226 bayt)
- en: bpb 1.4278 (ppl/token 54.758, 581 token, 2350 bayt)

### grammar - 75.70 puan

- accuracy: 0.757
- correct: 81
- total: 107
- mean_margin: 0.47
- median_margin: 0.4984
- ties_abs_lt_0.01: 2
- Modelin yanildigi 3 cift (en dusuk marj):
  - marj -1.044: dogru `Biz dün arkadaşı gördük.` / bozuk `Biz dün arkadaşı gördünüz.`
  - marj -0.804: dogru `Biz dün kitabı okuduk.` / bozuk `Biz dün kitabı okudunuz.`
  - marj -0.762: dogru `Biz her sabah erken geliriz.` / bozuk `Biz her sabah erken gelirsiniz.`
- Modelin dogru ayirdigi 3 cift (en yuksek marj):
  - marj +1.756: dogru `Yarın erken kalkacağım.` / bozuk `Yarın erken kalkacağim.`
  - marj +2.191: dogru `Okula mı gidiyorsun?` / bozuk `Okulamı gidiyorsun?`
  - marj +2.210: dogru `Ben dün arkadaşı gördüm.` / bozuk `Ben dün arkadaşı gördü.`

### knowledge - 28.00 puan

- accuracy: 0.28
- correct: 7
- total: 25

### math - 10.00 puan

- accuracy: 0.1
- correct: 2
- total: 20

### logic - 20.00 puan

- accuracy: 0.2
- correct: 3
- total: 15

### code - 41.67 puan

- accuracy: 0.4167
- correct: 5
- total: 12
- top1_first_token: 0.1667
- top1_chance: 6.1e-05

### generation - 42.32 puan

- mean_distinct1: 0.3187
- mean_distinct2: 0.3774
- mean_repeat4: 0.531
- note: Metrik dejenerasyonu olcer; rastgele metin de yuksek distinct alir.
- [tr] `Gece yarısı sokakta yürürken birdenbire` -> ` bire bire bire bire bire bire bire bire bire bire bire bire bire bire bire bire` (d1 0.0625, d2 0.0645, r4 0.931)
- [tr] `Küçük bir kasabada herkes birbirini tanırdı; ama` -> ` aynı zamanda bir kasabada da bir kasabada da bir kasabada da bir kasabada da bir kasabada da bir kasabada da bir kasabada da bir kasab` (d1 0.1875, d2 0.1935, r4 0.7931)
- [tr] `Öğretmen öğrencilerine şunu sordu:` -> `
"Annem ben de ben de ben de ben de ben de ben de ben de ben de ben de ben de ben de ben de ben de` (d1 0.25, d2 0.2581, r4 0.7241)
- [tr] `Bir zamanlar çok yüksek bir dağın tepesinde` -> ` olan bir köylünün, bir zamanların en büyük kentlerinden biri olan bir köylünün, bir zamanların en büyük kentlerinden biri olan bir` (d1 0.4375, d2 0.4839, r4 0.4828)
- [tr] `Yemek tarifi: domates çorbası için önce` -> `likle domates çorbası tarifini kullanabilirsiniz. Domates çorbası tarifi: domates çorbası tarifi, domates ç` (d1 0.5, d2 0.5806, r4 0.2414)
- [en] `The old man opened the letter and` -> ` said that he was not a man, but he was a man. He was a man, and he was a man. He was a man, and he` (d1 0.375, d2 0.4839, r4 0.3103)
- [en] `In a small laboratory at the edge of town,` -> ` the building was built in the midst of the building. The building was built in the midst of the building, and the building was built in the mid` (d1 0.375, d2 0.4839, r4 0.3793)
- [en] `She looked at the map and realized that` -> ` the map was not a map, but a map. The map was not a map, but a map was not a map. The map was not a map` (d1 0.2812, d2 0.3548, r4 0.4828)
- [en] `Once upon a time there was a dragon who` -> ` had been in the forest for a few years and had been in the forest for a few years and had been in the forest for a few years.` (d1 0.3438, d2 0.3871, r4 0.5862)
- [en] `Recipe for a simple bread: first mix` -> `ed with a particularly good bread. The bread is a good bread with a particularly good bread. The bread is a` (d1 0.375, d2 0.4839, r4 0.3793)

### context - 50.00 puan

- accuracy: 0.5
- accuracy_short: 1.0
- accuracy_long: 0.0
- needle: Gizli kod: 4718. Gizli şehir: Kars.

### instruction_format - 62.50 puan

- passed: 5
- total: 8
- note: Base model: yumusak degerlendirme; kontrol regex'leri heuristiktir.
- [OK] sayi ile baslama: ` 2 + 2
Soru:` (sans 0.0256)
- [OK] liste maddesi devami: ` armut
- armut
-` (sans 0.9890)
- [X] JSON dize devami: `1", "1": "1` (sans 0.9834)
- [OK] girintili kod devami: ` b
    return b
` (sans 0.6497)
- [X] baslik sonrasi metin: `
       ` (sans 0.9890)
- [OK] numarali liste devami: ` 2. 2. 2. 2. 2. 2. 2. 2.` (sans 0.9890)
- [OK] tirnakli alinti: `Karababa”
An` (sans 0.9895)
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
