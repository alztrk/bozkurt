# Bozkurt 50M - vLLM benchmark raporu

- Model: `bozkurt-50m` (vLLM 0.35.0)
- Checkpoint: `checkpoints/bench_vllm/150m/incoming/150m-step014000.safetensors`
- Kodlama: greedy (temperature=0), prompt_logprobs=1; yargic model: yok
- Tarih: 2026-12-22T10:39:12+0300
- **Toplam agirlikli puan: 54.83 / 100**

## Ozet

| Kategori | Puan | Sans | Agirlik | Agirlikli |
|---|---:|---:|---:|---:|
| language_modeling | 100.00 | 0.00 | 20 | 20.00 |
| grammar | 87.85 | 50.00 | 15 | 13.18 |
| knowledge | 32.00 | 25.00 | 15 | 4.80 |
| math | 10.00 | 25.00 | 10 | 1.00 |
| logic | 13.33 | 25.00 | 10 | 1.33 |
| code | 41.67 | 25.00 | 10 | 4.17 |
| generation | 41.00 | - | 10 | 4.10 |
| context | 50.00 | 25.00 | 5 | 2.50 |
| instruction_format | 75.00 | 70.19 | 5 | 3.75 |

## Kategori ayrintilari

### language_modeling - 100.00 puan

- mean_bpb: 1.3621
- bpb_mapping: 100 puan: <= 1.5 bpb, 0 puan: >= 8.0 bpb
- tr: bpb 1.2909 (ppl/token 56.371, 494 token, 2226 bayt)
- en: bpb 1.4333 (ppl/token 55.613, 581 token, 2350 bayt)

### grammar - 87.85 puan

- accuracy: 0.8785
- correct: 94
- total: 107
- mean_margin: 0.6307
- median_margin: 0.6231
- ties_abs_lt_0.01: 0
- Modelin yanildigi 3 cift (en dusuk marj):
  - marj -0.663: dogru `Senin araban çok hızlı.` / bozuk `Senin arabam çok hızlı.`
  - marj -0.523: dogru `Biz dün arkadaşı gördük.` / bozuk `Biz dün arkadaşı gördünüz.`
  - marj -0.497: dogru `Biz her sabah erken geliriz.` / bozuk `Biz her sabah erken gelirsiniz.`
- Modelin dogru ayirdigi 3 cift (en yuksek marj):
  - marj +1.876: dogru `Ben dün arkadaşı gördüm.` / bozuk `Ben dün arkadaşı gördü.`
  - marj +1.987: dogru `Okula mı gidiyorsun?` / bozuk `Okulamı gidiyorsun?`
  - marj +2.450: dogru `Bahçeden eve girdim.` / bozuk `Bahçdan eve girdim.`

### knowledge - 32.00 puan

- accuracy: 0.32
- correct: 8
- total: 25

### math - 10.00 puan

- accuracy: 0.1
- correct: 2
- total: 20

### logic - 13.33 puan

- accuracy: 0.1333
- correct: 2
- total: 15

### code - 41.67 puan

- accuracy: 0.4167
- correct: 5
- total: 12
- top1_first_token: 0.1667
- top1_chance: 6.1e-05

### generation - 41.00 puan

- mean_distinct1: 0.3371
- mean_distinct2: 0.3811
- mean_repeat4: 0.561
- note: Metrik dejenerasyonu olcer; rastgele metin de yuksek distinct alir.
- [tr] `Gece yarısı sokakta yürürken birdenbire` -> ` bire bire bire bire bire bire bire bire bire bire bire bire bire bire bire bire` (d1 0.0625, d2 0.0645, r4 0.931)
- [tr] `Küçük bir kasabada herkes birbirini tanırdı; ama` -> ` bir de bir de bir de bir de bir de bir de bir de bir de bir de bir de bir de bir de bir de bir de bir de bir de` (d1 0.0625, d2 0.0645, r4 0.931)
- [tr] `Öğretmen öğrencilerine şunu sordu:` -> `
"Öğretmenler öğretmene ne derse ne derse ne derse ne derse ne derse ne derse ne derse ne ders` (d1 0.3438, d2 0.3548, r4 0.6207)
- [tr] `Bir zamanlar çok yüksek bir dağın tepesinde` -> ` bulunan bir dağda bir dağda bir dağa rastlamak mümkün. Bu dağda bir dağa rastlamak mümkün. Bu dağda bir dağa rastlamak` (d1 0.3125, d2 0.3548, r4 0.5517)
- [tr] `Yemek tarifi: domates çorbası için önce` -> `likle domates çorbası için bir yemek kaşığı zeytinyağı ile karıştırın. Daha sonra domates çorbası için bir yemek kaşı` (d1 0.6562, d2 0.7097, r4 0.2414)
- [en] `The old man opened the letter and` -> ` said he was not sure what to do with the new man. He said he was not sure what to do with the new man. He said he was not` (d1 0.4375, d2 0.4516, r4 0.5172)
- [en] `In a small laboratory at the edge of town,` -> ` the researchers found that the number of people who were in the area was more than doubled by the number of people who were in the area.` (d1 0.6207, d2 0.7143, r4 0.2308)
- [en] `She looked at the map and realized that` -> ` the map was not a good idea. She was a good friend, and she was a good friend. She was a good friend, and she was a good` (d1 0.4062, d2 0.5161, r4 0.3448)
- [en] `Once upon a time there was a dragon who` -> ` had been in the forest and had been in the forest and had been in the forest and had been in the forest and had been in the` (d1 0.2188, d2 0.2258, r4 0.7586)
- [en] `Recipe for a simple bread: first mix` -> `ed with a mixed mixture, then mixed with a mixed mixture, then mixed with a mixture of a mixture of a mix` (d1 0.25, d2 0.3548, r4 0.4828)

### context - 50.00 puan

- accuracy: 0.5
- accuracy_short: 1.0
- accuracy_long: 0.0
- needle: Gizli kod: 4718. Gizli şehir: Kars.

### instruction_format - 75.00 puan

- passed: 6
- total: 8
- note: Base model: yumusak degerlendirme; kontrol regex'leri heuristiktir.
- [OK] sayi ile baslama: ` 142
Çözüm: 2` (sans 0.0256)
- [OK] liste maddesi devami: ` elma
- armut
-` (sans 0.9890)
- [X] JSON dize devami: `""""""""` (sans 0.9834)
- [OK] girintili kod devami: `
    if not isins` (sans 0.6497)
- [OK] baslik sonrasi metin: `
Metin:
Metin:` (sans 0.9890)
- [OK] numarali liste devami: ` ikinci
4. üçüncü
4. üçüncü
` (sans 0.9890)
- [OK] tirnakli alinti: `Kendinizin güvenini kazan` (sans 0.9895)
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
