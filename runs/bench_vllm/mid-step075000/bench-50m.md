# Bozkurt 50M - vLLM benchmark raporu

- Model: `bozkurt-50m` (vLLM 0.35.0)
- Checkpoint: `/mnt/d/projects/bozkurt/checkpoints/bench_vllm/incoming/mid-step075000.safetensors`
- Kodlama: greedy (temperature=0), prompt_logprobs=1; yargic model: yok
- Tarih: 2026-12-22T07:00:19+0300
- **Toplam agirlikli puan: 48.75 / 100**

## Ozet

| Kategori | Puan | Sans | Agirlik | Agirlikli |
|---|---:|---:|---:|---:|
| language_modeling | 91.80 | 0.00 | 20 | 18.36 |
| grammar | 56.07 | 50.00 | 15 | 8.41 |
| knowledge | 32.00 | 25.00 | 15 | 4.80 |
| math | 20.00 | 25.00 | 10 | 2.00 |
| logic | 6.67 | 25.00 | 10 | 0.67 |
| code | 33.33 | 25.00 | 10 | 3.33 |
| generation | 30.58 | - | 10 | 3.06 |
| context | 100.00 | 25.00 | 5 | 5.00 |
| instruction_format | 62.50 | 70.19 | 5 | 3.12 |

## Kategori ayrintilari

### language_modeling - 91.80 puan

- mean_bpb: 2.0328
- bpb_mapping: 100 puan: <= 1.5 bpb, 0 puan: >= 8.0 bpb
- tr: bpb 2.7663 (ppl/token 5655.025, 494 token, 2226 bayt)
- en: bpb 1.2992 (ppl/token 38.184, 581 token, 2350 bayt)

### grammar - 56.07 puan

- accuracy: 0.5607
- correct: 60
- total: 107
- mean_margin: 0.1347
- median_margin: 0.16
- ties_abs_lt_0.01: 0
- Modelin yanildigi 3 cift (en dusuk marj):
  - marj -2.055: dogru `O bir doktordur.` / bozuk `O bir doktorsun.`
  - marj -1.487: dogru `Biz eve gelmişiz.` / bozuk `Biz eve gelmiş.`
  - marj -1.370: dogru `Çocuklar parkta oynuyor.` / bozuk `Çocuklar parkta oynuyorsun.`
- Modelin dogru ayirdigi 3 cift (en yuksek marj):
  - marj +1.455: dogru `Ben dün mektubu verdim.` / bozuk `Ben dün mektubu verdi.`
  - marj +1.500: dogru `Yarın erken kalkacağım.` / bozuk `Yarın erken kalkacağim.`
  - marj +1.564: dogru `Ben dün eve geldim.` / bozuk `Ben dün eve geldi.`

### knowledge - 32.00 puan

- accuracy: 0.32
- correct: 8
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

### generation - 30.58 puan

- mean_distinct1: 0.2375
- mean_distinct2: 0.2807
- mean_repeat4: 0.669
- note: Metrik dejenerasyonu olcer; rastgele metin de yuksek distinct alir.
- [tr] `Gece yarısı sokakta yürürken birdenbire` -> `ße göre göre göre göre göre göre göre göre göre göre göre göre göre göre göre göre göre göre göre göre göre göre göre göre göre göre göre göre göre göre` (d1 0.0938, d2 0.0968, r4 0.8966)
- [tr] `Küçük bir kasabada herkes birbirini tanırdı; ama` -> `rukrukrukrukrukrukrukrukrukrukrukrukrukrukrukrukrukrukrukrukrukrukrukrukrukrukrukrukrukrukrukruk` (d1 0.0312, d2 0.0323, r4 0.9655)
- [tr] `Öğretmen öğrencilerine şunu sordu:` -> `
"It's a little bit like a little bit of a little bit of a little bit of a little bit of a little bit of a little bit` (d1 0.3125, d2 0.3548, r4 0.5517)
- [tr] `Bir zamanlar çok yüksek bir dağın tepesinde` -> ` bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir` (d1 0.0312, d2 0.0323, r4 0.9655)
- [tr] `Yemek tarifi: domates çorbası için önce` -> ` önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce` (d1 0.0312, d2 0.0323, r4 0.9655)
- [en] `The old man opened the letter and` -> ` the man was a young man. He was a young man, a young man, a young man, a young man, a young man, a young man` (d1 0.25, d2 0.3226, r4 0.5862)
- [en] `In a small laboratory at the edge of town,` -> ` the researchers found that the particles were not only the most important parts of the human body, but also the most important parts of the human body` (d1 0.5938, d2 0.7419, r4 0.2069)
- [en] `She looked at the map and realized that` -> ` the map was a part of the map. She looked at the map and realized that the map was a part of the map. She looked at the map and` (d1 0.4062, d2 0.4839, r4 0.4138)
- [en] `Once upon a time there was a dragon who` -> ` was a little girl, and a little girl, and a little girl, and a little girl, and a little girl, and a little girl, and a` (d1 0.1875, d2 0.1935, r4 0.7931)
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
- [OK] numarali liste devami: ` Orta
4. Orta
5. Orta
` (sans 0.9890)
- [OK] tirnakli alinti: `Let me tell you that I am` (sans 0.9895)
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
