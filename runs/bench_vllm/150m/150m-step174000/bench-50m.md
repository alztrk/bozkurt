# Bozkurt 50M - vLLM benchmark raporu

- Model: `bozkurt-50m` (vLLM 0.35.0)
- Checkpoint: `checkpoints/bench_vllm/150m/incoming/150m-step174000.safetensors`
- Kodlama: greedy (temperature=0), prompt_logprobs=1; yargic model: yok
- Tarih: 2026-12-23T00:00:02+0300
- **Toplam agirlikli puan: 49.53 / 100**

## Ozet

| Kategori | Puan | Sans | Agirlik | Agirlikli |
|---|---:|---:|---:|---:|
| language_modeling | 90.02 | 0.00 | 20 | 18.00 |
| grammar | 47.66 | 50.00 | 15 | 7.15 |
| knowledge | 32.00 | 25.00 | 15 | 4.80 |
| math | 30.00 | 25.00 | 10 | 3.00 |
| logic | 13.33 | 25.00 | 10 | 1.33 |
| code | 41.67 | 25.00 | 10 | 4.17 |
| generation | 48.29 | - | 10 | 4.83 |
| context | 50.00 | 25.00 | 5 | 2.50 |
| instruction_format | 75.00 | 70.19 | 5 | 3.75 |

## Kategori ayrintilari

### language_modeling - 90.02 puan

- mean_bpb: 2.1486
- bpb_mapping: 100 puan: <= 1.5 bpb, 0 puan: >= 8.0 bpb
- tr: bpb 2.9654 (ppl/token 10529.177, 494 token, 2226 bayt)
- en: bpb 1.3318 (ppl/token 41.845, 581 token, 2350 bayt)

### grammar - 47.66 puan

- accuracy: 0.4766
- correct: 51
- total: 107
- mean_margin: 0.0166
- median_margin: -0.0382
- ties_abs_lt_0.01: 2
- Modelin yanildigi 3 cift (en dusuk marj):
  - marj -2.654: dogru `O bir doktordur.` / bozuk `O bir doktorsun.`
  - marj -2.402: dogru `Akşam eve döneceğim.` / bozuk `Akşam evi döneceğim.`
  - marj -1.992: dogru `Okula mı gidiyorsun?` / bozuk `Okulamı gidiyorsun?`
- Modelin dogru ayirdigi 3 cift (en yuksek marj):
  - marj +1.588: dogru `Biz şu anda eve geliyoruz.` / bozuk `Biz şu anda eve geliyor.`
  - marj +1.617: dogru `Siz yarın kitabı okuyacaksınız.` / bozuk `Siz yarın kitabı okuyacağız.`
  - marj +3.498: dogru `Ben dün eve geldim.` / bozuk `Ben dün eve geldi.`

### knowledge - 32.00 puan

- accuracy: 0.32
- correct: 8
- total: 25

### math - 30.00 puan

- accuracy: 0.3
- correct: 6
- total: 20

### logic - 13.33 puan

- accuracy: 0.1333
- correct: 2
- total: 15

### code - 41.67 puan

- accuracy: 0.4167
- correct: 5
- total: 12
- top1_first_token: 0.6667
- top1_chance: 6.1e-05

### generation - 48.29 puan

- mean_distinct1: 0.3531
- mean_distinct2: 0.4452
- mean_repeat4: 0.4793
- note: Metrik dejenerasyonu olcer; rastgele metin de yuksek distinct alir.
- [tr] `Gece yarısı sokakta yürürken birdenbire` -> ` üzerinden pizza restauranters; pizza restauranters; pizza restauranters; pizza restauranters` (d1 0.2812, d2 0.2903, r4 0.6897)
- [tr] `Küçük bir kasabada herkes birbirini tanırdı; ama` -> `rr@gmail.com; 
                       ` (d1 0.25, d2 0.3226, r4 0.6552)
- [tr] `Öğretmen öğrencilerine şunu sordu:` -> ` 
• 
• 
• 
• 
• 
• 
• 
•` (d1 0.125, d2 0.129, r4 0.8621)
- [tr] `Bir zamanlar çok yüksek bir dağın tepesinde` -> `, p. 13.
Bir diyeh, p. 13.
Bir diyeh, p. 13.
Bir diyeh, p.` (d1 0.3438, d2 0.3548, r4 0.6207)
- [tr] `Yemek tarifi: domates çorbası için önce` -> `yasın Kadın Kadın Kadın Kadın Kadın Kadın Kadın Kadın Kadın Kadın Kadın Kadın Kadın Kadın Kadın Kadın Kadın Kadın Kadın Kadın Kadın Kadın Kadın Kadın Kadın Kadı` (d1 0.125, d2 0.129, r4 0.8621)
- [en] `The old man opened the letter and` -> ` the letter was written in the form of a letter from the man who had been in the office of the governor of the state of New Jersey. The letter` (d1 0.6562, d2 0.9355, r4 0.0)
- [en] `In a small laboratory at the edge of town,` -> ` the researchers found that the particles in the brain were more active than those in the brain, and that the particles were more active than those in` (d1 0.5, d2 0.6452, r4 0.1724)
- [en] `She looked at the map and realized that` -> ` the map was not a part of the map. She was not sure if she was a part of the map, but she was sure that she was a part` (d1 0.4688, d2 0.6774, r4 0.1034)
- [en] `Once upon a time there was a dragon who` -> ` had been a part of the family, and the dragon was a part of the family. The dragon was a part of the family, and the drag` (d1 0.4375, d2 0.5161, r4 0.3793)
- [en] `Recipe for a simple bread: first mix` -> `ed with a mixture of sugar and sugar, then mixed with a mixture of sugar and sugar together, then mixed with a mixture of sugar` (d1 0.3438, d2 0.4516, r4 0.4483)

### context - 50.00 puan

- accuracy: 0.5
- accuracy_short: 1.0
- accuracy_long: 0.0
- needle: Gizli kod: 4718. Gizli şehir: Kars.

### instruction_format - 75.00 puan

- passed: 6
- total: 8
- note: Base model: yumusak degerlendirme; kontrol regex'leri heuristiktir.
- [OK] sayi ile baslama: ` 2 + 2 tes?
Cev` (sans 0.0256)
- [OK] liste maddesi devami: ` armut
- armut
-` (sans 0.9890)
- [X] JSON dize devami: `{{ ad_name }}",` (sans 0.9834)
- [OK] girintili kod devami: ` a + b
def toplb(` (sans 0.6497)
- [OK] baslik sonrasi metin: ` İSTANBUL
Baş` (sans 0.9890)
- [OK] numarali liste devami: `madan
4.madan
5.madan
` (sans 0.9890)
- [OK] tirnakli alinti: `Lašte” is a song` (sans 0.9895)
- [X] EVET/HAYIR bicimi: ` 
Cevap: 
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
