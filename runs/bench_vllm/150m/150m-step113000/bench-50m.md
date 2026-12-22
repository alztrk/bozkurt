# Bozkurt 50M - vLLM benchmark raporu

- Model: `bozkurt-50m` (vLLM 0.35.0)
- Checkpoint: `checkpoints/bench_vllm/150m/incoming/150m-step113000.safetensors`
- Kodlama: greedy (temperature=0), prompt_logprobs=1; yargic model: yok
- Tarih: 2026-12-22T21:57:28+0300
- **Toplam agirlikli puan: 50.6 / 100**

## Ozet

| Kategori | Puan | Sans | Agirlik | Agirlikli |
|---|---:|---:|---:|---:|
| language_modeling | 90.80 | 0.00 | 20 | 18.16 |
| grammar | 55.14 | 50.00 | 15 | 8.27 |
| knowledge | 32.00 | 25.00 | 15 | 4.80 |
| math | 40.00 | 25.00 | 10 | 4.00 |
| logic | 13.33 | 25.00 | 10 | 1.33 |
| code | 41.67 | 25.00 | 10 | 4.17 |
| generation | 29.97 | - | 10 | 3.00 |
| context | 50.00 | 25.00 | 5 | 2.50 |
| instruction_format | 87.50 | 70.19 | 5 | 4.38 |

## Kategori ayrintilari

### language_modeling - 90.80 puan

- mean_bpb: 2.0981
- bpb_mapping: 100 puan: <= 1.5 bpb, 0 puan: >= 8.0 bpb
- tr: bpb 2.8385 (ppl/token 7084.697, 494 token, 2226 bayt)
- en: bpb 1.3577 (ppl/token 44.985, 581 token, 2350 bayt)

### grammar - 55.14 puan

- accuracy: 0.5514
- correct: 59
- total: 107
- mean_margin: 0.0261
- median_margin: 0.0431
- ties_abs_lt_0.01: 2
- Modelin yanildigi 3 cift (en dusuk marj):
  - marj -2.125: dogru `O bir doktordur.` / bozuk `O bir doktorsun.`
  - marj -1.889: dogru `Akşam eve döneceğim.` / bozuk `Akşam evi döneceğim.`
  - marj -1.708: dogru `Biz dün arkadaşı gördük.` / bozuk `Biz dün arkadaşı gördünüz.`
- Modelin dogru ayirdigi 3 cift (en yuksek marj):
  - marj +1.580: dogru `Biz şu anda eve geliyoruz.` / bozuk `Biz şu anda eve geliyor.`
  - marj +1.688: dogru `Sen eve gelmişsin.` / bozuk `Sen eve gelmişim.`
  - marj +3.066: dogru `Ben dün eve geldim.` / bozuk `Ben dün eve geldi.`

### knowledge - 32.00 puan

- accuracy: 0.32
- correct: 8
- total: 25

### math - 40.00 puan

- accuracy: 0.4
- correct: 8
- total: 20

### logic - 13.33 puan

- accuracy: 0.1333
- correct: 2
- total: 15

### code - 41.67 puan

- accuracy: 0.4167
- correct: 5
- total: 12
- top1_first_token: 0.5
- top1_chance: 6.1e-05

### generation - 29.97 puan

- mean_distinct1: 0.2296
- mean_distinct2: 0.272
- mean_repeat4: 0.6725
- note: Metrik dejenerasyonu olcer; rastgele metin de yuksek distinct alir.
- [tr] `Gece yarısı sokakta yürürken birdenbire` -> ` artık artık artık artık artık artık artık artık artık artık artık artık artık artık artık artık artık artık artık artık artık artık artık artık artık artık art` (d1 0.0312, d2 0.0323, r4 0.9655)
- [tr] `Küçük bir kasabada herkes birbirini tanırdı; ama` -> `rul için için için için için için için için için için için için için için için için için için için için için için için için için için için için için için için` (d1 0.0625, d2 0.0645, r4 0.931)
- [tr] `Öğretmen öğrencilerine şunu sordu:` -> ` „Eşşşşşşşşşşşşşşşşşşşşşşşşşşşşş` (d1 0.125, d2 0.129, r4 0.8621)
- [tr] `Bir zamanlar çok yüksek bir dağın tepesinde` -> `t daha daha daha daha daha daha daha daha daha daha daha daha daha daha daha daha daha daha daha daha daha daha daha daha daha daha daha daha daha daha daha` (d1 0.0625, d2 0.0645, r4 0.931)
- [tr] `Yemek tarifi: domates çorbası için önce` -> `sısısısısısısısısısısısısısısısısısısısısısındesısısısısısısısı` (d1 0.0938, d2 0.129, r4 0.7931)
- [en] `The old man opened the letter and` -> ` the letter was written in the same way as the letter. The letter was written in the same way as the letter was written in the same way as the letter` (d1 0.3125, d2 0.3871, r4 0.5172)
- [en] `In a small laboratory at the edge of town,` -> ` the researchers found that the particles in the brain were not in the same position as the particles in the brain.` (d1 0.5769, d2 0.72, r4 0.1739)
- [en] `She looked at the map and realized that` -> ` the map was not a part of the map, but rather a part of the map. She was able to see the map, and she was able to see` (d1 0.5312, d2 0.6774, r4 0.1034)
- [en] `Once upon a time there was a dragon who` -> ` was a part of the family. The dragon was a part of the family. The dragon was a part of the family. The dragon was a` (d1 0.3125, d2 0.3226, r4 0.6552)
- [en] `Recipe for a simple bread: first mix` -> `ed with a mixture of a mixture of a mixture of a mixture of a mixture of a mixture of a mixture of a mix` (d1 0.1875, d2 0.1935, r4 0.7931)

### context - 50.00 puan

- accuracy: 0.5
- accuracy_short: 1.0
- accuracy_long: 0.0
- needle: Gizli kod: 4718. Gizli şehir: Kars.

### instruction_format - 87.50 puan

- passed: 7
- total: 8
- note: Base model: yumusak degerlendirme; kontrol regex'leri heuristiktir.
- [OK] sayi ile baslama: ` 2 + 2 tek?
Cev` (sans 0.0256)
- [OK] liste maddesi devami: ` elmo
- elmo
-` (sans 0.9890)
- [X] JSON dize devami: `", "r": "", "` (sans 0.9834)
- [OK] girintili kod devami: ` a + b
def pytes` (sans 0.6497)
- [OK] baslik sonrasi metin: ` İSTANBUL
Metin` (sans 0.9890)
- [OK] numarali liste devami: ` Büyük Büyük Büyük Büyük Büyük Büyük Büyük Büyük` (sans 0.9890)
- [OK] tirnakli alinti: `Laštica” (“` (sans 0.9895)
- [OK] EVET/HAYIR bicimi: ` HAYIRacy.
Cev` (sans 0.0000)

## Sinirlamalar

- 50M parametre / 1B token: bilgi, matematik ve mantik problarinda
  sansa yakin sonuclar beklenir; tablo bunu oldugu gibi yansitir.
- Uretim kalitesi metrikleri (distinct-n, repeat-4) dejenerasyonu olcer,
  akiciligi degil; rastgele metin de yuksek distinct alir.
- Yargic LLM kullanilmadi: 50M base modelin uretimi gurultulu, yargic karari
  deterministik degil ve kosular arasi degisir. Tum puanlar kural tabanlidir.
- vLLM cekirdekleri ile referans PyTorch arasinda ~1e-3 nat/token duzeyinde
  sayisal fark vardir (fp32 agirliklarda bile); marji kucuk ciftler etkilenebilir.
