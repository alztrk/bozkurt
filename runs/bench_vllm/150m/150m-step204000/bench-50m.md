# Bozkurt 50M - vLLM benchmark raporu

- Model: `bozkurt-50m` (vLLM 0.35.0)
- Checkpoint: `/mnt/d/projects/bozkurt/checkpoints/bench_vllm/manual204k/150m-step204000.safetensors`
- Kodlama: greedy (temperature=0), prompt_logprobs=1; yargic model: yok
- Tarih: 2026-12-23T01:01:38+0300
- **Toplam agirlikli puan: 50.32 / 100**

## Ozet

| Kategori | Puan | Sans | Agirlik | Agirlikli |
|---|---:|---:|---:|---:|
| language_modeling | 89.94 | 0.00 | 20 | 17.99 |
| grammar | 50.47 | 50.00 | 15 | 7.57 |
| knowledge | 28.00 | 25.00 | 15 | 4.20 |
| math | 20.00 | 25.00 | 10 | 2.00 |
| logic | 20.00 | 25.00 | 10 | 2.00 |
| code | 41.67 | 25.00 | 10 | 4.17 |
| generation | 61.43 | - | 10 | 6.14 |
| context | 50.00 | 25.00 | 5 | 2.50 |
| instruction_format | 75.00 | 70.19 | 5 | 3.75 |

## Kategori ayrintilari

### language_modeling - 89.94 puan

- mean_bpb: 2.1542
- bpb_mapping: 100 puan: <= 1.5 bpb, 0 puan: >= 8.0 bpb
- tr: bpb 2.9859 (ppl/token 11227.577, 494 token, 2226 bayt)
- en: bpb 1.3225 (ppl/token 40.758, 581 token, 2350 bayt)

### grammar - 50.47 puan

- accuracy: 0.5047
- correct: 54
- total: 107
- mean_margin: 0.0173
- median_margin: 0.0169
- ties_abs_lt_0.01: 1
- Modelin yanildigi 3 cift (en dusuk marj):
  - marj -2.711: dogru `Akşam eve döneceğim.` / bozuk `Akşam evi döneceğim.`
  - marj -2.438: dogru `O bir doktordur.` / bozuk `O bir doktorsun.`
  - marj -2.228: dogru `Okula mı gidiyorsun?` / bozuk `Okulamı gidiyorsun?`
- Modelin dogru ayirdigi 3 cift (en yuksek marj):
  - marj +1.814: dogru `Biz şu anda okula gidiyoruz.` / bozuk `Biz şu anda okula gidiyor.`
  - marj +2.288: dogru `Biz şu anda eve geliyoruz.` / bozuk `Biz şu anda eve geliyor.`
  - marj +3.351: dogru `Ben dün eve geldim.` / bozuk `Ben dün eve geldi.`

### knowledge - 28.00 puan

- accuracy: 0.28
- correct: 7
- total: 25

### math - 20.00 puan

- accuracy: 0.2
- correct: 4
- total: 20

### logic - 20.00 puan

- accuracy: 0.2
- correct: 3
- total: 15

### code - 41.67 puan

- accuracy: 0.4167
- correct: 5
- total: 12
- top1_first_token: 0.6667
- top1_chance: 6.1e-05

### generation - 61.43 puan

- mean_distinct1: 0.5062
- mean_distinct2: 0.5839
- mean_repeat4: 0.3552
- note: Metrik dejenerasyonu olcer; rastgele metin de yuksek distinct alir.
- [tr] `Gece yarısı sokakta yürürken birdenbire` -> `j.` (d1 1.0, d2 1.0, r4 0.0)
- [tr] `Küçük bir kasabada herkes birbirini tanırdı; ama` -> `rt daha biroitoitoitoitoitoitoitoitoitoitoitoitoitoitoitoitoitoitoitoitoitoitoitoitoitoitoitoit` (d1 0.1562, d2 0.1613, r4 0.8276)
- [tr] `Öğretmen öğrencilerine şunu sordu:` -> ` 
Öğretmen karakteri : 
Öğretmen karakteri : 
Öğretmen karakteri : 
Öğret` (d1 0.2812, d2 0.2903, r4 0.6897)
- [tr] `Bir zamanlar çok yüksek bir dağın tepesinde` -> `n ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile ile` (d1 0.0625, d2 0.0645, r4 0.931)
- [tr] `Yemek tarifi: domates çorbası için önce` -> `lerizı.` (d1 1.0, d2 1.0, r4 0.0)
- [en] `The old man opened the letter and` -> ` the old man was arrested. He was arrested and charged with trespassing and trespassing. He was released on bail and sent to prison.` (d1 0.6875, d2 0.871, r4 0.0)
- [en] `In a small laboratory at the edge of town,` -> ` the researchers found that the particles in the brain were able to produce a powerful effect on the brain's ability to control the effects of the stimulus.` (d1 0.7812, d2 0.9677, r4 0.0)
- [en] `She looked at the map and realized that` -> ` the map was not a part of the map. She was not sure if she was a part of the map, but she was sure that she was a part` (d1 0.4688, d2 0.6774, r4 0.1034)
- [en] `Once upon a time there was a dragon who` -> ` was a little bit of a dragon and a little bit of a dragon who was a little bit of a dragon and a little bit of a drag` (d1 0.2812, d2 0.3548, r4 0.5517)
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
- [OK] sayi ile baslama: ` 2 + 2
Cevap:` (sans 0.0256)
- [OK] liste maddesi devami: ` armut
- armut
-` (sans 0.9890)
- [X] JSON dize devami: `{{ ad }}", "j` (sans 0.9834)
- [OK] girintili kod devami: ` a + b
def topla(` (sans 0.6497)
- [OK] baslik sonrasi metin: ` İSTANBUL
Baş` (sans 0.9890)
- [OK] numarali liste devami: `amike
4.amike
5.` (sans 0.9890)
- [OK] tirnakli alinti: `Katan” is a song by` (sans 0.9895)
- [X] EVET/HAYIR bicimi: ` Ya renku?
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
