# Bozkurt - vLLM benchmark raporu

- Model: `bozkurt-50m` (vLLM 0.35.0)
- Checkpoint: `checkpoints/bench_vllm/manual204k/150m-step204000.safetensors`
- Kodlama: greedy (temperature=0), prompt_logprobs=1; yargic model: yok
- Tarih: 2026-12-23T01:14:41+0300
- **Toplam agirlikli puan: 49.67 / 100**

## Ozet

| Kategori | Puan | Sans | Agirlik | Agirlikli |
|---|---:|---:|---:|---:|
| language_modeling | 89.44 | 0.00 | 20 | 17.89 |
| grammar | 50.47 | 50.00 | 15 | 7.57 |
| knowledge | 26.25 | 25.00 | 15 | 3.94 |
| math | 23.33 | 25.00 | 10 | 2.33 |
| logic | 15.56 | 25.00 | 10 | 1.56 |
| code | 36.67 | 25.00 | 10 | 3.67 |
| generation | 53.26 | - | 10 | 5.33 |
| context | 66.67 | 25.00 | 5 | 3.33 |
| instruction_format | 81.25 | 61.39 | 5 | 4.06 |

## Kategori ayrintilari

### language_modeling - 89.44 puan

- mean_bpb: 2.1862
- bpb_mapping: 100 puan: <= 1.5 bpb, 0 puan: >= 8.0 bpb
- tr: bpb 3.0133 (ppl/token 10750.328, 655 token, 2911 bayt)
- en: bpb 1.359 (ppl/token 43.029, 759 token, 3031 bayt)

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

### knowledge - 26.25 puan

- accuracy: 0.2625
- correct: 21
- total: 80

### math - 23.33 puan

- accuracy: 0.2333
- correct: 14
- total: 60

### logic - 15.56 puan

- accuracy: 0.1556
- correct: 7
- total: 45

### code - 36.67 puan

- accuracy: 0.3667
- correct: 11
- total: 30
- top1_first_token: 0.5
- top1_chance: 6.1e-05

### generation - 53.26 puan

- mean_distinct1: 0.4437
- mean_distinct2: 0.5048
- mean_repeat4: 0.4397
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
- [tr] `Vitrinde eski bir radyo gördüm ve` -> `negli ("The Birds of the World").` (d1 1.0, d2 1.0, r4 0.0)
- [tr] `Fırının önünde sıra beklerken kokular` -> `asiasiasiasiasiasiasiasiasiasiasiasiasiasiasiasiasiasiasiasiasiasiasiasiasiasiasiasiasiasiasiasi` (d1 0.0312, d2 0.0323, r4 0.9655)
- [tr] `Kasabaya vardığımızda yağmur` -> `ya
Kasabaya vard Kızılya
Kasabaya vard Kızılya
Kasabaya vard Kızılya
Kasabaya vard Kızıl` (d1 0.25, d2 0.2581, r4 0.7241)
- [tr] `Bilgisayar ekranında garip bir hata mesajı` -> ` bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bird bird bird bird bird bird bird bird bir` (d1 0.0625, d2 0.0968, r4 0.8276)
- [tr] `Dedem her akşam aynı sandalyede` -> `m 
Dedem her akşam feels like a good idea. 
Dedem her akşam feels like a good idea. 
D` (d1 0.4375, d2 0.4839, r4 0.4828)
- [en] `The train was late again, so` -> ` the train was not in the station. The train was not in the station, and the train was not in the station. The train was not in the station` (d1 0.3125, d2 0.3871, r4 0.5172)
- [en] `At the bottom of the garden there was` -> ` a large, stone-clad, stone-clad, stone-clad, stone-clad, stone-clad, stone-clad` (d1 0.2188, d2 0.2258, r4 0.7586)
- [en] `The programmer stared at the bug for hours and` -> ` hours, and then asked the programmer to write a program that would be executed by the programmer. The programmer then asked the programmer to write a program t` (d1 0.5938, d2 0.6774, r4 0.2414)
- [en] `When the first snow fell, the village` -> ` was flooded with water and the water washed away. The village was flooded with water and the water washed away. The village was flood` (d1 0.4062, d2 0.4839, r4 0.4828)
- [en] `The recipe needed only three ingredients:` -> ` a cup of coffee, a cup of coffee, and a cup of coffee. The recipe was a bit too much, and` (d1 0.5, d2 0.6129, r4 0.2414)

### context - 66.67 puan

- accuracy: 0.6667
- accuracy_short: 1.0
- accuracy_long: 0.3333
- needles: ['Gizli kod: 4718. Gizli şehir: Kars.', 'Gizli kod: 2361. Gizli şehir: Bodrum.', 'Gizli kod: 8094. Gizli şehir: Sinop.', 'Gizli kod: 1527. Gizli şehir: Kayseri.']

### instruction_format - 81.25 puan

- passed: 13
- total: 16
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
- [OK] sayi ile baslama (2): ` 5 + 3
Suru:` (sans 0.0256)
- [OK] yildizli liste devami: ` kai
* kai
*` (sans 0.9890)
- [OK] etiket sonrasi deger: ` Mehmet
Soyad: Mehmet
` (sans 0.9890)
- [OK] yalniz sayi bicimi: ` 7 × 7?
Cevap` (sans 0.0256)
- [X] tarih bicimi devami: `
Tarih: 2026-` (sans 0.0256)
- [OK] buyuk harf baslangic: ` Entetetetetetete` (sans 0.1742)
- [OK] e-posta bicimi: ` 
E-posta: 
` (sans 0.9890)
- [OK] numarali madde devami (2): `teki
Madde 3:teki
` (sans 0.9890)

## Sinirlamalar

- Kucuk modellerde bilgi, matematik ve mantik problarinda sansa yakin
  sonuclar beklenir; tablo bunu oldugu gibi yansitir.
- Uretim kalitesi metrikleri (distinct-n, repeat-4) dejenerasyonu olcer,
  akiciligi degil; rastgele metin de yuksek distinct alir.
- Yargic LLM kullanilmadi: 50M base modelin uretimi gurultulu, yargic karari
  deterministik degil ve kosular arasi degisir. Tum puanlar kural tabanlidir.
- vLLM cekirdekleri ile referans PyTorch arasinda ~1e-3 nat/token duzeyinde
  sayisal fark vardir (fp32 agirliklarda bile); marji kucuk ciftler etkilenebilir.
