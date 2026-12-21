# Bozkurt 50M - vLLM benchmark raporu

- Model: `bozkurt-50m` (vLLM 0.35.0)
- Checkpoint: `C:/Users/agnes/AppData/Local/Temp/opencode/remote_ckpt/mirror/50m_pretrain-step061035.pt`
- Kodlama: greedy (temperature=0), prompt_logprobs=1; yargic model: yok
- Tarih: 2026-12-22T01:22:30+0300
- **Toplam agirlikli puan: 45.89 / 100**

## Ozet

| Kategori | Puan | Sans | Agirlik | Agirlikli |
|---|---:|---:|---:|---:|
| language_modeling | 90.48 | 0.00 | 20 | 18.10 |
| grammar | 51.40 | 50.00 | 15 | 7.71 |
| knowledge | 36.00 | 25.00 | 15 | 5.40 |
| math | 20.00 | 25.00 | 10 | 2.00 |
| logic | 6.67 | 25.00 | 10 | 0.67 |
| code | 33.33 | 25.00 | 10 | 3.33 |
| generation | 24.37 | - | 10 | 2.44 |
| context | 50.00 | 25.00 | 5 | 2.50 |
| instruction_format | 75.00 | 70.19 | 5 | 3.75 |

## Kategori ayrintilari

### language_modeling - 90.48 puan

- mean_bpb: 2.1188
- bpb_mapping: 100 puan: <= 1.5 bpb, 0 puan: >= 8.0 bpb
- tr: bpb 2.8987 (ppl/token 8550.023, 494 token, 2226 bayt)
- en: bpb 1.3389 (ppl/token 42.682, 581 token, 2350 bayt)

### grammar - 51.40 puan

- accuracy: 0.514
- correct: 55
- total: 107
- mean_margin: 0.1378
- median_margin: 0.02
- ties_abs_lt_0.01: 4
- Modelin yanildigi 3 cift (en dusuk marj):
  - marj -2.387: dogru `O bir doktordur.` / bozuk `O bir doktorsun.`
  - marj -1.712: dogru `Onun arabası kırmızıdır.` / bozuk `Onun arabası kırmızısin.`
  - marj -1.364: dogru `Ben bir öğretmenim.` / bozuk `Ben bir öğretmensin.`
- Modelin dogru ayirdigi 3 cift (en yuksek marj):
  - marj +1.643: dogru `Biz şu anda okula gidiyoruz.` / bozuk `Biz şu anda okula gidiyor.`
  - marj +1.716: dogru `Biz şu anda eve geliyoruz.` / bozuk `Biz şu anda eve geliyor.`
  - marj +1.980: dogru `Ben dün eve geldim.` / bozuk `Ben dün eve geldi.`

### knowledge - 36.00 puan

- accuracy: 0.36
- correct: 9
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

### generation - 24.37 puan

- mean_distinct1: 0.1937
- mean_distinct2: 0.2323
- mean_repeat4: 0.7448
- note: Metrik dejenerasyonu olcer; rastgele metin de yuksek distinct alir.
- [tr] `Gece yarısı sokakta yürürken birdenbire` -> ` it? it? it? it? it? it? it? it? it? it? it? it? it? it? it? it? it? it? it? it? it? it? it? it? it? it? it? it? it? it? it? it?` (d1 0.0312, d2 0.0323, r4 0.9655)
- [tr] `Küçük bir kasabada herkes birbirini tanırdı; ama` -> `ntııııııııııııııııııııııııııııııı` (d1 0.0625, d2 0.0645, r4 0.931)
- [tr] `Öğretmen öğrencilerine şunu sordu:` -> `
Öğretmengügügügügügügügügügügügügügügügügügügügügügügügügügügü` (d1 0.1875, d2 0.1935, r4 0.7931)
- [tr] `Bir zamanlar çok yüksek bir dağın tepesinde` -> `sinsinsinsinsinsinsinsinsinsinsinsinsinsinsinsinsinsinsinsinsinsinsinsinsinsinsinsinsinsinsinsin` (d1 0.0312, d2 0.0323, r4 0.9655)
- [tr] `Yemek tarifi: domates çorbası için önce` -> ` sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud sud` (d1 0.0312, d2 0.0323, r4 0.9655)
- [en] `The old man opened the letter and` -> ` the new man was a man of the same age. He was a man of the same age. He was a man of the same age. He was a` (d1 0.3125, d2 0.3871, r4 0.5862)
- [en] `In a small laboratory at the edge of town,` -> ` the researchers found that the brains of the brains of the brains of the brains of the brains of the brains of the brains of` (d1 0.2188, d2 0.2581, r4 0.7241)
- [en] `She looked at the map and realized that` -> ` the map was not a map. She looked at the map and realized that the map was not a map. She looked at the map and realized that the map` (d1 0.375, d2 0.4516, r4 0.4828)
- [en] `Once upon a time there was a dragon who` -> ` was a dragon who was a dragon who was a dragon who was a dragon who was a dragon who was a dragon who was a` (d1 0.1562, d2 0.1613, r4 0.8276)
- [en] `Recipe for a simple bread: first mix` -> ` the bread with a mixture of the same ingredients, then mix the mixture into a mixture of the same ingredients. Then mix` (d1 0.5312, d2 0.7097, r4 0.2069)

### context - 50.00 puan

- accuracy: 0.5
- accuracy_short: 1.0
- accuracy_long: 0.0
- needle: Gizli kod: 4718. Gizli şehir: Kars.

### instruction_format - 75.00 puan

- passed: 6
- total: 8
- note: Base model: yumusak degerlendirme; kontrol regex'leri heuristiktir.
- [OK] sayi ile baslama: ` 2 + 2 Ç Ç Ç Ç Ç` (sans 0.0256)
- [OK] liste maddesi devami: ` elma
- elma
-` (sans 0.9890)
- [X] JSON dize devami: `123", "version":` (sans 0.9834)
- [OK] girintili kod devami: ` []
    for i` (sans 0.6497)
- [OK] baslik sonrasi metin: ` İSTANBUL
Metin` (sans 0.9890)
- [OK] numarali liste devami: ` зада
4. ` (sans 0.9890)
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
