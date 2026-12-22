# Bozkurt 50M - vLLM benchmark raporu

- Model: `bozkurt-50m` (vLLM 0.35.0)
- Checkpoint: `/mnt/d/projects/bozkurt/checkpoints/bench_vllm/incoming/mid-step030000.safetensors`
- Kodlama: greedy (temperature=0), prompt_logprobs=1; yargic model: yok
- Tarih: 2026-12-22T03:36:39+0300
- **Toplam agirlikli puan: 52.48 / 100**

## Ozet

| Kategori | Puan | Sans | Agirlik | Agirlikli |
|---|---:|---:|---:|---:|
| language_modeling | 91.80 | 0.00 | 20 | 18.36 |
| grammar | 56.07 | 50.00 | 15 | 8.41 |
| knowledge | 40.00 | 25.00 | 15 | 6.00 |
| math | 30.00 | 25.00 | 10 | 3.00 |
| logic | 13.33 | 25.00 | 10 | 1.33 |
| code | 33.33 | 25.00 | 10 | 3.33 |
| generation | 41.28 | - | 10 | 4.13 |
| context | 83.33 | 25.00 | 5 | 4.17 |
| instruction_format | 75.00 | 70.19 | 5 | 3.75 |

## Kategori ayrintilari

### language_modeling - 91.80 puan

- mean_bpb: 2.0327
- bpb_mapping: 100 puan: <= 1.5 bpb, 0 puan: >= 8.0 bpb
- tr: bpb 2.7505 (ppl/token 5382.069, 494 token, 2226 bayt)
- en: bpb 1.3149 (ppl/token 39.903, 581 token, 2350 bayt)

### grammar - 56.07 puan

- accuracy: 0.5607
- correct: 60
- total: 107
- mean_margin: 0.1098
- median_margin: 0.0915
- ties_abs_lt_0.01: 1
- Modelin yanildigi 3 cift (en dusuk marj):
  - marj -1.963: dogru `O bir doktordur.` / bozuk `O bir doktorsun.`
  - marj -1.800: dogru `Çocuklar parkta oynuyor.` / bozuk `Çocuklar parkta oynuyorsun.`
  - marj -1.398: dogru `Onun arabası kırmızıdır.` / bozuk `Onun arabası kırmızısin.`
- Modelin dogru ayirdigi 3 cift (en yuksek marj):
  - marj +1.435: dogru `Ben dün arkadaşı gördüm.` / bozuk `Ben dün arkadaşı gördü.`
  - marj +1.500: dogru `Ben dün mektubu verdim.` / bozuk `Ben dün mektubu verdi.`
  - marj +1.734: dogru `Ben dün eve geldim.` / bozuk `Ben dün eve geldi.`

### knowledge - 40.00 puan

- accuracy: 0.4
- correct: 10
- total: 25

### math - 30.00 puan

- accuracy: 0.3
- correct: 6
- total: 20

### logic - 13.33 puan

- accuracy: 0.1333
- correct: 2
- total: 15

### code - 33.33 puan

- accuracy: 0.3333
- correct: 4
- total: 12
- top1_first_token: 0.5
- top1_chance: 6.1e-05

### generation - 41.28 puan

- mean_distinct1: 0.3
- mean_distinct2: 0.3774
- mean_repeat4: 0.5517
- note: Metrik dejenerasyonu olcer; rastgele metin de yuksek distinct alir.
- [tr] `Gece yarısı sokakta yürürken birdenbire` -> ` katılacakes)
Gece Orta Orta Orta Orta Orta Orta Orta Orta Orta Orta Orta Orta Orta Orta Orta Orta Orta Orta Orta Orta Orta Orta Orta Orta Orta Orta` (d1 0.2188, d2 0.2258, r4 0.7586)
- [tr] `Küçük bir kasabada herkes birbirini tanırdı; ama` -> `nte varda varda varda varda varda varda varda varda varda varda varda varda varda varda varda` (d1 0.125, d2 0.129, r4 0.8621)
- [tr] `Öğretmen öğrencilerine şunu sordu:` -> `
Öğretmenüpüpüpüpüpüpüpüpüpüpüpüpüpüpüpüpüpüpüpüpüpüpüpüpüpüpüp` (d1 0.1875, d2 0.1935, r4 0.7931)
- [tr] `Bir zamanlar çok yüksek bir dağın tepesinde` -> ` bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir bir` (d1 0.0312, d2 0.0323, r4 0.9655)
- [tr] `Yemek tarifi: domates çorbası için önce` -> ` önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce önce` (d1 0.0312, d2 0.0323, r4 0.9655)
- [en] `The old man opened the letter and` -> ` started to write a letter to the editor. He was a member of the editorial board of the New York Times, and he was a member of the` (d1 0.6562, d2 0.8065, r4 0.069)
- [en] `In a small laboratory at the edge of town,` -> ` the researchers found that the particles in the brain were more likely to be involved in the development of the brain than the particles in the brain.` (d1 0.5938, d2 0.7419, r4 0.1379)
- [en] `She looked at the map and realized that` -> ` the map was not a map, but a map that was not part of the map. She looked at the map and realized that the map was not part of` (d1 0.5, d2 0.7097, r4 0.069)
- [en] `Once upon a time there was a dragon who` -> ` was a dragon who was a dragon who was a dragon who was a dragon who was a dragon who was a dragon who was a` (d1 0.1562, d2 0.1613, r4 0.8276)
- [en] `Recipe for a simple bread: first mix` -> ` the bread with a small amount of water and then mix it with the mixture. Then mix the mixture with the mixture and mix it with the` (d1 0.5, d2 0.7419, r4 0.069)

### context - 83.33 puan

- accuracy: 0.8333
- accuracy_short: 1.0
- accuracy_long: 0.6667
- needle: Gizli kod: 4718. Gizli şehir: Kars.

### instruction_format - 75.00 puan

- passed: 6
- total: 8
- note: Base model: yumusak degerlendirme; kontrol regex'leri heuristiktir.
- [OK] sayi ile baslama: ` 2 + 2 Ḥ` (sans 0.0256)
- [OK] liste maddesi devami: ` elma
- elma
-` (sans 0.9890)
- [X] JSON dize devami: `1", "ob": "1` (sans 0.9834)
- [OK] girintili kod devami: ` a.b.c[b]` (sans 0.6497)
- [OK] baslik sonrasi metin: ` İSTANBUL
Metin` (sans 0.9890)
- [OK] numarali liste devami: `ınar
4.ınar
4.ınar
` (sans 0.9890)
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
