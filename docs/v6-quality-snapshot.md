# V6 Staging Kalite Anlık Görüntüsü (2026-12-19)

Gerçek dosyalardan (`quality_report.py`, BTID boyutları + manifestler) alınmıştır.
Yalnız tamamlanmış koleksiyonlar; sürmekte olan `finemath3_v3` hariç. Token
sayıları mevcut 16K v2 tokenizer iledir.

| Koleksiyon | Train token | Eval token | Disk (MB) |
|---|---:|---:|---:|
| tr_web_v2 | 1.906.420.676 | 0 | 10.189,8 |
| tr_web_v1 | 947.450.508 | 0 | 5.069,9 |
| finemath3_v2 | 525.210.250 | 27.904.373 | 2.651,5 |
| openwebmath_v2 | 326.022.043 | 17.449.360 | 1.668,5 |
| finemath_v1 | 258.004.844 | 13.475.971 | 1.304,5 |
| openwebmath_v1 | 258.331.587 | 13.899.424 | 1.321,7 |
| finemath3_v1 | 210.472.588 | 10.964.427 | 1.071,5 |
| synth_v1 | 101.057.820 | 0 | 357,5 |
| tr_numina_v1 | 75.430.523 | 4.003.489 | 340,4 |
| en_code_instruct_v1 | 72.647.330 | 0 | 385,7 |
| en_code_sft_v2 | 51.168.953 | 0 | 276,9 |
| synth_v2 | 48.792.070 | 0 | 192,6 |
| en_code_csn_v1 | 46.597.360 | 0 | 263,2 |
| tr_stem_dpo_v1 | 19.508.761 | 0 | 98,8 |
| en_code_sft_v1 | 18.719.356 | 0 | 104,4 |
| tr_instruct_v2 | 17.369.310 | 0 | 95,2 |
| tr_science_verified_v1 | 12.310.240 | 0 | 50,6 |
| tr_instruct_v1 | 6.358.853 | 0 | 35,3 |
| synth_supp | 4.100.761 | 0 | 31,2 |
| openstax_calc_v1 | 75.302 | 0 | 0,3 |
| **Toplam** | **4.906.049.135** | **87.697.044** | **25.509,5** |

Ana corpus (20.277B) ile birlikte kullanılabilir havuz: **25.183B token**
(TR 13.236B / EN 11.948B). Eval token'ları eğitim toplamına dahil değildir.

Notlar:
- `tr_science_v1` listede yok: doğrulanmış sürümü (`tr_science_verified_v1`)
  kullanılıyor (bkz. `verify_arith.py`).
- Eval token'ları doğal kaynaklarda doküman-hash holdout'undan gelir; ana
  corpus holdout'u ayrıca `data/subsets/holdout` altında 454.977M'dir.
- Disk, koleksiyonun tüm dosyalarını (ham metin dahil) kapsar.
