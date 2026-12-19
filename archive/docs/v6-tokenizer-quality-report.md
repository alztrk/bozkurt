# Tokenizer Kalite Raporu (50M ölçeği, yerel RTX 3060)

Protokol: `tokenizer_quality_experiment.py`, eşit-FLOP (bütçe 4,2e14), 50M
model (d=512 sınıfı, `get_model_config("50m")`), batch 16, seq 256, lr 2e-4,
warmup+cosine, fp32, **2 seed**. Metrik: held-out BPB (bit/bayt), TR ve EN ayrı.
Ham veri: `docs/v6-tokenizer-quality-50m.json`; sıçrama günlüğü: `spike_50m.csv`.

## Sonuçlar (2 seed ortalaması)

| Vocab | Parametre | Adım | BPB TR | BPB EN | BPB ort. | MFU | Peak VRAM | tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8K | 45,86M | 372 | 2,8344 | 3,0642 | 2,9493 | 0,297 | 3,6 GB | 13.738 |
| 12K | 47,90M | 356 | 2,7567 | 3,0524 | 2,9045 | 0,263 | 3,9 GB | 11.667 |
| **16K** | 49,95M | 342 | 2,7100 | 3,0816 | **2,8958** | 0,285 | 4,2 GB | 12.136 |
| 24K | 54,05M | 316 | 2,6430 | 3,3803 | 3,0116 | 0,332 | 4,8 GB | 13.028 |
| 32K | 58,14M | 293 | 2,6143 | 3,4261 | 3,0202 | 0,328 | 5,4 GB | 11.966 |

Seed dağılımı (BPB ort.): 8K [2,9238; 2,9747] · 12K [2,8559; 2,9532] ·
16K [2,8663; 2,9253] · 24K [3,0163; 3,0069] · 32K [3,0354; 3,0050].

## Yorum

- **Türkçe:** vocab büyüdükçe BPB tekdüze iyileşiyor (2,834 → 2,614; −7,8%).
  Eklemeli morfoloji daha uzun sözlükten kazanıyor.
- **İngilizce:** aksine kötüleşiyor (3,064 → 3,426; +11,8%). Eşit FLOP'ta büyük
  vocab daha az token işler (adım 372 → 293) ve gömme/logit kapasitesi artar;
  İngilizce zaten düşük token/kelime oranında olduğundan bu takas ona zarar
  veriyor.
- **Ortalama:** en iyi 16K (2,8958), 12K neredeyse eşit (2,9045). 12K–16K
  farkı seed gürültüsü (~0,05) içinde; 24K/32K'nın EN kaybı ise gürültünün
  belirgin üstünde.
- **MFU** %26–33 (fp32, RTX 3060), VRAM 3,6–5,4GB, throughput ~12K tok/s.

## Kayıp sıçramaları

Koşu bazında 3-sigma analizi (10 koşu, 3.358 adım): **hiçbir koşuda 3σ üstü
sıçrama yok**; ortalama grad norm 2,3–3,2 aralığında ve patlama göstermiyor.
Daha önceki pilotlarda görülen yüksek kayıp değerleri, adım bazlı batch
varyansıdır (loss sd ~1,6 nat); gerçek bir kararsızlık kanıtı yok. Warmup+cosine
sonrası grad norm da kontrollü.

## 150M ölçeği (T4, FP16, 1 seed)

Aynı protokol, `150m` model, T4 15,6GB, FP16 + GradScaler. Ham veri:
`docs/v6-tokenizer-quality-150m.json`.

| Vocab | Parametre | Adım | BPB TR | BPB EN | BPB ort. | MFU | Peak VRAM |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8K | 143,46M | 119 | 2,9612 | 3,9444 | 3,4528 | 0,360 | 6,2 GB |
| 12K | 146,53M | 116 | 2,8916 | 3,8751 | 3,3834 | 0,312 | 6,4 GB |
| 16K | 149,60M | 114 | 2,9924 | 3,8111 | 3,4018 | 0,313 | 6,6 GB |
| 24K | 155,74M | 109 | 2,7197 | 3,7607 | 3,2402 | 0,315 | 6,9 GB |
| 32K | 161,89M | 105 | 2,6835 | 3,7247 | **3,2041** | 0,318 | 7,3 GB |

Yorum: 150M'da ortalama BPB vocab ile iyileşiyor (32K en iyi; TR −9,4%,
EN −5,6% 8K→32K). Bu, 50M'daki EN kötüleşmesiyle çelişir. Ancak bu koşu
**tek seed ve yalnız 105–119 adım** (430–487K token) olduğundan delil zayıftır;
BPB farkları (~0,2) seed gürültüsüyle karışabilir. MFU %31–36, VRAM 6,2–7,3GB.

## 150M çok-seed özeti (16K/24K/32K, 3 seed) + 48K/64K pilot

Aynı protokol, eşit-FLOP 3,7e15, BF16, 3060. Ham veri:
`v6-tokenizer-quality-150m-grid.json`, `v6-tokenizer-quality-150m-explore.json`.

| Vocab | Seed | BPB TR | BPB EN | Ort. | Seed SD | MFU | VRAM |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16K | 3 | 2,4634 | 2,4005 | **2,4319** | 0,039 | 0,274 | 6,56 GB |
| 24K | 3 | 2,4662 | 2,4961 | 2,4811 | 0,052 | 0,394 | 6,92 GB |
| 32K | 3 | 2,4343 | 2,5025 | 2,4684 | 0,022 | 0,362 | 7,29 GB |
| 48K | 1 | 2,4035 | 2,4737 | 2,4386 | — | 0,381 | 8,13 GB |
| 64K | 1 | 2,4005 | 2,5862 | 2,4933 | — | 0,336 | 9,07 GB |

Yorum: 16K/24K/32K ortalama BPB farkları (≤0,05) **seed sapmasından (0,02–0,13)
küçüktür** → 150M eşit-FLOP'ta vocab boyutunun öğrenme kalitesine etkisi
ölçülemedi (nötr). Tek-seed pilotlarda 48K/64K da 16K'yı geçmiyor. Büyük vocab'ın
maliyeti ise net: VRAM 6,56 → 9,07 GB, gömme payı artar. Bu, "en büyük sözlük en
iyi" beklentisini desteklemez; 150M için 16K savunulabilir bir tabandır.
Kesin karar için daha uzun eğitim ve daha çok seed gerekir.

## Bağımsız donanım tekrarı: T4 (FP16, 3 seed)

Aynı protokol (150M, eşit-FLOP 3,7e15), Tesla T4 15,6GB. Ham veri:
`docs/v6-tokenizer-quality-150m-grid-t4.json`.

| Vocab | BPB TR | BPB EN | Ort. | Seed SD | MFU | VRAM | tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16K | 2,4608 | 2,3913 | **2,4261** | 0,025 | 0,350 | 6,55 GB | 9.970 |
| 24K | 2,4509 | 2,4373 | 2,4441 | 0,015 | 0,350 | 6,92 GB | 9.593 |
| 32K | 2,4336 | 2,5336 | 2,4836 | 0,040 | 0,352 | 7,29 GB | 9.290 |

**Çapraz donanım karşılaştırması (150M, 3 seed, BPB ort.):**

| Vocab | T4 (FP16) | 3060 (BF16) |
|---:|---:|---:|
| 16K | **2,4261** | **2,4319** |
| 24K | 2,4441 | 2,4811 |
| 32K | 2,4836 | 2,4684 |

İki bağımsız donanım/örtüşmeyen örnekleme yolu **16K'yı ortalama en iyi**
buluyor; 24K/32K sıralaması ölçek ve gürültüye göre değişiyor. Bu, tek-seed
pilotlardaki "büyük vocab daha iyi" izlenimini zayıflatır. TR BPB büyük vocab'ta
hafif iyileşirken EN belirgin kötüleşiyor; karışık TR/EN hedefinde 16K dengeyi
sağlıyor.

## Sınırlılıklar

- 50M: yalnız 2 seed, fp32. 150M: 1 seed, fp16, çok kısa koşu. BPB farkları
  için daha çok seed ve daha uzun eğitim gerekir.
- İki ölçek farklı sonuç verdiği için vocab kararı bu verilerle kesinleştirilemez.
- Bu rapor karar vermez; ölçümü kaydeder.
