# Eşit-FLOP / Eşit-Metin Öğrenme Kalitesi Raporu (yerel GPU)

Ortam: RTX 3060 12GB, CUDA, Ryzen 7 5700X. Kod:
`scripts/dataset_expansion/equal_flop_experiment.py`. Metin: 24,1MB dengeli
TR+EN genel eğitim, 8,1MB held-out değerlendirme (ayrı shard'lar).
Mimari: d_model 256, 4 katman, 4 head, ffn 1024, seq 256, batch 16.
Metrik: held-out **bit/bayt (BPB)** = tokenizer'dan bağımsız kayıp.

Sınırlılık: tek seed, tek epoch ölçeği, küçük model (6–12M). Eğitim sırasında
kayıp sıçramaları görüldü (kararsızlık); aşağıdaki farklar yön bilgisidir,
kesin sıralama için çok-seed ve büyütülmüş ölçek gerekir.

## 1. İlk koşu (sabit LR, eşit-token) — GEÇERSİZ protokol

1600 adım, warmup yok, lr 3e-4. Tüm vocab'lar aynı token sayısında eğitildi
(eşit metin değil) → karşılaştırma için kullanılmaz. BPB: 8K 2,2308 ·
16K 2,2051 · 24K 2,1908 · 32K 2,1852. Kayıp eğrisi kararsızdı.

## 2. Eşit-metin (1 epoch), warmup + cosine, lr 2e-4

| Vocab | Parametre | Adım | Val loss (nat) | BPB | FLOP | Peak VRAM |
|---:|---:|---:|---:|---:|---:|---:|
| 8K | 6,24M | 2.257 | 4,454 | **2,2869** | 3,46e14 | 1,10 GB |
| 16K | 8,29M | 2.045 | 4,957 | **2,2971** | 4,17e14 | 1,65 GB |
| 24K | 10,34M | 1.946 | 5,187 | **2,2979** | 4,95e14 | 2,20 GB |
| 32K | 12,39M | 1.892 | 5,341 | **2,2946** | 5,76e14 | 2,75 GB |

Yorum: aynı metinde BPB farkı < %0,5 (gürültü aralığında), ancak büyük vocab
%66 daha fazla FLOP ve 2,5× VRAM harcıyor. Bu ölçekte tokenizer verimliliği
bayt-düzeyi kayba yansımadı.

## 3. Eşit-FLOP (bütçe 4,2e14), warmup + cosine, lr 2e-4

| Vocab | Adım | Val loss (nat) | BPB | FLOP | Peak VRAM |
|---:|---:|---:|---:|---:|---:|
| 8K | 2.736 | 4,328 | **2,2224** | 4,20e14 | 1,10 GB |
| 16K | 2.060 | 4,952 | **2,2950** | 4,20e14 | 1,65 GB |
| 24K | 1.652 | 5,307 | **2,3513** | 4,20e14 | 2,20 GB |
| 32K | 1.379 | 5,579 | **2.3971** | 4,20e14 | 2,75 GB |

Yorum: aynı FLOP bütçesinde vocab büyüdükçe BPB **kötüleşiyor** (8K en iyi,
32K en kötü; fark ~%7,9). Nedeni: sabit FLOP'ta büyük vocab daha fazla parametre
gerektirir ve daha az token işler; bu ölçekte gömme/logit maliyeti kazancı aşıyor.

## 4. Ölçek uyarısı ve öneri

Bu sonuçlar 6–12M parametreli pilot modeller içindir. Literatürde büyük
modellerde daha büyük vocab'ın faydalı olduğu bilinir; bu deney bunu
çürütmez, yalnız **küçük ölçekte eşit FLOP'ta büyük vocab'ın maliyetinin
baskın olduğunu** gösterir. 150M için mevcut 16K makul bir tabandır;
24K/32K ancak 150M ölçeğinde eşit-FLOP deneyi kazanırsa seçilmelidir.

Aynı protokol 150M'da tekrarlanmalı (RTX 3060 12GB, daha uzun koşu). Bu rapor
karar vermez; ölçümü ve sınırlarını kaydeder.
