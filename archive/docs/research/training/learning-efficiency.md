# Öğrenme Verimliliği Araştırması (V7 verisi, RTX 3060)

Durum: sürüyor (2026-12-20). Bu dosya protokolü ve ölçülen sonuçları birlikte
tutar. Ham kayıtlar: `checkpoints/learn_eff/*.jsonl` (her koşu tek satır JSON).

## 1. Soru ve başarı ölçütü

Aynı parametre, token ve GPU bütçesinde daha düşük doğrulama kaybı ve BPB elde
etmek. Her aday aynı ağırlıklandırılmamış next-token doğrulama CE'si ve BPB ile
değerlendirilir. Distilasyon/öğretmen LLM kullanılmaz. Nihai holdout ve
benchmark setleri hiperparametre seçiminde tüketilmez; pilotlar
`data/tokenized_v7` eğitim shard'larının son %10'undan ayrılan doğrulama
pencerelerini kullanır.

## 2. Deney altyapısı

`scripts/learn_eff_pilot.py`:

- **Veri**: 9 alan × 2 shard (TR/EN genel, kültür, tarih, matematik, kod) ≈
  16,7M eğitim tokenı; her shard'ın sonu doğrulamaya ayrılır
  (TR ≈ 1,0M / EN ≈ 1,3M token).
- **Model**: `--model-size` (varsayılan 50M: d512, 13 katman, 8 baş).
- **Eşit bütçe eksenleri**: eşit token (varsayılan 600–1500 adım ×
  batch 8 × seq 256), eşit FLOP (tüm dense adaylar aynı 6NT + dikkat
  işini yapar; optimizer'ın ek hesabı duvar saatinde görünür), eşit
  duvar saati (token/sn ve hedefe ulaşma süresi raporlanır).
- **Metrikler**: train loss, val loss, TR/EN/ortak BPB, perplexity,
  throughput, FLOP, tepe VRAM, gradyan normu (kırpma öncesi),
  loss/grad spike sayısı, NaN/Inf sayısı, hedefe ulaşmak için token
  (val eğrisi açıksa), duvar süresi.
- **Seed**: ekranlarda tek seed; finalistlerde en az üç seed.

Optimizer koşuları:

| ad | sınıf | not |
| --- | --- | --- |
| `adamw` | `torch.optim.AdamW` (fused) | üretim referansı |
| `normuon` | `HybridMuonAdamW` | mevcut üretim adayı (satır-normlu) |
| `muon` | `HybridMuonAdamW(row_norm=False)` | satır-norm ablasyonu |
| `lion` | `Lion` | tek state, işaret güncellemesi |
| `cautious` | `CautiousAdamW` | işaret uyumlu koordinat maskesi |
| `adafactor` | `Adafactor` | faktöre ayrılmış ikinci moment |
| `schedulefree` | `ScheduleFreeAdamW` | LR programı yerine ağırlık ortalaması |
| `ademamix` | `AdEMAMix` | hızlı + çok yavaş momentum |

Hepsi `src/bozkurt/optimizer.py` içinde; birim testleri
`tests/test_optimizer.py` (kuadratik yakınsama, state_dict gidiş-dönüşü).

## 3. Deney setleri

1. `optimizer_screen` — optimizer × LR ızgarası, 600 adım.
2. `scheduler` — cosine/constant/linear/WSD/inv-sqrt/OneCycle, warmup
   oranı {0, 2, 5, 10}%, min LR oranı {0, 0.1, 0.3}.
3. `stability` — QK-Norm, sandwich norm, SubLN, gömme ölçeği, orthogonal/
   Xavier/Kaiming init, residual ölçeği, grad clip {0.5, 1, 2, yok},
   gradient centralization, AGC.
4. `objective` — CE; z-loss; focal; zor-token ağırlıklama; selective
   backprop; self-paced; MTP-1/2.
5. `sampling` — doküman zorluğuna göre örnekleme (α = 0, 1, 2, −1) ve
   TR payı {30, 50, 70}%.
6. `efficiency` — gradient accumulation eşdeğerliği, ilerlemeli dizi
   uzunluğu (64→128→256), erken katman dondurma.
7. Finalistler: en iyi optimizer/scheduler/kararlılık adayları üç seed,
   1500 adım; sonra 150M kısa doğrulama.

## 4. Sonuçlar

### 4.1 Optimizer × LR taraması (50M, 600 adım, seq 256, batch 8, tek seed)

Ham kayıt: `checkpoints/learn_eff/optimizer_screen.jsonl`. Doğrulama: eğitim
shard'larının sonundan ayrılmış 2,3M token (TR+EN), 8 batch × 2 dil.

| optimizer | LR | val loss | BPB | TR BPB | EN BPB | tok/sn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NorMuon | muon 0,005 | **6,0995** | **2,4455** | 2,3325 | 2,4807 | 7.761 |
| AdamW | 1e-3 | 6,2814 | 2,5176 | 2,3922 | 2,5691 | 19.665 |
| Schedule-Free AdamW | 1e-3 | 6,3394 | 2,5408 | 2,4229 | 2,5818 | 16.823 |
| Cautious AdamW | 1e-3 | 6,3634 | 2,5515 | 2,4322 | 2,5964 | 21.308 |
| Adafactor | 3e-4 | 6,4216 | 2,5731 | 2,4679 | 2,6186 | 15.258 |
| AdamW | 3e-4 | 6,5561 | 2,6270 | 2,5379 | 2,6538 | 29.960 |
| Lion | 1e-4 | 6,5832 | 2,6378 | 2,5442 | 2,6616 | 27.095 |
| AdEMAMix | 3e-4 | 6,7503 | 2,7040 | 2,6097 | 2,7157 | 15.934 |
| NorMuon | muon 0,02 | 6,8620 | 2,7475 | 2,6641 | 2,7681 | 8.042 |
| Muon (satır-normsuz) | muon 0,02 | 6,8702 | 2,7509 | 2,6708 | 2,7688 | 6.808 |
| NorMuon | muon 0,05 | 7,0977 | 2,8409 | 2,7549 | 2,8729 | 8.404 |

Okuma:

- NorMuon LR'a çok duyarlı: 0,005 en iyi; 0,02'de gradyan normu 5,0;
  0,05'te 14,6 ve kayıp belirgin kötü. Üretim tarifi 0,002'dir
  (`docs/paper.md`); bu bütçede 0,002–0,005 bandı test edilmeli.
- NorMuon en iyi kaybı verirken token başına ~2,5× yavaştır (NS, her matris
  için ayrı çekirdek). **Eşit duvar saatinde** AdamW aynı sürede ~2,5× token
  işler; karar için §4.2'deki eşit-duvar koşuları gerekir.
- Satır-norm (NorMuon) ile düz Muon 0,02'de neredeyse aynı; ayrım 0,005'te
  ölçülmeli.
- Lion bu bütçede AdamW'nin gerisinde; Adafactor en düşük VRAM (1,23 GiB).
- AdamW'de LR hâlâ artan yönde iyiydi (1e-3 > 3e-4 > 1e-4); ızgara üst sınırı
  genişletildi (bkz. §4.2).

