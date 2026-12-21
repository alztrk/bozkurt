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
| `schedulefree` | `ScheduleFreeAdamW` | LR programı yerine ağırlık ortalaması (resmi v1.4 portu) |
| `schedulefree_plus` | `ScheduleFreePlus` | Polyak adımlı, LR'siz Schedule-Free (arXiv:2605.19095) |
| `scale` | `SCALE` | sütun-normlu minimalist optimizer (ICML 2026) |
| `ademamix` | `AdEMAMix` | hızlı + çok yavaş momentum |

Hepsi `src/bozkurt/optimizer.py` içinde; birim testleri
`tests/test_optimizer.py` (kuadratik yakınsama, state_dict gidiş-dönüşü).

Ek seçenekler: `--native-sf` native CUDA Schedule-Free çekirdeği
(`native/cuda/schedulefree/`), `--eval-seqs` ek bağlam uzunluklarında
değerlendirme, `--autocast fp16` T4/Turing için, `embed_scale_exp` varyant
alanı gömme üssü ablasyonu.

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
8. P0–P6 (bu tur): resmi Schedule-Free eşdeğerliği, ScheduleFree+,
   gömme üssü ablasyonu, SF hiperparametre taraması, kademeli uzun eğitim,
   ilerlemeli bağlam ve optimizer profili.

### 4.7 Alternatif hedefler (AdamW@1e-3, 600 adım, tek seed)

Ham kayıt: `checkpoints/learn_eff/objective.jsonl`. Tüm adaylar aynı
ağırlıklandırılmamış next-token doğrulama CE'si/BPB'si ile ölçüldü.

| hedef | val loss | BPB | not |
| --- | ---: | ---: | --- |
| CE + focal (γ=0,5) | **6,2616** | **2,5097** | tek pozitif, gürültü bandında |
| düz CE (kontrol) | 6,2907 | 2,5211 | |
| CE + z-loss (λ=1e-2) | 6,3412 | 2,5406 | nötr |
| CE + z-loss (λ=1e-4) | 6,3419 | 2,5414 | nötr |
| zor-token ağırlığı (p=0,5) | 6,3522 | 2,5446 | |
| focal (γ=2) | 6,3561 | 2,5464 | |
| MTP-1 (w=0,3) | 6,3737 | 2,5547 | kötü + yavaş |
| MTP-2 (w=0,3) | 6,3777 | 2,5567 | kötü + yavaş |
| zor-token ağırlığı (p=1) | 6,4501 | 2,5825 | |
| selective backprop (%50) | 8,0358 | 3,1952 | belirgin negatif |
| self-paced (eşik 2→8) | 20,6451 | 8,2177 | çöktü |

Okuma:

- MTP bu bütçede de zararlı ve adım başına daha yavaş; `docs/paper.md`'deki
  negatif sonucu bağımsız veriyle tekrarlandı.
- z-loss kaybı değiştirmedi (λ=1e-2 bile). Amacı kayıp düşürmek değil
  logit taşmasını önlemek; bu kolon yüksek LR/uzun koşuda yeniden sınanmalı.
- Selective backprop %50 bu ölçekte çok agresif: atılan tokenların bilgisi
  kaybı, kazanılan hesaptan büyük. Daha düşük oran (%)10–20) ve katman
  bazlı seçim denenmeli.
- Self-paced eşiği erken fazda neredeyse tüm tokenları dışladı; çöküş
  tasarımın sonucu, fikrin kesin reddi değil. Daha yumuşak eşik (4→8) ve
  sıcaklık 1,0 ile yeniden denenmeli.
- Focal γ=0,5 farkı (0,03 nat) tek seed gürültüsündedir; finalistte
  doğrulanmadan önerilmez.

### 4.8 Veri örnekleme (AdamW@1e-3, 600 adım, tek seed)

Ham kayıt: `checkpoints/learn_eff/sampling.jsonl`. Doküman-seviyesi örnekleme
V7 shard'larında mümkün değil (BOS/EOS hizasız); bunun yerine 16.384 pencere
lik referans model CE'siyle skorlandı ve egitimde agirlikli ornekleme yapıldı.
`alpha=0` kontrolü düzgün pencere örneklemesidir.

| strateji | val loss | BPB | TR BPB | EN BPB | not |
| --- | ---: | ---: | ---: | ---: | --- |
| uniform pencere (kontrol) | **6,2982** | **2,5240** | 2,4062 | 2,5705 | |
| TR payı %70 | 6,3055 | 2,5274 | **2,3165** | 2,6784 | TR kazancı EN kaybı |
| zorluk α=1 | 6,3128 | 2,5307 | 2,4027 | 2,5880 | nötr |
| TR payı %30 | 6,3519 | 2,5449 | 2,4646 | **2,5316** | ters yön |
| TR payı %50 | 6,3560 | 2,5472 | 2,4124 | 2,6136 | |
| zorluk α=2 | 6,4098 | 2,5681 | 2,4299 | 2,6256 | zararlı |
| anti-curriculum (α=−1) | 6,5902 | 2,6397 | 2,5561 | 2,6483 | 100 gradyan spike'ı |

Okuma:

- Bu bütçede zorluk-ağırlıklı örnekleme kazanç sağlamadı; kolay örnek vurgusu
  (anti-curriculum) hem daha kötü hem kararsız. Eğitimin çok erken fazında
  zor örnekler faydadan çok varyans getiriyor olabilir. RHO-LOSS gibi bir
  yaklaşım, eğitim ilerledikçe yeniden skorlanan skorlar gerektirir.
- TR payı bir denge değişkeni: %70 TR BPB'yi 0,09 iyileştirirken EN BPY'yi
  0,11 kötüleştiriyor. Dengeli proje için doğal karışım (~%54 TR) makul;
  hedef dil uygulamaya göre seçilmeli.
- Tek seed; 0,06 nat altı farklar yön bilgisidir.

### 4.9 Batch ölçeği

Ham kayıt: `checkpoints/learn_eff/batch_scaling.jsonl`.

| ayar | token | val loss | tok/sn |
| --- | ---: | ---: | ---: |
| batch 8, 600 adım | 1,23M | 6,2828 | 25.867 |
| batch 16, 300 adım | 1,23M | 6,6035 | 30.990 |
| batch 16, 600 adım | 2,46M | **5,9552** | 34.286 |

Okuma: batch 16 throughput'u yalnız 1,33× artırıyor (2× değil) ve eşit
token'da daha az güncelleme demek olduğu için daha kötü. Eşit duvarda iki
ayar kabaca başabaş. B_noise (~3,75K) batch 16'nın (4.096 token) altında
kaldığı için bundan sonra örneklem verimliliği kazancı beklenmez; batch 8
12 GB 3060'ta güvenli ve yeterli seçimdir.

### 4.10 Finalistler (3 seed, 1200 adım, 50M)

Ham kayıt: `checkpoints/learn_eff/finalists.jsonl`. Her tarif 3 seed
(17/1017/2017), 2,46M token.

| tarif | val loss | seed std | BPB | TR BPB | EN BPB | tok/s | duvar s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Schedule-Free + √d gömme | **5,1620** | 0,073 | **2,0361** | 1,9274 | 2,1413 | 20.533 | 124 |
| NorMuon NS-4 + √d gömme | 5,3689 | 0,075 | 2,1180 | 2,0322 | 2,2089 | 13.334 | 187 |
| AdamW WSD + √d gömme | 5,3823 | 0,097 | 2,1228 | 2,0176 | 2,2289 | 28.914 | 86 |
| AdamW cosine (taban) | 5,8248 | 0,078 | 2,2978 | 2,2132 | 2,3948 | 28.124 | 88 |

Hedef 5,6 nat'a ilk ulaşma: Schedule-Free 1,23M token; NorMuon NS-4
1,23M; AdamW WSD 1,84M; taban ulaşamadı.

Okuma:

- √d gömme ölçeği 3 seed'de de büyük kazanç: tabana göre −0,66 nat
  (Schedule-Free), seed std'nin ~8 katı. En sağlam tek bulgu bu.
- Schedule-Free + √d, eşit duvarda da en iyi: NorMuon NS-4'ten %34 daha hızlı
  ve 0,21 nat daha iyi. Muon ailesi per-token hâlâ güçlü ama 3060'ta
  duvar bütçesinde kaybediyor.
- AdamW WSD + √d, Schedule-Free'den 0,22 nat geride; fark 2 seed std'si
  mertebesinde, yani anlamlı ama kesin değil.
- Taban 61 kararlılık olayı ile en gürültülü; √d gömme koşuları 5–22 olay.

### 4.11 150M ölçek doğrulaması (üretim Hybrid FP, seq 512, batch 4, 600 adım)

Ham kayıt: `checkpoints/learn_eff/scale150m.jsonl`. Tek seed, 1,23M token
(~8 token/parametre): yön doğrulaması, nihai kalite kanıtı değil.

| tarif | val loss | BPB | TR BPB | EN BPB | tok/sn | duvar s | VRAM GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Schedule-Free + √d gömme | **6,0578** | **2,3726** | 2,2896 | 2,4947 | 8.251 | 150 | 4,64 |
| NorMuon (cubic) | 6,1189 | 2,3968 | 2,3296 | 2,4968 | 3.459 | 356 | 3,62 |
| AdamW WSD + √d | 6,1347 | 2,4027 | 2,3447 | 2,5081 | 9.827 | 134 | 4,12 |
| AdamW + √d | 6,2546 | 2,4493 | 2,3991 | 2,5603 | 8.413 | 128 | 4,12 |
| AdamW WSD | 6,3114 | 2,4713 | 2,4195 | 2,5776 | 9.105 | 135 | 4,11 |
| AdamW cosine | 6,4368 | 2,5196 | 2,4994 | 2,6226 | 9.601 | 128 | 4,12 |
| Schedule-Free | 6,5028 | 2,5450 | 2,5148 | 2,6532 | 7.805 | 159 | 4,65 |

Okuma:

- √d gömme 150M'de her optimizer'da kazanç veriyor: AdamW 6,437 → 6,255
  (−0,18), WSD 6,311 → 6,135 (−0,18), Schedule-Free 6,503 → 6,058 (−0,44).
  Etkileşim büyüklüğü tek seed'de belirsiz; yön her durumda pozitif.
- NorMuon per-token iyi (√d'siz tariflerin en iyisi) ama 2,4× yavaş; eşit
  duvarda açık farkla geride. 50M bulgusu 150M'de tekrarlanıyor.
- Schedule-Free tek başına 150M'de AdamW'den kötü (6,503 vs 6,437); 50M'deki
  eşit-duvar üstünlüğü bu bütçede/seed'de görünmüyor. √d ile birlikte en iyi.
- AdamW'de WSD, cosine'a göre −0,13; 50M'deki yön aynı.

Kapsam dışı (gerekçeli): SOAP/Shampoo (tek GPU'da adım maliyeti ve state
4–6×; literatürde uzun koşuda AdamW yetişiyor, bkz. literatür notu §1.2–1.3),
Sophia (uzun koşuda ıraksama riski), GaLore/APOLLO/LISA/ReLoRA (bu repoda ayrı
modül: `src/bozkurt/lowrank_optim.py`), aşamalı model büyütme ve LayerDrop
(aynı bütçede param/derinlik değiştirir; mimari ajanının işiyle çakışır).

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
  işler; karar için §4.3'teki eşit-duvar koşuları gerekir.
- Satır-norm (NorMuon) ile düz Muon 0,02'de neredeyse aynı; ayrım 0,005'te
  ölçülmeli.
- Lion bu bütçede AdamW'nin gerisinde; Adafactor en düşük VRAM (1,23 GiB).
- AdamW'de LR hâlâ artan yönde iyiydi (1e-3 > 3e-4 > 1e-4); ızgara üst sınırı
  genişletildi (bkz. §4.2).

### 4.2 Genişletilmiş LR ızgarası (aynı protokol)

Ham kayıt: `checkpoints/learn_eff/lr_extend.jsonl`.

| optimizer | LR | val loss | BPB | tok/sn | duvar s |
| --- | ---: | ---: | ---: | ---: | ---: |
| NorMuon (cubic) | muon 0,002 | **6,0510** | **2,4265** | 8.970 | 137 |
| Muon (satır-normsuz) | muon 0,005 | 6,0912 | 2,4422 | 9.590 | 128 |
| NorMuon (cubic, batched NS + foreach) | muon 0,005 | 6,1247 | 2,4555 | 7.910 | 156 |
| NorMuon (cubic) | muon 0,005 | 6,1844 | 2,4793 | 10.700 | 115 |
| AdamW | 1e-3 | 6,2814 | 2,5176 | 27.481 | 45 |
| Cautious AdamW | 1e-3 | 6,3641 | 2,5518 | 19.419 | 64 |
| Schedule-Free AdamW | 1e-3 | 6,3974 | 2,5636 | 21.564 | 59 |
| AdamW | 2e-3 | 6,3508 | 2,5452 | 27.481 | 45 |
| NorMuon (cubic) | muon 0,01 | 6,6089 | 2,6475 | 8.325 | 148 |
| Lion | 6e-5 | 6,6293 | 2,6564 | 23.367 | 53 |
| AdEMAMix | 1e-3 | 6,6692 | 2,6704 | 21.214 | 58 |

Notlar:

- NorMuon'un en iyi noktası 0,002 (üretim tarifiyle aynı); 0,005 ve 0,01
  monoton kötüleşiyor. LR optimumu bütçeye duyarlı, bu yüzden finalistlerde
  0,002 sabitlenir.
- Satır-norm ablasyonu: düz Muon 0,005'te 6,091, NorMuon 0,002'de 6,051;
  fark tek seed gürültüsü mertebesinde. Satır-normun katkısı bu bütçede
  kanıtlanmadı (daha uzun koşu gerekir).
- `--muon-batched-ns --adamw-foreach` bu boyutta hız kazandırmadı (ölçüm
  gürültülü; iki koşu arasında GPU yükü değişti). Tekrar ölçülmeden
  üretime alınmamalı.
- AdamW'de 1e-3 tepe; 2e-3 ve 3e-3 daha kötü. Bu bütçede AdamW'nin LR
  optimumu 1e-3 civarındadır.
- NorMuon adım başına en iyi kaybı verirken token başına 2,5–3× yavaştır.
  Eşit-duvar karşılaştırması §4.3'tedir.

### 4.3 Eşit duvar saati (GPU süresi) karşılaştırması

Bütçe: NorMuon@0,002'nin 600 adımı = 137 s (ölçülen). Diğer optimizer'lar
ölçülen tok/sn ile bu bütçeye kalibre edildi; gerçek duvar süreleri
GPU yükü yüzünden 121–175 s arasında değişti (raporda ham hâli var).
Ham kayıt: `checkpoints/learn_eff/equal_wall.jsonl`.

| optimizer | LR | adım | val loss | BPB | duvar s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Schedule-Free AdamW | 1e-3 | 1.930 | **5,4229** | **2,1744** | 175 |
| AdamW | 1e-3 | 1.840 | 5,4812 | 2,1978 | 121 |
| Lion | 1e-4 | 2.100 | 5,5027 | 2,2068 | 160 |
| Cautious AdamW | 1e-3 | 1.740 | 5,5895 | 2,2414 | 162 |
| AdEMAMix | 3e-4 | 1.900 | 5,7610 | 2,3100 | 163 |
| Adafactor | 3e-4 | 1.360 | 5,8708 | 2,3544 | 125 |
| Muon (satır-normsuz) | 0,005 | 640 | 6,0694 | 2,4337 | 120 |
| (referans) NorMuon | 0,002 | 600 | 6,0510 | 2,4265 | 137 |

**Kritik bulgu:** eşit GPU süresinde Muon ailesi geride kalıyor. Nedeni
kalite değil, adım maliyeti: Newton–Schulz her matris için ayrı çekirdek
başlatıyor ve 3060'ta ~3× yavaşlık yaratıyor. Per-token/eşit-FLOP'ta NorMuon
açık ara önde (§4.1–4.2); eşit duvarda AdamW ve Schedule-Free önde.

**NS maliyet muhasebesi (analitik, `newton_schulz_flops`):** 5 iterasyonlu
NS, 50M modelde adım başına 4,97e11 FLOP; model adımı 6,19e11 → NS modelin
%80'i. 150M'de NS 2,45e12, model 1,87e12 → NS modelin %131'i. Yani Muon
ailesinin ek maliyeti ölçekle büyüyor; bu yalnız çekirdek başlatma değil,
hesabın kendisidir. NS iterasyon bütçesini kısmak (§4.3b) en doğrudan kaldıraç.

#### 4.3b NS iterasyon bütçesi (NorMuon@0,002, 600 adım)

Ham kayıt: `checkpoints/learn_eff/ns_budget.jsonl`.

| NS adımı | mod | val loss | BPB | tok/sn | duvar s |
| ---: | --- | ---: | ---: | ---: | ---: |
| 5 | cubic | **6,0588** | **2,4296** | 8.944 | 138 |
| 4 | cubic | 6,1109 | 2,4505 | 12.945 | 95 |
| 3 | quintic | 6,1883 | 2,4812 | 14.433 | 85 |
| 3 | cubic | 6,2234 | 2,4951 | 15.420 | 80 |
| 2 | cubic | 6,3472 | 2,5444 | 17.596 | 70 |

Okuma: NS bütçesi kalite/hız arasında net bir takas sunuyor. 4 adım
−0,05 nat karşılığında 1,45× hız; 3 adım −0,16 nat / 1,7×. 2 adım belirgin
kötü. Cubic, aynı adım sayısında quintic'ten biraz daha iyi (3 adımda
6,1883 vs 6,2234; tersi beklenirdi, tek seed gürültüsü olabilir).

Eşit-duvar (138 s) doğrudan koşuları (`ns_equal_wall.jsonl`):

| ayar | adım | val loss | BPB |
| --- | ---: | ---: | ---: |
| NS-4 | 865 | 5,8054 | 2,3277 |
| NS-3 | 1.030 | 5,8569 | 2,3492 |
| NS-5 (referans, §4.3) | 600 | 6,0510 | 2,4265 |
| AdamW (referans, §4.3) | 1.840 | **5,4812** | **2,1978** |

NS bütçesini 5'ten 4'e indirmek eşit duvarda 0,25 nat geri kazandırıyor,
ama AdamW hâlâ 0,32 nat önde. Yani NS iterasyonu en büyük tek kaldıraçtır;
füzyonlu tek çekirdek olmadan Muon ailesi 50M'de eşit duvarda kazanmıyor.

### 4.3c Verimlilik teknikleri (AdamW@1e-3, 600 adım)

Ham kayıt: `checkpoints/learn_eff/efficiency.jsonl`.

| değişken | val loss | BPB | not |
| --- | ---: | ---: | --- |
| gradient accumulation 2 (mikro batch 4) | **5,9407** | **2,3819** | çok-seed doğrulaması gerekli |
| ilerlemeli dizi 64→128→256 | 6,1152 | 2,4506 | pozitif |
| ilerlemeli dizi 128→256 | 6,2205 | 2,4938 | hafif pozitif |
| taban (seq 256) | 6,2803 | 2,5172 | |
| ilk %25'te yarı katman dondurma | 6,6284 | 2,6538 | zararlı, 5 spike |

Gradient accumulation'ın 0,34 nat kazancı beklenmedik ve kuramsal olarak
aynı etkin batch'e (8) denk gelir; fark büyük olasılıkla farklı pencere
dizisinden gelen şans. Üç seed'le doğrulanmadan önerilmez. İlerlemeli dizi
uzunluğu ise hem hızlı hem daha iyi: kısa bağlamda başlamak bir müfredat
etkisi yaratıyor. Erken katman dondurma net negatif.

### 4.3d Gradyan gürültü ölçeği / kritik batch boyu

`--noise-scale` (mikro batch 256 token, 16 mikro batch):

| nokta | gradyan normu | B_noise (token) |
| --- | ---: | ---: |
| init | 8,37 | 3.774 |
| 100 adım sonra | 0,85 | 3.748 |

Yorum: gürültü ölçeği eğitim boyunca kararlı ve ~3,75K token. Mevcut eğitim
batch'i 2.048 token olduğundan kritik batch'in altındayız; McCandlish'e göre
bu bölgede batch büyütmek örneklem verimliliğini artırır. Batch 8/16
karşılaştırması `batch_scaling.jsonl`'da ölçülür. Not: B_noise basit SGD
için türetilmiştir; AdamW'de yön bilgisi olarak okunmalı.

Sınır: bu karşılaştırma erken eğitimdedir (5,4–6,1 nat bandı). Muon ailesinin
per-token avantajı uzun koşuda birikebilir; kesişme noktası §4.4'te daha uzun
bütçeyle sınanır. Ayrıca NorMuon'un duvar maliyeti uygulamaya bağlıdır:
füzyonlu/native bir NS çekirdeği bu tabloyu değiştirebilir (bkz. §6).

### 4.4 Eşit duvar, 2× bütçe (~275 s hedefi)

Ham kayıt: `checkpoints/learn_eff/equal_wall_2x.jsonl`. Gerçek duvar süreleri
GPU yükü nedeniyle 230–396 s arasında değişti; tablo olduğu gibi okunmalı.

| optimizer | LR | adım | val loss | BPB | duvar s |
| --- | ---: | ---: | ---: | ---: | ---: |
| AdamW | 1e-3 | 4.200 | **4,9506** | **1,9843** | 396 |
| Schedule-Free AdamW | 1e-3 | 3.090 | 4,9956 | 2,0029 | 291 |
| Muon (satır-normsuz) | 0,005 | 1.470 | 5,3572 | 2,1480 | 258 |
| NorMuon (cubic) | 0,002 | 1.200 | 5,4277 | 2,1766 | 230 |

Okuma: bütçe 2× olunca sıralama değişmiyor; Muon ailesi eşit duvarda
0,4–0,5 nat geride. AdamW en uzun süre koştuğu için 4,95 iyimser bir üst
sınırdır, ama Schedule-Free (291 s) bile Muon ailesinden 0,36 nat iyi
olduğundan sonuç yön olarak sağlamdır. Per-token avantaj Muon ailesinde
sürüyor (aynı token sayısında daha iyi); fark, 3060'taki adım maliyetinden
geliyor. Bu, "eşit GPU süresi" ekseninde 50M ölçeğinde Muon ailesinin
kazanmadığını gösterir.

### 4.5 LR programı ve scheduler (AdamW@1e-3, 600 adım, tek seed)

Ham kayıt: `checkpoints/learn_eff/scheduler.jsonl`.

| program | val loss | BPB | not |
| --- | ---: | ---: | --- |
| WSD (%80 sabit + cosine kuyruk) | **6,2455** | **2,5037** | en iyi |
| cosine, min-LR %30 | 6,2596 | 2,5095 | ikinci |
| cosine (varsayılan) | 6,2814 | 2,5176 | referans |
| cosine, warmup %10 | 6,2826 | 2,5188 | warmup farkı küçük |
| constant | 6,3070 | 2,5280 | |
| cosine, warmup %0 | 6,3196 | 2,5334 | warmup gerekli |
| cosine, warmup %2 | 6,3231 | 2,5338 | |
| AdamW β2=0,99 | 6,3250 | 2,5355 | |
| linear | 6,3401 | 2,5419 | |
| OneCycle | 6,3597 | 2,5491 | |
| inverse-sqrt | 6,3632 | 2,5508 | sabit bütçede zayıf |
| cosine, min-LR %0 | 6,4440 | 2,5823 | en kötü: son LR önemli |
| Schedule-Free, LR 2e-3 | 6,4333 | 2,5778 | 1e-3 en iyisi |
| AdamW β2=0,95 | 6,4566 | 2,5874 | |
| Schedule-Free, LR 3e-3 | 6,5124 | 2,6086 | |

Okuma: bu bütçede sıralama WSD ≳ cosine(minLR %30) > cosine > constant >
linear/OneCycle/inv-sqrt. En büyük tek etki son LR: min-LR %0 felaket,
%10–30 iyi. Warmup'sız eğitim hafif kötü; warmup %5–10 arası fark yok.
Tek seed ve 600 adım olduğu için 0,03 nat altı farklar yön bilgisidir.

### 4.6 Kararlılık / başlatma paketi (AdamW@1e-3, 600 adım, tek seed)

Ham kayıt: `checkpoints/learn_eff/stability.jsonl`.

| değişken | val loss | BPB | not |
| --- | ---: | ---: | --- |
| gömme × √d (`scale_embedding_by_sqrt_d`) | **5,9776** | **2,3972** | en büyük tek kazanç |
| Kaiming init | 6,1222 | 2,4549 | |
| QK-Norm | 6,2435 | 2,5028 | |
| orthogonal init | 6,2671 | 2,5121 | |
| Xavier init | 6,2743 | 2,5145 | |
| SubLN | 6,2779 | 2,5162 | |
| taban (normal 0,02 + residual ölçeği) | 6,3279 | 2,5367 | referans |
| AGC (0,01) | 6,3300 | 2,5380 | etkisiz |
| grad clip 0,5 | 6,3436 | 2,5414 | |
| gradient centralization | 6,3636 | 2,5504 | zararlı |
| grad clip 2,0 | 6,3720 | 2,5535 | |
| grad clip yok | 6,3918 | 2,5624 | |
| sandwich norm | 7,9285 | 3,1624 | büyük kayıp |

Okuma:

- Gömme ölçeği (√d) ve Kaiming init bu bütçede en kârlı iki değişiklik;
  QK-Norm ve orthogonal init de pozitif. Bu dördü birleştirilebilir
  (kombinasyon seti `stability_combo`).
- Sandwich Norm bu mimaride belirgin zararlı; SubLN küçük pozitif.
- Grad clip 1,0 civarı en iyisi; tamamen kapatmak ve çok sıkı kırpmak daha
  kötü. AGC ve gradient centralization bu bütçede kazanç göstermedi.
- **Tekrar üretilebilirlik uyarısı:** aynı konfigürasyonun iki koşusu
  (sd_cosine 6,2814 ve st_base 6,3279) 0,047 nat fark verdi. Nedeni
  SDPA/flash geri yayılımının atomik toplama içeren çekirdekleri olabilir;
  bu yüzden 0,05 nat civarı farklar tek seed'de gürültüdür. Finalistler
  en az üç seed ile koşulur.

Kombinasyon koşuları (`stability_combo.jsonl`): gömme ölçeği + Kaiming
5,9550; + QK-Norm 5,9609; + orthogonal 5,9756; gömme ölçeği + Kaiming +
QK-Norm 5,9676. Hepsi tek başına gömme ölçeğine (5,9776) yakın: asıl kazanç
gömme ölçeğinden gelir, diğerleri gürültü bandında. Residual ölçeği
×0,5 6,2638 (tabandan iyi), ×2 6,3646 (kötü) — küçük residual ölçeği hafif
pozitif, ama gömme ölçeğinin yanında ikincil.

### 4.12 P0: Schedule-Free doğruluğu ve P1: yeni optimizer adayları

**P0 (sayısal doğrulama).** Yerel `ScheduleFreeAdamW`, resmi
`schedulefree` paketi (v1.4.1, `AdamWScheduleFree`) ile karşılaştırıldı
(`tests/test_schedulefree.py`): 40 adım, iki parametre grubu, warmup 5,
weight decay 0,1, r=0,5. Parametreler, `z` ve `exp_avg_sq` tamponları
1e-7 toleransla birebir aynı. `eval()` p'yi x'e, `train()` p'yi y'ye
getiriyor; eval modunda `step()` hata veriyor (sessizce yanlış ağırlıkla
ilerlemiyor). Safetensors checkpoint resume: 15 adım + kayıt + 15 adım,
kesintisiz 30 adımla 1e-6 içinde eşdeğer. Warmup ve weight decay davranışı
resmi kaynakla aynı testte doğrulandı.

Not: bu port resmi v1.4 sürümüdür (`weight_lr_power=2`, ağırlıklı ortalama).
Bölüm 4.1'deki eski yerel SF sonuçları bu sürümle birebir karşılaştırılabilir
değildir; yeni bölümlerdeki SF sayıları resmi portla üretildi.

**P1 (600 adım, 50M, seq 256, batch 8, tek seed, gömme ölçeği yok).**
ScheduleFree+ (arXiv:2605.19095) resmi referans implementasyonuyla test
edildi ve en iyi ayarları tarandı: lr çarpanı 0,5/1/2, Adam beta2
0,95/0,99, c_warmup 0/50, Polyak beta 0/0,9, AdamC weight decay 0/20.

| optimizer | ayar | val loss | BPB | TR BPB | EN BPB | tok/sn |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| NorMuon NS-4 | muon 0,002 | **6,1096** | **2,4500** | 2,3367 | 2,4788 | 10.739 |
| AdamW WSD | lr 1e-3 | 6,2472 | 2,5047 | 2,3779 | 2,5548 | 25.756 |
| Schedule-Free | lr 1e-3 | 6,4150 | 2,5703 | 2,4642 | 2,6029 | 23.657 |
| ScheduleFree+ | lr 1,0, b2 0,99 | 6,5282 | 2,6161 | 2,4915 | 2,6768 | 11.196 |
| ScheduleFree+ | lr 1,0, b2 0,95 | 6,6044 | 2,6462 | 2,5335 | 2,6966 | 15.583 |
| SCALE | lr 1e-4 | 6,6855 | 2,6796 | 2,5778 | 2,7166 | 18.171 |

Okuma:

- ScheduleFree+ bu bütçede Schedule-Free'nin gerisinde; lr çarpanı 2 ve
  weight decay 0 açıkça zararlı (wd 0: 9,70 ve 1,7e11 gradyan normu).
  Polyak adımı erken eğitimde avantaj sağlamadı.
- SCALE ilk kez bu protokolde koşuldu: en iyi LR 1e-4 (3e-4: 7,08; 1e-3:
  7,74; 3e-5: 6,92) ve son sırada. CPU taramasındaki 1e-3 en iyisi GPU'da
  doğrulanmadı.
- NorMuon yine en iyi per-token; en yavaş (10,7k tok/sn).

### 4.13 P2: gömme ölçeği ablasyonu (50M, 600 adım, tek seed)

Yalnız giriş gömme çıktısı `d^p` ile ölçeklendi; tied çıktı başlığının
ağırlığı değişmedi (`tests/test_embedding_scale.py`: d^0,5 mevcut
`scale_embedding_by_sqrt_d` bayrağıyla birebir aynı, başlık ağırlığı sabit).
Initialization değişiklikleri bu ablasyonda yok; onlar 4.6'da ayrı ölçüldü.

| p | Schedule-Free val | SF BPB | AdamW WSD val | WSD BPB |
| ---: | ---: | ---: | ---: | ---: |
| 0,00 | 6,4144 | 2,5702 | 6,2427 | 2,5027 |
| 0,25 | 6,0980 | 2,4456 | 6,0623 | 2,4309 |
| 0,50 | **5,6090** | **2,2491** | 5,9377 | 2,3808 |
| 0,60 | 5,6151 | 2,2515 | - | - |
| 0,75 | 5,6941 | 2,2832 | 5,8483 | 2,3450 |
| 1,00 | 5,8243 | 2,3354 | **5,5195** | **2,2129** |

Okuma:

- Gömme ölçeği her iki optimizer'da da büyük kazanç; optimizer ile
  etkileşim var: Schedule-Free'nin en iyi noktası p≈0,5, AdamW WSD'nin
  en iyi noktası p=1,0 (test edilen aralığın sınırı, daha yukarısı
  denenmedi). Fark 0,09 nat (SF 5,61 vs WSD 5,52) ve tek seed.
- Tek seed gürültüsü ~0,07–0,10 nat olduğundan p=0,5 ile 0,6 arasındaki
  fark yorumlanmamalı; p=0,5'e karşı p=0 farkı (~0,8 nat) gürültünün çok
  üzerinde.
- AdamW WSD + p=1,0 bu bütçede ölçülen en iyi tekil val kaybı (5,5195).

### 4.14 P3: Schedule-Free hiperparametre taraması (aşamalı + successive halving)

Gömme p=0,5 sabit; 50M, seq 256, batch 8, tek seed. İstenen 108'lik ızgara
brute-force yerine koordinat taraması ve halving ile daraltıldı.

| aşama | adaylar | bütçe | en iyi |
| --- | --- | ---: | --- |
| A: LR | 5e-4 / 1e-3 / 2e-3 / 3e-3 | 600 | lr 1e-3 (5,6816) |
| B: beta1 | 0,90 / 0,95 / 0,98 | 600 | 0,90 (5,6810) |
| B: warmup | %1 / %2 / %5 | 600 | %5 (5,6808) |
| C: beta2 | 0,95 / 0,98 / 0,99 | 600 | 0,98 (5,7157; varsayılan 0,999 = 5,6816) |
| D: yerel ızgara | lr 7e-4, lr 1,5e-3, b1 0,80/0,85, b2 0,998, wu %10, ref | 600 | wu %10 (5,6734) |
| E: halving | wu10 / ref / lr7e-4 / b2 0,998 | 1200 | wu10 (5,0822) |
| F: halving | wu10 / b2 0,998 | 2400 | b2 0,998 (4,6812) |

Okuma:

- En iyi bölge: lr 1e-3, beta1 0,90, beta2 0,998–0,999, warmup %5–10.
  İstenen ızgaradaki beta2 0,95/0,98/0,99 ve beta1 0,95/0,98 değerleri
  varsayılandan kötü; warmup %1–2 belirgin kötü.
- 2400 adımda iki finalist neredeyse eşit (4,681 vs 4,693; fark 0,012,
  gürültü bandının altında). Bu yüzden tek bir "kazanan" hiperparametre
  seti iddia edilmiyor; varsayılana yakın bölge yeterli.
- Bu tarama tek seed'dir; seçim gürültüye duyarlıdır.

### 4.15 P4: uzun eğitim doğrulaması (kademeli eleme, 50M)

Adaylar P1–P3'ün liderleri; aynı veri sırası, tokenizer ve doğrulama seti.
İlk eleme 1200 adım (2,46M token), ikinci eleme 4883 adım (10,0M token),
tek seed (17).

| aşama | aday | val loss | BPB | tok/sn | duvar s |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Schedule-Free + √d | **5,0705** | **2,0330** | 24.388 | 101 |
| 1 | AdamW WSD + d^1 | 5,1177 | 2,0517 | 26.962 | 91 |
| 1 | NorMuon NS-4 + √d | 5,3047 | 2,1271 | 13.235 | 186 |
| 1 | ScheduleFree+ + √d | 5,5925 | 2,2415 | 19.998 | 123 |
| 2 | Schedule-Free + √d | **4,3749** | **1,7536** | 24.090 | 416 |
| 2 | AdamW WSD + d^1 | 4,4984 | 1,8032 | 28.588 | 351 |

Okuma:

- Schedule-Free + √d iki kesimde de lider; 10M token'da WSD'den 0,12 nat iyi.
- NorMuon per-token ikinci sırada ama en yavaş; eşit duvarda daha da geride.
- ScheduleFree+ bu ölçekte sonuncu; Polyak adımı kısa koşuda avantaj vermedi.
- 50M-token finalistler (2 tarif × 3 seed) ve 150M (20M token) doğrulaması bu
  oturumda koşulmadı; `notebooks/learning_efficiency_colab.ipynb` içinde hazır.
  Bu yüzden "finalist" iddiası yok.
- 10M-token kesimi 16,7M token'lık eğitim havuzunun ~0,6 epoch'udur; 50M-token
  aşaması ~3 epoch olur (tekrar riski, bkz. §6).

### 4.16 P5: ilerlemeli bağlam (512 → 1024 → 2048)

Schedule-Free + √d, 1200 adım, aynı token (4,92M) ve adım başına aynı token
(4096; aşamaya göre batch 8/4/2). Sabit 512 kontrolü aynı bütçede.

| koşu | BPB@512 | BPB@1024 | BPB@2048 | duvar s |
| --- | ---: | ---: | ---: | ---: |
| sabit 512 | **1,9239** | **1,9198** | 1,9497 | 161 |
| 512→1024→2048 | 1,9458 | 1,9412 | **1,9500** | 169 |

Okuma:

- Eşit token ve eşit duvarda ilerlemeli bağlam kazanç vermiyor: 512 ve
  1024'te biraz kötü, 2048'de başabaş. Önceki turdaki "ilerlemeli dizi
  pozitif" bulgusu bu optimizer/ölçek/bütçede tekrarlanmadı.
- Uzun bağlam kalitesi (BPB@2048) eşit; ilerlemeli eğitim 2048'de yalnız
  400 adım gördüğü için bu bütçede beklenen bir sonuç.
- Sabit-512 modelinin 2048'de değerlendirilmesi RoPE ile mümkün ve kayıp
  makul; "eğitilmediği uzunlukta çöker" varsayımı burada doğrulanmadı.

### 4.17 P6: optimizer maliyeti, bellek trafiği ve native CUDA çekirdeği

Uçtan uca (50M, seq 256, batch 8, RTX 3060):

| yol | optimizer ms/adım | toplam ms/adım | optimizer payı |
| --- | ---: | ---: | ---: |
| saf PyTorch döngü | 16,54 | 82,50 | %20,1 |
| native CUDA | **5,38** | **72,69** | **%7,4** |

Saf optimizer (50M parametre, 50 iterasyon, aynı gradyanlar):

| uygulama | ms/adım |
| --- | ---: |
| Schedule-Free native CUDA | **4,57** |
| AdamW fused | 4,44–4,89 |
| AdamW foreach | 12,7 |
| Schedule-Free resmi foreach | 14,55 |
| Schedule-Free resmi (foreach yok) | 15,65 |
| Schedule-Free yerel döngü | 15,62–16,5 |

Bellek ve allocation:

- Yerel döngü adım başına ~1,81 GB trafik, etkin 115 GB/s (3060 ~360 GB/s
  tepe) → gecikme/başlatma sınırlı, bant genişliği değil.
- Adım başına 191 MiB geçici allocation (`aten::div`; en büyük parametre
  32 MiB) → native çekirdekte 0 MiB.
- Native çekirdek: 1,40 GB/adım, etkin 305 GB/s.

Native çekirdek `native/cuda/schedulefree/` altında (`sf_adamw.cu/.cpp/.h`,
`sf_ops.py`, `bench.py`): parametre başına tek fused kernel (ikinci moment,
normalize, weight decay, ortalama lerp'i, güncelleme, z adımı). ATen'in
yuvarlama sırası `__fmul_rn/__fadd_rn/fmaf` ile birebir eşlendi; sonuç saf
PyTorch yoluyla **bit düzeyinde aynı** (bench farkı 0,0; 600 adımlık pilot
val 5,6090 iki yolda da aynı). Hızlanma 3,4–3,65×. Pilot `--native-sf` ile
kullanır.

Karar: optimizer payı %20 ile anlamlı darboğazdı; çekirdek geliştirildi ve
pay %7'ye indi. Daha ileri native çalışma gerekmiyor. NorMuon ikincil aday
olarak kalıyor (NS maliyeti düşürülmeden varsayılan yapılmamalı).

### 4.18 P0-native: 50M/150M doğrulama, dtype, checkpoint, CUDA Graphs

`scripts/bench_sf_native.py` (tek GPU, izole). Saf optimizer adımı (aynı
parametre şekilleri ve gradyanlar, 30 iterasyon):

| model | mimari | PyTorch SF | native SF | fused AdamW | hızlanma |
| --- | --- | ---: | ---: | ---: | ---: |
| 50M | dense | 18,35 ms | **6,03 ms** | 5,34 ms | 3,04× |
| 50M | hybrid_fp | 21,76 ms | **7,18 ms** | 5,79 ms | 3,03× |
| 150M | dense | 49,05 ms | **13,80 ms** | 13,67 ms | 3,55× |
| 150M | hybrid_fp | 46,95 ms | **13,62 ms** | 14,65 ms | 3,45× |

Native, her iki ölçekte de fused AdamW seviyesinde; PyTorch SF'ye göre
3–3,6× hızlı. 150M'de kazanç daha büyük çünkü Python döngüsünün parametre
başına yükü parametre sayısıyla doğrusal büyürken kernel tek geçişte kalıyor.

Doğruluk ve dayanıklılık:

- **Dtype**: fp32 parametrede native kabul edilir ve state fp32 kalır
  (`z`, `exp_avg_sq`); bf16 parametrede native reddeder (0/2) ve PyTorch
  yoluna düşer. Üretimde parametreler fp32 olduğundan state her zaman
  fp32'dir.
- **Checkpoint/resume**: native ile 20 adım + kayıt + 20 adım, kesintisiz
  40 adımla 1,5e-8 içinde eşdeğer (safetensors biçimli state_dict).
- **CUDA Graphs**: native adımlar grafe alınabiliyor; replay ile eager
  yürütme arasında fark 0,0 (p, z, v bit düzeyinde aynı). Sınır: grafikte
  host tarafındaki `k`, `ckp1`, `weight_sum` donar; tam eğitim grafiği için
  bu skalerlerin cihazda tutulması veya parça parça yeniden yakalama gerekir.
- **Varsayılan**: pilot uzantı varsa native adımı otomatik açar
  (`--no-native-sf` kapatır, `--native-sf` zorlar).

Farklı batch / bağlam / grad accumulation (50M, 150 adım, bf16, native):

| yapılandırma | token/adım | tok/sn | VRAM GiB |
| --- | ---: | ---: | ---: |
| batch 8, accum 1, seq 256 | 2.048 | 22.080 | 1,61 |
| batch 16, accum 1, seq 256 | 4.096 | 36.382 | 2,54 |
| batch 8, accum 4, seq 256 | 8.192 | 33.763 | 1,80 |
| batch 8, accum 1, seq 512 | 4.096 | 35.430 | 2,55 |

Optimizer maliyeti yalnız parametre sayısına bağlıdır; bu yapılandırmalar
model tarafını ve adım başına Python yükünün amortismanını değiştirir.
Kısa koşularda tok/sn ±%20 dalgalanır (paylaşımlı GPU), bu yüzden
native/PyTorch farkı buradan okunmaz; mikrobench (6,03 vs 18,35 ms) esastır.

### 4.19 P1: 50M-token uzun eğitim (50M model, seq 256, batch 8)

Üç aday, aynı veri sırası/tokenizer/doğrulama, 24.414 adım = 50,0M token
(eğitim havuzunun ~3 epoch'u; doğrulama ayrı). Tek seed ön eleme:

| aday | val loss | BPB | TR BPB | EN BPB | tok/sn | duvar s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SF + √d (native) | **3,8417** | **1,5398** | 1,3186 | 1,7055 | 28.369 | 1768 |
| SF + √d + ilerlemeli bağlam | 3,8494 | 1,5428 | 1,3302 | 1,7158 | 21.995 | 2279 |
| AdamW WSD + d^1 | 4,1044 | 1,6451 | 1,4369 | 1,7965 | 23.737 | 2113 |

İlerlemeli bağlam eşit kalitede (0,008 nat, gürültü) ama %22 daha yavaş;
eşit GPU süresinde geride kaldığı için finalist doğrulamasına alınmadı.
WSD tek farklı optimizer olarak 0,26 nat geride.

Üç seed (17 / 1017 / 2017, aynı bütçe):

| aday | val loss (3 seed) | std | BPB | TR BPB | EN BPB |
| --- | ---: | ---: | ---: | ---: | ---: |
| SF + √d (native) | **3,9112** | 0,0636 | **1,5428** | 1,3737 | 1,7131 |
| AdamW WSD + d^1 | 4,1695 | 0,0626 | 1,6445 | 1,4918 | 1,7933 |

Okuma:

- 0,258 nat fark, seed standart sapmasının ~4 katı ve ortalamanın standart
  hatasının (~0,036) ~7 katı: Schedule-Free + √d 50M-token rejiminde de
  WSD'den belirgin şekilde iyi.
- Aynı zamanda %19 daha hızlı (28,4k vs 23,7k tok/sn): eşit token ve eşit
  GPU süresinde avantaj aynı yönde.
- İlerlemeli bağlam uzun koşuda da kazanç getirmedi; kısa bütçedeki P5
  sonucuyla tutarlı.
- Aynı seed'de 10M token 4,3749 → 50M token 3,8417: doğrulama kaybı ~3
  epoch sonrası da düşmeye devam etti; bu bütçede aşırı öğrenme işareti yok.

### 4.20 P2: FP16 + dinamik loss scaling ve bf16 CE (50M, 300 adım, tek seed)

| değişken | val loss | BPB | tok/sn | VRAM GiB | nonfinite |
| --- | ---: | ---: | ---: | ---: | ---: |
| bf16 referans (CE fp32) | 6,3820 | 2,5808 | 31.447 | 1,61 | 0 |
| bf16 CE (fp32 kopya yok) | 6,2230 | 2,5165 | 32.581 | 1,54 | 0 |
| fp16 + dinamik loss scaling | 6,2087 | 2,5106 | 31.141 | 1,61 | 0 |

Okuma:

- FP16 + dinamik ölçekleme kararlı çalışıyor: taşma nedeniyle duran koşu yok,
  nonfinite 0. Kalite farkı tek seed'de gürültü içinde; yol çalışıyor.
- `ce_fp32=False` fp32 logits kopyasını kaldırır: VRAM −0,07 GiB (~%4,5),
  tok/sn ~%3,6. Kayıp matematiksel olarak aynı, ama logit gradyanı bf16'ya
  yuvarlanır; kalite farkı (±0,16) tek seed'de gürültüdür ve varsayılan
  yapılmadı.
- Bu bölümde kalan P2 maddeleri uygulanmadı (gerekçe): fused linear CE
  (head GEMM'i zaten cuBLAS; kazanç yalnız logits trafiğinde ~%5 ve Liger
  opsiyonel olarak mevcut), fused SwiGLU/RoPE entegrasyonu (çekirdekler
  motorda var ama PyTorch model yoluna bağlı değil; paylaşılan model
  dosyalarını değiştirmek gerekir), workspace reuse ve fused grad clip
  (profilde asıl israf olan adım başı allocation native kernel ile zaten
  0'a indi; `clip_grad_norm_` foreach kullanıyor).

### 4.21 P1: 150M ölçek doğrulaması (Hybrid FP, seq 512, batch 4)

20M token (9.766 adım), tek seed, üretim mimarisi:

| aday | val loss | BPB | TR BPB | EN BPB | tok/sn | duvar s | VRAM GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SF + √d (native) | **4,1352** | **1,6191** | 1,4643 | 1,8038 | 9.837 | 2036 | 4,12 |
| AdamW WSD + d^1 | 4,5543 | 1,7834 | 1,6712 | 1,9583 | 9.758 | 2053 | 4,12 |

Okuma:

- 50M-token rejimindeki yön 150M'de de aynı: SF + √d 0,42 nat iyi.
- Gradyan normu SF'de 1,15, WSD'de 3,98; WSD'nin daha salınımlı olduğu
  görülüyor (duvar süreleri aynı, tok/sn eşit).
- 20M token 150M modelde çok erken bir bütçedir (0,13 token/parametre);
  bu bir yön doğrulamasıdır, nihai kalite kanıtı değil. Tek seed'dir.

### 4.22 Warmup: sabit adım mı, oransal mı? (50M, 10M token, tek seed)

| warmup | val loss | BPB |
| --- | ---: | ---: |
| sabit 500 adım | **4,3623** | **1,7486** |
| sabit 2000 adım | 4,3653 | 1,7497 |
| oransal %10 (488 adım) | 4,3702 | 1,7517 |

Okuma:

- Üç seçenek arasındaki fark ≤0,008 nat: warmup uzunluğu bu ölçekte
  hassas bir değişken değil. Uzun koşularda warmup'ı oransal büyütmek
  gereksiz; ~1000 sabit adım (veya %5–10 tavanlı) yeterli.

### 4.23 P1: 200M-token uzun doğrulama ve aşırı öğrenme sınırı

En iyi aday (SF + √d, native), 50M model, 97.656 adım = 200M token; her
10.000 adımda 2-batch doğrulama (gürültülü, eğilim için):

| token | 20,5M | 41,0M | 61,4M | 81,9M | 102,4M | 122,9M | 143,4M | 163,8M | 184,3M |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| val loss | 4,6261 | 4,3513 | **4,3065** | 4,3688 | 4,4824 | 4,6295 | 4,7849 | 4,9733 | 5,1420 |

Son 8-batch değerlendirme (200M token): val 4,7265, BPB 1,8946
(TR 1,5884 / EN 2,1237), 31.866 tok/sn, duvar 6294 s, VRAM 1,61 GiB,
MFU %40,9, gnorm ortalama 1,41 (maks 6,09), nonfinite 0.

Okuma:

- Doğrulama ~61M token'da (2-batch) en düşük, sonra tekdüze kötüleşiyor:
  16,7M token'lık eğitim havuzunda faydalı bütçe ~50–60M token (~3,5 epoch).
  200M token = ~12 epoch ve belirgin aşırı öğrenme.
- Bu yüzden 200M koşusu "daha iyi model" değil, veri sınırının ölçümüdür.
  Yeni veri toplama kapsam dışı olduğu için daha uzun bütçe önerilmez.
- 2-batch eğri ile 8-batch final değerleri farklı değerlendirme boyutlarıdır;
  mutlak değerler değil, eğrinin şekli yorumlanmalı.

### 4.24 P4: nihai değerlendirme tablosu

Pratik bf16 tepe ölçümü: 4096³ matmul, RTX 3060, 23,53 TFLOP/s (MFU paydası).

| aday | bütçe | val loss | BPB | TR BPB | EN BPB | tok/sn | duvar s | VRAM GiB | MFU % | gnorm | nonfinite |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SF + √d (3 seed) | 50M tok | **3,9112 ± 0,0636** | **1,5428** | 1,3737 | 1,7131 | 28.369 | 1772 | 1,61 | 36,4 | 1,12 | 0 |
| AdamW WSD + d^1 (3 seed) | 50M tok | 4,1695 ± 0,0626 | 1,6445 | 1,4918 | 1,7933 | 29.080 | 1757 | 1,60 | 37,3 | 0,84 | 0 |
| SF + √d + ilerlemeli (1 seed) | 50M tok | 3,8494 | 1,5428 | 1,3302 | 1,7158 | 21.995 | 2279 | 1,60 | 28,2 | 1,17 | 0 |
| SF + √d (150M, 1 seed) | 20M tok | **4,1352** | **1,6191** | 1,4643 | 1,8038 | 9.837 | 2036 | 4,12 | 36,1 | 1,15 | 0 |
| AdamW WSD + d^1 (150M, 1 seed) | 20M tok | 4,5543 | 1,7834 | 1,6712 | 1,9583 | 9.758 | 2053 | 4,12 | 35,9 | 3,98 | 0 |
| SF + √d (200M token) | 200M tok | 4,7265 | 1,8946 | 1,5884 | 2,1237 | 31.866 | 6294 | 1,61 | 40,9 | 1,41 | 0 |

Optimizer/kernel süreleri (saf adım): 50M'de native 6,03 ms (PyTorch SF
18,35; fused AdamW 5,34); 150M'de native 13,80 ms (PyTorch SF 49,05; fused
AdamW 13,67). Checkpoint/resume farkı 1,5e-8. Hedefe ulaşma: 200M koşusunda
4,31 hedefine 61,44M token'da ulaşıldı.

Not: "olay" (spike) sayacı uzun koşularda eğitim kaybı düşerken sık tetiklenir
ve karşılaştırma için güvenilir değildir; kararlılık için nonfinite=0 ve
gradyan normu kullanılmalı.

## 5. Sonuç ve öneriler

1. **Eşit token/FLOP:** NorMuon@0,002 en iyi optimizer (50M: 6,05 vs AdamW
   6,28). NS-4 ~1,45× hız, −0,05 nat.
2. **Eşit GPU süresi:** Muon ailesi kazanamıyor. NS maliyeti model
   FLOP'unun %80'i (50M), %131'i (150M). 3-seed finalist: Schedule-Free +
   √d 5,162; NorMuon NS-4 + √d 5,369; AdamW WSD + √d 5,382; taban 5,825.
3. **LR programı:** WSD ≥ cosine(min-LR %30) > cosine; son LR'yi %0'a
   indirmekten kaçın; warmup %5–10.
4. **Stabilite:** √d gömme en büyük ve tekrarlanan kazanç (−0,44…−0,66);
   QK-Norm/Kaiming küçük pozitif; sandwich norm zararlı; grad clip ≈1;
   AGC ve gradient centralization kazanç göstermedi.
5. **Hedef:** focal γ=0,5 marjinal; z-loss nötr; MTP negatif; selective
   backprop ve self-paced bu haliyle negatif.
6. **Örnekleme:** zorluk-ağırlıklı örnekleme bu bütçede kazanç yok;
   TR/EN payı bir denge değişkeni.
7. **Verimlilik:** ilerlemeli dizi uzunluğu pozitif; erken katman
   dondurma negatif; gradient accumulation'ın 0,34 nat'ı doğrulanmalı.
8. **B_noise ≈ 3,75K token:** batch 8 kritik batch'in altında; batch 16
   örneklem kazancı veriyor ama duvar saatinde başabaş.
9. **Gömme ölçeği (yeni ablasyon):** optimizer ile etkileşimli; Schedule-Free
   için p≈0,5, AdamW WSD için p=1,0 en iyi. p=0'a göre kazanç 0,4–0,8 nat.
10. **ScheduleFree+:** bu ölçekte Schedule-Free'nin gerisinde (600 adım:
    6,53 vs 6,42; 1,2M token: 5,59 vs 5,07); varsayılan yapılmamalı.
11. **SCALE:** bu protokolde son sırada (en iyi LR 1e-4, 6,69); varsayılan
    aday değil.
12. **SF hiperparametreleri:** lr 1e-3, beta1 0,90, beta2 0,998–0,999,
    warmup %5–10. İstenen ızgaradaki beta1 0,95/0,98, beta2 0,95/0,98/0,99 ve
    warmup %1–2 daha kötü.
13. **Uzun eğitim:** 10M token'da Schedule-Free + √d 4,375; WSD + d^1 4,498.
    50M-token finalistler ve 150M doğrulaması Colab notebook'unda.
14. **İlerlemeli bağlam:** 512→1024→2048 bu bütçede kazanç yok (BPB@2048
    1,9497 vs 1,9500); önceki pozitif bulgu tekrarlanmadı.
15. **Native Schedule-Free:** optimizer payı %20,1 → %7,4; bit düzeyinde
    eşdeğer, 3,4–3,65× hızlı. Pilot `--native-sf` ile kullanır.
16. **50M-token uzun eğitim (3 seed):** Schedule-Free + √d 3,911 ± 0,064;
    AdamW WSD + d^1 4,170 ± 0,063 (fark 0,258 nat). SF aynı zamanda %19
    daha hızlı. İlerlemeli bağlam eşit kalitede ama %22 yavaş.
17. **150M (20M token, tek seed):** SF + √d 4,1352 vs WSD + d^1 4,5543
    (−0,42 nat); tok/sn eşit, WSD'nin gradyan normu 3,5× yüksek.
18. **Warmup:** sabit 500 / sabit 2000 / oransal %10 arasındaki fark ≤0,008
    nat (10M token). Uzun koşuda warmup'ı oransal büyütmek gereksiz.
19. **200M-token:** aşırı öğrenme; doğrulama ~61M token'da en iyi (4,31),
    200M sonunda 4,73. Sabit V7 havuzunda faydalı bütçe ~50–60M token.
20. **MFU:** %28–41 (ölçülen pratik bf16 tepe 23,53 TFLOP/s). SF+√d %36,4
    (50M) ve %36,1 (150M); ilerlemeli bağlam %28,2.

**Nihai tarif (ölçülen):** Schedule-Free AdamW + native CUDA kernel, lr 1e-3,
beta2 0,998, ~1000 adım warmup, sabit program, gömme p=0,5; bütçe ~50M token
(veri havuzu sınırı). 150M'de aynı tarif 0,42 nat önde.

**Önerilen 50M tarifi (ölçülen):** Schedule-Free AdamW, LR 1e-3, beta2 0,998,
warmup %5–10, sabit program (kendi ortalamasını tutar), gömme p=0,5; isteğe
bağlı QK-Norm ve native kernel. AdamW WSD + d^1 kısa bütçede denk/iyi bir
alternatif.

**Açık sorular:** 50M-token finalist sıralaması ve 150M doğrulaması (Colab);
√d gömmenin uzun koşuda kalıcılığı; WSD için p>1; ScheduleFree+'ın daha uzun
koşuda toparlanıp toparlanmadığı; native kernelin çok-seed eşdeğerliği.

## 6. Sınırlar

- Pilotlar erken eğitimdir (≤2,5M token, 8–50 token/parametre) ve tek veri
  karışımı kullanır.
- Ekranlar tek seed; gürültü ±0,05–0,10 nat; yalnız finalistler 3 seed.
- GPU paylaşımlı; duvar süreleri değişken. Eşit-duvar adım sayıları ölçülen
  tok/sn ile kalibre edildi, gerçek süreler raporda ham hâliyle var.
- SDPA geri yayılımı deterministik değil: aynı konfig iki kez 0,047 nat
  fark verdi.
- Nihai holdout ve benchmark setleri hiperparametre seçiminde kullanılmadı;
  bu yüzden benchmark performansı bu protokolde raporlanmadı.
- 150M koşuları tek seed ve Hybrid FP iledir; pencere etkisi seq 512'de tam
  test edilmedi (pencere 512).
- Doküman-seviyesi örnekleme V7 shard hizasızlığı (BOS/EOS) nedeniyle
  yapılamadı; pencere seviyesine inildi.
- 50M-token finalistler (2 tarif × 3 seed) ve 150M 20M-token doğrulaması bu
  oturumda koşulmadı; `notebooks/learning_efficiency_colab.ipynb` ile Colab'da
  çalıştırılabilir. Bu yüzden bu raporun en uzun yerel bütçesi 10M token'dır.
- 10M-token kesimi eğitim havuzunun (~16,7M token) ~0,6 epoch'udur; 50M-token
  aşaması ~3 epoch olur ve doğrulama dağılımından sapma riski taşır.
- P2 gömme ablasyonu ve P3 hiperparametre taraması tek seed'dir; seçim
  gürültüye duyarlıdır.
- P5 tek bütçede (4,92M token) ve tek seed'dir; ilerlemeli eğitimin 2048
  aşaması yalnız 400 adım görür.
- Native kernel PyTorch yoluyla bit düzeyinde aynıdır (bench), ama uçtan uca
  600 adım karşılaştırması tek seed'dir.
- 150M ve 200M koşuları tek seed'dir; 200M doğrulama eğrisi 2-batch
  tahminidir (final değer 8-batch).
- MFU, tek ölçümlük pratik bf16 matmul tepesine (23,53 TFLOP/s) göredir;
  teorik tepe değildir.
- P3 (MoE ve alternatif mimariler) bu oturumda tamamlanmadı: MoE modülü
  (`src/bozkurt/model/moe.py`) modele bağlı değil; entegrasyon paylaşılan
  mimari dosyalarını değiştirir ve bu oturumun GPU kuyruğu P1/P2 ile doluydu.
  Mevcut GQA/RWKV-7/hibrit attention deneyleri korunuyor.
