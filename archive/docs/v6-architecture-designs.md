# V6 Mimari Adayları — Teknik Tasarım ve Doğrulanmış Hesaplar

Sayımlar `config.py` + meta-device model üzerinden hesaplandı
(2026-12-15). FLOP/token, kontrolün ölçülmüş 1,04 GFLOP'una
kalibreli analitik tahmindir (6N + dikkat ekleri); Faz 0 sonrası
profiler değerleriyle değiştirilecek.

## Doğrulanan tablo (~142M sınıfı)

| Aday | Param | Train FLOP/tok | Infer FLOP/tok ≈ | KV @2048 (bf16) | Etkin derinlik |
| --- | --- | --- | --- | --- | --- |
| Kontrol V5 (d768 L19 loop1) | 142,2M | 1,04G | 0,35G | 48,0 MB | 19 |
| Loop2 (aynı gövde ×2) | 142,2M | 2,08G | 0,70G | 95,9 MB | 38 |
| Recurrent (d1024 L10 unique ×3) | 137,9M | 2,97G | 0,35–1,05G (loop'a göre) | 97,5 MB (loop3) | 30 |
| Deep-narrow (d512 L44) | 141,9M | 1,07G | 0,36G | 74,4 MB | 44 |
| Wide-shallow (d1280 L6) | 134,9M | 0,96G | 0,32G | 26,2 MB | 6 |
| Kontrol+MTP2 | 143,4M | 1,22G | 0,35G (başlıklar atılırsa) | 48,0 MB | 19+2 başlık |

KV hesabı: pencere katmanları 512 tokenla sınırlı, global katmanlar
tam 2048; loop adaylarında her geçiş ayrı KV tutar (kod: effective
layer başına cache girdisi).

## Bellek (aktivasyon) projeksiyonu

Kontrol tepe VRAM'i 32,9 GiB (b32×2048, checkpointing kapalı);
bunun ~30 GiB'ı aktivasyon varsayılır. Katman×genişlik ölçeğiyle:

- **Loop2:** aktivasyon ×2 geçiş → ~60 GiB → **b32 sığmaz**.
  Pilot: gradient checkpointing açık veya b16×accum2 (etkin batch aynı).
- **Recurrent ×3:** ~×3 → yalnız checkpointing ile.
- **Deep-narrow:** katman×d = 44×512 / (19×768) = 1,54× → ~46 GiB →
  b16×accum2 veya checkpointing gerekir.
- **Wide-shallow:** 6×1280 / (19×768) = 0,53× → ~16 GiB aktivasyon;
  b48'e kadar pay var (Faz 0'da doğrulanır).
- **MTP2:** başlıklar yalnız 2 ek lm-head geçişi; aktivasyon etkisi küçük.

## KV cache ve inference latency

- Decode gecikmesi kabaca inference FLOP/token ile orantılıdır;
  ayrıca kernel başlatma sayısı derinlikle artar: deep-narrow en
  yavaş, wide-shallow en hızlı (FLOP oranının ötesinde launch etkisi).
- Loop2 latency: her token 2 tam geçiş → ~2× kontrol (FLOP oranıyla aynı).
- Recurrent adaptif çıkışta latency değişkendir (loop sayısına göre);
  sabit-loop çıkarımda oran FLOP tablosundaki gibidir.
- KV belleği: batch×KV@2048; 32 batch'te kontrol 1,5 GB, loop2 3,1 GB.

## Gradient stabilitesi (recurrent)

- Mevcut kod: residual init ölçeği `0,02/sqrt(2×effective_n_layers)`
  ile loop'a duyarlı (transformer.py). Bu, ikinci geçişte gradyan
  varyansını kısmen dengeler ama paylaşılan ağırlıkların gradyanı
  her iki geçişten toplanır → etkin adım büyüklüğü ~loop× büyür.
  Pilot değişkeni: `loop_lr_scale ∈ {1.0, 0.5}`.
- Truncated backprop (son k geçişten gradyan) bellek + stabilite
  için hazır desen (Huginn k=8); bizim Rmax≤4 ölçeğimizde tam
  backprop da denenebilir. İkisi de pilot matrisesine değişken girer.
- Loop embedding (geçiş indeksi gömmesi): parametre maliyeti ihmal
  edilebilir (Rmax×d ≈ 3K); Universal Transformer desenidir, ikinci
  faz değişkeni.
- Sıfırdan eğitilen loop ile zero-shot loop aynı şey değildir:
  bizim eski başarısız deneyimiz ikincisiydi (holdout 2,575→2,924).

## Eşit-FLOP pilot bütçeleri (P0, b32×2048)

Eşit-token referansı: 2000 adım (131M token) her adayda.
Eşit-FLOP adımları = 2000 × 1,04 / candidate_FLOP:

| Aday | Eşit-token adım | Eşit-FLOP adım | Eşit-FLOP token |
| --- | --- | --- | --- |
| Kontrol | 2000 | 2000 | 131M |
| Loop2 | 2000 | 1000 | 65M |
| Recurrent ×3 | 2000 | ~700 | 46M |
| Deep-narrow | 2000 | ~1950 | 128M |
| Wide-shallow | 2000 | ~2150 | 141M |
| MTP2 | 2000 | ~1700 | 111M |

50M proxy ölçekte oranlar korunur; mutlak süreler Faz 0 hızıyla
yeniden hesaplanır. MTP faktöriyeli: Kontrol+MTP2 ve kazanan gövde+MTP2.

## Aday bazında tasarım notları

- **Loop2:** Kod yolu hazır (`loop_count=2`). İlk iş gradyan normu
  izleme + checkpointing'li bellek ölçümü. Partial sharing'in uç
  hâlidir; MobileLLM-LS'deki ardışık-blok paylaşımı (her bloğu iki kez
  koş) ayrı bir ara tasarım olarak P1'de düşünülebilir.
- **Recurrent-depth:** Huginn deseni (prelude/coda + çekirdek loop +
  rastgele r eğitimi) yeni kod ister; önce Loop2 deseniyle yaklaşık
  sonuç alınır, P1 sonrası prelude/coda ayrımı onaylanırsa yazılır.
- **Deep-narrow:** Hybrid FP deseni d512'ye taşınır (yerel kv4/global kv8).
  Depth Delusion uyarısına karşı pilot kararı verir.
- **Wide-shallow:** d1280 L6, FFN 3520 (2,75×), kv 10/20. Minimal
  derinlik riski küçük-pilot literatüründe de işaretli (6 katman
  yetersiz bulunmuştu) — yine de en ucuz duvar-saati adaydır.
- **MTP2:** Mevcut paralel başlıklar (residual projeksiyon + tied head)
  kullanılır; DeepSeek ardışık varyantı ancak paralel pilot kazanç
  gösterirse ikinci aşamada yazılır.
