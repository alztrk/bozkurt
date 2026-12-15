# Araştırma Yol Haritası (öncelik sıralı)

Kural: GPU yokken CPU deneyi + literatür; GPU gelince Faz 0 ilk iş.

## Kuyruk

1. **Faz 0 GPU profiling** (gpu-ready/queue.md) — 30 dk bütçe onaylı,
   script hazır. Engeli: GPU bütçesi.
2. **Recurrent stabilite paketi** (CPU devam): mikro deneylerde loop
   gradyan sıçramaları görüldü (max 302). Sonraki CPU adımı:
   truncated backprop (loop başına detach) + loop embedding +
   loop_lr_scale varyantlarını aynı mikro protokolde test etmek.
   Kod: deneysel flag'ler (varsayılan kapalı), ana branch kararlı kalır.
3. **P0 pilotları** (50M proxy): kontrol/loop2/deep/wide/MTP eşit-token
   ve eşit-FLOP çiftleri. GPU bütçesi kapısında.
4. **SFT matrisi E2** (maskeli validation ile lr×bütçe) — GPU kapısında;
   Dolly verisinin yeniden üretimi (Marian çevirisi GPU ister) dahil.
5. **Eval v3**: MC konum-permütasyon puanlaması (position-debiased),
   strict/normalize/exact-match ayrımı, EOS/tekrar metrikleri —
   CPU'da yazılabilir, GPU'da koşulur.
6. **Kuantizasyon (GPU'suz):** packed inference tasarımı (fake-quant
   ile gerçek packed ayrımı), INT4 ağırlık-only CPU kernel prototipi
   (SIMD) — ternary eğitimi yok.
7. **Mimari kombinasyonlar** (architectures/candidates-v2.md):
   deep+MTP, wide+loop2, recurrent+MTP1 — P0'a yalnız mikro/CPU
   eleme sonrası girer.

## Tamamlanan
- V5 kök neden + SFT düzeltmeleri (bkz. v6-research.md §1)
- Corpus denetimi (kontaminasyon 0, dedup ölçümleri)
- Kalıcı checkpoint altyapısı (mirror+sha256+retention+auto-resume)
- Aday hesapları (parametre/FLOP/KV/bellek)
- Mikro-deney turu 1 (experiments/2026-12-15-micro.md)
- Literatür taraması turu 1 (literature/2026-12-15-sweep.md)
