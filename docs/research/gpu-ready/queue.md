# GPU Hazırlık Kuyruğu

GPU bütçesi sağlandığında bu sırayla koşulur. Her madde: script,
konfig, seed, tahmini süre/CU (@9,59 CU/sa, 117,6K tok/s tabanı),
beklenen VRAM, başarı/durdurma kriteri, checkpoint politikası.

## 0. Faz 0 profiling (İLK İŞ)
- Script: `scripts/colab_perf_phase0.py` (30 dk bütçe, güvenlik kapılı)
- Sıra: graph-break → baseline 150M (profile) → chunked_ce →
  batched_ns / adamw_foreach / opt_both → rope_cache / fused_rms →
  all_on → (zaman kalırsa) max-autotune → 50M ölçek
- Başarı: baseline 117,6K tok/s ±%10 üretilir; Flex fused-kernel
  adından doğrulanır; segment payları ölçülür.
- Durdurma: süre aşımı betikte otomatik; sonuçlar artımlı JSON'da.

## 1. P0 pilotları (50M proxy, 2000 adım eşit-token + eşit-FLOP çifti)
Komut deseni:
```
python -m bozkurt.train --data <subset> --output <ckpt> --model-size 50m \
  --steps 2000 --batch-size 32 --sequence-length 2048 --learning-rate 3e-4 \
  --warmup-steps 100 --hybrid-fp --optimizer normuon --muon-lr 0.002 \
  --muon-ns cubic --compile --fused-ce --eval-interval 500 \
  --checkpoint-mirror-dir /content/drive/bozkurt-mirror --auto-resume
```
Adaylar: kontrol, loop2 (1000 ad eşit-FLOP), deep-narrow, wide-shallow,
MTP (ayrı koşu: kontrol+MTP2). Loop varyantlarında
`--gradient-checkpointing` (bellek) ve gerekiyorsa `--loop-detach-between`
yalnız karşılaştırma kolu olarak.
Tahmin: 50M @ ~300K tok/s → 2000 adım ≈ 7 dk/aday; toplam ~1 sa.
Başarı: holdout Δ ≥0,02 nat iki eksende (bkz. protokol).

## 2. SFT matrisi E2 (50M)
Önce Dolly+Marian veri üretimi (GPU çeviri ~20 dk), sonra
lr×bütçe matrisi (9 koşu × ~10 dk). Seçim metriği: maskeli validation.

## 3. P1 (150M kısa, 6000 adım)
P0'dan geçen ≤3 aday + kontrol. Tahmin ~35 dk/aday @150M hızı.

Checkpoint politikası: tüm koşularda mirror → kalıcı alan
(`/content/drive/...`), keep=3, auto-resume açık.
Dataset sürümü: 20,28B havuzdan dengeli altküme (dataset ajanı
koordinasyonuyla yeniden kurulur; pilotlarda mevcut altküme kabul edilebilir).
Seed: 17 (üretim tohumu) tüm koşularda aynı.
