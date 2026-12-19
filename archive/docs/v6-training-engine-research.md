# RTX 3060 Eğitim Motoru / CUDA Denetimi

Kaynak: paralel araştırma ajanı (salt okunur), 2026-12-19. 3060 sayıları ölçüm
değil, repoda belgelenmiş eski ölçümlerdir (`research/training-memory-128k.md`).

## Mevcut durum (kod referanslarıyla)

| Bileşen | Durum | 3060 etkisi |
|---|---|---|
| Autocast | bf16 (+fp32 seçeneği), GradScaler yok (`train.py:634-637,905`) | Doğru: bf16 için scaler gerekmez |
| TF32 | Hiç ayarlanmıyor; PyTorch varsayılanı kapalı | fp32 kalan yollar TF32 hızından mahrum |
| Global attention | `F.scaled_dot_product_attention(is_causal=True, enable_gqa)` (`attention.py:671-675`) | Flash/mem-efficient adayı; backend doğrulanmalı |
| Pencere attention (mask) | Elle `[1,1,T,T]` bool maske + SDPA (`attention.py:731-769`) | Keyfi maske **Flash'ı devre dışı bırakır** |
| Pencere attention (flex) | `flex_attention` + blok maske önbelleği (`attention.py:681-729`) | Yalnız derlenince fused; eager'da tam skor matrisi |
| `window_backend` seçimi | flex yalnız `--compile` açıksa (`train.py:965,978`) | Windows'ta compile yoksa flex eager/unfused |
| torch.compile | Varsayılan kapalı (`train.py:438-443,930`) | En büyük tek kaynak; L4'te +%64 (`docs/proje.md:253`) |
| AdamW | `fused=True` saf yolda (`train.py:388,396`) | İyi |
| NorMuon AdamW grupları | Elle döngü; `--adamw-foreach` opsiyonel | Varsayılan yavaş yol |
| Muon NS | Parametre başına matmul; `--muon-batched-ns` opsiyonel | Küçük GPU'da launch payı büyük |
| Gradient checkpointing | Kapalı varsayılan | 12GB'ta gerekirse +%30 recompute |
| Chunked CE | `chunk_tokens=4096`, fp32 kopya (`train.py:89-120`) | ~256MiB geçici; ayarlanabilir |
| Veri hattı | Ana thread NumPy + senkron `.to(device)` (`batcher.py:113-122`) | `prefetch_batches=0` varsayılan; pin/non_blocking yok |
| Adım başı senkron | `finite_ok = bool(...item())` her adım (`train.py:819-834`) | Küçük GPU'da ölçülebilir sync maliyeti |

## En yüksek kazançlı 5 optimizasyon (ölçülecek sırayla)

1. **`torch.compile` (+ flex pencere) çalışır hâle getirmek.** Beklenen +%30–90
   (L4'te ölçülen +%64); 3060'ta ölçülmedi. Windows'ta Triton gerekir; güncel
   torch 2.11+cu128 ile yeniden doğrulanmalı.
2. **Pencere katmanlarında mask yerine derlenmiş FlexAttention.** Yoğun pencere
   maskesinin −%30 cezasını geri almak (3060'ta ölçülmedi).
3. **TF32'yi fp32 yollar için açmak** (`torch.set_float32_matmul_precision("high")`).
   Beklenen +%1–3.
4. **`--prefetch-batches 2` + pin/non_blocking.** Beklenen +%2–4.
5. **`--fused-rms-norm --rope-cache --muon-batched-ns --adamw-foreach` birleşik.**
   Beklenen bileşik +%8–16 (hipotez).

## MFU denetimi (kritik doğrulama)

- `6N` doğru: forward 2N + backward 4N. 150M için 0,853 GFLOP/token.
- Attention ayrı terim olarak eklenmeli (`perf-plan.md:46-47` ≈0,19 GFLOP;
  kaba kontrol ~0,09 mertebesi veriyor → terim ~2× yüksek olabilir, ölçüm değil).
- **`scripts/colab_perf_phase0.py:22-24,62` paydası A100 312 TFLOPS sabitidir.**
  3060'ta koşarsa MFU ~4× düşük görünür; payda cihaza göre parametrelenmeli.
- Türetilmiş (ölçüm değil) 3060 bf16 MFU: 26,6K tok/s × 0,383 GFLOP / 25,3 TFLOPS
  ≈ **%40**.
- `colab_perf_phase0.py:59` adım gecikmesini `32×2048` sabitle hesaplıyor;
  başka batch/seq'te yanlış. HFU (gradient checkpointing açıkken) raporlanmıyor.

## Ölçüm planı

1. Ortam: `torch.__version__`, cihaz adı/kapasitesi, `allow_tf32`,
   `get_float32_matmul_precision()`, `triton.__version__`.
2. SDPA backend doğrulaması: profiler'da flash/mem-efficient/math kernel adlarını
   global ve pencere katmanları için ayrı oku; maskenin Flash'ı kapattığını doğrula.
3. Steady-state A/B: `python -m bozkurt.benchmark --model-size 50m --arch hybrid
   --data <dir> --steps 200 --warmup 30 --batch-size 8 --sequence-length 2048
   --timing-segments --profile`, sonra tek tek `--fused-rms-norm`, `--rope-cache`,
   `--muon-batched-ns`, `--adamw-foreach`, `--compile/--no-compile`.
4. Uçtan uca `train.py`: kısa koşuda `tokens_per_second`; validation/checkpoint
   aralıklarında metriğin düştüğünü not et (`train.py:839-868`).
5. Bellek: `peak_allocated/reserved_gib`, gradient checkpointing açık/kapalı,
   batch 8→16→24 OOM sınırı.
6. En az 3 tekrar medyanı; warmup/derleme süresi ayrı raporlanır.
