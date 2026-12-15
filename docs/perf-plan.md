# Bozkurt Eğitim Performans Optimizasyonu Planı (onay bekliyor)

Durum: kaynak kod denetimi tamamlandı. GPU profiling ve implementasyon
**bu plan onaylanmadan yapılmayacak**. Devam eden ternary eğitimi ve
corpus (HPLT) çalışmalarına bu aşamada dokunulmadı; GPU bütçesi
tüketilmedi.

## 0. Başlangıç noktasının aritmetiği (ölçülmüş değerler)

- Model: Hybrid FP 150M — d768, L19, H12, head_dim 64, FFN 2112,
  vocab 16384 (tied), seq 2048, yerel katman GQA(6)+pencere512,
  global katman MHA(12) her 3'te 1, 142.226.688 parametre.
- Ölçülen hız (v5, A100): **117,6K tok/sn**, adım başına
  32×2048 = 65.536 token → **0,557 sn/adım**, tepe VRAM 32,9 GiB.
- Token başına eğitim FLOP'u ≈ 1,04 GFLOP (6N gövde+başlık ≈ 0,85 +
  dikkat (global+pencere) ve LM-head ekleri ≈ 0,19).
  → Etkili verim ≈ **122 TFLOPS**. A100-40 BF16 yoğun tepe değeri
  312 TFLOPS olduğundan **MFU ≈ %39** (6N tanımıyla ≈ %32).
- Hedef çevirisi (aynı FLOP/token ile):
  - 150K tok/sn → MFU ≈ %50
  - 200K tok/sn → MFU ≈ %67 (bu ölçeğin üst sınırı; ancak baskın bir
    stall bulunursa mümkün)
  - 250K tok/sn → MFU ≈ %83; 300K → MFU ≈ %100 (fiziksel tavan)
- **Dürüst çerçeve:** 250–300K, FLOP/token azalmadan ve A100'de
  %83–100 MFU olmadan erişilemez; bu ölçekte gerçekçi tavan
  literatürde %55–65 MFU bandıdır. Bu yüzden planın ilk kapısı
  profiling'dir: 200K ancak büyük bir gizli stall (örn. unfused
  FlexAttention kalıntısı, dev optimizer Python döngüsü) bulunursa
  inandırıcıdır. Aksi hâlde mütevazı ama ölçülebilir kazanç
  (%15–30 → 135–155K) hedeflenir ve hedef revize edilir.

## 1. Kod denetimi bulguları (mevcut durum)

Zaten mevcut (tekrar implemente edilmeyecek):
- Gövde `torch.compile` (default mod) + Liger fused linear CE;
  tam logit matrisi (32×2048×16384 = 2,1 GB bf16) materialize edilmiyor.
- QKV tek fused GEMM; FFN gate+up tek fused GEMM; SDPA globalde
  causal (Flash/mem-efficient seçimine uygun), GQA'da `enable_gqa`.
- Pencere katmanlarında FlexAttention (block mask önbellekli).
- Activation checkpointing **kapalı** (v5 koşusunda); gradient
  accumulation = 1; batch = 32×2048.
- Her adımda tek `.item()` senkronu (sonluluk kapısı, P0 koruması)
  + log aralığında senkronlar.
- Veri: `TokenBatcher` ana thread'de NumPy örnekleme +
  `torch.from_numpy(int64)` + senkron `.to(device)` (pin/prefetch yok).
- Optimizer: NorMuon — parametre başına Python döngüsü; grad fp32'ye
  kopyalanıyor, cubic NS (5 iter × 2 matmul) parametre başına ayrı
  küçük matmul'lerle; AdamW grupları da elle yazılmış döngüyle
  (torch fused AdamW kullanılmıyor).
- RMSNorm: saf PyTorch fp32 (float() kopya + square/mean/rsqrt +
  iki çarpma + geri cast), katman başına 2, adımda 38 kez.
- RoPE: `cos_sin` her katmanda yeniden üretiliyor (aynı tablo 19 kez);
  `_rotate_half` cat kopyası + çarp-topla zinciri.
- Dikkat çıkışı: `transpose(1,2).contiguous()` kopyası katman başına.
- Checkpoint/eval maliyeti ihmal edilebilir (2000 adımda bir ~1,2 GB
  yazım; 1000 adımda 20 batch validation).

## 2. Faz 0 — Profiling (onay sonrası, izole ve sınırlı GPU bütçesi)

Amaç: tahminleri ölçmek. Tek koşu sınıfı: `scripts/benchmark.py`
v5 tarifinin birebiri (150M Hybrid FP, seq2048, b32, bf16,
compile+Liger, **NorMuon** — benchmark.py'ye NorMuon yolu eklemek
Faz 0'ın tek kod değişikliğidir; üretim `train.py`'ye dokunulmaz).

Ölçümler (her biri ~200 steady-state adım, ~2 dk GPU):
1. `torch.profiler` (CUDA+CPU, shape'li) → fwd/bwd/optimizer/CE
   süre dağılımı; ilk 25 kernel tablosu.
2. CUDA event'li adım içi zamanlama: data (batcher+copy) / fwd /
   bwd / clip / optimizer ayrı ayrı (senkronlu ölçüm, 50 adım).
3. nsys benzeri boşluk analizi (profiler timeline): kernel arası
   GPU boşlukları = launch/data stall miktarı.
4. FlexAttention'ın gerçekten fused Triton kerneline indiğinin
   doğrulanması (kernel adı + score materializasyonu yokluğu);
   SFT logundaki "unfused flex" uyarısının kaynağı.
5. `TORCH_LOGS=graph_breaks` ile gövde derlemesinde graph break
   sayısı/yeri.
6. MFU/HFU hesabı: ölçülen FLOP/token × tok/sn / 312 TFLOPS;
   HBM bant genişliği kullanımı (profiler'dan bytes gray-area).
7. VRAM bütçesi: b48/b64 denemesi için kalan pay (şu an 32,9/40 GiB).

Kapı: Faz 0 sonunda her aday kazanç, ölçülen pay ile yeniden
puanlanır; payı <%2 olan madde elenir. Faz 1'e geçmeden önce
ara rapor ve onay.

## 3. Faz 1 adayları (etki/VRAM/risk/maliyet)

Kazanç aralıkları Faz 0 öncesi **hipotezdir**; paylar denetim
tahminidir.

| # | Madde | Hipotez kazanç | VRAM | Sayısal risk | Maliyet |
| --- | --- | --- | --- | --- | --- |
| 1 | NorMuon toplu NS: aynı şekilli matrisler `bmm` ile, momentum/row_v `_foreach` ile | %3–7 (optimizer Python+launch) | +geçici ~0,5 GB (stack) | Çok düşük (aynı matematik, bmm sırası farkı ~1e-6) | M |
| 2 | AdamW gruplarında torch'un fused/foreach yolu | %1–2 | 0 | Düşük (aynı formüller; bias düzeltme eşdeğerliği testle) | S |
| 3 | Veri hattı: pinned memory + `non_blocking` + arka planda double-buffer prefetch (GPU hesap yaparken sonraki batch) | %2–4 | +~0,1 GB (pin) | Yok (bit-identik) | S |
| 4 | RMSNorm → `F.rms_norm` (fused) veya Liger karşılığı | %2–4 | −geçici fp32 kopyalar | Düşük-orta (fp32 mean eşdeğerliği; birim test + kısa loss paritesi şart) | S |
| 5 | RoPE tablosu önbelleği (seq/dtype anahtarlı, katman başına tek üretim) + `_rotate_half`'ın compile'da birleşmesi | %1–2 | ~0 | Yok (aynı değerler) | S |
| 6 | NS matmul'lerinde TF32 (`float32_matmul_precision='high'` yalnızca optimizer çevresinde) | %1–2 (NS payına bağlı) | 0 | Düşük (ortogonalizasyon toleranslı; nihai adım bf16 cast'li) — **eğitim GEMM'lerini etkilememesi için kapsam dar tutulmalı** | S |
| 7 | `compile_mode='max-autotune'` denemesi (GEMM şablonları) | %0–10 (belirsiz) | +derleme belleği | Düşük (aynı cebir; autotune seçimi kaybı değiştirmez, uzun derleme) | S (deneme) |
| 8 | `compile_mode='reduce-overhead'` (CUDA graphs) — girdi şekilleri sabit (stream batcher), static buffer kopyası gerekir | %2–5 (launch payına bağlı) | +~0,3 GB (graph havuzu) | Düşük; fakat optimizer/clip grafa girmez, kazanç yalnızca trunk fwd/bwd | M |
| 9 | Dikkat çıkışı `contiguous()` kopyasını `view`/strided GEMM ile ikame (compile'ın ne ürettiğine bağlı) | %0–2 | 0 | Yok-düşük | M |
| 10 | Batch 48 (bellek yeterse), grad-acc ile efektif batch sabitlenerek | %0–3 (GEMM'ler zaten 65K satır) | ~+10 GiB aktivasyon — **sığmayabilir** | Yok (aynı efektif batch; mikro-batch sırası kaybı değiştirmez) | S (deneme) |

Toplam gerçekçi beklenti (bileşik, Faz 0 paylarına bağlı):
**+%15–30 → 135–155K tok/sn**. 200K ancak Faz 0 beklenmedik büyük
bir stall gösterirse (örn. Flex unfused yolu trunk'ta aktifse)
takip edilebilir.

## 4. Açıkça yapılmayacaklar

- Mimari/parametre/context/batch-token bütçesi küçültme (hız
  illüzyonu) — yasak, eşit karşılaştırma şartı.
- Activation checkpointing açmak (recompute ~+%30; b32'de gerek yok).
- Saf-bf16 master weight (sayısal kalite riski; mevcut fp32 master
  + autocast korunur).
- FP8 (A100'de tensor-core FP8 yok), sparsity/structured pruning.
- Yeni Triton kernel yazımı — ancak Faz 0, mevcut fused yolların
  (Liger CE, Flex, SDPA) dışında baskın bir kernel darboğazı
  gösterirse ve ayrı onayla.

## 5. Doğrulama protokolü (her kabul için)

1. Eşit koşullar: aynı 150M Hybrid FP config, seq2048, bf16,
   b32(×grad-acc), aynı veri alt kümesi ve tohum, 200 adım
   steady-state (ilk 30 ısınma elenir), GPU saatleri sabitlenemezse
   üç tekrar medyanı.
2. Sayısal parite: (a) saf-hız dönüşümlerinde (3,5,9) aynı
   batch'lerde loss farkı ~0; (b) formül değişenlerde (2,4,6)
   sabit tohumlu 500 adımlık koşuda validation farkı gürültü
   bandında (|Δ| < 0,005) ve birim test eşdeğerliği.
3. Bellek: tepe VRAM ≤ baseline + 1 GiB (b48 denemesi hariç).
4. Kayıp eğrisi ve tok/sn, `docs/proje.md`'ye ham değerlerle;
   başarısız adaylar da raporlanır, sessizce elenmez.
5. Üretim `train.py` değişikliği yalnızca Faz 1 kapısı onaylarıyla,
   madde madde ve geri alınabilir biçimde.

## 6. Bütçe ve sıra

- Faz 0: ~0,5 sa GPU (ternary bitmişken, ayrı oturumda) + rapor.
- Faz 1: her madde ~30 dk ölçüm; toplam ~4–6 sa GPU, madde madde
  onay kapılarıyla.
- V6 eğitimi bu planın sonuçlarına göre hızlandirilmiş tarifle
  başlayacak; mimari kararı perf planından bağımsızdır.
