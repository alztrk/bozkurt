# Bozkurt Eğitim Performans Optimizasyonu Planı (onaylandı)

Durum: plan 2026-12-15'te onaylandı. Uygulama, ternary eğitimi
tamamlandıktan sonra başlayacak (Faz 0 bütçesi 30 dk GPU onaylı;
sonrası için ayrı bütçe onayı istenecek). Corpus (HPLT)
çalışmalarına müdahale edilmeyecek.

Hazırlık (GPU'suz, tamamlandı): Faz 1 adayları varsayılanı kapalı
bayraklarla kodlandı — `--muon-batched-ns` (şekil-gruplu bmm NS +
foreach momentum), `--fused-rms-norm`, `--rope-cache`,
`--prefetch-batches N` (pin'li double-buffer, birebir aynı batch
sırası). `benchmark.py`'ye NorMuon yolu ve segment zamanlaması
(data/fwd/bwd/opt) eklendi. CPU birim testleri
(`tests/test_perf_flags.py`, 5 test) geçti: toplu NS sıralıyla
birebir yakın (1e-5), prefetch'li koşu sıralıyla bit-birebir aynı
checkpoint üretti. GPU ölçümü (Faz 0) ternary bitince koşulacak;
ternary adım 1.850/35.000'deyken bakiye ~8 CU idi. Hedefler güncellendi:
**150K tok/sn ilk hedef, 175K ileri hedef, 200K araştırma hedefi**
(hiçbiri garanti değildir; ölçüm koşulları hedef için değiştirilmez).

Ek gereksinimler (uygulamaya işlendi):
- Unfused FlexAttention şüphesi **ilk sırada** doğrulanır.
- Fused Linear CE ve LM-head maliyeti ayrıca ölçülür.
- MFU'nun yanında, matematiksel eşdeğerliği koruyarak
  **FLOP/token azaltan** dönüşümler de aranır (örn. gereksiz
  kopyaların ve tekrar hesapların kaldırılması).
- %2 eşiği katı değildir: düşük riskli/düşük maliyetli maddeler
  ayrı ayrı **ve birlikte** benchmark edilir; birleşik etki esastır.
- Derleme/warmup süreleri steady-state ölçümlerinden ayrı raporlanır.
- Raporlananlar: ortalama throughput, step latency, tepe VRAM,
  MFU, HFU, FLOP/token, CU/token.
- Sayısal doğrulama yalnızca validation loss ile sınırlı değildir:
  forward çıktı, gradient, optimizer update ve kısa eğitim
  eğrisi karşılaştırılır.
- Ölçeklenebilirlik 50M ve 150M'de ölçülür; daha büyük modeller
  için analitik projeksiyon yapılır.
- Checkpoint/resume uyumluluğu korunur; gereksiz bağımlılık eklenmez.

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
  - 150K tok/sn (ilk hedef) → MFU ≈ %50
  - 175K tok/sn (ileri hedef) → MFU ≈ %58
  - 200K tok/sn (araştırma hedefi) → MFU ≈ %67 (bu ölçeğin üst
    sınırı; ancak baskın bir stall bulunursa mümkün)
- **Dürüst çerçeve:** 200K, FLOP/token azalmadan ve %67 MFU
  olmadan erişilemez; bu ölçekte gerçekçi tavan literatürde
  %55–65 MFU bandıdır. Bu yüzden planın ilk kapısı profiling'dir:
  200K ancak büyük bir gizli stall (örn. unfused FlexAttention
  kalıntısı, dev optimizer Python döngüsü) bulunursa
  inandırıcıdır. Aksi hâlde mütevazı ama ölçülebilir kazanç
  (%15–30 → 135–155K) hedeflenir ve hedef revize edilir.
  Matematiksel eşdeğer FLOP azaltma (gereksiz kopya/tekrarn)
  bulunursa MFU metriğinden bağımsız ayrıca raporlanır.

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
0. **Unfused FlexAttention kontrolü (ilk madde):** trunk'ta pencere
   katmanlarının gerçekten fused Triton kerneline indiği kernel
   adından doğrulanır; score materializasyonu (B×H×T×T) varsa
   büyüklüğü ve payı ölçülür; SFT logundaki uyarının kaynağı bulunur.
   Aynı kontrolde global katman SDPA backend'i (Flash/mem-efficient)
   ve Liger CE/LM-head payı ayrıca ölçülür.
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

## 6. Kaynak araştırması notları (kod seviyesi, 2026-12-15)

- **FlexAttention:** kod yolu yalnız şu koşullarda flex'e iner
  (`attention.py._attend`): pencere katmanı, padding maskesi yok,
  offset 0, tam seq. Eğitim trunk'u bunların tümünü karşılar; risk
  derleme dışı çağrıdır. Eager CUDA çağrısında artık tek seferlik
  uyarı basılır (unfused + skor materializasyonu). Global katmanlar
  SDPA causal yolunda. Faz 0'da kernel adından doğrulanacak.
- **Fused Linear CE / LM head:** Liger yolu
  `liger_fused_linear_cross_entropy(hidden, tied_weight, targets)`
  (train.py): logit matrisi (2,1 GB bf16) ve fp32 kopyası hiç
  oluşmaz; başlık GEMM'i (65536×768 @ 768×16384) adım FLOP'unun
  ~%7'si (fwd+bwd). Chunked CE yedeği mevcut ama daha yavaş;
  softcap ile kullanılamıyor (kodda guard'lı). Faz 0'da CE payı
  segment zamanlamasında ayrıca ölçülecek (chunked_ce ablasyonu
  eklendi; gövde her iki yolda da derli).
  - **Completion-only uyumu (2026-12-15):** Önceden
    completion-only + fused CE kodda yasaktı. Liger'ın
    `ignore_index=-100` desteğiyle maskesiz tokenlar -100
    işaretlenerek aynı maskeli ortalama elde edilebildiği için
    yasak kaldırıldı (`apply_completion_mask_targets`, CPU'da
    ignore_index'li CE ile birebir eşdeğerlik testi geçti).
    `ignore_index` yalnız maskeli yolda geçiliyor; standart
    yolun çağrısı birebir korunuyor. GPU parite testi (loss +
    grad) Faz 1'de GPU onayıyla koşulacak; VM'deki Liger
    sürümünün imzası da Faz 0'da doğrulanacak.
  - Not: validation, fused CE açıkken bile chunked yoldan
    hesaplanır; eğitim/validation kayıpları bu yüzden bit-birebir
    karşılaştırılamaz, yalnızca yakınlık beklenir.
- **Fused AdamW:** `torch.optim.AdamW(fused=True)` mevcut ancak
  HybridMuonAdamW ile durum formatı/resume uyumu için iç nesne
  eşlemesi gerekir; foreach yolu aynı durum formatıyla (int adım
  sayacı dahil) uygulandı ve sıralıyla adım başına ~1e-6, 10 adımda
  ~1e-4 farkla eşdeğer bulundu. Gerçek fused yolun beklenen ek
  kazancı <%1 olduğundan ertelendi (gerekçe bu).
- **CUDA Graphs:** trunk eğitim yolunda veri-bağımlı kontrol akışı
  yok (sabit katman döngüsü, graph break kaynağı `.item()` yok;
  SGF dalları config dışı). `--compile-mode reduce-overhead`
  zaten CLI'da seçilebilir. Sınırlar: Liger CE ve optimizer/kırpma
  graf dışındadır; kazanç yalnız launch-overhead payı kadardır.
  Faz 0 sonrası denenir.
- **torch.compile:** v5 default modda koştu. max-autotune GEMM
  şablonları seçebilir; compile süresi dakika mertebesi olabilir,
  steady-state ölçümünden ayrı raporlanır (script bunu yapıyor).

### Batched NS VRAM analizi (150M)

Matris parametre toplamı ≈ 98,7M eleman (qkv 25,9M + out 11,2M +
gate_up/down 61,6M). Sıralı NS'nin geçici belleği en büyük
matrisle sınırlı (~10 MB). Toplu yolun ek maliyeti:
- tüm grad'lerin fp32 kopya listesi: ≈ 395 MB,
- şekil grubu başına stack kopyası + ortho: en büyük grup
  (gate_up/down, 19×2112×768) ≈ 123+123 MB.
Grup başına uygulama yapıldığından tepe ek VRAM ≈ **0,65 GB**
(önceki "tümünü tut" tasarımı ≈1,2 GB olurdu). 32,9 GiB tabanın
üstüne kabul edilebilir; Faz 0'da ölçülecek.

### Prefetch bellek ve hata davranışı

- Kuyruk sınırı: `maxsize=prefetch_batches`; batch başına pin'li
  iki int64 tensor ≈ 1 MB (32×2049×8×2), maskeli modda +0,5 MB.
  Derinlik 2 → ~2 MB. Üretici kuyruk doluyken bloklanır (CPU'da
  örnekleme yalnızca kuyruk+1 batch ileridedir).
- Hata: üretici istisnası kuyruk üzerinden ana thread'e taşınır ve
  orada yükseltilir (sessiz kilitlenme giderildi).
- Resume determinizmi: checkpoint, son tüketilen batch'in üretim
  sonrası RNG durumunu yazar; resume'da uctan uca aynı sıra sürer.
  Test: kesintili ve kesintisiz koşu bit-birebir aynı checkpoint.

### RoPE cache doğruluğu

Anahtar: (parametre tabanı, seq uzunluğu, offset, dtype, device).
dtype/offset/seq değişimi ayrı girdilerdir (testli); device
dizesi aygıt indeksini içerir. Paylaşılan tablolar salt-okunur.
Önbellek 64 girdide temizlenir (~16 MB üst sınırı).

## 7. Faz 0 deney sırası (30 dk bütçe için)

Betik: `scripts/colab_perf_phase0.py` (VM'de; başka eğitim
algılarsa kendini durdurur, sonuçlar artımlı JSON'a yazılır):

1. Graph-break kontrolü (50M, 2 adım; ~1 dk).
2. Baseline 150M + profil (150 adım) — Flex/CE/kernel tablosu.
3. Optimizer ablasyonları (yeniden derleme yok, hızlı):
   batched_ns, adamw_foreach, ikisi birden.
4. Trunk'a dokunanlar: rope_cache, fused_rms, hepsi birleşik.
5. max-autotune (zaman kalırsa; uzun derleme).
6. 50M baseline + birleşik (ölçek).

Her koşuda: throughput, adım gecikmesi, tepe VRAM (alloc/reserved),
MFU, FLOP/token, CU/1B token, segment payları (data/fwd/bwd/opt),
derleme+warmup süresi steady-state'ten ayrı.

## 8. Bütçe ve sıra

- Faz 0: ~0,5 sa GPU (ternary bitmişken, ayrı oturumda) + rapor.
- Faz 1: her madde ~30 dk ölçüm; toplam ~4–6 sa GPU, madde madde
  onay kapılarıyla.
- V6 eğitimi bu planın sonuçlarına göre hızlandirilmiş tarifle
  başlayacak; mimari kararı perf planından bağımsızdır.
