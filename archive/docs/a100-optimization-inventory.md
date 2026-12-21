# A100 Optimizasyon Envanteri (Colab A100-SXM4-80GB)

Tarih: 2026-12-22. Ortam: Colab A100-SXM4-80GB (SM80), Colab CLI oturumu
`a100-web`. Bu belge: A100'de kullanılabilir her ayarın durumunu
(ölçüldü / denendi-kazanç yok / açık / uygulanamaz) tek yerde tutar.

## Donanım profil (A100 80GB SXM4)

- 108 SM, 312 TFLOPS bf16 yoğun (sparsity'siz), 19,5 TFLOPS fp32,
  80 GB HBM2e, ~2 TB/s bellek bant genişliği, 40 MB L2.
- SM80: bf16/fp16 tensor core, TF32, FlashAttention-2, cp.async.
- Colab'da tek GPU, MIG yok, NVLink/NCCL (çoklu GPU) devre dışı.

## Ölçülmüş durum (bu proje, 50M, A100)

| Ayar | Sonuç | Not |
|---|---|---|
| `bf16` | temel | A100'de bf16 tensor core; fp16 ile eşit tepe, daha kararlı |
| `torch.compile` default | **170K → 303K tok/s (+%78%)** | 16K batch'te |
| 32K + compile | 298,2K tok/s (12,6 GiB) | 16K'yı geçmedi |
| 65K + compile | 262,0K tok/s (24,3 GiB) | belirgin düşüş |
| Batch 8K / 16K / 32K / 65K (compile'sız) | 153,7K / 170,4K / 172,6K / 163,1K | 32K'da doygunluk |
| `--compile-mode max-autotune-no-cudagraphs` | 311,7K tok/s | default'a göre +%2,4 (tek ölçüm, gürültü sınırında) |
| `--compile-mode reduce-overhead` | **çalışmıyor** | CUDA Graphs çıktı tensörünü ezme hatası; kod tarafı düzeltmesi gerekir |
| `--fused-rms-norm` (compile altında) | 304,0K vs 304,6K | kazanç yok - compile zaten füzyon yapıyor; kapalı kalır |
| SDPA backend | **mem-efficient** (flash değil) | `fmha_cutlassF...sm80`; FA2'yi zorlayıp ölçmek açık aday |
| LR 1e-3 / 1,5e-3 / 2e-3 | val 2,943 / **2,910** / 2,916 | 62M token, tek seed |
| `--native-sf` | backend=native doğrulandı | 80/80 çağrı kabul; sessiz fallback yok |
| `--rope-cache` | açık | 3060'ta +%25'in parçasıydı |
| `--embedding-scale sqrt_d` | açık | 3060 A/B'de SF lehine |
| MFU (tahmin) | **~%37** | 303K tok/s × 0,383 GFLOP/token / 312 TFLOPS |

## Açık olanlar (denenmedi / sırada)

| Ayar | Neden | Durum |
|---|---|---|
| FlashAttention-2'yi zorlamak | SDPA şu an mem-efficient seçiyor | `torch.nn.attention.sdpa_kernel` ile zorlayıp tok/s ölçülecek |
| `--fused-ce` (Liger) | LM head + CE maliyeti | liger-kernel kurulumu gerekir; A/B yapılmadı |
| `max-autotune` tekrarı | +%2,4 tek ölçüm | ABBA tekrarı olmadan üretim tarifine alınmaz |
| seq 2048 + compile | Uzun bağlam maliyeti | Midtraining fazında ölçülüyor |

## Elenenler (ölçüldü veya geçersiz)

| Ayar | Sebep |
|---|---|
| GQA | %14 yavaş, kalite eşit (3060 ölçümü) |
| `--chunked-head` | %1,4 yavaş |
| `--gradient-checkpointing` | VRAM 6,8/80 GiB - gereksiz |
| `--gradient-accumulation` | 16K batch zaten büyük |
| CUDA Graphs (manuel, 3060) | 1,03x - launch değil kernel süresi darboğaz |
| `tf32` / `set_float32_matmul_precision` | bf16 autocast'ta fp32 matmul yok |
| fp16 | Ampere'de bf16 ile eşit tepe; bf16 daha kararlı |
| çoklu GPU / FSDP / MIG | Tek A100, Colab kısıtı |
| `--prefetch-batches`, `--data-engine native` | Veri bekleme %1 - düşük getiri |
| AdamW/foreach/Muon yolları | SF + native kernel kullanılıyor |

## Yerel 3060 notu: WSL + Triton

Windows venv'de Triton yok; ancak WSL2 Ubuntu gerçek Linux. `docs/triton-escape-research.md`
WSL2'yi Triton/SSM işleri için birincil yol olarak kaydetmişti. Yerel
`torch.compile` testleri için WSL ortamı kurulabilir - üretim hattı A100'de
olduğu için bu yalnız geliştirme hızı kazandırır.

## Sıradaki deney sırası (A100 boşken)

1. FlashAttention-2 zorlama A/B'si (SDPA backend'i şu an mem-efficient).
2. `max-autotune-no-cudagraphs` ABBA tekrarı (+%2,4 şüpheli).
3. `--fused-ce` (Liger) A/B'si - kurulum gerektirir.

Koşuldu ve kapandı: 32K/65K compile süpürmesi; compile-mode (reduce-overhead
uyumsuz, max-autotune +%2,4); fused-rms-norm (kazanç yok).

Kural: her deney ABBA/aynı seed, eşzamanlı GPU işi yok, kazanç ancak
gürültü dışında üretim tarifine girer.
