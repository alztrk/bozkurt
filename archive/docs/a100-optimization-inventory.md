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
| `torch.compile` default | **170K → 303K tok/s (+%78)** | 16K batch'te |
| Batch 8K / 16K / 32K / 65K | 153,7K / 170,4K / 172,6K / 163,1K | compile'sız; 32K'da doygunluk |
| LR 1e-3 / 1,5e-3 / 2e-3 | val 2,943 / **2,910** / 2,916 | 62M token, tek seed |
| `--native-sf` | backend=native doğrulandı | 80/80 çağrı kabul; sessiz fallback yok |
| `--rope-cache` | açık | 3060'ta +%25'in parçasıydı |
| `--embedding-scale sqrt_d` | açık | 3060 A/B'de SF lehine |
| MFU (tahmin) | **~%37** | 303K tok/s × 0,383 GFLOP/token / 312 TFLOPS |

## Açık olanlar (denenmedi / sırada)

| Ayar | Neden | Durum |
|---|---|---|
| 32K ve 65K + compile | Doygunluk noktası compile ile değişiyor mu? | `sweep_a100.py` hazır, eğitim bitince koşacak |
| `--compile-mode reduce-overhead` | CUDA Graphs; 50M'de launch-bound kısım için | A/B yapılacak (statik şekil şartı sağlanıyor) |
| `--compile-mode max-autotune-no-cudagraphs` | Triton GEMM autotune | A/B yapılacak |
| `--fused-rms-norm` | 3060'ta +%15'ti; compile altında fark? | A/B yapılacak (şu an kapalı) |
| `--fused-ce` (Liger) | LM head + CE maliyeti | A/B yapılacak; liger-kernel kurulumu gerekir |
| SDPA backend doğrulaması | FA2 gerçekten seçiliyor mu? | GPU boşken tek seferlik kontrol |
| seq 2048 + compile | Uzun bağlam maliyeti (128K hattı için girdi) | Ertelendi - faz ayrı planda |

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

## Sıradaki deney sırası (A100 boşken, toplam ~15 dk hedef)

1. `sweep_a100.py`: 32K + 65K compile (hazır).
2. compile mode A/B: default vs reduce-overhead vs max-autotune-no-cudagraphs.
3. fused-rms-norm açık/kapalı (compile altında).
4. fused-ce açık/kapalı.
5. SDPA backend raporu (flash/mem_efficient/math).

Kural: her deney ABBA/aynı seed, eşzamanlı GPU işi yok, kazanç ancak
gürültü dışında üretim tarifine girer.
