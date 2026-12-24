# Depo Dizin Haritası

Bu belge `alztrk/bozkurt` deposunun güncel klasör yapısını ve her aracın görevini özetler.

| Dizin | Rol | Notlar |
| --- | --- | --- |
| `src/bozkurt/` | Çekirdek Python paketi | Model (`model/`), veri yükleyici (`dataset/`), eğitim (`train.py`), değerlendirme (`evaluate.py`), optimizer'lar |
| `native/` | Rust veri araçları & CUDA çekirdekleri | `tokenizer`, `filter`, `batcher` (Cargo) ve `native/cuda/` (fused RoPE, fused RMSNorm, native SF AdamW) |
| `tools/colab_supervisor/` | **Genel amaçlı Colab TUI supervisor** | Config tabanlı canlı takip, CU bakiye/bitiş tahmini, A100 kurtarma, HF sync, yerel vLLM v2 benchmark, Drive yedekleme |
| `configs/supervisor/` | Supervisor profil dosyaları | `bozkurt_300m.json` (aktif 300M koşusu) ve yeni projeler için `template.json` |
| `scripts/bench_vllm_v2/` | **Aktif yerel vLLM benchmark paketi (v2)** | 9 kategori, bootstrap %95 GA, şans normalizasyonu, `per_checkpoint.py` (tek checkpoint + HF izleyici) ve 57 CPU testi |
| `scripts/bench_vllm/` | Eski vLLM benchmark v1 | Tarihsel sonuçların yeniden üretilebilirliği için korunur |
| `scripts/colab_train/` | Aktif Colab VM otomasyonu | `vm_setup.py`, `vm_status.py`, `vm_ckpt_sync.py`, `ensure_a100.sh`, `export_inference.py`, `eval_model.py`, `sft_150m.py` |
| `scripts/colab/` | Birleştirilmiş Colab yardımcı CLI'ları | `status.py` ve `export_slim.py` (eski v1–v5 kopya betiklerinin tek parametreli hâli) |
| `scripts/dataset_expansion/` | V6/V7 derlem toplama ve paketleme hattı | `ingest.py`, `pack.py`, `final_index_v7.py`, `generators/` |
| `tests/` | Python birim testleri | CI'da `unittest` ile çalışır (`test_colab_supervisor.py` dahil) |
| `docs/`, `research/` | Makale, teknik notlar ve deney kayıtları | `docs/paper.md`, `docs/proje.md`, `docs/btid-format.md` |
| `runs/` | Takip edilen benchmark raporları | JSON/Markdown özetler (`runs/P2*/`, `runs/P3*/` gitignore'lu) |

## Eğitim + Yerel vLLM Test Akışı

1. **Colab A100:** `bozkurt.train` eğitimi koşar, checkpoint'leri aynaya / HF reposuna (`alztrk/bozkurt-work`) yazar.
2. **WSL Supervisor (`tools.colab_supervisor`):**
   - Tek terminal panelinde GPU/VRAM/RAM/Disk, step/loss/LR/tok/s/ETA ve tahmini CU bitişini canlı gösterir.
   - Süreç veya oturum düşerse `ensure_a100.sh` + konfigdeki `restart_command` ile kurtarır.
   - Yeni checkpoint geldiğinde yerelde indirir, yerel WSL vLLM v2 (`scripts/bench_vllm_v2/per_checkpoint.py --checkpoint ...`) ile puanlar, skoru panele yazar, Drive'a arşivler ve HF geçmişini temizler.
