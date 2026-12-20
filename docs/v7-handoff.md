# V7 Veri Altyapısı - Ana Eğitim Ajanına Devir

Tarih: 20.12.2026. Ayrıntılı ölçümler: `docs/v7-final-report.json` yerine
`docs/v7-final-report.md` ve makine çıktıları `data/v7_index/`.

## 1. Nihai kimlik

| Bileşen | Değer |
|---|---|
| Tokenizer | `data/v6_tokenizer/final_bpe_16k.vocab` |
| Vocab boyutu | 16.384 (16.124 öğrenilmiş) |
| Fingerprint | `14006730773891962284` |
| Byte fallback | 256/256 |
| Corpus | `data/tokenized_v7` (62.785.792 doküman) |

Eğitim başlatırken **her zaman** `--vocab` ve `--index-manifest` verin; train.py
fingerprint/corpus uyuşmazlığında fail-fast durur:

```powershell
python -m bozkurt.train `
  --data data/tokenized_v7 `
  --vocab data/v6_tokenizer/final_bpe_16k.vocab `
  --index-manifest data/v7_index/final_index_v7_main.json `
  --data-engine native --checkpoint-format safetensors `
  --steps 1000 --batch-size 8 --sequence-length 512 --model-size 50m --precision bf16
```

Checkpoint `--output` taban yolu (ör. `checkpoints/bozkurt.pt`) üç dosya yazar:
`.safetensors`, `.json`, `.sha256`. Resume için aynı taban yolu `--resume` verin.
Resume eşdeğerliği deterministik CPU koşusunda kanıtlandı (birebir loss,
bit düzeyinde aynı ağırlık).

## 2. Kullanılabilir indeksler

| Yol | İçerik |
|---|---|
| `data/v7_index/final_index_v7_main.json` | Nihai ana-corpus bölümlemesi |
| `data/v7_index/dedup_v7_train/index.bin` | Tekil doküman indeksi (shard, start, len) |
| `data/v7_index/dedup_v7_train/doc_ids.bin` | İndeks satırı -> global doküman no |
| `data/v7_index/dedup_v7_train/benchmark_exclusions.bin` | Benchmark dışlamaları |
| `data/v7_index/near_dup_removed.bin` | Near-dup ile çıkarılan doküman no'ları |
| `data/subsets_v7/holdout` | Holdout (3.139.831 doküman / 832.350.636 token) |
| `data/v7_index/holdout_positions.tsv` | Holdout doküman konumları (V6 kimliğinden taşındı) |
| `data/pools_v7/*.json` | Pretraining/midtraining/SFT/RLVR/MoE manifestleri |

Ana-corpus train: **44.791.216 doküman / 13.339.190.496 token**
(TR 7.231.698.361 / EN 6.107.492.135). Bölümleme kanıtı manifestte.

Havuzlar: pretraining **35.750.809.478** token, midtraining 22,52B,
SFT 72,7M, RLVR 14,48B, 5 ayrık MoE uzmanı (bölüşüm kanıtı OK).

## 3. Değişmezler / dikkat

- Eski `tokenized_v6`, `subsets_v6`, `dedup_v6_train` temizlendi; kaynak
  `data/filtered`, `data/dataset_expansion`, `data/benchmarks` korunuyor.
- Holdout kimliği V6'dan konumla taşındı; token hash'i taşınmadı. Holdout
  yeniden hash'lenerek seçilmemeli.
- Near-dup koruma kuralı "bileşende corpus sırasında ilk doküman"; doküman
  düzeyinde kalite/lisans meta verisi yok. Daha iyi kalite skoru gelirse
  `near_dup_keep.py` kuralı güncellenebilir.
- Benchmark eşik politikası: nihai indeks muhafazakâr (kapsama 0,2 / bitişik 10).
  V6 politikası katıydı (0,5 / 50) ve aynı corpus'ta 5.173 doküman verir.
- Teknik borç: staging ile ana corpus arasındaki **çapraz near-dup** taranmadı
  (near_dup BTID corpus tarar; staging metindir, ayrı 23B token'lık geçiş
  gerektirir). Exact kopyalar staging keep-list'te zaten dışlanıyor.

## 4. GPU performans desteği (ölçülmüş)

- 50m model, BF16, batch 8, seq 512: **~25.600 tok/s** (200 adım medyan),
  MFU **%14,9** (6NT = 7,70 TFLOPS; tepe varsayımı 51,8 TFLOPS),
  GPU util ~%23, VRAM 2,99 GiB.
- Fused RMSNorm + RoPE cache ile **32.071 tok/s** (MFU ~%18,6) - en iyi bulunan ayar.
- Veri bekleme: Python %0,19, native %0,06 (maks %0,10) → veri hattı darboğaz
  değil; **%1 hedefi karşılandı**.
- Darboğaz GPU adım işi. Önerilen sıra: (1) `--compile-model` ile torch.compile,
  (2) daha büyük batch/seq ile occupancy, (3) fused CE / fused RMSNorm gibi
  mevcut hızlı yolları açmak. Hızlı CUDA/PyTorch yollarını yalnız dil tercihi
  için Rust'a çevirmeyin; veri tarafı zaten native ve sınırda değil.
- Batch taraması (50m, seq 512, BF16, native): 40 adımlık ölçümler yanıltıcı
  (ısınma). 200 adımda batch 8 ~25.600, batch 32 ~24.500 tok/s (gürültü
  içinde); batch 32 8,01 GiB VRAM harcar. Ayrıntı: `docs/gpu-optimization.md`.
- Fused RMSNorm ~+%15, fused RMSNorm + RoPE cache birlikte ~+%25 (32.071 tok/s).
- Checkpoint yazma/yükleme süresi kısa koşuda ölçüldü; safetensors akışı
  doğrulandı (bozuk dosya checksum ile reddedilir, `load_latest_valid` kurtarır).

## 5. Yeniden doğrulama

```powershell
python scripts/dataset_expansion/verify_v7.py
cargo test --release --manifest-path native/Cargo.toml
python -m pytest tests -q
```
