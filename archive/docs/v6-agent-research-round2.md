# V6 Paralel Araştırma Turu 2 (alt ajan raporları)

2026-12-19. Üç bağımsız araştırma: öğretmen-kaynak envanteri, tokenizer sentezi,
manifest tabanlı subset tasarımı. Hiçbir corpus değiştirilmedi.

## 1. Öğretmen LLM kaynak envanteri

Tokenlar BTID boyutlarından; kaynaklar `ingest_meta.json`, `summary.json`,
`provenance.json` ve `docs/*.md` kayıtlarından.

| Koleksiyon | Token | Öğretmen? | Öneri |
|---|---:|---|---|
| tr_web_v1–v4 | 6,57B | HAYIR (doğal TR web, Apache-2.0) | Pretraining |
| finemath_v1, finemath3_v1–v3 | 1,60B | HAYIR (ODC-By doğal web) | Pretraining |
| openwebmath_v1–v3 | 990M | HAYIR (ODC-By doğal web) | Pretraining |
| en_code_csn_v1 | 46,6M | HAYIR (CodeSearchNet) | Pretraining |
| OpenStax (9 dizin) | 3,07M | HAYIR (CC BY 4.0, insan yazımı) | Pretraining |
| synth_v1/v2/supp | 160,9M | HAYIR (deterministik programatik) | Pretraining (SFT biçimliler SFT'ye) |
| tr_zlm/tr_web smoke | 0,43M | HAYIR | Havuz dışı |
| **tr_numina_v1** | 79,4M | **EVET** (Gemini çevirisi) | **Karantina** |
| **en_code_instruct_v1** | 72,7M | **EVET** (NVIDIA üretimi) | **SFT-only/karantina** |
| **en_code_sft_v1** | 18,7M | **EVET** (self-oss) | **SFT-only/karantina** |
| **en_code_sft_v2** | 51,2M | **EVET** (GPT-3.5 üretimi) | **SFT-only/karantina** |
| tr_instruct_v1/v2 | 23,7M | ŞÜPHELİ (üretim yöntemi belgelenmemiş) | Karantina/SFT-only |
| tr_science_v1 + verified | 25,96M | ŞÜPHELİ (sentetik) | Karantina |
| tr_stem_dpo_v1 | 19,5M | ŞÜPHELİ (üretim belgelenmemiş) | SFT/DPO-only |

**Toplam:** kesin öğretmen **222,0M**; şüpheli ek **69,2M**; ayrılması önerilen
**291,2M** (süperseded `tr_science_v1` hariç aktif **277,5M**). Alt plan:
pretraining karantinası 105,4M; SFT/DPO-only 185,8M.
Doğal web/kod/ders kitabı derlemeleri insan kaynaklıdır; synth_* bizim
programatik üretimimizdir. ŞÜPHELİ sınıflandırma köken doğrulanana kadar
pretraining'e alınmamalıdır.

## 2. Tokenizer sentezi (8K–64K)

Ayrıntılı tablolar `docs/v6-tokenizer-quality-report.md` ve
`docs/v6-tokenizer-comparison.md` içinde. Ana bulgular:

- **50M (2 seed):** BPB ort. 8K 2,9493 · 12K 2,9045 · **16K 2,8958** ·
  24K 3,0116 · 32K 3,0202. TR büyük vocab'tan kazanıyor, EN kaybediyor.
- **150M (3 seed, 16/24/32K):** BPB ort. 16K 2,4319 · 24K 2,4811 · 32K 2,4684;
  seed SD 0,02–0,13 → farklar anlamsız. 48/64K tek seed: 2,4386 / 2,4933.
- **Eşit duvar saati:** ham bayt/s büyük vocab'ı öne çıkarır ama MFU
  eşitlenince ±%6 içinde düz → duvar-saati kazancı iddiası desteklenmiyor.
- **VRAM:** 6,56GB (16K) → 9,07GB (64K); logit aktivasyonu asıl darboğaz.
- **Çelişen iddialar:** "32K en iyi" (T4 tek seed) çok-seed ile
  desteklenmiyor; "EN büyük vocab'la iyileşir" 50M ve 150M grid'te tersi.
- **Öneri (karar değil):** 150M → 16K (veya TR ağırlıklıysa 24K);
  300M → 24K; 1B → 32K; 8K/12K elenmeli.
- **Hâlâ eksik:** üretim CE'siyle ≥500M–1B token, ≥3 seed, downstream
  benchmark, seq 2048 gerçek VRAM.

## 3. Manifest tabanlı mantıksal subset tasarımı

Mevcut `subset.py` seçimi hash ile yapıyor; eksik olan seçimi kalıcı bir
**indeks** olarak yazıp token kopyası üretmemek.

Örnek manifest:
```json
{
  "schema": "bozkurt.subset/1",
  "id": "150m-20261219-7f3a9c",
  "pool": {"root": "data/tokenized", "shard_list": "pool_manifest.json",
           "vocab_size": 16384, "vocab_fingerprint": 10506954425432846517},
  "selection": {"rule": "blake2b8(salt || doc_tokens) % 10000 / 10000",
                "seed": 0, "bands": {"test": [0.0, 0.05], "eval": [0.05, 0.07]}},
  "epochs": 3,
  "index": {"train": "train.index.npz", "sha256": "…"}
}
```
İndeks (`.npz`): shard_id u16, start u32, length u32. `SubsetShard`,
`TokenShard` arayüzünü taklit eder; `TokenBatcher` yalnız seçili span'ları okur.
Sürümleme ekleme-yalnız registry ile; geri alma eğitimi eski id'ye yönlendirmek
yeterlidir.

Uygulama: yeni `src/bozkurt/dataset/subset_index.py`; `subset.py`'de
`select_documents`/`build_logical_subset`/`materialize_subset` ayrımı;
`btid.py`'de `SubsetShard`; `batcher.py`'de span-farkında örnekleme;
`train.py --data-manifest`; testler (roundtrip, bozuk indeks, iç içelik,
holdout ayrımı, span eşitliği).

Riskler: mevcut manifestler güncel havuzu temsil etmiyor (yeniden üretim
gerekir), `_hash_fraction` birebir korunmalı, dağınık span'lar I/O
yerelliğini düşürebilir.

**Disk kazancı:** mevcut subsetler ≈99GB (1b 14,08 + 150m 10,55 + 50m 7,03 +
data50m4 12,94 + holdout 0,91 + packed 13,2 …) → mantıksal indeksler <0,3GB;
**tahmini ~58GB (%59) azalma**. Fiziksel kopya yalnız paketlenmiş/rastgele
erişimsiz formatlarda, uzak depoda veya ciddi throughput düşüşünde gerekir.

## 4. Rust-first ML altyapısı araştırması

Katman bazında sonuç:

| Katman | Rust adayı | Beklenen etki | Risk |
|---|---|---|---|
| Veri filtre/dedup | Rayon, xxHash, BLAKE3 | Orta-yüksek (8 çekirdek tam kullanım) | Düşük |
| Tokenizer | Kendi kodumuzu koru (`tokenizers` crate'i u16/BTID ile uyumsuz) | Zaten native | Düşük |
| Shard IO / batcher | memmap2, PyO3 ile Rust sampler | Orta (kopya + GIL azalır) | Orta |
| Model fwd/bwd | Candle/Burn/CubeCL | **Çoğu durumda daha yavaş** | Çok yüksek |
| Eğitim döngüsü/optimizer | tch-rs / PyO3-torch | Kazanç yok denecek kadar az | Yüksek |
| Checkpoint | safetensors + BLAKE3 | Düşük-orta (güvenli format) | Düşük |
| Çıkarım/serving | Candle (ileride) | Orta | Orta |
| Metrik/audit | serde_json/simd-json/Polars | Düşük (darboğaz değil) | Çok düşük |

**PyTorch'ta kalmalı:** eğitim matmul/attention/backward (cuBLAS/cuDNN/SDPA tensor core avantajı), optimizer (fused AdamW/Muon), autograd + STE semantiği, kayıp (chunked CE/Liger), küçük zincirlenmiş elementwise işlemler ve karmaşık ops (SGF/latent KV).

**İlk 3 pilot (ölçülecek):**
1. Rust batcher + pinned prefetch (PyO3): tokens/s, adım süresi, GPU kullanımı, veri bekleme oranı, resume bit-eşliği.
2. mmap BTID okuma + BLAKE3 manifest doğrulama: shard açma ms, peak RSS, checksum GB/s, ilk batch gecikmesi.
3. Checkpoint IO: safetensors + atomik yazım + BLAKE3: kaydetme/yükleme süresi, boyut, bozuk dosya tespiti.

**Düşük seviye, bu donanımda anlamlı olanlar:** LTO (zaten açık), PGO (%5–15 tipik, doğrulanmadı), AVX2 SIMD (AVX-512 yok), arena/buffer yeniden kullanımı, pinned memory (zaten `--prefetch-batches`), CUDA Graphs yalnız `--compile reduce-overhead` ölçülürse. CUDA streams eğitimde sınırlı fayda.

**Sonuç:** Veri/tokenizer/IO katmanı Rust'ta güçlendirilmeli; model, eğitim ve optimizer PyTorch'ta kalmalı. Candle/Burn/CubeCL ancak ayrı bir çıkarım/serving hedefi olarak değerlendirilmeli. Kendi makinemizde ölçülmeyen hız iddiaları doğrulanmadı olarak işaretlendi.
