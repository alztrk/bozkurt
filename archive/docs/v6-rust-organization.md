# Rust Organizasyonu ve Python→Rust Port Planı

Amaç: veri hattının sıcak yollarını Rust'a taşımak ve `native/` crate'ini
okunabilir modüllere ayırmak. Her adım ölçümle ve testle kapanır.

## Mevcut yapı

```
native/
  Cargo.toml            # bozkurt-tools lib (rlib+cdylib) + [[bin]]'ler + `python` feature
  src/
    lib.rs              # çekirdek + yeniden dışa aktarımlar
    hashing.rs          # normalize + SHA-256 (Python norm_hash ile birebir)
    text.rs             # split_records, satır sonu normalizasyonu
    arith.rs            # aritmetik zincir + birim doğrulama (Rust testleri)
    btid.rs             # zero-copy BTID görünümü (mmap)
    python.rs           # PyO3 köprüsü (NativeVocab, NativeSubsetIndex)
    bin/
      tokenizer.rs      # train / train-bpe / encode-doc-dir / count-doc-dir / decode
      filter.rs         # kalite + dedup + dil etiketi
      subset.rs         # hash-tabanlı alt küme (fiziksel)
      subset_view.rs    # manifest tabanlı mantıksal görünüm (list/verify/index)
      subset_identity.rs # iki BTID ağacının doküman kimliği
      pack.rs           # tokenized -> sıkıştırılmış paket
      unpack.rs
      fertility.rs
      classify_append.rs
      dedup_audit.rs    # exact + minhash
      hash_scan.rs      # dizin(ler)den normalize hash üretimi (.txt ve .bin)
      encode_docs.rs    # uzunluk-önekli kayıt akışı -> BTID + sayım
      verify_arith.rs   # metindeki aritmetik/birim zincirleri
      btid_zstd.rs      # BTID+zstd paralel sıkıştırma/doğrulama
      btid_manifest.rs  # SHA-256 bütünlük manifesti üret/doğrula
      btid_report.rs    # (dil,kategori) token özeti
      btid_bench.rs     # fs::read vs mmap ölçümü
```

## Modül hedefi (aşamalı, davranış korunarak)

`lib.rs` tek dosyada büyük; aşağıdaki modüller **tek tek**, her adımda
`cargo test` yeşil kalacak şekilde çıkarılacak:

| Modül | İçerik | Durum |
|---|---|---|
| `hashing` | normalize + SHA-256 | ✅ ayrıldı |
| `text` | `split_records`, normalizasyon, dil yardımcıları | ✅ ayrıldı |
| `arith` | aritmetik zincir + birim doğrulama (Rust testleri) | ✅ ayrıldı |
| `btid` | BTID v2 oku/yaz, `TokenShard` mantığı | planlı |
| `vocab` | `Vocab` (trie), BPE eğitimi | planlı |
| `filter` | kalite kuralları + dedup | planlı |
| `subset` | hash tabanlı seçim | planlı |
| `packing` | paketleme/açma | planlı |

Adlandırma: bin dosyaları fiil/isim (küçük harf + alt çizgi), kütüphane
modülleri tekil isim (`hashing`, `vocab`). Ortak yardımcılar `lib.rs`'te
yeniden dışa aktarılır (`pub use`), böylece bin'ler tek importla çalışır.

## Port kuyruğu (öncelik sırası, ölçüme dayalı)

| # | Python işi | Durum | Ölçüm |
|---|---|---|---|
| 1 | `pack.scan_existing_hashes` (cross-corpus dedup taraması) | ✅ `hash_scan` + önbellekli Python köprüsü | **4,1×** (24,6 → 100,1 MB/s) |
| 2 | `pack.py` doküman başına `Vocab.encode` + manifest sayımı | ✅ `encode_docs` | **1,33×** uçtan uca, manifest birebir |
| 3 | `compress_btid.py` (paralel zstd) | ✅ `btid_zstd` | **3,14×** (18,9 → 59,4 MB/s) |
| 4 | `verify_arith.py` | ✅ `verify_arith` | **2,76×** (6,40 → 2,32 s) |
| 5 | `scrape.py` frontier + HTML çıkarma | planlı (fetch zaten Obscura/Rust) | orta |
| 6 | `audit.py` / `quality_report.py` | ✅ `btid_report` (eşdeğer) | **kazanç yok** (1,02 vs 1,03 s, I/O sınırlı) → Python birincil |

## Rust'ta kalan iyileştirmeler

- `hash_scan`: dosyalar arası paralellik (şu an tek çekirdek; 100 MB/s),
  `split_records` kopyalarını azaltma.
- `encode_doc_dir`: shard içi paralellik, `split_raw_spans` için `memchr`.
- `train_vocab_bpe`: sık çiftlerde kelime kümesi güncellemesini azaltma.
- Eski uyarı: `lib.rs`'te kullanılmayan `std::sync::Mutex` importu.

## Kurallar

- Her port: aynı çıktı (hash/token birebir) + öncesi/sonrası süre ölçümü + test.
- Ana ajanın dosyalarına dokunma; iş ayrı worktree/dalda.
- Ölçülmemiş kazancı "gerçekleşti" olarak raporlama.
