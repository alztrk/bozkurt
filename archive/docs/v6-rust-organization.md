# Rust Organizasyonu ve Python→Rust Port Planı

Amaç: veri hattının sıcak yollarını Rust'a taşımak ve `native/` crate'ini
okunabilir modüllere ayırmak. Her adım ölçümle ve testle kapanır.

## Mevcut yapı

```
native/
  Cargo.toml            # bozkurt-tools lib + [[bin]]'ler
  src/
    lib.rs              # çekirdek (metin, BTID, vocab/trie/BPE, filtre, subset, pack)
    hashing.rs          # YENİ: normalize + SHA-256 (Python norm_hash ile birebir)
    bin/
      tokenizer.rs      # train / train-bpe / encode-doc-dir / decode
      filter.rs         # kalite + dedup + dil etiketi
      subset.rs         # hash-tabanlı alt küme
      pack.rs           # tokenized -> sıkıştırılmış paket
      unpack.rs
      fertility.rs
      classify_append.rs
      dedup_audit.rs    # exact + minhash
      subset_identity.rs # iki BTID ağacının doküman kimliği
      hash_scan.rs      # YENİ: dizin(ler)den normalize hash üretimi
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
| 2 | `pack.py` doküman başına `Vocab.encode` + manifest sayımı | sırada | Encode'da ~36× üst sınır |
| 3 | `compress_btid.py` (paralel zstd) | ✅ `btid_zstd` | **3,14×** (18,9 → 59,4 MB/s) |
| 4 | `verify_arith.py` | ✅ `verify_arith` | **2,76×** (6,40 → 2,32 s) |
| 5 | `scrape.py` frontier + HTML çıkarma | planlı (fetch zaten Obscura/Rust) | orta |
| 6 | `audit.py` / `quality_report.py` | düşük öncelik | I/O sınırlı |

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
