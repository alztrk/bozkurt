# V6 Dataset Engineering — Performans Benchmark Raporu

Donanım: Ryzen 7 5700X, 48GB RAM, Windows (pwsh). Tüm değerler bu oturumda
komut çıktısından alınmıştır. Ölçülmemiş metrikler açıkça işaretlidir.

## Tokenizer (16K v2 sözlük)

| Metrik | Değer | Yöntem |
|---|---:|---|
| Encode (önce, 1 worker) | 9.63M tok/s · 24.5 MB/s | 111.8MB / 43.912.880 token, Finemath shard'ları |
| **Encode (sonra, 1 worker)** | **26.68M tok/s · 67.9 MB/s** | trie + yoğun kök; **2.77×** |
| Encode (önce, 8 worker) | 49.86M tok/s · 126.9 MB/s | aynı girdi |
| **Encode (sonra, 8 worker)** | **118.76M tok/s · 302.3 MB/s** | **2.38×** |
| Encode çıktı eşitliği | 12/12 shard sha256 aynı | eski binary = aynı dalın değişiklik öncesi kodu |
| Encode (trie, buffer yeniden kullanımı öncesi, 1 worker) | 26.97M tok/s | `d5b87f4` kodu |
| **Encode (trie + kopyasız yazım + buffer yeniden kullanımı, 1 worker)** | **28.31M tok/s** | **1.05×** |
| Aynı, 8 worker | 115.37M → **125.63M tok/s** | **1.09×** |
| Decode (Rust) | 76M tok/s | tokenizer decode, 2.26M token |
| Decode (Python) | 8.75M tok/s | aynı dosya, `Vocab.decode_bytes` (Rust 8.7×) |
| Python encode | 778K tok/s (TR), 761K tok/s (EN) | `Vocab.encode`, tek çekirdek |
| Round-trip | 7/7 bayt-aynı | TR harfler, ZWJ emoji, bayrak, CRLF, birleşik aksan, ﬁ |
| Rust testleri | 19/19 geçti | `cargo test --release` |

## Fertility (16K v2, tüm tokenize havuz)

| Dil | Token | Kelime | Token/kelime | Karakter/token |
|---|---:|---:|---:|---:|
| TR | 10.169.410.868 | 4.163.265.271 | **2.443** | 3.19 |
| EN | 10.107.851.250 | 4.866.732.287 | **2.077** | 3.01 |

TR, EN'den %17,6 daha kötü. Sözlük boyutu eğrisi (yaklaşık, yeniden eğitilmedi):
8K → 2.807/2.156, 12K → 2.596/2.023, 16K → 2.459/1.933 (TR/EN).

## Sözlük boyutu (held-out fertility)

Örneklem: dengeli TR+EN genel havuz. Sözlükler 32MB yarıda Rust `tokenizer train`
ile eğitildi, ölçüm diğer yarıda yapıldı (aynı veride eğitim yok). 16K v2 tam
havuzda eğitilmiş sözlüktür; yani karşılaştırma 16K'nın lehinedir.

| Vocab | TR tok/kelime | EN tok/kelime | Toplam token | 16K'ya göre |
|---|---:|---:|---:|---:|
| 16K v2 | 2.481 | 2.344 | 11.167.877 | — |
| 24K | 2.304 (−7,1%) | 2.117 (−9,7%) | 10.212.893 | **−8,6%** |
| 32K | 2.199 (−11,4%) | 2.044 (−12,8%) | 9.809.829 | **−12,2%** |

Sınırlılık: Yukarıdaki tablo eski sezgisel sözlük eğiticisiyle üretildi
(iteratif merge yok). Aşağıdaki tablo gerçek BPE ile aynı örneklemde ölçüldü.

### Gerçek BPE (yeni `tokenizer train-bpe`, artımlı çift sayımı + tembel heap)

Aynı 32MB train / held-out eval örneklemi. Eğitim süresi: 24K için **11,1 s**
(32MB), 32K için 11,4 s.

| Vocab | TR tok/kelime | EN tok/kelime | Toplam token | vs BPE-16K |
|---|---:|---:|---:|---:|
| BPE 16K | 2.025 | 1.613 | 8.322.799 | — |
| BPE 24K | 1.885 | 1.520 | 7.796.077 | **−6,3%** |
| BPE 32K | 1.798 | 1.463 | 7.470.985 | **−10,2%** |

BPE-16K, mevcut sezgisel 16K v2'ye göre bile **−25,5%** token üretir
(11.167.877 → 8.322.799). Yani asıl kazanç sözlük boyutundan değil,
gerçek BPE algoritmasından gelir; 16K→24K→32K ek kazanç sırasıyla %6,3 ve
%10,2'dir.

### Tam-corpus doğrulaması (BPE-24K, `bpe_24k_256mb.vocab`)

`data/filtered` (78GB metin) tamamı yeni sözlükle yeniden encode edildi
(8 worker, geçici 29,19GB çıktı sonra silindi):

| Dil | 16K v2 | BPE-24K | Değişim |
|---|---:|---:|---:|
| TR | 10.169.410.868 | 7.646.197.719 | **−24,8%** |
| EN | 10.107.851.250 | 8.024.304.989 | **−20,6%** |
| **Toplam** | **20.277.262.118** | **15.670.502.708** | **−22,7%** |

Not: karşılaştırma `data/filtered` metni üzerinde yapıldı; ana corpus tokenize
edilmiş hâliyle birebir aynı kümeyi içerdiği varsayılmıştır (küçük sapma
olabilir). Türkçe kazancın daha yüksek olması eklemeli yapıyla tutarlıdır.
Mevcut 24,689B havuz bu oranla ~19,1B BPE-24K tokenına denk gelir; hedef
tokenizer seçilirse 40B hedefi yeniden tanımlanmalıdır (aynı metin daha az
token üretir).

## Filtre (Rust `filter`)

Girdi: 55.7MB metin, kabul edilen 34.7MB.

| Worker | Süre | Throughput |
|---:|---:|---:|
| 1 | 6.15 s | 9.1 MB/s |
| 8 | 1.29 s | **43.1 MB/s** (4.7×) |

## Pack / dedup / bellek

| Metrik | Değer | Kurulum |
|---|---:|---|
| Packing throughput | **141,6M tok/s** (0,34 s, 48.792.070 token) | `pack` 8 worker, zlib 6 |
| Sıkıştırma oranı | **6,30×** (93,1 MB → 14,8 MB) | aynı koşu |
| Pack peak RAM | **25 MB** | çalışma sırasında 25 ms örnekleme |
| Dedup throughput (exact) | **138,5 MB/s** (656,2 MB, 4,74 s) | `dedup_audit exact`, FineMath metni |
| Dedup peak RAM | **68 MB** | aynı koşu |
| Exact kopya oranı | **%23,48** (4.663.781 kayıt: 3.568.791 benzersiz) | FineMath metni |
| MinHash near-dup | **1,04 s, 86MB RAM**, 300.000 kayıt → 11.487 aday çift → **9.067 doğrulanmış** (Jaccard ≥ 0,8) | `dedup_audit minhash 300000`, FineMath metni |
| Cross-corpus hash taraması, Python | 24,6 MB/s (1.054 MB, 42,78 s, 1.058.104 hash) | `pack.scan_existing_hashes` |
| **Cross-corpus hash taraması, Rust (`hash_scan`)** | **100,1 MB/s (10,52 s, aynı 1.058.104 hash)** | **4,1×** |
| Pack uçtan uca (51.000 doküman, 5,57M token) | Python 26,6 s → **Rust 20,0 s** | **1,33×** |
| Pack token eşitliği | 51.000 doküman, **0 fark**, toplam 5.573.807 | birebir |
| Aritmetik doğrulama, Python | 6,40 s | `verify_arith.py`, 100.000 TR bilim kaydı |
| **Aritmetik doğrulama, Rust** | **2,32 s** | **2,76×**; pass/fail/unchecked ve normalize edilmiş 90.370 kayıt birebir aynı |
| Eğitim veri yükleyicisi | **179,2M tok/s** (32.768.000 token, 0,18 s) | `TokenBatcher` stream, 1b subset, seq 2048, batch 8, 2000 batch |
| Tokenizer CPU kullanımı | **%45** (8 worker / 16 mantıksal çekirdek) | 656MB FineMath, wall 1,51 s, CPU 10,9 s |
| Tokenizer peak RAM | **241 MB** | aynı koşu |
| Tokenizer encode (aynı koşu) | 171,1M tok/s | sıcak önbellek; önceki soğuk koşu 118,8M |

Not: ilk dedup koşusu soğuk disk önbelleğiyle 9,67 s sürdü; ikincisi 4,74 s.
Disk IOPS henüz ölçülmedi.

## MFU hesabının denetimi

- Kullanılan formül: `MFU = FLOP/s / tepe_TFLOPS`, `FLOP/s = 6·N·batch·seq·step / süre`.
- `6N` (ileri 2N + geri 4N) standart yaklaşımdır ve **attention skor matmul'lerini
  içermez** (parametresiz). Causal attention ek FLOP'u ≈ `12·L·seq·d` /token:
  150M'da (L=19, d=768, seq=256) ≈ 44,8M, `6N`=900M'in ≈ %5'i; 50M'da ≈ %2.
  Yani MFU **~%2–5 düşük** hesaplanır (muhafazakâr).
- Tepe değerleri: RTX 3060 FP32 12,74 TFLOPS, BF16/FP16 tensor 25,6 TFLOPS;
  T4 FP16 tensor ≈ 65 TFLOPS. RTX 3060'ın BF16 tensor hızı FP16 ile aynı kabul edildi.
- `train_time` veri yükleme ve optimizer adımını da içerdiğinden bu **uçtan uca**
  MFU'dur, çekirdek MFU'su değildir; ikisi karıştırılmamalıdır.
- Ölçülen MFU: 50M'de %26–33 (fp32, 3060), 150M'de %31–36 (fp16, T4).

## BTID erişimi: fs::read vs mmap

120 shard (484,5 MB, 996.575 doküman), sıcak önbellek:

| Yol | Süre | Hız |
|---|---:|---:|
| `fs::read` + Vec kopyası | 6,502 s | 75 MB/s |
| **mmap (zero-copy, `BtokMap`)** | **0,312 s** | **1.551 MB/s** |

**20,82×** hızlanma, doküman sayısı birebir aynı. Soğuk önbellekte fark I/O'ya
bağlı olarak küçülür; asıl kazanç kopya/allocasyonun kalkması ve RSS'in
dokunulan sayfalarla sınırlı kalmasıdır.

## Depolama sıkıştırma (BTID + zstd)

`compress_btid.py`, OpenWebMath tokenized koleksiyonu (58 shard):

| Metrik | Değer |
|---|---:|
| Girdi | 516,66 MB |
| Çıktı (zstd seviye 12) | 256,05 MB |
| Oran | **2,02×** |
| Süre | 27,4 s (18,9 MB/s) |
| Roundtrip doğrulama | **58/58 kayıpsız** |

Rust `btid_zstd` (8 worker, seviye 12) aynı girdide: **8,76 s, 59,4 MB/s,
oran 2,02×, 58/58 kayıpsız doğrulandı** → Python'a göre **3,14×** daha hızlı.

Karşılaştırma: `pack` formatı 6,30× sıkıştırıyor (doküman bazlı paketleme) ama
rastgele erişim BTID kadar kolay değil. Öneri: uzun vadeli arşivde yüksek oran
için `pack`; shard bazında rastgele erişim gerekiyorsa BTID+zstd (2,02×).

## Disk

| Metrik | Değer |
|---|---:|
| Güvenli temizlik (finemath_test + cache + pycache) | **280.7 MB** kazanıldı |
| Subset fazlalığı (300m, 500m, 750m silindi; 1b kanonik) | **42.23 GB** (39.4 GiB fiilen boşaldı) |
| D: boş alan (subset temizliği sonrası) | ~182 GB |

Subset silme kanıtı: `subset_identity.exe` her dokümanı 64-bit hash'e indirip
kümeleri karşılaştırdı → 1b ile 300m/500m/750m için `esit: true`, 0 fark,
38.655.194 doküman / 37.589.090 tekil. Geri alma: `subset.exe data/tokenized
data/subsets/<ad> <boyut> 16 0` (deterministik, seed 0).

## Ölçülmemişler (henüz)

Dedup throughput (tam corpus), disk read/write IOPS, peak disk kullanımı.
Bunlar ölçülmeden "kazanıldı" olarak raporlanmaz.
