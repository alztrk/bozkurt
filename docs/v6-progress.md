# Bozkurt V6 Dataset Engineering — İlerleme Kaydı

Master görev listesi: `docs/bozkurt-v6-dataset-engineering-master-tasks.md`
(ana repo). Bu dosya her turda güncellenir; ölçülen değerler gerçek
dosyalardan/komut çıktılarından alınır.

## Tur 1 (2026-12-19)

### Disk denetimi (gerçek ölçüm)

| Dizin | Boyut |
|---|---:|
| checkpoints (v5-periodic dahil: 10.0 GB) | 11.6 GB |
| native/target | 0.4 GB |
| data/raw | yok |
| data/filtered | 72.7 GB |
| data/tokenized | 37.8 GB |
| data/subsets | 94.0 GB |
| data/dataset_expansion | 3.3 GB |
| data/notes | 0.6 GB |
| runs / logs / cache / build | yok |
| D: boş alan | 147.9 GB |

Not: GB değerleri PowerShell GiB ölçümüdür; token raporlarındaki GB ondalıktır.

### Yapılan güvenli temizlik (280.7 MB kazanıldı)

- `data/dataset_expansion/finemath_test` silindi: 300 dokümanın tamamı
  `finemath_v1` içinde (hash kesişimi 300/300 doğrulandı).
- `data/dataset_expansion/hf_cache` ve tüm `__pycache__`/`.pytest_cache`
  dizinleri (1.700 dizin, 253.8 MB) temizlendi.
- Hiçbir corpus, checkpoint veya ana ajan dosyası silinmedi.

### Subset fazlalığı (42.2 GB plan; uygulama kimlik kanıtı sonrası)

`data/subsets` altında 50m, 150m, 300m, 500m, 750m, 1b, data50m4, holdout var.
Manifestler: 300m/500m/750m/1b hepsi aynı havuzdan (pool 7.038.943.813, seed 0,
vocab fingerprint 10506954425432846517) ve %100 kapsamla üretilmiş; unique
token sayısı dördünde de 7.038.943.813. 50m (%50) ve 150m (%75) aynı hash
seçimiyle bu kümenin iç içe alt kümeleridir.

Kod/doküman referansları: 300m/500m/750m/1b için referans yok; yalnız
`data/subsets/150m` (pack_dataset.py örneği), `data/subsets/data50m4` ve
`holdout` (eval_categories.py) referanslanıyor.

`scripts/dataset_expansion/logical_subset.py` eklendi: manifestleri gruplar,
fiziksel kopyalar yerine mantıksal registry üretir ve `--apply-delete` olmadan
silmez. `--plan --keep 1b` çıktısı: 3 fazlalık dizin (300m, 500m, 750m),
toplam 42.2 GB. Doküman-hash kimlik doğrulaması çalıştırıldı; sonucu
doğrulandıktan sonra silme yapılacak.

### Paralel ajanlar

- TR veri kaynağı araştırması: TAMAMLANDI → `docs/v6-dataset-sources-tr.md`
  (23 KULLAN, 10 BEKLE, 7 RED aday; lisanslar HF API'den doğrulandı).
- Tokenizer mühendisliği analizi: sürüyor.

### Tur 1b (devam)

- Tokenizer analizi TAMAMLANDI. Ölçülenler: fertility TR 2.443 / EN 2.077
  token/kelime (16K v2, tüm havuz); Python encode 778K tok/s TR, 761K tok/s EN;
  decode Rust 76M tok/s vs Python 8.75M tok/s (8.7×); round-trip 7/7 bayt-aynı.
  Vocab eğrisi (yaklaşık): 8K → 2.807/2.156, 12K → 2.596/2.023,
  16K → 2.459/1.933 (TR/EN). Öneri: 50–150M model için 24K, ≥300M için 32K,
  gerçek BPE/Unigram ile yeniden eğitim. Rust encode throughput ölçülmedi.
- `scripts/dataset_expansion/ingest_hf_text.py` eklendi: genel HF metin
  ingest (streaming, dil filtresi, kalite, mevcut havuza karşı exact dedup,
  history/culture/general yönlendirme, resume state.json, disk guard,
  Rust tokenizer). Smoke: 300 TR doküman → 320.459 token (~1068/dok).
- `hasankursun/turkish-corpus-100b` (Apache-2.0, pretrain) TR ingest'i
  başlatıldı: 1.000.000 doküman hedefi (~1B token), mevcut TR havuzuna karşı
  dedup ile. Sonuç `tr_web_v1.log`.

### Tur 1c: tokenizer trie optimizasyonu (native/src/lib.rs)

Değişiklik: `Vocab` içindeki `HashMap<Vec<u8>,u16>` + 11'e kadar hash araması yapan
`longest_match`, düz dizili trie ile değiştirildi (sıralı kenar dizisi + kök için
256 girişli yoğun tablo). `encode_into` eklendi, `encode`/`encode_document`
kapasite ayırıyor. Token ID'leri ve çıktı birebir korunur.

Ölçüm (111.8 MB, 12 FineMath shard'ı, 43.912.880 token):

| Yol | Önce | Sonra | Kazanç |
|---|---:|---:|---:|
| 1 worker | 9.63M tok/s (4.56 s) | **26.68M tok/s (1.65 s)** | **2.77×** |
| 8 worker | 49.86M tok/s (0.88 s) | **118.76M tok/s (0.37 s)** | **2.38×** |

Doğruluk: `cargo test --release` → 19/19 geçti; eski ve yeni binary'nin 12 çıktı
shard'ı sha256 ile karşılaştırıldı → **0 fark**. "Önce" binary'si aynı dalın
değişiklik öncesi kodundan derlendi (`native/target` ayrı, ana repo etkilenmedi).

### Tur 1d: tokenizer ikinci optimizasyon + scraping altyapısı

- `write_btok` kopyasız yazıma, `encode_doc_dir` shard'lar arası tek buffer
  yeniden kullanımına geçti (`encode_document_into`). Önceki trie sürümüne göre:
  1 worker 26.97M → **28.31M tok/s (1.05×)**, 8 worker 115.37M →
  **125.63M tok/s (1.09×)**; çıktılar sha256 ile aynı, 19/19 Rust testi geçti.
- `scripts/dataset_expansion/scrape.py` eklendi: robots.txt uyumu, host başına
  hız sınırı, retry + exponential backoff, SQLite frontier (URL dedup + resume),
  HTML ana içerik çıkarma, PDF (pypdf), lisans haritası (bilinmeyen → karantina),
  kalite filtresi, disk kotası, atomik shard yazımı, opsiyonel Rust dil filtresi.
- Smoke test (ağ): OpenStax (CC BY 4.0) ve Project Gutenberg (kamu malı) sayfaları
  çekildi → 2 doküman, 50.849 bayt, `pages_meta.csv` lisans kayıtlı. Wikipedia
  robots'u botumuzu engelledi → buna uyuldu (`skipped_robots`).
- Testler: 7 passed (scraper yardımcıları ve frontier resume testleri dahil).

### Tur 1e: TR web corpus ingest tamamlandı

`hasankursun/turkish-corpus-100b` (`pretrain`, Apache-2.0, FineWeb-2 tabanlı) →
`data/dataset_expansion/tr_web_v1`. 1.065.216 satır tarandı, mevcut TR havuzuna
karşı exact dedup sonrası **1.000.000 doküman kabul**:
**TR 947.450.508 train token** (culture 132.369.524 · general 392.716.869 ·
history 422.364.115). Red: too_short 58.388, encoding 954, duplicate 3.485,
too_large 1.140, too_few_words 1.228, diğer <20.

Güncel havuz (dedup öncesi):

| | TR | EN | Toplam |
|---|---:|---:|---:|
| Ana corpus | 10.169B | 10.108B | 20.277B |
| Staging train (7 koleksiyon) | 1.104B | 589M | 1.693B |
| **Toplam** | **11.274B** | **10.697B** | **21.970B** |

40B hedefine kalan ≈ 18.0B; 30B hedefine kalan ≈ 8.0B. TR/EN oranı %51,3/%48,7.

### Tur 1f: FineMath-3+ ingest

`finemath-3plus` (ODC-By), mevcut EN math havuzu + `finemath_v1` +
`openwebmath_v1` doküman hash'lerine karşı dedup ile: 143.472 satır tarandı,
**train 114.098 doküman = 210.472.588 token**, eval 5.902 doküman =
10.964.427 token. Red: repeated_lines 10.737, too_short 5.953, low_alpha 4.257,
duplicate 1.324, too_large 714, encoding 243, diğer <300.

Güncel havuz (dedup öncesi): **TR 11.274B / EN 10.907B / toplam 22.181B**.
TR/EN: %50,8/%49,2. 30B'ye kalan ≈ 7,8B; 40B'ye kalan ≈ 17,8B.

### Tur 1g: TR talimat SFT ingest

`merve/turkish_instructions` (Apache-2.0) → `tr_instruct_v1`:
51.088 örnek kabul, **6.358.853 token**, mevcut chat biçimiyle
(`### Instruction:` / `### Response:`). `ingest_hf_text.py`'ye parametreli
kalite kapısı ve SFT sütun desteği eklendi. Kaynak kartında üretim yöntemi
etiketi yok; bu nedenle öğretmen-kaynaklı olabilecek talimat verisi ayrı
koleksiyonda tutuldu ve ana pretraining havuzuna karıştırılmadı.

Güncel havuz: **TR 11.280B / EN 10.907B / toplam 22.187B**.

### Tur 1h: subset fazlalığının silinmesi (42.23 GB)

Uzun süren Python kimlik taraması (disk I/O'da saatler) durduruldu; yerine
`native/src/bin/subset_identity.rs` yazıldı: BTID ağacını sıralı okur, her
dokümanı (BOS..EOS) 64-bit hash'e indirir ve iki ağacın kümelerini karşılaştırır.
Sonuç: 1b ile 300m, 500m ve 750m için **`esit: true`, yalniz_a=0, yalniz_b=0**
(38.655.194 doküman, 37.589.090 tekil). Ardından
`logical_subset.py --plan --keep 1b --apply-delete` ile üç dizin silindi:
**42.23 GB mantıksal, 39.4 GiB fiilen boşaldı**. Kalan subsetler: 50m, 150m,
1b, data50m4, holdout ve .packed dosyaları. Geri alma komutu benchmark
dokümanında.

### Tur 1i: checkpoint retention + kod SFT + yeni TR dilimi

- Checkpoint retention: `v5-periodic` içindeki poll8…poll64 (8 dosya) silindi;
  `ckpt-poll72` (son resume noktası) ve `bozkurt-150m-v5-bf16.pt` korundu.
  **8,86 GB kazanıldı.** Aktif eğitim süreci yoktu.
- Kod veri kaynağı araştırması tamamlandı → `docs/v6-dataset-sources-code.md`.
- Kod SFT ingest: `bigcode/self-oss-instruct-sc2-exec-filter-50k` (ODC-By,
  çalıştırma-doğrulamalı) 50.000 örnek = 18.719.356 token; `ise-uiuc/
  Magicoder-OSS-Instruct-75K` (MIT) 74.517 örnek = 51.168.953 token (ilk sete
  karşı dedup). İkisi de model üretimi olup öğretmen-kaynaklı olarak ayrı
  koleksiyonlarda tutulur.
- Güncel havuz: **TR 11.280B / EN 10.977B / toplam 22.257B**.
- İkinci TR web dilimi (`tr_web_v2`, 2M doküman hedefi) arka planda başlatıldı:
  önceki dilimin bittiği satırdan (`--seed-skip 1065216`) ve
  `filtered/tr` + `tr_web_v1` metnine karşı dedup ile.

### Tur 1j: gerçek BPE sözlük eğitimi

`native/src/lib.rs`: `train_vocab_bpe` eklendi (kelime frekansları üzerinde
iteratif BPE; artımlı çift sayımı, pair→kelime indeksi, tembel heap,
deterministik eşitlik kırma). CLI: `tokenizer train-bpe <dir> <vocab>
[vocab_size] [sample_kib]`. 20/20 Rust testi geçti (BPE roundtrip testi dahil).

Held-out ölçüm (32MB train, ayrı eval shard'ları):

| Vocab | TR tok/kelime | EN tok/kelime | Toplam | vs BPE-16K |
|---|---:|---:|---:|---:|
| BPE 16K | 2.025 | 1.613 | 8.322.799 | — |
| BPE 24K | 1.885 | 1.520 | 7.796.077 | −6,3% |
| BPE 32K | 1.798 | 1.463 | 7.470.985 | −10,2% |

BPE-16K, mevcut sezgisel 16K v2'ye göre −25,5%. Eğitim: 24K için 11,1 s (32MB).
Sonuç: asıl kazanç algoritmada; 24K/32K ek kazanç sağlıyor. Tam corpus
üzerinde doğrulama ve eğitim altyapısına entegrasyon ana ajanla yapılmalı.

### Tur 1k: TR web v2 tamamlandı

`tr_web_v2`: 2.132.884 satır tarandı, çift dedup sonrası **2.000.000 doküman
kabul = 1.906.420.676 TR token** (culture 269.489.307 · general 790.492.407 ·
history 846.438.962). Red: too_short 119.172, duplicate 7.200, too_few_words
2.421, encoding 2.010, too_large 2.048, benchmark_marker 3.

Güncel havuz: **TR 13.187B / EN 10.977B / toplam 24.164B** (TR/EN %54,6/%45,4).
30B'ye kalan ≈ 5,84B; 40B'ye kalan ≈ 15,84B. FineMath-3+ devam dilimi
(`finemath3_v2`, 300K doküman) arka planda başlatıldı.

### Tur 1l: FineMath-3+ devam dilimi + tam-corpus BPE doğrulaması (başlatıldı)

- `finemath3_v2`: 502.519 satır tarandı; **train 285.107 doküman = 525.210.250
  token**, eval 14.893 doküman = 27.904.373 token. Duplicate 125.137 (önceki
  math koleksiyonlarına karşı dedup çalışıyor), repeated_lines 37.742,
  low_alpha 14.631, too_short 20.742, too_large 2.519, benchmark_marker 6.
- Güncel havuz: **TR 13.187B / EN 11.502B / toplam 24.689B** (%53,4/%46,6).
  30B'ye kalan ≈ 5,31B; 40B'ye kalan ≈ 15,31B.
- 256MB dengeli örneklemde gerçek BPE 24K sözlük eğitildi (76,8 s):
  `data/dataset_expansion/v6_tokenizer/bpe_24k_256mb.vocab`.
- Tam-corpus BPE encode doğrulaması başlatıldı: `data/filtered` (78GB metin)
  yeni sözlükle `encode-doc-dir` ile geçici dizine yazılıyor; sonuç per-dil
  token toplamı olarak raporlanacak ve geçici çıktı silinecek.

### Tur 1m: tam-corpus BPE doğrulaması tamamlandı

`data/filtered` (78GB) tamamı BPE-24K sözlüğüyle encode edildi (16.481 shard,
29,19GB geçici çıktı; sonra silindi). Sonuç 16K v2'ye karşı: TR **−%24,8**,
EN **−%20,6**, toplam **−%22,7** (20.277B → 15.671B). Ayrıntı:
`docs/v6-benchmark.md`. Tokenizer değişimi eğitim altyapısıyla senkronize
edilmeli (checkpoint uyumsuzluğu bilinçli kabul).

### Tur 1n: 8K–32K tokenizer karşılaştırması + kod talimat ingest

- `nvidia/OpenCodeInstruct` (CC-BY-4.0) ingest: 150.000 örnek =
  **72.647.330 token**; `average_test_score < 0,8` olan 93.805 örnek elendi.
  Güncel havuz: **TR 13.187B / EN 11.575B / toplam 24.761B**.
- Beş gerçek BPE sözlüğü (8K/12K/16K/24K/32K) aynı 128MB dengeli örneklemde
  eğitildi; TR/EN genel, TR/EN matematik, kod, talimat alanlarında held-out
  ölçüm; ayrıca Unicode roundtrip ve Türkçe morfoloji testi yapıldı.
  Sonuçlar: `docs/v6-tokenizer-comparison.md`.
  Özet: 8K→32K arasında TR genel 2,385→1,850 (−%22), EN genel 1,863→1,487,
  TR matematik 2,031→1,650, morfoloji 46→38 token; Unicode beşinde de doğru;
  eğitim süresi ~40–52 s, peak RAM 485–596MB, sözlük ≤0,22MB.
  150M model için 24K ön öneri (logit belleği 786MB bf16 @ 8×2048); nihai
  karar ana eğitim ajanının VRAM/FLOP değerlendirmesiyle.
- Eşit-FLOP öğrenme kalitesi **ölçülmedi** (GPU gerekir); protokol dokümanda.
- Kalıcı tam-corpus yeniden tokenization **başlatılmadı** (karar öncesi yasak).

### Tur 1o: TR bilim/STEM/talimat ingest

- `DevHunterAI/turkish-science-data` (CC-BY-4.0): 100.000 örnek =
  **13.648.330 token**; duplicate 103.127, too_short 40.328, low_alpha 7.798.
- `veripazari/Turkish-STEM-DPO-Dataset` (Apache-2.0): `chosen_score ≥ 8`
  filtresiyle 16.116 örnek = **19.508.761 token**.
- `zonay/turkish-instruct-50k` (Apache-2.0): çok-turlu `messages` 50.000
  örnek = **17.369.310 token** (`ingest_hf_text.py` çok-tur desteği eklendi).
Güncel havuz: **TR 13.237B / EN 11.575B / toplam 24.812B**.
Tokenizer karar matrisi (50M/150M/300M/1B × 16K/24K/32K) eklendi:
`docs/v6-tokenizer-comparison.md` §9.

### Tur 1p: TR bilim verisi örneklem denetimi (karantina kararı)

`tr_science_v1`ten rastgele 6 doküman incelendi (seed 3). 5/6 fizik örneği
sayısal olarak doğru; **1/6 hatalı**: 166V × 3,5A = 581W, 1 saat =
2.091.600 J = **0,581 kWh**, kaynak metin "2.0916 kWh" diyor (birim dönüşümü
hatası). Ayrıca eğik atış örneğinde yuvarlama kaynaklı küçük sapmalar var.
Karar: `tr_science_v1` **karantinada** (ana havuza merge edilmez), kaynağın
sentetik olması ve doğrulanabilir hata içermesi nedeniyle. Bağımsız aritmetik
doğrulayıcı yazılırsa hatalı alt küme elenerek geri alınabilir. Kullanılabilir
havuz bu nedenle 13,65M daha az sayılmalıdır: **~24,798B** (karantina hariç).

### Tur 1q: scraping altyapısı gerçek kullanım + entegrasyon dokümanı

- `scrape.py` OpenStax Calculus Volume 1 üzerinde çalıştırıldı (robots.txt
  uyumlu, host başına 1 s hız sınırı, CC BY 4.0 lisans kaydı): 6 sayfa
  çekildi, 172.445 bayt ana içerik, 0 karantina; ardından 16K tokenizer ile
  tokenize edildi → **75.302 token** (`openstax_calc_v1`).
- `docs/v6-corpus-integration.md` yazıldı: snapshot sabitleme, SHA256SUMS,
  cross-corpus exact + MinHash near-dup, tokenizer fingerprint ve BTID
  doğrulaması, train/eval izolasyonu, atomik indeks güncellemesi, rollback,
  dağılım denetimi ve tokenizer değişimi prosedürü.
- Güncel havuz: **TR 13.237B / EN 11.622B / toplam 24.859B**
  (karantina hariç kullanılabilir ≈ 24.845B).

### Tur 1r: OpenWebMath devam dilimi tamamlandı

`openwebmath_v2`: 329.758 satır tarandı; **train 142.429 doküman =
326.022.043 token**, eval 7.571 doküman = 17.449.360 token. Duplicate 127.918
(önceki tüm math koleksiyonlarına karşı dedup), repeated_lines 17.284,
too_short 25.512, too_large 4.821, low_alpha 3.048, encoding 701,
benchmark_marker 10.

Güncel havuz: **TR 13.237B / EN 11.948B / toplam 25.185B**
(karantina hariç kullanılabilir ≈ 25.171B). 30B'ye kalan ≈ 4,82B;
40B'ye kalan ≈ 14,82B. `finemath3_v3` (300K doküman) başlatıldı.

### Tur 1s: TR bilim verisi doğrulanarak kurtarıldı

`verify_arith.py` (bağımsız aritmetik zincir denetleyici: ifadeyi Fraction ile
değerlendirir, yuvarlama toleransı %1; ayrıca J→kWh birim kontrolü) yazıldı:
- İlk sürüm ikili zincirlerde yanlış pozitif verdi (410×100×0.8 gibi ifadelerin
  ortasından eşleşme) → tam ifade zinciri ayrıştırmasıyla düzeltildi.
- 100.000 kayıt: 98.040 aritmetik olarak tutarlı, 0 zincir hatası,
  1.960 doğrulanamaz.
- Birim kontrolü eklendikten sonra: **7.670 kayıt hatalı J→kWh dönüşümü**
  (ör. 27.924.480 J = 7,757 kWh iken "27.9245 kWh"), 90.370 kayıt geçti.
- `tr_science_verified_v1`: 90.370 kayıt → **12.310.240 token**.
  `tr_science_v1` artık kullanılmıyor (karantina yerine doğrulanmış sürüm).
- Kalan sınırlılık: başka birim hata sınıfları (W→kWh dışı) kapsam dışı.

Güncel havuz: **TR 13.236B / EN 11.948B / toplam 25.183B**.

### Tur 1t: FineMath-3+ üçüncü dilim tamamlandı

`finemath3_v3`: 742.354 satır tarandı; **train 285.090 doküman =
524.995.759 token**, eval 14.910 doküman = 28.121.312 token. Duplicate 328.262
(önceki tüm math koleksiyonlarına karşı dedup), repeated_lines 55.546,
too_short 30.637, low_alpha 21.568, too_large 3.722, encoding 1.240,
digit_heavy 655, benchmark_marker 9.

Güncel havuz: **TR 13.236B / EN 12.473B / toplam 25.708B** (%51,5/%48,5).
30B'ye kalan ≈ 4,29B; 40B'ye kalan ≈ 14,29B.

### Tur 1u: OpenStax scraping genişletildi (gerçek kısıt kaydedildi)

- Kimya, biyoloji ve fizik kitaplarından scraping (CC BY 4.0, robots uyumlu,
  host başına 0,5 s): 11 + 5 + 11 sayfa (derinlik 2). `college-physics-2e`
  slug'ı 404 verdi; doğru kitap `university-physics-volume-1` idi.
- Gerçek kısıt: OpenStax sayfaları JS ile render ediliyor; statik HTML'de
  gezinme linkleri yok (test: 38 linkten yalnız 3'ü, hepsi aynı sayfa). Bu
  yüzden derin tarama sınırlı kaldı. Selenium/Playwright kurulu değil; JS
  render için yeni bağımlılık gerekir (bu ortamda eklenmedi).
- Toplam OpenStax: 8 koleksiyon, **283.069 token** (bu tur +207.767).
  Boş/404 koleksiyon silindi.
- Güncel havuz: **TR 13.236B / EN 12.473B / toplam 25.709B**.

### Tur 1v: Obscura ile JS render eden scraping

- Öneri üzerine `h4ckf0r0day/obscura` (Apache-2.0, Rust headless browser,
  V8 tabanlı) incelendi. Windows x86_64 release'i geçici dizine indirildi
  (obscura.exe 80MB + worker + runtime DLL'leri; repo'ya commit edilmedi).
- `scrape.py`'ye opsiyonel `--browser-bin` eklendi: verilirse HTML, JS render
  edilerek `obscura fetch <url> --dump html --quiet` ile alınır; robots.txt ve
  host hız sınırı yine bizim tarafımızdan uygulanır.
- Gerçek ölçüm: OpenStax chemistry-2e, 134 sayfa çekildi, 119 kaliteli doküman
  → **1.429.030 token** (statik HTML'de bir sayfa yalnız ~3 link verirken
  obscura 38 kitap linki çıkarıyor; JS render kısıtı çözüldü).
- Biyoloji kitabı taraması arka planda başlatıldı.
- Güncel havuz: **TR 13.236B / EN 12.474B / toplam 25.710B**.

### Tur 1w: biyoloji taraması tamam + doğrulayıcı testi

- OpenStax biology-2e obscura ile tarandı: 150 sayfa → **1.357.460 token**.
  OpenStax toplamı 3,07M token (calculus, kimya, biyoloji, fizik).
- `validate_collection.py` uçtan uca test edildi: geçerli koleksiyon kabul,
  3 bayt kesilmiş shard red (`HATA`). Testler: **10 passed**.
- Güncel havuz: **TR 13.236B / EN 12.476B / toplam 25.711B**.
- `tr_web_v3` hâlâ sürüyor.

### Tur 1x: ZLM Türkçe pretrain kaynağı hazırlandı

- `137N/zlm-turkish-pretrain` (CC-BY-SA-4.0) incelendi: `text`, `quality_score`,
  `genre_label`, `topic_label`, `nsfw_prob`, `text_hash` gibi zengin meta
  alanları var; dekontamine ve kalite skorlu olduğu kartta belirtiliyor.
- `ingest_hf_text.py`'ye meta filtreleri eklendi: `--max-score-column/--max-score`
  (ör. nsfw_prob), `--match-column/--match-values` (ör. genre_label).
- Smoke (havuza sayılmadı): 300 doküman, quality_score ≥ 3.0 ve nsfw ≤ 0.1 ile
  → 109.663 token; 12 düşük skor elendi. Büyük dilim, `tr_web_v3` bitince
  başlatılacak.
- Paylaş-a-aynı (SA) lisans yükümlülüğü kaynak kaydında; atıf korunacak.

### Tur 1y: sunucu yeniden başlatması sonrası durum

- `tr_web_v3` arka plan işi yeniden başlatmaya rağmen çalışmaya devam ediyor
  (PID 16468, dedup aşaması).
- `dataset-expansion` dalı temiz ve `ac8b230`'da; tüm önceki commit'ler
  `origin`'de.
- Eşit-FLOP analizi tamamlandı: sabit toplam parametre ve FLOP'ta işlenen token
  sayısı aynıdır; görülen metin (ölçülen bayt/token ile) 16K'ya göre 8K 0,88×,
  12K 0,95×, 24K 1,07×, 32K 1,12×; gömme dışı kapasite kaybı 24K'da %4,7,
  32K'da %9,5. Net etki eşit-FLOP eğitim deneyiyle ölçülmeli
  (`docs/v6-tokenizer-comparison.md` §7 ve §10).

### Tur 1z: TR web v3 tamamlandı + yerel GPU eşit-FLOP deneyi

- `tr_web_v3`: 2.129.934 satır tarandı, **2.000.000 doküman kabul =
  1.905.764.422 TR token** (culture 267.216.219 · general 788.928.633 ·
  history 849.619.570). Red: too_short 116.241, duplicate 7.133,
  too_few_words 2.476, too_large 2.031, encoding 2.021, benchmark_marker 3.
- Güncel havuz: **TR 15.141B / EN 12.476B / toplam 27.617B** (%54,8/%45,2).
  30B'ye kalan ≈ 2,38B; 40B'ye kalan ≈ 12,38B.
- Kullanıcı izniyle yerel GPU (RTX 3060 12GB, CUDA) üzerinde eşit-FLOP
  öğrenme kalitesi deneyi başlatıldı: `equal_flop_experiment.py`, aynı 24MB
  metin bütçesi, sabit gömme-dışı mimari (d=256, 4 katman), 8K/16K/24K/32K
  vocab; ana metrik held-out **bit/bayt (BPB)**. Sonuçlar
  `docs/v6-equal-flop-results.json` (koşu sürüyor).

### Tur 2a: yerel GPU eşit-FLOP öğrenme kalitesi (pilot)

RTX 3060 üzerinde üç koşu yapıldı (ayrıntı: `docs/v6-equal-flop-report.md`,
JSON: `docs/v6-equal-flop-results.json`):
- İlk koşu (sabit LR, eşit-token) protokol hatası nedeniyle geçersiz sayıldı.
- Eşit-metin (1 epoch): BPB 8K 2,2869 · 16K 2,2971 · 24K 2,2979 · 32K 2,2946
  (fark < %0,5; büyük vocab %66 daha fazla FLOP ve 2,5× VRAM).
- **Eşit-FLOP (4,2e14): BPB 8K 2,2224 · 16K 2,2950 · 24K 2,3513 · 32K 2,3971**
  → bu ölçekte vocab büyüdükçe öğrenme kalitesi düşüyor (gömme/logit maliyeti
  baskın).
- Sınırlılık: tek seed, 6–12M pilot model, kayıp sıçramaları. 150M ölçeğinde
  tekrarlanmalı. Bu pilot, daha önce "ölçülemez" denen eşit-FLOP metriğini
  ölçülebilir hale getirdi.

### Tur 2b: kota-farkındalıklı üretim optimizasyonu (ölçüldü)

`generate_one` artık `allowed_categories` alıyor; `pack.py` dolu kotaların
üreteçlerini hiç seçmiyor (eskiden üretip `quota_full` ile atıyordu).

A/B (aynı kotalar: math 10K, logic 6K, science 3K, code 3K, concept 1,5K,
instruction 1,5K, dialogue 500; seed 99, 25.500 doküman/dil):

| Metrik | Eski | Yeni | Kazanç |
|---|---:|---:|---:|
| Duvar süresi | 78,8 s | **30,4 s** | **2,59×** |
| Deneme/dil | 1.210.001 | **~193.000** | 6,3× az |
| `quota_full` reddi | 2.025.516 | **0** | — |

Çıktı kalitesi aynı filtrelerden geçer (kotalar, iskelet, dedup); yalnız RNG
akışı değiştiği için dokümanlar farklı. Testler: 11 passed.

### Tur 2c: Python→Rust port #1 (dedup taraması) + Rust organizasyonu

- `native/src/hashing.rs` ayrı modül olarak eklendi: Python `norm_hash` ile
  birebir aynı normalize + SHA-256 (test: bilinen SHA-256 vektörü ve
  normalizasyon örnekleri).
- `native/src/bin/hash_scan.rs`: dizin(ler)deki kayıtları normalize hash'e
  çevirir, `--union` ile çoklu dizin birleşimi, `--limit-files` ile ölçüm.
  Crate'e `sha2` bağımlılığı eklendi.
- Python köprüsü: `pack.scan_existing_hashes` artık Rust `hash_scan` varsa
  sonucu diske önbellekler (dizin mtime'ı ile geçersizleşir) ve sonraki
  koşularda anında yükler; binary yoksa eski Python yoluna düşer.
- Ölçüm (aynı 1.054 MB, 250 dosya, aynı 1.058.104 hash):
  Python 42,78 s (24,6 MB/s) → **Rust 10,52 s (100,1 MB/s) = 4,1×**.
- Rust yapısı ve port kuyruğu: `docs/v6-rust-organization.md`.
- Testler: Python **12 passed**, Rust **22 passed**.

### Tur 2d: Port #2 - pack tokenization Rust'a taşındı

- `native/src/bin/encode_docs.rs`: uzunluk-önekli ikili kayıt akışını
  (`[u32 LE uzunluk][UTF-8 metin]` tekrarı) BTID'e kodlar ve kayıt başına
  token/karakter sayımı yazar. Bu format, boş-satır ayırıcısının çok paragraflı
  dokümanları bölmesi sorununu ortadan kaldırır (ilk denemede manifest
  sayıları bu nedenle uyuşmadı).
- `pack.py`: `--rust-tokenize` modu; dokümanlar `BinaryShardWriter` ile ikili
  shard'lara yazılır, `encode_docs` ile BTID + sayım üretilir, manifest
  satırları bu sayımlardan doldurulur.
- Ölçüm (51.000 doküman, 5.573.807 token): Python 26,6 s → **Rust 20,0 s
  (1,33×)**; hash kümesi ve doküman başına token sayıları **birebir aynı
  (0 fark)**.

### Tur 2e: Port #4 - verify_arith Rust'a taşındı

- `native/src/bin/verify_arith.rs` (fancy-regex + i128 rasyonel aritmetik):
  Python ile aynı semantik - tam ifade zincirleri, yuvarlama toleransı,
  J→kWh birim kontrolü, `--clean-out`.
- Ölçüm (100.000 TR bilim kaydı): Python 6,40 s → **Rust 2,32 s (2,76×)**.
- Sonuç eşitliği: pass 90.370 / fail 7.670 / unchecked 1.960 ve doğrulanan
  148.078 zincir birebir; temiz çıktıdaki kayıtlar normalize edilince
  **90.370/90.370 aynı**. (Ham dosya hash'i farklı: Python regex ayırıcısı
  kayıt sınırında bir `\\n` bırakıyor - mevcut Python davranışı, veri farkı değil.)
- Port kuyruğunda kalanlar: #3 compress_btid (paralel zstd), #5 scrape
  frontier/HTML, #6 audit araçları.

### Tur 2f: Python araçları tek dosyalarda toplandı

- `audit.py` + `quality_report.py` → `corpus_report.py` (alt komutlar:
  `tokenized`, `collections`).
- `generators.py` + `generators_extra.py` → `generators/` paketi
  (`core.py`, `extra.py`, `__init__.py`); döngüsel import kaldırıldı.
- Dört `ingest_*.py` (finemath, openwebmath, hf_text, tr_numina) → tek
  `ingest.py`: dil/skor/değer/zorunlu-alan filtreleri, metin/instruction/
  messages/şablon render, kalite kapısı, dedup (dizin + meta), %5 holdout,
  sınıflandırma, ikili kayıt + Rust `encode_docs`, resume, disk guard.
  Smoke: 200 SFT örneği → 22.588 train + 898 eval token.
- Silinen süperseded dosyalar: `equal_flop_experiment.py`,
  `compress_btid.py`, `native/src/bin/token_count.rs`.
- `scripts/dataset_expansion` artık **9 Python dosyası** (önce 17):
  `__init__`, `corpus_report`, `ingest`, `logical_subset`, `pack`, `scrape`,
  `tokenizer_quality_experiment`, `validate_collection`, `verify_arith`
  + `generators/` paketi.
- `verify_arith` mantığı `native/src/arith.rs`'e taşındı; Rust testleri 27.
- Testler konu bazında ayrıldı: `test_generators.py`, `test_pack_pipeline.py`,
  `test_tools.py` (12 test).

### Tur 2g: OpenWebMath üçüncü dilim + dosyadan doğrulanmış havuz toplamı

- `openwebmath_v3` (birleşik `ingest.py` ile): 483.671 satır tarandı,
  **150.000 doküman = 356.148.393 token** (eval 18.153.565). Duplicate
  279.271 (önceki tüm math koleksiyonlarına karşı dedup), too_short 37.581,
  too_large 7.052, low_alpha 4.435, repeated_lines 3.591, encoding 1.091,
  benchmark_marker 16.
- Havuz toplamı bu kez aritmetikle değil **diskteki BTID dosyalarından**
  yeniden hesaplandı; yalnız gerçek koleksiyonlar sayıldı (smoke ve
  süperseded `tr_science_v1` hariç):
  ana corpus 20.277B + staging 7.696B = **27.973B**
  (TR 15.141B / EN 12.832B). 30B'ye kalan ≈ 2,03B; 40B'ye kalan ≈ 12,03B.
- `tr_web_v4` hâlâ sürüyor; T4'te 150M ızgarasının FP16 tekrarı sürüyor.

### Tur 2h: ingest hattı profillendi ve batch optimizasyonu eklendi

- cProfile (10.097 doküman, merve/turkish_instructions): toplam 12,0 s;
  ~2,7 s ağ (SSL read), ~2,6 s `datasets` satır başına tablo dönüşümü
  (`cast_table_to_features`), geri kalanı Python işleme.
- `ingest.py --batch-rows N`: satırlar N'lik gruplar halinde istenir; 10K
  dokümanda ölçüm: batch=1 **8,2 s**, batch=256 **6,3 s (1,30×)**,
  batch=1024 6,5 s. Önerilen değer 256.
- Kalan maliyet büyük ölçüde ağ: anonim HF erişimi. `HF_TOKEN` yalnızca
  kullanıcı tarafından sağlanabilir; hız sınırı onunla düzelir.
- Dedup taraması zaten `hash_scan` önbelleğiyle sonraki koşularda hızlı
  yüklenir (ilk tarama I/O sınırlı).

### Tur 2i: paralel dilim ingest + TR web v4

- `ingest.py --max-rows`: ham satır sınırı (paralel dilimler için).
- `ingest_parallel.py`: aynı HF kaynağını ayrık satır aralıklarında N süreçle
  işler (her worker kendi `--seed-skip/--max-rows/--out` değeriyle).
- Ölçüm (240.000 satır, hasankursun): tek süreç **95,1 s**; 4 worker × 60.000
  satır **46,8 s → 2,03×**. Doğrusal ölçeklenmiyor (ağ/datasets payı).
  Train token toplamı iki yolda aynı (~203,3M).
- `tr_web_v4` tamamlandı: **1.810.033.394 TR token**.
- `bozkurt-v6` worktree'si kaldırıldı; tüm iş `D:\projects\bozkurt` altında.
- Güncel havuz: **TR 16.951B / EN 12.832B / toplam 29.783B**
  (30B'ye kalan ≈ 0,22B; 40B'ye kalan ≈ 10,2B).

### Tur 2j: paralel parquet ingest (2M satır) tamamlandı

- `en_finemath_v4`: 4 worker × 500.000 satır (parquet motoru, dedup-meta).
  Toplam 2.475.537.391 token (train+eval); **train 2.351.052.564 token**.
  Süre **425 s** (~5,8M tok/s toplam). Önceki streaming 2M satır saatler
  sürüyordu; parquet + paralel dilim ile dakikalara indi.
- Yarış koşulu düzeltmesi stres testiyle doğrulandı (4 eşzamanlı süreç);
  `hash_scan` stdout sızıntısı da giderildi.
- Güncel havuz: **TR 16.951B / EN 15.183B / toplam 32.134B**
  (40B'ye kalan ≈ 7,87B).

### Tur 2k: ikinci paralel parquet dilimi

- `en_finemath_v5` (FineMath satır 2.000.000'den, 4×500K): toplam 3.426B
  (train+eval); **train 3.253.962.472 token**, süre **431 s** (~7,9M tok/s).
- Güncel havuz: **TR 16.951B / EN 18.437B / toplam 35.388B**
  (40B'ye kalan ≈ 4,61B). EN artık TR'nin önünde; denge için
  `tr_web_v5` başlatıldı (7.462.301. satırdan, parquet motoru).

### Tur 3a: nihai tokenizer kararı (gerçek BPE 16.384)

- 257,8MB dengeli TR+EN örneklemde gerçek BPE 16K eğitildi (137,2 s):
  `data/v6_tokenizer/final_bpe_16k.vocab`, **fingerprint 7704091608306739673**,
  15.740 öğrenilmiş girdi (toplam 16.000), 104.078 bayt.
- Doğrulama (`tokenizer_finalize.py` → `final_bpe_16k.json`): özel ID'ler
  değişmedi (BOS 256/EOS 257/PAD 258/UNK 259), **256/256 byte fallback**,
  tüm Unicode roundtrip'leri doğru, fertility **TR 1,974 / EN 1,667**
  (eski sezgisel 16K: 2,443/2,077).
- Karar: V6 150M için nihai tokenizer. Tokenizer boyutu araştırması kapandı.
- Kontrollü yeniden tokenization başlatıldı: `data/filtered` → `data/tokenized_v6`
  (eski `data/tokenized` korunuyor). Bitince nihai-tokenizer havuz ölçümü ve
  40B hedefinin yeni tanımı raporlanacak.
- Öğretmen kaynaklarının pretraining'den çıkarılması ve manifest subset/native
  batcher/checkpoint işleri kuyrukta.

### Tur 3b: öğretmen kaynakları karantinaya alındı

- `data/dataset_expansion/quarantine/teacher_exact/`: tr_numina_v1,
  en_code_instruct_v1, en_code_sft_v1, en_code_sft_v2 (kesin öğretmen).
- `quarantine/pending_verification/`: tr_instruct_v1/v2, tr_science_verified_v1,
  tr_stem_dpo_v1 (kökeni doğrulanana kadar).
- Toplam 221,97M kesin + 55,55M şüpheli = **277,52M token** (train-only 273,51M)
  tüm eğitim aşamalarından çıkarıldı. Silinmedi; `QUARANTINE.json` geri alma
  talimatı içerir.
- Güncel kullanılabilir havuz: **TR 16.821B / EN 18.294B / toplam 35.115B**.

### Tur 3c: karantina silindi

- Karantinadaki öğretmen kaynakları (221,97M kesin + 55,55M şüpheli) kullanıcı talimatıyla tamamen silindi: **1,29 GB** geri kazanıldı.
- Veri gitti, kayıt kaldı: docs/v6-quarantine-record.json (kaynak adları, gerekçeler, token sayıları, geri getirme notu: HF'den yeniden indirilebilir).
- Anlık boş alan farkı negatif göründü (−0,29 GB) çünkü retokenization ve tr_web_v5 eşzamanlı yazıyor.

### Tur 3d: nihai tokenizer ile corpus yeniden tokenize edildi

- `data/filtered` (78GB metin) nihai BPE-16K ile `data/tokenized_v6`'ya encode
  edildi (8 worker). Sonuç: **16.697.225.413 token** (TR 8.266B / EN 8.431B) -
  eski tokenizer'da aynı metin 20.277B idi. Oran **0.8234**.
- 40B hedefi artık nihai tokenizer ile izlenir: mevcut kullanılabilir havuz
  (35.115B eski token) ≈ **28.92B nihai token**; 40B'ye kalan
  ≈ **11.08B**, 30B'ye kalan ≈ **1.08B**.
- Dikkat: subset/holdout seçimi doküman token hash'ine bağlı olduğundan yeni
  tokenizer ile **holdout yeniden üretilmeli** (karıştırılmamalı).
- Eski `data/tokenized` doğrulama için korunuyor; ana ajan yeni snapshot'a
  geçtikten sonra disk için kaldırılabilir.

### Tur 3e: TR web v5 tamamlandı

- `tr_web_v5` (2M doküman, parquet motoru, 7.462.301. satırdan): **train
  1.878.569.394 TR token**.
- Eski tokenizer havuzu: **TR 18.699B / EN 18.294B / toplam 36.993B**.
- Nihai tokenizer (BPE-16K) eşdeğeri, ölçülen 0,8234 oranıyla **tahmini
  ~30,46B token** → 30B hedefi nihai tokenizer ölçeğinde de aşıldı;
  40B'ye kalan ≈ 9,54B. (Oran tam corpus retokenization ölçümünden gelir;
  koleksiyon bazında küçük sapma olabilir.)

### Tur 3f: nihai tokenizer altında KESİN havuz ölçümü

- Yeni Rust modları: `encode_docs --count-only` (BTID yazmadan sayım) ve
  `tokenizer count-doc-dir` (metin dizinini yazmadan sayma).
- `final_token_audit.py` tüm staging'i nihai BPE-16K ile saydı:
  **14.590.482.057 token** (TR 7.083.151.089 / EN 7.507.330.968). Smoke ve
  süperseded `tr_science_v1` hariç kullanılabilir staging
  **14.578.961.154** (TR 7.071.630.186 / EN 7.507.330.968).
- Ana corpus (final) 16.697.225.413 + staging 14.578.961.154 =
  **31.276.186.567 nihai token** (TR 15.337.787.297 / EN 15.938.399.270).
  TR/EN: %49,0 / %51,0.
- 30B hedefi **aşıldı** (+1,28B); 40B'ye kalan ≈ **8,72B**. Bu sayı artık
  tahmin değil, dosyalar üzerinden ölçümdür.

### Tur 3g: manifest tabanlı mantıksal subset (Rust) uygulandı

- `native/src/bin/subset_view.rs`: master BTID + `manifest.json` (seed, katman
  inclusion, %5 holdout bandı) ile doküman seçimini yeniden hesaplar; `verify`
  modunda fiziksel subset'in doküman hash kümesiyle karşılaştırır.
- Doğrulama (birebir):
  - 50M: fiziksel 17.676.727 = seçilen 17.676.727, eksik 0, `esit: true`.
  - 150M: fiziksel 27.476.672 = seçilen 27.476.672, eksik 0, `esit: true`.
- Bu kanıt üzerine fiziksel `data/subsets/50m` ve `150m` kopyaları silindi:
  **16,21 GB kazanıldı**. Geri gereksinim: aynı master+manifestten yeniden
  üretilebilir (`subset_view`) ya da `subset.exe` ile yeniden materyalize.
- Kalan fiziksel subsetler: `1b` (görünümlerin master'ı), `data50m4(+packed)`,
  `50m.packed`, `holdout` (eval). `1b` dahil kalan kopyalar için karar ana
  eğitim ajanına bağlı; en fazla ~17 GB daha kazanılabilir.

### Tur 4a: mmap BTID okuyucu (Rust) + tr_web_v6

- 
ative/src/btid.rs: zero-copy BtokMap (mmap + başlık doğrulaması +
  doküman aralıkları). 
ative/src/bin/btid_bench.rs ile ölçüm.
- Ölçüm (120 shard, 484,5 MB, 996.575 doküman): fs::read 6,502 s (75 MB/s) →
  **mmap 0,312 s (1.551 MB/s) = 20,82×**; doküman sayıları birebir.
- 	r_web_v6 tamamlandı; nihai BPE-16K ile sayıldı: **1.178.369.178 token**.
- **Nihai havuz: 32.454.555.745 token** (32,455B); 40B'ye kalan ≈ **7,55B**.
- Paralel araştırma raporları (PyO3 batcher, mmap+safetensors checkpoint,
  tam-corpus dedup/kontaminasyon planı) alındı; uygulama sırayla sürüyor.

### Tur 4b: paralel ingest + mantıksal indeks

- `en_finemath_v6` (4×500K satır, parquet) tamamlandı: toplam 3.430B;
  nihai BPE-16K ile **2.852.381.457 token** (EN).
- `tr_web_v6` nihai katkısı 1.178.369.178 (TR) ile birlikte **kesin nihai havuz:
  35.306.937.202 token** (TR 16.516B / EN 18.791B). 40B'ye kalan **4,69B**;
  50/50 için TR +3,48B, EN +1,21B.
- `subset_view index` modu eklendi: seçilen aralıkları (shard_id, start, len)
  olarak yazar. 50M için 18.133.660 span (217,6MB), 150M için 28.224.125 span
  (338,7MB) - fiziksel 7/10,5GB kopyalara karşı.
- Span sayısı fiziksel doğrulamadaki *tekil* sayıdan fazladır; nedeni 1B
  ağacındaki yinelenen içerikli dokümanlardır. Tekil sayı ayrıca doğrulanıyor.
- Kusur bulundu ve düzeltildi: index modu manifest'i kaynak manifestin üzerine
  yazıyordu; artık `index_manifest.json` ayrı yazılıyor.
- `src/bozkurt/dataset/subset_index.py` okuyucusu eklendi (span sorgulama,
  bozuk indeks reddi) + 3 test.

### Tur 4c: mantıksal indeksin doğrulanması

- 50M indeksi için tekil doküman sayısı **17.676.727** ölçüldü; bu, silmeden
  önce fiziksel kopyada doğrulanan sayıyla **birebir aynı**. Span sayısı
  (18.133.660) bundan fazladır çünkü 1B ağacında yinelenen içerikli dokümanlar
  vardır. Böylece 1B manifestinden yeniden türetilen inclusion'ların kesin
  doğru olduğu kanıtlandı.
- 150M için aynı doğrulama arka planda.

### Tur 4d: 150M indeksi doğrulandı + disk temizliği

- 150M mantıksal indeksi için tekil doküman sayısı **27.476.672** ölçüldü;
  silmeden önceki fiziksel doğrulamayla birebir aynı. Böylece 50M ve 150M
  manifestleri 1B havuzundan kesin olarak yeniden türetilebiliyor.
- HF önbelleği (47,6GB, tamamı yeniden indirilebilir) temizlendi → D: boş alan
  14,9GB'dan 66GB'a çıktı (15GB güvenlik eşiğinin üzerinde).
- 40B'yi kapatacak FineMath dilimi (n_finemath_v7, 4×500K satır,
  6.000.000. satırdan) arka planda başlatıldı; tahmini +2,85B nihai token.

### Tur 4e: BTID bütünlük manifesti (Rust)

- 
ative/src/bin/btid_manifest.rs: bir BTID koleksiyonu için dosya başına
  (göreli yol, boyut, mtime, SHA-256) ve genel özet hash'i üretir; erify
  boyut/hash uyuşmazlıklarını raporlar ve hata koduyla çıkar. 4 worker paralel.
- Test (OpenStax calculus, 2 dosya / 75.302 token): generate → verify TAMAM;
  bir shard 3 bayt kesilince → 2 sorun (boyut + hash); geri yüklenince → TAMAM.

### Tur 4f: port #6 (corpus raporu) - ölçüldü, kazanç yok

- `native/src/bin/btid_report.rs`: Python `corpus_report.py tokenized` ile
  aynı çıktı (13 satır, birebir karşılaştırıldı).
- Ölçüm (data/tokenized_v6, 16.481 shard): Rust 1,02 s · Python 1,03 s →
  **hız kazancı yok** (I/O-metadata sınırlı). Bu nedenle Python birincil kalır;
  Rust sürümü eşdeğerlik aracı olarak tutulur. "Sadece dil değişikliği için
  port yapılmaz" kuralına uygun karar: devreye alma yok.

### Tur 4g: PyO3 köprüsü + en_finemath_v7

- `native/src/python.rs`: `bozkurt_native` abi3 uzantısı (`NativeVocab`
  pyclass: count_tokens/encode/decode/fingerprint/total_size; `record_hash`;
  `native_version`). Derleme `cargo build --release --features python`,
  çıktı `bozkurt_tools.dll` → `bozkurt_native.pyd`.
- İlk pilot her çağrıda sözlüğü diskten yüklüyordu (ölçüldü: çok yavaş).
  `NativeVocab` bir kez yükler: 1000 metin (200 karakter) üzerinde
  Python `Vocab.encode_document` 0,098 s → **Native 0,004 s = 23,84×**,
  token sayıları ve fingerprint birebir aynı.
- `en_finemath_v7` tamamlandı: nihai BPE-16K ile **2.851.555.531 token** →
  **kesin havuz 38.158.492.733 (38,158B)**; 40B'ye kalan **1,84B**.

### Tur 4h: NativeSubsetIndex (PyO3)

- `NativeSubsetIndex` sınıfı eklendi: index.bin + index_manifest.json okur,
  `spans_for_shard`, `shard_tokens`, `shard_count`, `__len__` sunar.
- Ölçüm (logical/50m, 18.133.660 doküman): Python okuyucu 1,06 s →
  **Native 0,21 s = 5,0×**; doküman sayısı, span'lar ve shard token toplamları
  birebir aynı.
- Böylece manifest tabanlı subset sisteminin hem yazıcısı (Rust) hem okuyucusu
  (PyO3) native tarafta; Python modülü fallback olarak duruyor.

### Tur 5a: 40B HEDEFİ AŞILDI

- `en_finemath_v8` (4×350K satır) tamamlandı: nihai BPE-16K ile
  **1.998.174.040 token** (EN).
- **Nihai havuz: 40.156.666.773 token = 40,157B** (TR 16.516B / EN 23.641B).
  Hedef 40B idi; +0,157B aşıldı. (TR/EN: %41,1 / %58,9 - İngilizce önde;
  bundan sonra denge için TR eklenmeli.)
- Disk: 6,7GB'a kadar düşmüştü (15GB güvenlik eşiğinin altında).
  HF önbelleği (27,43GB, yeniden indirilebilir) temizlendi → **33,7GB boş**.
- Doğrulama: tüm sayılar BTID dosyalarından, nihai tokenizer ile.

### Tur 5b: SNAPSHOT_v6 üretildi ve doğrulandı - 40B iddiası düzeltildi

- `snapshot.py build` + `verify`: **DOĞRULAMA TAMAM**. Ana corpus 16.481 shard'ın tamamı
  nihai fingerprint ile uyumlu.
- Kesin toplamlar: ana corpus 16.697.225.413; staging train 22.926.896.697,
  eval 1.002.384.228 → **havuz train 39.624.122.110 (39,624B)**, eval 1,002B.
- **Düzeltme:** daha önce raporlanan 40,157B, staging eval tokenlarını da içeren
  karışık bir sayımdı. Train-only kesin ölçümde 40B hedefi **376M eksik**.
  Snapshot sha256: `8115619131815ce5fa183a4fb698d3ae5a74e62a04d20c5ec9784c8fefa1be18`.
- Kapatmak için `tr_web_v7` (500K satır TR) başlatıldı.
- Yeni holdout 835,9M token üretildi ve `data/subsets_v6/holdout` altına alındı;
  eski holdout kullanılmamalı.

### Tur 5c: 40B train hedefi KESİN ölçümle karşılandı

- `tr_web_v7` (500K satır TR) tamamlandı: nihai BPE-16K ile
  **train 397.344.444**, eval 20.328.861 token.
- SNAPSHOT_v6 yeniden üretildi ve doğrulandı: **train 40.021.466.554
  (40,021B)**, eval 1.022.713.089. Önceki düzeltilmiş değer 39,624B idi;
  fark +397,3M ile hedef aşıldı.
- Dil: ana corpus TR 8,266B / EN 8,431B; staging (train+eval) TR 8,730B /
  EN 15,617B. TR/EN toplam içinde hâlâ EN lehine (~%58).
- `snapshot.py verify` → DOĞRULAMA TAMAM; tüm ana-corpus başlıkları nihai
  fingerprint ile uyumlu.

### Tur 6a: 40B kabul sonrası doğrulama, temizlik ve dengeleme

- **Eski veri temizliği:** `data/tokenized` (37,77GB) ve `data/subsets`
  (38,83GB) silindi → **76,5GB kazanıldı**, boş alan 102,1GB. Yeni snapshot
  (`SNAPSHOT_v6.json`) ve `data/subsets_v6/holdout` korunuyor.
- **Checksum manifesti:** `btid_manifest generate data/tokenized_v6` →
  16.481 dosya, 16.697.225.413 token, dosya başına SHA-256 + özet hash
  (`data/v6_tokenizer/btid_manifest.json`).
- **Exact dedup (tam main corpus):** `subset_identity` taraması 62.785.792
  doküman aralığına karşı **48.304.502 tekil** → %23,07 yinelenen aralık.
  (Not: bu doküman-düzeyi FNV-64; 64-bit çakışma olasılığı ihmal edilebilir.)
- **Near-dup (MinHash, tr_web_v1 metni):** 1.035.497 kayıt, 47.514 aday çift,
  **24.094 doğrulanmış (≥0,8) ≈ %2,33**; 61,7 s.
  `dedup_audit` BTID dizinlerini okumaz (metin bekler) → BTID üzerinde exact
  tarama için `subset_identity`, near-dup için metin örneği kullanıldı.
- **Benchmark kontaminasyonu:** benchmark setleri (MMLU-TR, GSM8K test,
  HumanEval, MBPP) yerelde bulunmadığı için 13-gram taraması henüz yapılamadı;
  setler sağlanınca `hash_scan`/13-gram aracıyla koşulacak.
- **TR/EN dengeleme:** `src/bozkurt/dataset/weighted_sampler.py` eklendi:
  hedef paya göre göreli çarpan, `max_repeat` sınırı, gerçekleşen pay raporu ve
  deterministik `WeightedShardSampler`. Fiziksel kopya yok. 4 test geçti.

### Tur 6b: BTID üzerinde native exact dedup (Rust)

- `native/src/bin/dedup_stats.rs`: BTID ağacını mmap ile okur, her dokümanı
  128-bit hash'e indirir (iki bağımsız FNV varyantı), ilk görüleni tekil sayar;
  `--index` ile mantıksal eğitim indeksini (shard_id, start, len) yazar.
- Ölçüm (`data/tokenized_v6`, 16.481 shard):
  - doküman: toplam **62.785.792** · tekil **48.304.502** · yinelenen **14.481.290**
  - token: toplam 16.697.225.413 · tekil **14.911.245.913** · yinelenen
    **1.785.979.500 (%10,70)**
  - tekil dil dağılımı: TR 8.168.327.765 · EN 6.742.918.148
- Mantıksal tekil indeks yazıldı: `data/dedup_v6/index.bin` +
  `index_manifest.json` (48.304.502 doküman, 14.911.245.913 token).
- Dedup sonrası havuz (staging değişmeden): 14.911B + 23.324B =
  **~38,235B tekil train token**. Bu 40B'nin altındadır; kullanıcı talimatı
  gereği otomatik yeni veri toplama başlatılmadı.
- Global (ana corpus ↔ staging) exact dedup, iki tarafın farklı temsilleri
  (BTID vs metin) nedeniyle henüz tamamlanmadı; staging'i nihai tokenizer ile
  BTID'e kodlayıp tek hash uzayında karşılaştırmak gerekir (doküman: aynı iş
  mantıksal; fiziksel yeniden yazım yok).
- Near-dup: tam corpus BTID üzerinde henüz yok; `dedup_audit` metin bekliyor
  (örnek: TR web 1,03M kayıtta %2,33 doğrulanmış).

### Tur 6c: global exact dedup, holdout dislama ve kaynak olcumu

- **Holdout dislama (mantiksal egitim indeksi):** `dedup_stats --exclude-holdout`
  ile 3.139.070 holdout dokumani (tam %5,000) indeksten cikarildi.
  Train-only indeks: **45.889.536 dokuman / 14.164.296.907 token**
  (`data/dedup_v6_train`); TR 7.759B / EN 6.405B.
- **Global exact dedup (ana corpus + tum staging, ortak 128-bit token hash
  uzayi):** staging 51.675.327 dokuman / 23.324.241.141 token islendi.
  - Ana corpus ile kesisim: **2.099.037 dokuman / 376.702.114 token**
    (EN 2.098.845 / TR 192).
  - **Staging'in kendi icindeki kopyalar: 9.861.138 dokuman /
    308.398.491 token** (EN 9.799.123 / TR 62.015).
  - **Global tekil token: 37.550.386.449 (37,550B).**
- **Kaynak olcumu:** duvar **508,0 s**, CPU **1.300 s** (~2,56 cekirdek),
  **peak RAM 3.055 MB**, uctan uca **~78,8M token/s** (56GB metin okuma).
  Rapor: `docs/v6-global-dedup.json`.
- 40B hedefi yeniden yakalanmaya calisilmadi (kullanici talimati); veri
  miktari yeterli kabul edildi.
- Benchmark kontaminasyon taramasi, benchmark setleri henuz bulunmadigi icin
  beklemede; BTID-native MinHash/SimHash/LSH tarayici sirada.

### Tur 6d: global dedup muhasebesi düzeltildi (kesin)

- Önceki 37.550.386.449 değeri, holdout dahil ana corpus tekil tokenını
  kullanıyordu - yanlıştı. Düzeltilmiş araçla (holdout ayrı sayılır, duplicate
  kategorileri `if/else if` ile birbirini tekrar saymaz) ölçülen kesin toplam:
  **36.803.437.443 token**.
- Ana corpus: train tekil **14.164.296.907**; holdout 3.139.070 doküman /
  **835.894.456** token (indekse girmez).
- Staging: 51.675.327 doküman / 23.324.241.141 token.
  - Ana corpus train ile kesişim: 1.984.626 doküman / 357.767.808 token.
  - **Holdout ile kesişim: 114.411 doküman / 18.934.306 token** (EN 114.383,
    TR 28) - staging'deki bu dokümanlar eğitim indeksine alınmamalı.
  - Staging içi kopya: 9.861.138 doküman / 308.398.491 token.
- Kaynak ölçümü (düzeltilmiş koşu): duvar **822,5 s**, CPU **1.263,2 s**
  (~1,54 çekirdek), **peak RAM 3.023 MB**.
- Rapor: `docs/v6-global-dedup.json` (global_unique_tokens + not).

### Tur 6e: benchmark setleri ve kontaminasyon tarayıcısı

- **Benchmarklar edinildi** (`data/benchmarks`, 14 set, 61.514 kayıt, 19,9MB):
  MMLU, MMLU-TR (Q-bert, Apache-2.0), GSM8K, MGSM (EN), ARC, HellaSwag, PIQA,
  WinoGrande, HumanEval, MBPP, IFEval, TruthfulQA, BBH, Belebele. Her birinde
  MANIFEST.json (HF id, lisans, split, örnek, sha256). Edinilemeyenler:
  FLORES-200 (gated; lisansı belirsiz ayna `_license_unclear/`), MMLU-TR
  (alibayram, gated + NC-ND), MGSM TR (veride Türkçe yok). Eğitim corpus'undan
  tamamen ayrı dizinde; hiçbir train indeksine girmez.
- **Ortak metin formatı:** `benchmark_text.py` → `data/benchmarks/_text/*.bin`
  (uzunluk-önekli kayıtlar; her örnek bir kayıt).
- **Native Rust tarayıcı** (`native/src/bin/contamination.rs`): token uzayında
  exact (128-bit), normalize-exact ve 13-gram rolling-hash eşleşmesi; her
  benchmark dokümanı için kapsama oranı ve **en uzun bitişik eşleşme serisi**
  hesaplanır (dağınık ortak kalıpları elemek için).
- **Örnek tarama** (2M corpus dokümanı, 841M token, 5–6 s):
  - Gevşek eşik (bitişik ≥10, kapsama ≥0,2): HumanEval ve MBPP'de çok sayıda
    eşleşme - kod benchmarklarında ortak kalıplar nedeniyle yanlış pozitif riski.
  - **Katı eşik (bitişik ≥50, kapsama ≥0,5): yalnız HumanEval 3.868 güçlü
    doküman; MMLU/MMLU-TR/GSM8K/ARC/BBH/TruthfulQA/Belebele/PIQA/WinoGrande 0.**
  - Yorum: kod benchmarkları web kodunda gerçekten bulunabilir; HumanEval/MBPP
    için decontamination (eğitimden çıkarma) gerekir. Metin benchmarkları
    örneklemde temiz görünüyor.
- Near-dup (MinHash/SimHash/LSH) BTID-native tarayıcı ve tam corpus taraması
  henüz tamamlanmadı.

### Tur 6f: tam ana-corpus kontaminasyon taraması + dışlama indeksi

- Ana corpus tamamı tarandı: **62.785.792 doküman / 16.571.653.829 token,
  135,9 s** (8 worker).
- Katı eşik (bitişik ≥50, kapsama ≥0,5, ≥10 eşleşen 13-gram) ile güçlü eşleşmeler:
  **HumanEval 5.141 doküman** (baskın), MMLU 26, Belebele 4, IFEval 1, MBPP 1;
  diğer 9 benchmark 0.
- **Dışlama indeksi yazıldı:** `data/dedup_v6_train/benchmark_exclusions.bin`
  → **5.173 doküman / 13.762.626 token** eğitimden çıkarılacak.
- Ana corpus train-only tekil 14.164.296.907; benchmark dışlaması sonrası
  **14.150.534.281 token** (yalnız ana corpus).
- Kod benchmarklarında ortak kalıplar nedeniyle yanlış pozitif riski sürüyor;
  kesin ayrım near-dup (MinHash/LSH) ile pair bazında yapılmalı.
- JSON: `docs/v6-contamination-main.json`.

### Tur 6g: token muhasebesi standardı ve kısa benchmark doğrulaması

- **125.571.584 tokenlık fark açıklandı:** 16.697.225.413 (BTID toplamı) −
  16.571.653.829 (kontaminasyon taramasında sayılan) = **125.571.584**, yani
  tam olarak **62.785.792 doküman × 2** (her dokümanın BOS + EOS tokenı).
  Standart: *toplam token* = BOS/EOS dahil (snapshot, BTID muhasebesi);
  *içerik tokenı* = BOS/EOS hariç (model girdisi, kontaminasyon/near-dup
  taraması). İki tanım dokümanda ayrıca belirtilir; karıştırılmamalı.
- **Kısa benchmark soruları:** sentetik test (4 ve 7 tokenlık sorular)
  exact ve normalize-exact ile eşleşti (`exact 2`), 13-gram ise ≥13 token
  gerektirdiği için uygulanmadı (0). Yani kısa sorular uzunluk eşiğine
  takılmıyor; exact/normalize yolu uzunluktan bağımsızdır.
- Sırada: staging kontaminasyon taraması (metin kaynaklarını streaming
  tokenize eden mod gerekli), BTID-native MinHash/SimHash/LSH, keep-list ve
  birleşik final indeks.

### Tur 7a: native veri motoru (Ajan 3)

- `native/src/batcher.rs`: BTID memmap okuyucu, ağırlıklı sampler (pencere
  sayısı), stream/document modları, sınırlı prefetch (sync_channel + thread),
  `BufferPool`, kendi SplitMix64 + PCG-XSH-RR RNG'si, `state()/restore()`
  (RNG, epoch, batches_consumed, shard ağırlık sürümü). 9 test.
- `native/src/packer.rs`: sequence packing (EOS ayırıcı, sınır koruma, PAD/drop
  dolgu, maske, document_starts). 7 test.
- `native/src/python.rs`: `NativeBatcher` (numpy int32 (B,T), GIL bırakılmış,
  `into_parts` ile sahiplik devri - ekstra kopya yok), `state_dict/load_state_dict`.
- Ölçüm (128 shard, seq 512, batch 8, prefetch 2):
  - stream: native 135–210M tok/s vs Python 31–59M → **3,0–5,0×**, tepe RSS 7,3MB
  - document: native 1038M vs Python 81M → **12,75×**
  - Not: Python tabanı int64 torch tensörü üretir (ek astype kopyası); karşılaştırma
    pencere kopyalama işi üzerinden adildir ama birebir aynı çıktı yolu değildir.
- `cargo test --release --lib`: **48 passed**. PyO3 uzantısı derlendi ve 64 shard
  üzerinde stream/document + state_dict/load_state_dict birebir eşliği doğrulandı.

### Sonraki adımlar

1. Subset kimlik kanıtı → 42.2 GB fazlalık dizinin silinmesi ve raporu.
2. `hasankursun/turkish-corpus-100b` (Apache-2.0) streaming dilim ingest'i.
3. Küçük yüksek kaliteli TR kaynakları (`merve/turkish_instructions`, `zonay/*`).
4. Tokenizer analizi sonucuna göre vocab/throughput optimizasyonu.
5. Checkpoint retention: 11.6 GB (v5-periodic 10 GB) için ana ajan koordinasyonu
   olmadan silme yapılmadı; karar bekleniyor.
