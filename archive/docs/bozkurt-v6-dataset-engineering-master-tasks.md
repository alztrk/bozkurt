# Bozkurt V6 — Dataset Engineering Master Tasks

## 1. Genel yetkiler ve çalışma kuralları

- Mevcut kodlara, tokenizer'a, veri formatlarına ve eski eğitim kararlarına bağlı kalma zorunluluğun yoktur.
- Gerekirse veri işleme altyapısını tamamen yeniden geliştir.
- Gerekirse sıfırdan eğitim yapılacaktır. Eski checkpoint'leri korumak zorunlu değildir.
- Alt ajan kullanımı serbesttir.
- Ücretsiz veri kaynaklarını, açık veri setlerini, scraping ve programatik veri üretimini kullanabilirsin.
- Öğretmen LLM, ücretli API veya ücretli GPU kullanma.
- Ana eğitim ajanıyla koordineli çalış.
- Aktif eğitim süreçlerine zarar verme.
- Performans, veri kalitesi, düşük RAM kullanımı ve düşük disk kullanımı temel gereksinimlerdir.
- Sadece plan hazırlama; araştır, uygula, ölç, karşılaştır ve iyileştir.

## 2. Paralel ajan organizasyonu

### Ajan 1 — Türkçe veri toplama

- Türkçe matematik, mantık, bilim ve teknik içerikler.
- Türkçe akademik kaynaklar.
- Eğitim materyalleri.
- Açık ders içerikleri.
- Soru-cevap veri setleri.
- Türkçe kodlama ve algoritma anlatımları.
- Kavram açıklamaları.
- Doğal Türkçe diyaloglar.
- Lisansı uygun web kaynakları.
- Türkçe veri kalitesi ve dil doğrulaması.

### Ajan 2 — İngilizce veri toplama

- Matematik ve ileri matematik.
- Mantık ve muhakeme.
- Bilim ve mühendislik.
- Programlama ve algoritmalar.
- Problem çözme.
- Teknik dokümantasyon.
- Eğitim materyalleri.
- Instruction ve doğal diyalog verileri.
- Yüksek kaliteli açık kaynak veri setleri.

### Ajan 3 — Tokenizer mühendisliği

- Mevcut Rust tokenizer implementasyonunu kapsamlı incele.
- Hugging Face Tokenizers, SentencePiece, tiktoken ve diğer yüksek performanslı tokenizer implementasyonlarıyla karşılaştır.
- BPE, Unigram, byte-level BPE ve alternatif algoritmaları araştır.
- 8K, 12K, 16K, 24K ve 32K vocabulary seçeneklerini karşılaştır.
- Türkçe eklemeli dil yapısını dikkate al.
- Türkçe ve İngilizce token fertility ölç.
- Matematik, kod ve Unicode tokenization verimliliğini ölç.
- Tokenizer eğitim hızını optimize et.
- Encode/decode throughput değerlerini ölç.
- Gereksiz allocation ve memory copy işlemlerini kaldır.
- SIMD optimizasyonlarını araştır.
- Çok çekirdekli CPU kullanımını optimize et.
- Rayon ve thread pool yapılandırmalarını karşılaştır.
- Batch tokenization geliştir.
- Streaming tokenization geliştir.
- Memory-mapped veri erişimini araştır.
- Vocabulary lookup yapılarını optimize et.
- Tokenizer eğitimindeki peak RAM kullanımını azalt.
- BOS, EOS, PAD ve özel token davranışlarını doğrula.
- Unicode round-trip doğruluğunu test et.
- Gerekirse yeni tokenizer geliştir.
- Yeni tokenizer daha iyiyse eski checkpoint uyumluluğu zorunlu değildir.
- Yeni tokenizer'ın tüm corpus üzerindeki tahmini ve ölçülen token sayısı etkisini raporla.

### Ajan 4 — Dataset pipeline ve performans

- Mevcut Rust ve Python veri işleme kodlarını denetle.
- Download, decompress, parse, filter, dedup, tokenize ve pack aşamalarını optimize et.
- Gereksiz ara dosya üretimini kaldır.
- Mümkün olan işlemleri tek geçişte gerçekleştir.
- Streaming pipeline geliştir.
- Bounded queue ve backpressure kullan.
- CPU çekirdeklerini verimli kullan.
- Disk I/O darboğazlarını belirle.
- Asenkron indirme ve işleme geliştir.
- Dosya okuma/yazma buffer boyutlarını optimize et.
- Gereksiz serialization ve deserialization işlemlerini kaldır.
- JSONL, Parquet, Arrow, Zstandard ve özel binary formatları karşılaştır.
- Mevcut BTID formatını incele.
- Eğitim sırasında random access ve sequential read performansını koru.
- Memory mapping kullan.
- Sıkıştırılmış shard formatlarını araştır.
- İşlem kesintilerinde kaldığı yerden devam edebilme desteği ekle.
- Atomic write, checksum ve manifest doğrulaması ekle.
- Ryzen 7 5700X ve 48 GB RAM için kaynak kullanımını optimize et.

### Ajan 5 — Veri kalitesi, dedup ve depolama

- Tüm corpus üzerinde kalite denetimi gerçekleştir.
- Exact duplicate ve normalized duplicate tespiti.
- Near-duplicate tespiti.
- MinHash, SimHash, LSH ve alternatif yöntemleri karşılaştır.
- Doküman ve paragraf seviyesinde deduplication.
- Boilerplate temizliği.
- Spam, reklam ve navigasyon metinlerini temizle.
- Bozuk Unicode ve encoding sorunlarını düzelt.
- Düşük kaliteli makine çevirilerini tespit et.
- Tekrarlayan şablonları filtrele.
- Train/eval contamination denetimi yap.
- Disk kullanımını optimize et.
- Veri kaybına neden olmadan gereksiz kopyaları kaldır.
- Kalite puanlama ve kategori sınıflandırma altyapısı geliştir.

Lider ajan mevcut kaynaklara göre alt ajan sayısını dinamik olarak ayarlayabilir. Birden fazla ajan aynı anda ağır tokenization veya dedup işlemi çalıştırarak RAM ve disk darboğazı oluşturmamalıdır.

## 3. Disk temizliği

İlk olarak tüm proje klasörünün gerçek disk kullanımını analiz et.

Özellikle incele:

- data/raw
- data/filtered
- data/tokenized
- data/subsets
- data/dataset_expansion
- checkpoints
- runs
- logs
- cache
- build
- target
- Geçici indirme dosyaları
- Eski deney klasörleri
- Kullanılmayan worktree'ler
- Hugging Face dataset cache

Temizlik kuralları:

- Kullanılmayan eski checkpoint'leri sil.
- Başarısız deneylerin ağırlıklarını sil.
- Gereksiz optimizer state dosyalarını sil.
- Eski build ve derleme çıktılarını sil.
- Tekrar üretilebilir veri kopyalarını sil.
- Kullanılmayan eski tokenized veri setlerini sil.
- İşlenmesi tamamlanmış ve güvenli şekilde tekrar elde edilebilen ham dosyaları sil.
- Gereksiz dataset cache dosyalarını sil.
- Aynı verinin farklı klasörlerde saklanan kopyalarını kaldır.
- Aktif süreçlerin kullandığı dosyaları silme.
- Tek kopya olan nitelikli veriyi, tokenizer değişimi için gerekli kaynak metinleri ve yeniden elde edilemeyecek verileri yanlışlıkla silme.
- Silme öncesinde dosyanın bağımlılıklarını ve yeniden üretilebilirliğini doğrula.
- Silinen dosyaları ve kazanılan disk alanını raporla.
- Gereksiz yedekler oluşturarak disk kullanımını tekrar artırma.

Özellikle yaklaşık 101 GB yer kaplayan data/subsets klasörünü incele. Fiziksel corpus kopyaları yerine manifest, shard index, offset index veya uygun referans tabanlı veri erişimi kullan.

## 4. Disk kullanımının kalıcı optimizasyonu

- Aynı dokümanı raw, filtered, subset ve tokenized biçimlerinde gereksiz yere çoğaltma.
- Ham metinlerin yeniden tokenization için gerekli olan tek bir sıkıştırılmış canonical kopyasını saklamayı değerlendir.
- Dataset subset'lerini fiziksel kopyalar yerine mantıksal görünümler olarak oluştur.
- Train/eval split işlemlerinde aynı veriyi iki kez depolama.
- Streaming download → filter → dedup → tokenize → pack pipeline oluştur.
- İşlenen geçici dosyaları otomatik temizle.
- Shard tabanlı işleme kullan.
- Disk kotası ve otomatik backpressure ekle.
- Varsayılan olarak en az 30 GB boş alan hedefle.
- Boş alan 15 GB altına düşmeden yeni ağır işlemleri durdur.
- Paralel ajanların toplam disk rezervasyonlarını merkezi olarak yönet.
- Eski checkpoint retention politikasını optimize et.
- Eğitim ajanıyla ortak checkpoint saklama politikası oluştur.

## 5. İnternetten veri toplama ve scraping

Mevcut Hugging Face veri setleriyle sınırlı kalma.

Araştırılacak kaynaklar:

- Hugging Face
- GitHub
- Wikimedia projeleri
- Common Crawl
- Açık ders kitapları
- Açık akademik yayınlar
- Üniversitelerin açık eğitim kaynakları
- Kamuya açık eğitim materyalleri
- Açık lisanslı teknik dokümantasyon
- Açık lisanslı soru-cevap platformları
- Matematik ve programlama arşivleri
- Kamu kurumlarının açık veri kaynakları

Scraping altyapısı:

- Asenkron HTTP indirme.
- Bağlantı havuzu.
- Kaynak başına concurrency kontrolü.
- Rate limiting.
- Retry ve exponential backoff.
- URL deduplication.
- Resume desteği.
- HTML ana içerik çıkarımı.
- Boilerplate temizliği.
- PDF metin çıkarımı.
- Dil tespiti.
- Kalite filtreleme.
- Lisans ve kaynak metadata kaydı.
- Streaming işleme.
- Disk kotası kontrolü.

Kaynakların kullanım koşullarına, robots.txt kurallarına ve veri lisanslarına uy. Paywall, CAPTCHA veya erişim kontrollerini aşma. Kişisel ve hassas verileri filtrele. Lisansı belirsiz içerikleri doğrudan ana eğitim havuzuna ekleme.

## 6. Programatik sentetik veri üretimi

Öğretmen LLM kullanmadan geliştir:

- Aritmetik.
- Cebir.
- Geometri.
- Olasılık.
- İstatistik.
- Lineer cebir.
- Sayı teorisi.
- Denklem çözme.
- Mantık problemleri.
- Boolean logic.
- Constraint satisfaction.
- Graf problemleri.
- Algoritma soruları.
- Kod çıktısı tahmini.
- Fizik problemleri.
- Kimya hesaplamaları.
- Birim dönüşümleri.
- Kavram kartları.
- Doğrulanabilir soru-cevap çiftleri.
- Çok adımlı problem çözme.
- Instruction following.
- Şablon çeşitliliği yüksek diyaloglar.

Her üretim ailesinde bağımsız doğrulayıcı kullan. Hatalı cevapları, aşırı tekrarları ve yüzeysel varyasyonları filtrele.

Sentetik veri hacmini artırırken gerçek doğal dil çeşitliliğini ve doğal kaynakların oranını koru.

## 7. Veri dağılımı

Mevcut yaklaşık 21.019B tokenlık havuz başlangıç noktasıdır.

Öncelikli hedefler:

- En az 40B kaliteli tokenlık veri havuzu.
- Yaklaşık %50 Türkçe / %50 İngilizce.
- Matematik, mantık, bilim ve kodlama ağırlığının artırılması.
- Instruction, kavram ve diyalog verilerinin geliştirilmesi.
- Tarih, kültür ve genel içeriklerin gereksiz şekilde büyütülmemesi.
- Genel kategorisi içindeki bilimsel ve teknik içeriklerin yeniden sınıflandırılması.

40B hedefi tokenizer değişiminden etkilenebilir. Bu nedenle token sayısının yanında benzersiz doküman sayısı, metin byte miktarı, kalite ve bilgi çeşitliliği metriklerini de raporla.

Veri havuzu dağılımı ile eğitim sampling dağılımını birbirinden ayır.

## 8. Benchmark ve doğrulama

Aşağıdaki metrikleri optimizasyon öncesi ve sonrası ölç:

- Tokenizer training süresi.
- Encode tokens/s.
- Decode tokens/s.
- Doküman/s.
- MB/s.
- Filter throughput.
- Dedup throughput.
- Packing throughput.
- Peak RAM.
- Peak disk kullanımı.
- CPU kullanımı.
- Disk read/write throughput.
- Compression ratio.
- Eğitim veri yükleyicisinin throughput değeri.
- Türkçe ve İngilizce token fertility.
- Tokenizer round-trip doğruluğu.
- Veri kalite metrikleri.
- Train/eval leakage.

Ölçülmemiş performans kazanımlarını gerçekleşmiş gibi raporlama.

## 9. Nihai teslimatlar

- Optimize edilmiş veri işleme altyapısı.
- Gerekirse yeni tokenizer.
- Yüksek performanslı scraping altyapısı.
- Streaming dataset pipeline.
- Düşük disk kullanımlı dataset formatı.
- Manifest tabanlı subset sistemi.
- Gelişmiş kalite filtreleri.
- Exact ve near-dedup sistemi.
- Güvenli train/eval izolasyonu.
- Kaynak ve lisans kayıtları.
- Güncel dataset istatistikleri.
- Öncesi/sonrası performans benchmark raporu.
- Disk temizliği raporu.
- Ana eğitim ajanına entegrasyon dokümantasyonu.

Tüm çalışmalar boyunca ana eğitim ajanıyla koordinasyonu koru. Tokenizer veya veri formatı değişikliklerini eğitim altyapısına entegre etmeden önce uyumluluğu doğrula. Küçük ve anlamlı commit'ler oluştur. İlerlemeyi kaydet. Bir görevi tamamladıktan sonra sıradaki göreve otomatik geç.