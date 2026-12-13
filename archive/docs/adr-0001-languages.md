# ADR-0001: İki Dilli Yapı — Python ve Rust

**Durum:** Kabul edildi (2026-12-13)
**Karar veren:** Alican Öztürk

## Bağlam

Proje iki temel iş yükünden oluşur: (1) model tanımı, eğitimi ve değerlendirmesi;
(2) gigabaytlarca metin üzerinde çalışan veri araçları (filtreleme, belirteçleme).
İlk koşuda her iki iş de sırasıyla Python ve C ile yapılmıştı. Sıfırdan kurulumda
dil seçiminin yeniden ve bilinçli verilmesi gerekmektedir.

## Karar

- **Python + PyTorch:** model, eğitim, değerlendirme, deney betikleri (`src/`, `scripts/`).
- **Rust:** veri hattı araçları — belirteçleyici ve korpus filtresi (`native/`).

İki taraf yalnızca dosya biçimi (BTID belirteç dosyaları) ve komut satırı arayüzü
üzerinden konuşur. Dolayısıyla native tarafın dili değişse bile Python tarafı
etkilenmez.

## Gerekçe

Rust lehine: UTF-8 doğruluğu standart kütüphanede; v1'deki elle yazılmış yaklaşık
Unicode aralıklarına gerek kalmaz. Çok iş parçacıklı filtrelemede (özellikle
kopya tablosu), derleyici veri yarışlarını daha tasarım aşamasında eler. Tek
komutla (`cargo build --release`) Windows ve Colab/Linux için tek binary üretilir;
harici bağımlılık gerekmez.

C lehine olanlar (reddedilme gerekçesiyle birlikte): v1'de kanıtlanmış bir C
uygulaması vardır ve C öğrenme eğrisi daha düşüktür. Ancak elle bellek yönetimi ve
kilitleme karmaşıklığı, bu projenin tam da hata çıkardığı noktalardır; güvenlik
kazanımı, öğrenme maliyetine tercih edilmiştir.

## Sonuçlar

- Öğrenme maliyeti kabul edildi: Rust aşaması, proje adımlarının bir parçası olarak
  adım adım ilerlenecek.
- BTID biçimi ve CLI sözleşmesi, `native/` içindeki uygulamadan bağımsız olarak
  ayrıca belgelenecektir; böylece gerekirse tek araç C'ye geri taşınabilir.
- Colab tarafında Python çalışır; native araç gerekirse Linux binary'si Colab'da
  derlenir ya da önceden derlenmiş hâliyle kullanılır.
