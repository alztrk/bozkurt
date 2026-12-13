# TurboQuant'ı İyileştirmek: Araştırma Notu ve Deney Planı

**Tarih:** 2026-12-13
**Bağlam:** `research/kv-cache-context-memory.md` içindeki ~%90 bellek azaltma
hedefinin nicemleme kolu. Soru: Google'ın TurboQuant'ı (PolarQuant + QJL,
3–4 bit KV cache) bizim modellerimizde olduğu gibi alınıp kullanılabilir mi,
yoksa küçük başlık boyutunda iyileştirilmesi mi gerekir?

## 1. TurboQuant'ın varsayımları ve bizim durumumuz

TurboQuant'ın gücü veri-bağımsız (data-oblivious) olmasından geliyor: vektörü
rastgele döndür (Hadamard), koordinatları kutupsal gösterimde standart
nicemleyiciyle sıkıştır, artığa 1 bitlik QJL ekle. Ölçek saklama ek yükü yok,
kalibrasyon yok. Ama bu tasarım büyük başlık boyutlarında (örn. Llama'da 128)
ve büyük modellerde sınandı. Bizim durumumuz farklı:

- **Başlık boyutu 64.** Boyut küçüldükçe nicemleme hatasını ortalayacak
  koordinat sayısı azalıyor; küçük başlık boyutunda 3-bitte kalite düşüşü
  bildirildi (mlx-lm topluluğu notu). PolarQuant'ın özyinelemeli yarıçap
  toplama derinliği (L=4) da büyük boyutlar için tasarlandı; d=64'te optimal
  derinlik/bit dağılımı yeniden ölçülmeli.
- **RoPE anahtarları.** RoPE, anahtar çiftlerini konum açısıyla döndürüyor;
  aykırı değerler çiftlerden birindeyken döndürme sonrası iki boyuta da
  dağılıyor. KVQuant bu yüzden anahtarları **RoPE'dan önce** nicemliyor.
  PolarQuant'ın anahtarlara özel varyantı ise çiftleri kutupsal temsil ediyor —
  çünkü RoPE döndürmesi kutupsal gösterimde yalnızca açıya ekleme yapar.
  Bu, bizim için en umut verici hizalama: nicemleme ile RoPE aynı geometriyi
  (çiftleri) paylaşırsa hata yapısal olarak küçülür.
- **Uygulama maliyeti.** Yoğun rastgele rotasyon, her token için matris çarpımı
  demek. Fast-TurboQuant (2026) bunu işaret çevirme + hızlı Walsh–Hadamard
  dönüşümüyle çarpansız hâle getirmiş ve aynı bozulma sınırlarına ulaştığını
  bildirmiş. Bizim ölçekte (tek GPU, küçük yığın) rotasyonun kendisi baskın
  maliyet olabilir; çarpansız sürüm özellikle Rust tarafında da uygulanabilir.

## 2. İyileştirme eksenleri

### 2.1 RoPE-hizalı kutupsal nicemleme (ana aday)

Anahtar çiftleri RoPE çiftleriyle aynı gruplansın: her çift (radius, angle)
olarak nicemlensin; RoPE uygulaması açıya konum açısını eklemekten ibaret
olduğu için nicemlenmiş değer döndürülebilir ve hata açıda sınırlı kalır.
Değerler için standart PolarQuant. Hipotez: aynı bit bütçesinde, rastgele
rotasyonlu sürüme göre daha iyi iç-çarpım sadakati (dikkat logitleri için kritik).

### 2.2 Duyarlılığa göre bit dağılımı

Tekdüze bit her katman/her başlık için eşit hata demek değildir. KVTuner
(ICML 2025) katman duyarlılıklarının tutarlı olduğunu ve katman başına
karma bit ile 8B modelde ~3,25 bitin neredeyse kayıpsız olduğunu gösterdi.
Bizde karşılığı: her katman ve başlık için duyarlılık ölçümü → bit bütçesini
duyarlı katmanlara/başlıklara kaydırma + sink ve yakın penceredeki token'lara
yüksek hassasiyet. Bu, TurboQuant'ın "veri-bağımsız" doğasını bozmadan
üstüne kalibrasyon katmanı ekler.

### 2.3 Küçük boyuta göre kalibrasyon

d=64'te açı dağılımının asimptotik varsayımları zayıf. Lloyd–Max kod
kitaplarını büyük model varsayılanları yerine, eğitilmiş kendi modellerimizin
KV dağılımlarından kalibre etmek (katman başına) bozulmayı azaltabilir.
Bedeli: kalibrasyon verisi gerekir; kazancı bizim ölçeğe özel.

### 2.4 Çarpansız rotasyon ve uygulama

Fast-TurboQuant çizgisinde: işaret çevirme + FWHT. Hem PyTorch prototipinde
hem ileride Rust/Triton tarafında ucuz. Rotasyon maliyeti, nicelemeden gelen
kazancı yerse bu eksen zorunlu olur.

### 2.5 Zaman boyutunda artıklık

Ardışık token'ların KV vektörleri birbirine benzer. Soğuk token'lar için
zaman yönünde artık (delta) kodlama, bit bütçesini düşürür. Risk: hatalar
zincirlenirse birikir; periyodik tam referans token'larıyla sınırlanmalı.
Bu eksen en spekülatif olanı; ancak sıralı akışlı KV cache'e en özgü fırsat.

### 2.6 QJL'yi sorgulamak

Topluluk uygulamalarında QJL katmanının pratikte zararlı olabildiği iddia
edildi (doğrulanmamış, tek kaynak). Bizde ablasyonla sınanmalı: PolarQuant
tek başına vs +QJL, aynı toplam bit bütçesinde. Karar veriye göre verilecek.

## 3. Deney planı (transformer v0.2 sonrası)

TurboQuant iyileştirmesi, eğitilmiş bir model ve işleyen bir KV cache olmadan
sınanamaz; bu yüzden sıra şöyledir:

1. **v0.1/v0.2:** Dense transformer + KV cache (nicemlemesiz) yazılır, KV
   istatistikleri (katman/başlık/token dağılımları) kaydedilir.
2. **Aşama A — baz ölçüm:** Standart TurboQuant (PolarQuant+QJL) ve KIVI
   karşılaştırması; metrikler: bit başına perplexity, TR+EN iğne testi,
   uzun bağlamda geri çağırma. d=64 bozulması burada ölçülür.
3. **Aşama B — eksenler tek tek:** RoPE-hizalı çiftler (2.1), duyarlılık
   dağılımı (2.2), kalibrasyon (2.3). Her biri aynı toplam bit bütçesinde,
   baz TurboQuant'a karşı.
4. **Aşama C — uygulama maliyeti:** Çarpansız rotasyonun duvar saati ve
   bellek etkisi; gerekirse Rust tarafında prototip.
5. Karar: hangi bileşim %90 hedefini hangi kalite kaybıyla tutturuyor?
   Sonuç, makalenin nicemleme bölümünün omurgası olacak.

Ölçüm disiplini ilk koşudaki gibi: aynı token bütçesi, aynı değerlendirme
pencereleri, dil başına ayrı metrikler. "İyileştirme" iddiası, baz
TurboQuant'a karşı aynı bit bütçesinde iğne + perplexity'de ölçülemeyen
bir kazanç gösterilmeden yapılmayacak.

## 4. Kaynaklar

1. Zandieh ve ark., *TurboQuant: Online Vector Quantization with Near-optimal
   Distortion Rate*, 2025. https://arxiv.org/abs/2504.19874
2. Han ve ark., *PolarQuant: Quantizing KV Caches with Polar Transformation*,
   2025. https://arxiv.org/abs/2502.02617
3. *Fast-TurboQuant: A Multiplier-Free Online Vector Quantization Approach*,
   2026. https://arxiv.org/abs/2606.21448
4. Li ve ark., *KVTuner: Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache
   Quantization*, 2025. https://arxiv.org/abs/2502.04420
5. *PolarQuant: Leveraging Polar Transformation for Efficient Key Cache
   Quantization and Decoding Acceleration*, 2025. https://arxiv.org/abs/2502.00527
6. Google Research blogu, *TurboQuant: Redefining AI efficiency with extreme
   compression*, 24 Mart 2026.
   https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/
7. Proje içi: `research/kv-cache-context-memory.md`.
