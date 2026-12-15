# V6 Deney Protokolü

Durum: hazırlık aşaması (2026-12-15). Bu doküman pilotları ve eleme
sırasını sabitler; hiçbir koşu GPU onayı olmadan başlamaz.
Kontrol grubu: V5 Hybrid FP 150M (ve pilotlarda 50M kardeşi).

## 1. Recurrent yöntemler (araştırma özeti)

Kaynaklar: Geiping et al. 2025 (Huginn recurrent-depth), Yang et al.
ICLR 2025 (looped transformers), Dehghani et al. 2018 (Universal
Transformer), Schwarzschild et al. 2021 (training looped models),
PonderNet (Banino et al. 2021), ACT (Graves 2016).

- **Eğitim recurrence'ı:** Sabit iterasyon (bizim `loop_count`) yerine
  her batch'te rastgele r örneklemek (Huginn: ağır-kuyruklu Poisson)
  tek modelin her derinlikte çalışmasını sağlar ve test-zamanı
  ölçeklenebilirliğin koşuludur. Aday uygulamada r, batch bazında
  `{1..Rmax}` aralığından örneklenir; kayıp tüm r'lerin beklentisi
  üzerinden (pratikte batch başına tek r).
- **Truncated backprop:** Yalnızca son k iterasyondan gradyan
  geçirmek bellek/FLOP'u r'den bağımsız yapar; Huginn k=8 kullanır.
  Bizim ölçekte (Rmax≤4) tam backprop da denenebilir; protokol ikisini
  değişken olarak koyar.
- **Gradient stabilitesi:** Aynı ağırlıkların tekrarı gradyanı büyütür.
  Önlemler: residual ölçeği `1/sqrt(loop_count)` (kodda etkin
  derinlikle zaten var), iterasyon başına gradyan kırpma izleme
  (norm raporu), düşük loop_lr çarpanı pilot değişkeni olarak.
  Patlama olursa ilk savunma: giriş enjeksiyonu (her iterasyonda
  embed'i yeniden eklemek, Bansal et al. — Huginn prelude deseni).
- **Loop embedding:** Hangi geçişte olunduğunu belirten küçük bir
  loop-index embedding'i (Universal Transformer deseni) kararsızlığı
  azaltabilir; parametre maliyeti: Rmax × d (örn. 4×768 ≈ 3K) —
  ihmal edilebilir. Pilot değişkeni.
- **Adaptive exit:** Per-token erken çıkış (ACT/PonderNet tarzı
  halting) inference FLOP'unu göreve göre ayarlar; çıkarım kolunda
  "kolay token az loop, zor token çok loop" davranışı Huginn'de
  gözlendi. Eğitim maliyeti: halting başlığı + ceza terimi. Faz-2
  değişkeni; pilotlara yalnız "sabit r taraması" girer.
- **KV cache:** Loop'lar aynı K/V konumlarını her geçişte yeniden
  hesaplar (geçişler arası cache paylaşımı yok). Window katmanlarda
  bu, effective attention alanının her geçişte sıfırdan kurulması
  demektir; beklenen davranış literatürdeki gibidir.

## 2. Pilot protokolü (aşamalı eleme)

### Aşamalar
- **P0 (50M proxy, 2000 adım):** tüm adaylar eşit-token koşulunda;
  loop adayları ek olarak eşit-FLOP koşulunda (yarım token).
  Her koşu ~0,5-1 GPU-saati hedefiyle 50M'de tutulur.
- **P1 (150M kısa, 6000 adım):** P0'dan geçen en fazla 3 aday +
  kontrol. Eşit-token ve eşit-duvar-saati raporlanır.
- **P2 (ana koşu):** yalnız P1 kazananı (40B token adayı, pilot
  sonuçlarıyla kesinleşir).

### Değişkenler ve eşitlik eksenleri
Her pilot dört eksende ayrı raporlanır: parametre sayısı, eğitim
tokenı, eğitim FLOP'u (≈6N×token×loop), duvar-saati (tok/sn).
Karar kuralı: aday, kontrolü **en az iki eksende** (biri token,
biri FLOP) holdout'ta ≥0,02 nat ile geçmeden P1'e çıkamaz;
MC v2 ve gramer ikincil doğrulamadır. Küçük pilotların büyük
koşuyu garanti etmediği kuralı: P0 kazananı bile P1'de elenebilir.

### Adaylar (tek değişken ilkesi)
1. Kontrol (Hybrid FP 150M/50M)
2. Loop2 (aynı gövde loop_count=2) — P0'da 2000 ve 1000 adım (eşit FLOP)
3. Recurrent (d1024, geçici kod yolu: gövde loop3; Huginn prelude/coda
   ayrımı ancak P1 sonrası implementasyon onayıyla)
4. Deep-narrow (d512 L44) ve Wide-shallow (d1280 L6) — yalnız P0
5. MTP faktöriyeli: Kontrol+MTP2 ve (P1'e geçerse) Loop2+MTP2 —
   MTP bağımsız değişken olarak ayrı ölçülür

### Metrikler (her pilot)
Holdout kategori kaybı (8 grup), validation eğrisi, MC v2
(konum dengeli ≥200 madde), TR gramer107, insan-eval alt kümesi
(5 kategori × 10), tepe VRAM, tok/sn, derleme+warmup ayrı.

## 3. SFT pilot matrisi (E2)

50M base üzerinde, Dolly+Marian verisiyle (VM cache'i kayboldu;
yeniden üretim ~20 dk GPU-olmayan CPU işi + Marian çevirisi GPU ister
— bütçe kapısında):
- lr ∈ {1e-4, 3e-4, 1e-3}, bütçe ∈ {1x, 2x, 4x} token katı,
  completion-only, **maskeli validation** ile seçim.
- Her koşuda: held-out maskeli loss + 10 probluk format puanı +
  EOS-boş oranı. Kazanan tarif 150M SFT'ye taşınır.

## 4. Checkpoint altyapısı doğrulama (oturum kaybı senaryosu)

- CPU simülasyonu testli: mirror kopya + sha256 doğrulaması,
  retention, auto-resume sürekliliği, başarısızlıkta sesli hata.
- Gerçek koşuda zorunlu kontrol listesi: mirror hedefi VM dışı
  kalıcı alan olmalı (`/content/drive/...` veya harici yol);
  `/content` altına yazılırsa eğitim açılışında uyarı basılır.
  Her koşu sonunda mirror dizinindeki son kopyanın checksum'ı
  bağımsız doğrulanır ve kayıt `docs/proje.md`'ye işlenir.
- Resume determinizmi prefetch ile de testli (bit-birebir koşu).

## 5. Sıralama ve onay kapıları

1. **Faz 0 profiling** (30 dk GPU, ilk iş GPU sağlandığında):
   baseline üretimi, Flex doğrulaması, CE ablasyonu, optimizer
   ablasyonları, birleşik koşum.
2. **P0 pilotları** (50M): bu dokümandaki matris; sonuçlarla eleme.
3. **SFT matrisi** (E2).
4. **P1** ve ana koşu onayı ayrıca istenir.

Ternary eğitimi yeniden başlatılmayacak. 40B token ana koşu adayı
olarak kalır; pilotlar görülmeden kesinleşmez.
