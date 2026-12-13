# DFlash ve MTP: Çıkarım Hızlandırma Araştırma Notu

**Tarih:** 2026-12-13
**Bağlam:** MoE kolu iptal edildi; hız cephesi çıkarım aşamasına taşındı.
Bu not, çok-token tahmini (MTP) ve DFlash'in ne olduğunu, aralarındaki farkı
ve Bozkurt'ta hangi sırayla denenmesi gerektiğini kaydeder.

## 1. Sorun: tek token tek geçiş

Otoregresif üretimde her token, modelin tam bir ileri geçişini gerektirir.
Küçük modellerde GPU tam kullanılmaz (bellek bant genişliği darboğazı);
büyük modellerde de gecikme token sayısıyla doğrusal büyür.

**Spekülatif kod çözme** bu sorunu çözer: hızlı bir taslak (draft) model birkaç
token önerir, ana model bunları tek geçişte **paralel** doğrular. Kabul edilen
kısım doğrudan kullanılır; ilk uyuşmazlıkta ana modelin o konumu için ürettiği
token devreye girer. Greedy üretimde sonuç, spekülasyonsuz üretimle **birebir
aynıdır** — hızlanma kayıpsızdır; kalite tartışması yalnızca taslak hızı ve
kabul uzunluğudur.

Klasik taslaklar da otokarsiftir (EAGLE-3 bile öyle): taslak maliyeti token
sayısıyla büyüdüğü için taslak model sığ kalmak zorundadır; bu da kabul
uzunluğunu sınırlar. Pratik hızlanma ~2–3× civarında tavan yapar.

## 2. DFlash nedir?

DFlash (Chen, Liang & Liu, ICML 2026; arXiv:2602.06036), taslağı otokarsif bir
model yerine **blok difüzyon** modeliyle üretir:

- Gelecek blok (deneylerde 16 token) **tek ileri geçişte paralel** tahmin edilir.
  Taslak maliyeti blok boyutundan neredeyse bağımsızdır; bu yüzden taslak
  derin olabilir (birçok katman), gecikme yine de düşüktür.
- Kritik numara **hedef koşullandırması**: Hedef modelin çeşitli katmanlarından
  gizli özellikler füzyonlanır ve taslak modelin **her katmanının KV cache'ine**
  enjekte edilir. EAGLE-3 özelliği yalnız ilk katmana girdi olarak verir
  (sinyal derinlikte seyrelir); DFlash'ta her katman tam bağlamı görür, kabul
  uzunluğu derinlikle ölçeklenir.
- Taslak model, hedef modelin gömme ve çıkış başlığını paylaşır; eğitilen
  yalnızca ara katmanlardır.
- Doğrulama standarttır: hedef modeli bloğu tek geçişte kontrol eder.

Sonuçlar (Qwen3-8B, greedy): 6×'in üzerinde kayıpsız hızlanma; EAGLE-3'ten
görevlerin çoğunda ~2,5× daha hızlı. Örnekleme (sıcaklık 1) ve akıl yürütme
modunda da ~4,5× bildiriliyor. SGLang ve Transformers desteği var; follow-up
çalışmalar (kapasite ölçekleme, dinamik özellik projeksiyonu) 2026 içinde
gelmiş.

Neden difüzyon tek başına yetmiyordu? Saf (koşulsuz) küçük difüzyon taslağı
denemesinde hızlanma ~3×'te kalıyordu: küçük model, hedef modelin bildiği
gelecek token bilgisine uzaktan tahmin yapıyordu. DFlash'in farkı, bu bilgiyi
hedef özelliklerinden taslağa taşımasıdır.

## 3. MTP ile ilişkisi

Çok-token tahmini (MTP), ana gövdenin son gizli durumundan gelecek token'ları
öngören ek başlıklardır (Meta'nın çalışması; DeepSeek-V3'te üretimde kullanıldı).
Bunlar spekülatif kod çözmede taslak olarak kullanılabilir. DFlash, bu fikir
ailesinin rakibi/değil devamıdır — karşılaştırma noktası: SGLang blogunda
DFlash taslağı, Qwen3.5'in **yerleşik MTP spekülasyonundan daha hızlı**
sonuçlanmış. Yani MTP başlıkları basit ve gövdeyle eğitilebilir bir başlangıç;
DFlash ise ayrı eğitilmiş derin bir taslakla daha yükseğe çıkan tavandır.
İkisi de "kayıpsız" garantisini doğrulamadan alır, kalite kaybı MTP'nin
eğitim nesnesine (çok-token kaybı gövdeyi etkileyebilir) göre değişir.

## 4. Bozkurt'a uygulanabilirlik

Bizim ölçekte dürüst değerlendirme:

- **Kazanç koşulu:** Küçük modellerde ileri geçiş ucuz ve GPU yarı boştur;
  spekülasyon tam da bu boşluğu doldurur. Ancak 50M'de taslak/ana model hızlı
  geçişlerinin sabit maliyetleri (çekirdek başlatma, rotasyon vb.) kazancı
  yiyebilir. Ölçülmeden vaat yok: kabul uzunluğu (τ) ve duvar saati birlikte.
- **Eğitim yükü:** DFlash taslağı ayrı eğitilir (hedef özelliklerine koşullu).
  Bu, ana model eğitildikten sonra ek bir eğitim aşaması demektir; ilk koşuya
  değil, ilk çalışır modele biner.
- **Sıralama önerisi:**
  1. Önce spekülatif döngünün iskeleti: mevcut `generate`'in üstüne,
     aynı modelin MTP başlığıyla (veya basitçe aynı modelin kendisiyle)
     taslak+doğrulama döngüsü. Doğrulama iskeleti, her iki yöntemde de gerekir.
  2. MTP başlıkları 150M pilotunda: ek başlıklar gövdeye ucuza eklenir;
     kabul uzunluğu ölçülür, kazanç yoksa atılır.
  3. DFlash tarzı blok difüzyon taslağı: ayrı bir araştırma kolu; önce
     koşulsuz küçük taslakla baz çizgi, sonra hedef özellik füzyonu.
- **128k bağlamla etkileşim:** Spekülatif doğrulamada blok, KV cache'e tek
  geçişte yazılır; budanmış yerel KV ile birleşimi ayrıca sınanmalıdır.

## 5. Model ve DFlash'i paralel eğitmek olur mu?

Kısa cevap: Evet, ama sıfırdan itibaren tam paralellik yerine **aşamalı
birleşme** (hedef önce tek başına, sonra ortak ince ayar) daha sağlam.
Gerekçeler:

**Orijinal tarif sıralıdır.** DFlash taslağı, eğitilmiş ve dondurulmuş hedef
modelin özelliklerinden öğrenir (gömme ve LM başlığı da dondurulur, yalnız
taslak katmanları güncellenir). EAGLE de aynı düzendedir. Bunun nedeni
öğretmenin sabit olmasıdır: taslak, sabit bir dağılıma uyum sağlar.

**Sıfırdan paralellikte hedef hareketlidir.** İlk binlerce adımda hedef
modelin özellikleri hızla değişir; taslak, daha olgunlaşmamış bir öğretmeni
takip etmeye çalışır. Erken adımlar büyük ölçüde boşa gider ve kabul
uzunluğu düşük ölçülür — bu, tasarımın değil zamanlamanın hatası olur.

**Yine de paralelliğin gerçek avantajı var: veri verimliliği.** Sıralı düzende
taslak eğitimi, derlemin ikinci bir geçişini (özellik çıkarmak için hedef
ileri geçişleriyle) gerektirir. Ortak eğitimde taslak, ana eğitimin aynı
token'larından öğrenir; derlemimiz birkaç milyar token ile sınırlıysa bu
önemlidir. Birinci koşuda derlemin ancak ~1 dönüşü işlenmişti.

**Maliyet hesabı:** Ortak aşamada adım başına ek yük, taslak ileri+geri
geçişidir. 50M hedefte 3–5 katmanlı taslak, adım süresine kabaca
%30–40 ekler; bütün koşuya yayılırsa toplamda ~%10 mertebesi. Bellek:
taslağın optimizer durumu hedefinkine eklenir (1B hedefte taslak ~250M
parametre → ~4 GiB ek durum) — yerel 12 GB'da ortak aşama 500M üstünde
sıkışır, bulut gerekir.

**Üç düzen, öneri sırasıyla:**

1. **Aşamalı birleşme (önerilen):** Ana eğitimin ilk %70–80'i hedef tek
   başına; son bölümde hedef düşük öğrenme hızıyla sürerken taslak aynı
   batch'lerden, özellikleri **koparılmış (detached)** olarak eşzamanlı
   eğitilir; gerekirse sonunda kısa bir dondurulmuş taslak cila aşaması.
   Özellik dağılımı o noktada zaten yavaş değiştiği için hedef takibi
   kararlıdır ve ikinci geçişe gerek kalmaz.
2. **Sıralı klasik:** Hedef tamamen bitirilir, taslak sonra eğitilir.
   En temiz kabul ölçümü budur; ablasyon baz çizgisi olarak kullanılmalı.
3. **Sıfırdan tam paralel:** En risklisi. Yalnızca araştırma sorusu olarak:
   "hareketli hedefe rağmen kabul uzunluğu sıralıya ne kadar yaklaşıyor?"
   Öğretmen hedefi (EMA ağırlıklarından özellik) gibi yumuşatmalar
   deneysel seçeneklerdir.

Önemli bir ayrım: koparılmış özelliklerle ortak eğitim, hedef modeli
değiştirmez. Gradyanın hedefe akmasına izin vermek (Medusa-2 tarzı ortak
ince ayar) hedef kalitesini riske atar ve ayrı bir deney sorusudur.

Sıralama önerisi: İlk eğitilmiş modelde önce (1) sıralı klasik düzenle
taslak eğitilir, kabul uzunluğu baz çizgisi ölçülür. Sonra aynı taslak
bütçesiyle aşamalı birleşme tekrarlanır; fark, makalenin çıkarım bölümünün
verisi olur. MTP başlıkları bu sıralamanın dışında, gövdeyle eğitilen ucuz
paralel yoldur ve ilk denenecek olandır.

## 6. Kaynaklar

1. Chen, Liang & Liu, *DFlash: Block Diffusion for Flash Speculative Decoding*,
   ICML 2026. https://arxiv.org/abs/2602.06036
   Proje sayfası: https://z-lab.ai/projects/dflash/
2. Google Research blogu, *TurboQuant* (nicemleme kolu; bu notun komşusu).
3. Gloeckle ve ark., *Better & Faster Large Language Models via Multi-token
   Prediction*, 2024. https://arxiv.org/abs/2404.19737
4. DeepSeek-AI, *DeepSeek-V3 Technical Report* (MTP'nin üretim kullanımı), 2024.
   https://arxiv.org/abs/2412.19437
5. LMSYS, *The next generation of speculative decoding: DFlash and Spec V2*, 2026.
   https://lmsys.org/blog/2026-06-15-next-generation-speculative-decoding-dflash-v2
6. Proje içi: `research/dense-vs-moe.md`, `research/kv-cache-context-memory.md`.
