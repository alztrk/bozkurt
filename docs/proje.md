# Bozkurt Projesi

**Alican Öztürk**
**Mehmet Arda Süzer**

Makale taslağı: [docs/paper.md](paper.md) — bu döküman laboratuvar kaydıdır.

Bu döküman projenin tek kaynağıdır: proje nedir, ilk denemede neler oldu, neden
baştan başlıyoruz ve yeni kurulum nasıl ilerleyecek, hepsi burada yazılı.

Bozkurt, yaklaşık 50 milyon parametreli küçük bir dil modelidir. Amacı, Türkçe ve
İngilizce tutarlı metin üretebilen iki dilli bir modeli tek bir GPU ile sıfırdan
eğitmektir.
Modelin kendisi PyTorch ile yazılır; veri tarafında ise tokenizer ve korpus filtresi
gibi araçlar Rust ile geliştirilir.

## İlk koşuda ne oldu?

İlk koşuda her şeyi baştan yazmıştık: C ile bir filtre ve tokenizer, PyTorch ile
13 katmanlı bir transformer (gizli genişlik 512, 8 dikkat başlığı, SwiGLU, RoPE).
Modeli 157 bin adım eğittik; yaklaşık 1,29 milyar token işlendi. Derlemin tamamı
1,37 milyar token olduğu için bu, fiilen bir tam dönüşten biraz eksikti.

Sonuçlar karışık çıktı. Doğrulama kaybı 3,27'ye, şaşkınlık yaklaşık 26'ya indi ve
bu değerler düzenli biçimde iyileşti. Ama metin üretimi düzelmedi. "Türkiye'nin
başkenti" diye sorduğumuzda model hâlâ Bolu, Tokat, Göztepe gibi alakasız şeyler
söylüyordu. Yani kayıp düşüyordu ama model konuşmayı öğrenmiyordu. Üstelik 100 bin
adımdan sonra kayıp neredeyse plato yaptı; son 56 bin adımda yalnızca 0,07 kadar
azaldı.

Bu yüzden ilk koşunun kodu, verisi ve checkpoint'leri silindi. Elimizde kalanlar
bu döküman ve öğrendiklerimiz.

## Neler öğrendik?

**Veri kalitesi, mimariden önemli çıktı.** Filtre aracımız yalnızca yapısal denetim
yapıyordu: uzunluk, kelime sayısı, harf oranı, kopya kaydı gibi. Anlamsal kaliteye
bakmıyordu. Sonuçta spekülatif kozmoloji yazıları ve eski forum kayıtları derleme
içine girdi. Ayrıca derlemin hangi kısmının Türkçe, hangi kısmının İngilizce olduğu
bile belli değildi; shard'lar etiketli değildi. Üretim kalitesindeki başarısızlığın
en olası nedeni bu. Kanıtlanmış bir neden değil, ama yeni koşuda ilk düzeltilecek
şeyin veri olduğu açık.

**Doğrulama kümesi sessizce kirlenebiliyor.** Shard düzeyinde böldüğümüz için aynı
belgenin kopyaları hem eğitimde hem doğrulamada yer aldı. Sonradan parçacık
(shingle) karşılaştırmasıyla 6 yakın kopya bulup temizledik. Ders basit: bölünme
ne kadar kâğıt üstünde düzgün olursa olsun, denetim şart.

**Benchmark ölçümü sandığımızdan zor.** GPU'yu masaüstüyle paylaşırken bir ölçümde
verim saniyede 56 bin belirteçten 20 bin belirtece düştü; fark tamamen arka plan
yükünden kaynaklanıyordu. Ayrıca herkesin kullandığı "101 TFLOP" değeri seyrek
çalışma içindir; yoğun eğitimin tavanı yaklaşık 51 TFLOP'tur. Yanlış paydayı
kullanmak verimliliği iki katına şişirir. Artık ölçümler boşta GPU'da ve tekrarlı
alınacak.

**Uzun bağlamda model çöküyor, YaRN toparlıyor.** Model 1024 belirteçle eğitildiği
için 4096'ya çıktığımızda şaşkınlık 140'a fırladı. YaRN düzenlemesi bunu yaklaşık
32'ye indirdi. Ama bu sadece ekstrapolasyonu kurtarıyor; modelin uzun bağlamda
eğitildiğini kanıtlamaz. Onu ayrıca yapmak gerekir.

**Ortam, koddan daha kırılgan çıktı.** FlashAttention ortamımız proje dışında,
silinebilir bir klasördeydi ve bir gün klasör silinince ortam yok oldu. Kod
taşınabilirdi, ortam taşınamazdı. Bu yüzden artık her şey proje kökünde: `.venv`,
bağımlılık dosyası ve kurulum notları.

Bir de işe yaramayan bir deneme yaptık: Q/K normu eklemek. Kayıp kötüleşti, hız
%9 düştü. Kısa pilotla genelleme yapılmaz ama somut kazanç da görülmediği için
kaldırdık.

## Yeni kurulum

### Dil kararı

İki dil kullanacağız ve bu bilinçli bir tercih:

- **Python** — model, eğitim ve değerlendirme. PyTorch ekosistemi ve Colab uyumu
  burada belirleyici.
- **Rust** — tokenizer ve korpus filtresi. Bu araçlar gigabaytlarca veriyi akış
  hâlinde işler; UTF-8 doğruluğu ve çok iş parçacıklı çalışma Rust'ta derleyici
  güvencesiyle geliyor. İlk koşudaki C sürümünde elle yazdığımız Unicode
  aralıkları ve kilitli kopya tablosu gibi zorluklar tekrarlanmayacak.

İki taraf yalnızca dosya biçimi (BTID belirteç dosyaları) ve komut satırı üzerinden
haberleşir; biri değişirse diğeri etkilenmez.

### Dense mi MoE mi?

**Karar: bütün boyutlarda tam dense ilerlenecek (2026-12-13).** MoE (uzman
karışımı) kolu tamamen iptal edildi; büyük boyutlarda da ayrı bir MoE deneyi
yapılmayacak. Bu kararın arkasında genel bir "MoE küçük ölçekte işe yaramaz"
düşüncesi yok — literatür tam tersini, ince taneli uzmanlar ve yeterli token
ile MoE'nin bu ölçeklerde de dense'i geçebildiğini gösteriyor
(ayrıntılı araştırma: `research/dense-vs-moe.md`). Kararın gerekçesi bizim
koşullarımız ve sadeleşme isteğidir:

- **Token bütçemiz yetmiyor.** MoE'nin kazancı, dense'den daha uzun eğitim
  ister. FLAME-MoE'nin en küçük modeli (100M toplam) bile 4,4 milyar token
  gördü; üst boyutlar 12–23 milyar token kullandı. Bizim derlemimiz birkaç
  milyar token mertebesinde olacak; 300M ve üzeri bir MoE bu veriyle aç kalır.
- **Bellek duvarı hesapla değil toplam parametreyle hesaplanır.** Eğitimde her
  parametre için yaklaşık 16 bayt gerekir (ağırlık + gradyan + AdamW durumları).
  "Toplam 1B, aktif 290M" bir MoE, bellekte dense 1B ile aynı yeri kaplar.
  MoE'nin hesap tasarrufu belleğe yansımaz; bizim asıl sınırlarımız bellek ve
  duvar saatidir.
- **Önce baz çizgi, sonra kıyas.** Dense olmadan MoE sonucunun anlamı yoktur.
  Aynı token ve hesap bütçesiyle iki hat ölçülmeden "MoE daha iyi" denilemez.
- **Adım adım yazıyoruz.** MoE; router, yük dengeleme kaybı, uzman çökmesi gibi
  yeni arıza modları ve izleme yükü getirir. Sağlam bir dense temelin üzerine
  deney kolu olarak binmesi, her şeyi aynı anda öğrenmekten daha öğretici ve
  daha az riskli.

Yani hat tek: her boyut dense eğitilecek. Hız ve kapasite cephesinde MoE'nin
yerine, çıkarım hızlandırmaya odaklanacağız: çok-token tahmini (MTP) ve blok
difüzyon taslak modeli (DFlash) araştırma kolu olarak ayrıca incelenecek
(`research/dflash-mtp.md`). DFlash taslağının hedef modelle aşamalı ortak
eğitimi (hedef önce tek başına, sonda birlikte) bu kolun deney sorularından
biridir.

### İki dil desteği

Model Türkçe ve İngilizce'yi tek bir modelde destekleyecek; ayrı ayrı iki model
eğitilmeyecek. İki dillilik esas olarak veri ve değerlendirme katmanında çözülür,
mimarinin kendisi dilden bağımsızdır:

- Derlem, adımında dil etiketleriyle toplanacak; iki dilin oranı veri hattı
  adımında kararlaştırılacak. İlk koşudaki gibi etiketsiz karışık veri kabul
  edilmiyor.
- Tokenizer sözlüğü iki dilden dengeli örneklemeyle eğitilecek. 16.384'lük
  sözlük başlangıç değeri; tokenizer adımında her dil için "token verimliliği"
  (fertility: kelime başına düşen token) ölçülüp dengesizlik görülürse sözlük
  boyutu yeniden değerlendirilecek.
- Doğrulama metrikleri dil başına ayrı raporlanacak; tek bir karışık loss değeri
  yeterli sayılmayacak. Üretim örnekleri de iki dilde sabit istemlerle bakılacak.
- İki dilin aynı Latin alfabesini ve bayt tabanlı sözlüğü paylaşması ortak bir
  avantajdır; ancak Türkçe'nin eklemeli yapısı daha fazla alt-kelime birimi
  isteyebilir. Bu, tahminle değil tokenizer adımındaki ölçümle kararlaştırılacak.

### Bellek hedefi: ~%90 azaltma

Bağlam uzadıkça KV cache belleği doğrusal büyüyor; 128k bağlamda 1B modelde
~19 GiB'a ulaşıyor. Bu kabul edilemez: bağlam belleğini yaklaşık %90 azaltmak
projenin açık hedeflerinden biri. Azaltma tek hileyle değil, çarpımsal
bileşimle geliyor: GQA (KV başlığını azaltma) tek başına 1B'de 16× verebiliyor;
üstüne FP8/INT4 KV nicemleme gelirse %93–96 bandına çıkılıyor. Nicemleme
kolunda Google'ın TurboQuant araştırması (3–4 bit, ölçülebilir kayıpsız)
özellikle incelenecek ve küçük başlık boyutumuza göre iyileştirme
eksenleri ayrıca çalışılacak (`research/turboquant-improvements.md`).
MLA gibi gizil sıkıştırma da aday ama en karmaşık yol.

Eğitim belleği ayrı bir cephedir ve ayrıca çalışılacak: 128k bağlamda
eğitim hesabının %91–97'si dikkatten gelir; yani tam dikkatle uzun eğitim
ekonomik değildir. Yolumuz: gradient checkpointing, parçalı cross-entropy
(logitler 128k'da tek başına 12 GiB tutar), FlashAttention ve en önemlisi
kısa bağlamda ucuz öğrenip uzun bağlamı sonda kısa aşamalarla öğretmek;
32k+ kademelerinde kayan pencereli/hibrit dikkat hız için zorunlu aday
olacak. Optimizer tarafında da AdamW durumu 1B'de 7,5 GiB tuttuğu için
8-bit Adam ve Muon aynı düzende karşılaştırılacak. Ayrıntılar:
`research/training-memory-128k.md`.

Sıralama bilinçli: önce transformer tasarlanacak (v0.1), context ve KV cache
bu sırada öğrenilecek, örnek kodlar incelenecek; bellek verimli yapı bu
bilgilerle tasarımın içine yazılacak, sonradan yamanmayacak. Ayrıntılar ve
boyut bazında hesaplar: `research/kv-cache-context-memory.md`.

### Dizin düzeni

| Klasör | Ne var |
| --- | --- |
| `src/bozkurt/` | Python paketi: model, eğitim, değerlendirme |
| `src/bozkurt/dataset/` | Veri yükleme kodu (ileri adımda dolacak) |
| `native/` | Rust araçları: `tokenizer`, `filter` |
| `tests/` | Python birim testleri |
| `scripts/` | Yardımcı betikler (örn. ortam kontrolü) |
| `data/` | Veri hattı aşamaları: `raw/` → `filtered/` → `tokenized/` (sözleşme: `docs/btid-format.md`) |
| `checkpoints/` | Eğitim çıktıları |
| `research/` | Araştırma notları (matris temsili, dense–MoE) |
| `archive/` | Yok — ilk koşu silindi |

### Sıra

1. Proje iskeleti ve ortam — **yapıldı** (venv, paket iskeleti, Rust iskeleti, testler yeşil)
2. Transformer mimarisi (v0.1–v0.4 + MTP/spekülatif üretim) — **tamamlandı**
3. Veri hattı araçları (Rust filtre + dil etiketi, Rust tokenizer, Python
   dataset paketi, denetim) — **tamamlandı**; derlem planı hazır
   (MIT-only + onaylı istisnalar, TR/EN eşit, beş kategori:
   `research/corpus-plan.md`, 20B araştırması: `research/corpus-20b.md`);
   boyuta göre iç içe alt kümeler hazır (`dataset/subset.py`),
   gerçek indirme kaynak onaylarıyla başlayacak
4. Tokenizer — **tamamlandı** (bkz. madde 3; gerçek sözlük, derlem gelince eğitilecek)
5. Eğitim hattı (eğitim/değerlendirme/örnek araçları) — **tamamlandı**;
   kısa pilot koşu gerçek derlemle yapılacak
6. Değerlendirme ve üretim örnekleri
7. Uzun koşu ve uzun bağlam aşaması

Her adımda bir öncekinin testleri yeşil olmadan sonrakine geçilmeyecek.

## Sayılar (özet)

Model tek boyutta değil; altı boyutlu bir aile olarak tanımlı. Hepsinde sözlük
(16.384), başlık boyutu (64) ve FFN oranı (2,75 × gizli genişlik) aynı; boyutlar
yalnızca gizli genişlik, katman sayısı ve bağlam uzunluğuyla büyüyor.
Yapılandırmalar `src/bozkurt/config.py` içinde, parametre sayıları analitik
hesaplanıp testlerle sabitlenmiştir. Aşağıdaki tablo **varsayılan** ayarlar
için geçerlidir; opsiyonel alanların varsayılanları ve parametre
sayısına etkileri `src/bozkurt/config.py`'de tanımlıdır.

| Boyut | Gizli genişlik | Katman | Başlık | FFN | Bağlam | Parametre |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 50M | 512 | 13 | 8 | 1408 | 2048 | 50.148.864 |
| 150M | 768 | 19 | 12 | 2112 | 2048 | 149.894.400 |
| 300M | 1024 | 22 | 16 | 2816 | 4096 | 299.414.528 |
| 500M | 1280 | 24 | 20 | 3520 | 4096 | 502.723.840 |
| 750M | 1536 | 25 | 24 | 4224 | 8192 | 747.778.560 |
| 1B | 2048 | 19 | 32 | 5632 | 8192 | 1.009.858.560 |

Bağlam uzunluğu parametre sayısına orantılı büyür: 50M'den başlayarak 2048,
iki boyda bir ikiye katlanarak en yüksek 8192. Bu, parametre sayısını
değiştirmez; yalnızca dikkat hesabını ve eğitim belleğini etkiler. Uzun
bağlamın bedeli, gövde büyüdükçe karşılanabilir hâle gelir.

Küçük boyutlarla yerelde, büyük boyutlarla bulut GPU'sunda çalışılacak; 1B'nin
yerel 12 GB kartta eğitimi gerçekçi değildir, yapılandırma şimdilik tanımlı.

Uzun bağlam ekstrapolasyonunda (100 bin adımlık checkpoint, eğitilmiş uzun bağlam
değildir):

| Bağlam | RoPE | Kayıp | Şaşkınlık |
| --- | --- | --- | --- |
| 1024, ölçeksiz | — | 3,294 | 26,95 |
| 4096, ölçeksiz | — | 4,941 | 139,86 |
| 4096, YaRN | — | 3,478 | 32,40 |
| 8192, YaRN | — | 3,502 | 33,18 |

### 2026-12-14 güncellemesi: hız bulguları ve hedefler

50M modelin v1 tam koşusu (A100, seq2048, b32, compile+Liger) tamamlandı:
1.092.878.336 token, validation 4,426 → 2,640. Metriklerin ağırlıklı
yeniden hesabı önemli bir düzeltme getirdi: **genel ortalama 341.398
token/sn** (daha önce raporlanan 351K, yalnızca normal aralıkların hızıydı;
validation+checkpoint sonrası aralıklar ~276K). Ek yük ~89 saniye.

| Metrik | v1 ölçülen | İlk hedef | İleri hedef |
| --- | ---: | ---: | ---: |
| Normal eğitim hızı | 351K | 370K | 400K |
| Validation+checkpoint dahil | 341K | >350K | 390K |
| Kısa benchmark (base) | 363K | 390K | 420K |

Ek süreler aynen kalsa bile normal hızın ~360K olması genel ortalamayı
350K'nın üstüne taşıyor. Donanım sınırları: nedensel FLOP hesabıyla
(≈382,7 MFLOP/token) RTX 3060'ın kuramsal tavanı ~66K, L4'ün ~316K
token/sn; 350K hedefi bu iki kartta mevcut mimariyle gerçekçi değil,
A100'de (~815K tavan) makul. Kernel sonuçları özeti: `torch.compile`
(+%64-90) ve Liger fused CE (+%21) benimsendi; naive chunked LM-head
compile'ı baypas ettiği için yavaşladı ve geri alındı; FP8 yolu
derleme altında 2. adımda NaN veriyor (A100'de native FP8 de yok);
yoğun pencere maskesi −%30 yavaş, FlexAttention bunu kurtarıyor;
seq4096'da HLT-flex base'i +%19 geçiyor; batch 64'ün kazancı +%2-4 ile
sınırlı. Uygulanan hız düzeltmeleri (kazançları v2 sonrası A/B ile
doğrulanacak): adım-başı CPU-GPU senkronlarının kaldırılması, validation'da
hidden üzerinden chunked CE, batcher'ın vektörleştirilmesi, FFN'de fused
gate/up projeksiyonu, paylaşılan Flex maske cache'i.

### Mimari karşılaştırma: Base, HLT ve üçüncü yol (Hybrid FP)

131M token'lık eşit bütçeli pilotlar (eval seq2048): base fp **3,511**,
HLT (pencere+latent+seq4096) 3,676, HLT+asym2 ternary 3,695. Farkın
~%90'ı HLT gövdesinden, ~%10'u ternary'den geliyor; yani asimetrik
ternary'nin kendisi ucuz, gövde değişikliği pahalı. Bu yüzden arada
üçüncü bir mimari tanımlandı ve koda preset olarak eklendi:
**Hybrid FP** — lokal katmanlarda GQA4 + pencere 512, global katmanlarda
tam MHA ve standart dikkat (latent yok), 47.789.568 parametre, KV cache
@128K ~1,08 GB (base 3,49 GB, HLT ~0,20 GB). HLT'nin asıl vaadi uzun
bağlam ve çıkarım belleği; Hybrid FP'nin vaadi base'e yakın kaliteyle
hesaplama kazancı.

### Ayrıştırma pilotları (2026-12-14, sek2048, 131M token, 4 kol)

Tüm kollar aynı bütçe, aynı veri (eski 50M alt kümesi), cosine aynı; eval seq2048:

| Kol | eval kaybı | Train val | Tok/sn |
| --- | ---: | ---: | ---: |
| Base fp (referans) | 3,511 | 3,557 | 351K |
| **Hybrid FP (lokal GQA4+pencere, global MHA8)** | **3,432** | **3,468** | **378K** |
| HLT fp (latentli) | 3,570 | 3,630 | 384K |
| Base + asym2 ternary | 3,533 | 3,561 | 359K |

Sonuçlar: (1) **Hybrid FP hem kalite hem hızda Base'i geçiyor**
(−0,079 nat, +%7,7 hız) — ara mimari hipotezi doğrulandı; (2) HLT latentli
gövde base'in gerisinde ama Hybrid'den hızlı, uzun bağlam/bellek kolunda
kalıyor; (3) asimetrik ternary bedeli +0,022 nat ile küçük, hız ~aynı.
Uyarı: base kolu eski kodla (fused FFN öncesi) koştu; Hybrid lehine farkın
bir kısmı bu olabilir — v3 öncesi tekrarlı doğrulama önerilir.

**NorMuon (65,5M token, b8):** muon-lr 0,002 ile 3,297 vs AdamW 3,441 —
ilk deneme (0,02) ıraksıyordu (adım ~13×). NorMuon v3 adayı.

**Ham kanonik bench (base, seq2048):** b32 367K, b36 373K, b40 374K
(fused FFN + senkron düzeltmeleriyle; öncekiyle fark gürültü bandında).
Gerçek eğitim 351K → aradaki ~%5 validation/checkpoint + veri hattı.

### Bağımsız denetim bulguları ve düzeltmeler

Harici denetimde bulunan ve (çoğu) düzeltilen başlıca sorunlar:
global holdout'un değerlendirmede yeniden bölünmesi (`--holdout` bayrağı),
resume'da örnekleyici RNG durumunun kaybolması (artık checkpoint'te) ve
tokenizer fingerprint kontrolü, Türkçe manifestte 555 adet `record=0`
satırı (yazıcı düzeltildi; veri yeniden üretilecek), HLT `v_up`
projeksiyonunun nicemleme şemasını atlaması (düzeltildi), Hybrid FP
preset'inin 150M/500M'de açılmaması (boyuta göre ölçekleniyor), NorMuon'da
büyük Gram yönü + senkron maliyeti (düzeltildi), beam search'ün erken
bitmesi (skor koşuluna bağlandı). Ayrıca bir pilot kolunun yarı token
bütçesiyle koştuğu tespit edildi; o kolun "daha kötü" sonucu geri çekildi.

### Odak önerisi (transformerin baştan aşağı incelemesi sonrası)

Bileşen bazında verdict: RMSNorm/RoPE/SwiGLU/tied embedding korunacak
(Fused gate/up ve norm füzyonu ölçülerek); tam dikkat referans kol olarak
kalacak; GQA/pencere/latent yalnızca **ayrıştırılmış pilotlarla** (seq2048,
aynı bütçe) değerlendirilecek; ternary ayrı bir kol olarak Base+asym2
pilotuyla ölçülecek; NorMuon solo pilotla ölçülecek; MTP eğitim kaybı
bağlanana, loop 1'de kalana kadar kapalı tutulacak; CoT, SFT verisi
üretilmeden hedeflenmeyecek.

Sıralama: (1) ölçüm güvenilirliği (holdout/TR-EN/kategori bazlı eval,
TR manifestinin yeniden üretimi), (2) v2 bitince tek A100 oturumunda
solo deney bloğu — gerçek yol profili, fused FFN A/B, batch 36/40,
HLT@2048, Hybrid FP, Base+asym2, NorMuon — (3) kazanan tarifle 150M,
(4) veri havuzu büyütülerek 300M+, (5) uzun bağlam kolu (seq4096+,
YaRN, statik ring-cache) sonra.

### 2026-12-15 güncellemesi: v3/v4, pilotlar, Rust veri hattı, referans benchmark

**Korpus:** 7,41B → **9,09B token** (TR 869M → 2,545B). TR büyümesi Fine-News TR'nin
kalan parquet'lerinden geldi (iki toplu örnekleme + kaynak-üstü %67/%40 örtüşme
dedup'ı ile). 150m fraksiyonlu alt küme `data50m4`: 6,472B unique (TR %31,6).

**Rust veri araçları** (`native/`): tokenizer ve filter'ın yanına `subset`
(490→363 sn; Python seri engeli ~40+ dk idi), `pack`/`unpack` (paralel zlib,
Python ile birebir uyumlu), `fertility` (922 sn → 100,7 sn, sayılar birebir),
`classify_append` (29,2 sn → 8,3 sn, çıktı aynı). Python paralel subset denemesi
MemoryError ile öldü; kalıcı yol Rust.

**v3 (Hybrid FP + NorMuon, 1,96B token):** kendi validation'ı 2,350. Local holdout
kategori ortalaması 2,187 (v2: 2,336). İngilizce iyileşti, Türkçe hafif geriledi
(yeni havuz karışımı + tarif değişimi aynı koşuda; ayrıştırma pilotlarla).

**Ayrıştırma pilotları (2000 adım, 131M token, final validation):**
base 3,516 · **NorMuon 3,127 (−0,389)** · MTP 3,593 (+0,077 ve +%65 yavaş →
reddedildi) · ternary++ asym2 5,780 / sym15 5,699 (bu bütçede felaket).
Sonrası teşhis: **anneal ortada biten düz asym2 3,608** (FP'ye +0,09),
ternary++ anneal'lı 3,945; sıfır-band oranı %16-20. Ders: ternary'de kaldıraç
anneal takvimi; ternary++ paketi bu bütçede düz asym2'den kötü.

**Cubic-NS NorMuon (arXiv:2606.00371):** pilot 3,1231 vs quintic 3,1270 (parite),
NS rutini %20 hızlı. WD=1,0 pilotu tek epoch'ta +0,024 (tekrar cezası testi
çok-epoch'lu koşuda yapılacak). v4/v5 cubic kullanıyor.

**Referans benchmark** (aynı holdout metinlerinde bits/byte + üretim):
TR'de v2/v3 (1,26-1,35) en iyi referansın (Pythia-410M 1,62-1,69) önünde;
EN genel/kodda SmolLM2-360M önde (1,037 / 0,763 vs bizim 1,466 / 1,164).
**TR gramer (107 minimal çift):** v3 90/107, v2 89/107; referanslar ≤14/22 (eski
22'lik sette). Sistematik zayıflık: **2. şahıs uyumu** (haber verisi 3. şahıs
ağırlıklı); ünlü uyumu çiftleri tamamına yakını geçiliyor.

**v4 akıcılık koşusu (5,0B token, ~100 tok/parametre):** validation 2,242;
holdout ortalaması **2,085** (v3'e göre −0,103; TR general −0,387 en büyük kazanç).
Gramer 91/107. Üretim: "Türkiye'nin başkenti Ankara…" artık doğru ve akıcı;
soru tekrarı / boş kod / yanlış matematik sürüyor.

**SFT denemesi (v4 + Dolly EN/TR çeviri, 30K doküman):** format öğrendi
(soruyu tekrarlamıyor, dil eşleşiyor) ama olgular düzelmedi; 6 epoch overfit
ediyor (val 1,038 → 1,351). Ders: SFT formatı öğretir, bilgiyi pretraining'den
alır; 150M sonrası 1-2 epoch + checkpoint seçimiyle tekrarlanacak.

**v5 (150M) koşuyor:** Hybrid FP + NorMuon cubic, 35.000 adım = 2,29B token
(bütçe-güvenli; tam Chinchilla 3B bakiyeyi aşardı). ~117K tok/s, ~5,4 saat.

**İkinci denetim turu ve veri genişletme (2026-12-15):** EN havuzu
OWT2 devamıyla 8,51B tokena çıktı (toplam 11,05B); TR matematiğe
GSM8K-TR-Gold eklendi (2,9M token). TR havuzunda exact kopya oranı
%0,21 ölçüldü; MinHash adaylarının yalnızca %1,2'si doğrulanmış
yakın-kopya çıktı — adaylar tek başına temizlik için kullanılamaz.
Tokenizer'da 8 baytı aşan 538 girdi eski encoder'da erişilemezdi;
dinamik tavan düzeltmesi TR'de %0,95 token tasarrufu sağlıyor,
eski shard/checkpoint'ler geriye uyumlu kaldı.

**V6 yol haritası (2026-12-15):** Hedef ~150M bütçesinde en yüksek
kalite; 5/10/20/50/100B token bütçelerinin maliyeti ölçüldü
(117,6K tok/sn: 20B ≈ 47 sa / ~453 CU). Kalıcı corpus hedefi
10B TR + 10B EN (açık ~7,45B TR). Önce v5 final + SFT
değerlendirmeleri tamamlanacak; büyük veri indirmeleri, mimari
deneyler ve V6 eğitimi rapor onayı sonrası başlayacak.
Ara checkpoint insan değerlendirmesi 0/150 (katı) ve MC %21,7
ile base-model tavanını doğruladı; ham çıktılar
`docs/v5-eval-raw.md` içinde.

**Veri genişletme uygulaması (ara rapor):** Temiz OSCAR 2301 pilot
dilimi (1,5M kayıt) akışla indirildi, Rust filtre (1,275M kabul),
hedef-dedup'lu kategori ekleme ve tokenizasyonun ardından TR havuzu
2,55B → **7,03B token** oldu (pilot +1,09B, kalan dilim +3,40B).
HPLT 3.0 üst kalite dilimleri sonraki aşama (~2,97B açık).

**v5 final sonuçları (2026-12-15):** 35.000 adım, 2,294B token,
final validation 2,2966 (ppl 9,94). Holdout kategori ortalaması
2,143 (v4'ün gerisinde: bütçe 5,0B yerine 2,29B). Gramer 99/107
(%92,5; hataların 6'sı 2. şahıs). İnsan değerlendirmesi finalde
de katı 0/150 (ara checkpoint ile aynı; boş 15/150). MC final
17/60 (ara 13/60); joint puanlama varyantı 15/60 ve 14/60 —
token-sınırı hipotezi reddedildi, skorlar şans gürültü bandında;
matematikte 0/10 ve doğru-indeksi yanlılığı (34/60) tasarım
kusuru olarak kayıtlı. v5 SFT (1x/2x, completion-only): eğitim
kaybı düştü ama held-out SFT validation ~3,15'te düz, problar
0/10 — format genelleştirilemedi. Ternary zinciri (asym2+anneal)
VM'de sürüyor; oturum açık bırakıldı. Ham çıktılar:
`docs/v5-final-eval-raw.md`, metrikler `data/notes/v5_eval.json`,
`v5_mc_eval_final.json`, `v5_mc_eval_v2.json`, `sft5_eval.json`.

**HPLT 3.0 TR genişletmesi:** CC0, kalite-sıralı (WDS) shard'lar;
bin-10 1,63 GB, bin-9 51,3 GB (toplam TR 228,9 GB). Akışlı ingest
betiği `scripts/ingest_hplt_tr.py`. Pilot (bin-10 ilk 20K
doküman): filtre 20.000/20.000 kabul, +174,5M token,
TR havuzu 7,03B → 7,21B. Kalan bin-10 dilimi indiriliyor;
10B TR hedefi için ~2,8B token açığı bin-9 dilimleriyle kapanacak.

**Eğitim performans planı (2026-12-15):** 117,6K tok/sn →
200K/250–300K hedefleri için kaynak kod denetimi yapıldı,
profiling öncesi plan `docs/perf-plan.md`'ye yazıldı (onay
bekliyor). Dürüst çerçeve: aynı FLOP/token ile 250K ≈ %83 MFU,
300K ≈ %100 MFU demektir; gerçekçi tavan %55–65 MFU bandı.
Kod bulgularından adaylar: NorMuon toplu NS, fused AdamW grupları,
pin+prefetch veri hattı, fused RMSNorm, RoPE tablo önbelleği,
TF32'li NS, compile modları (max-autotune/reduce-overhead).
Ternary ve HPLT corpus çalışmalarına dokunulmadı.

**Perf hazırlığı (GPU'suz, 2026-12-15):** Faz 1 adayları flag'lerle
kodlandı ve testlendi — toplu NS (foreach bug'ı bulundu/düzeltildi:
sqrt(1-b2^t)), foreach AdamW (aynı state formatı, ~1e-6/adım fark),
fused RMSNorm, RoPE cache, async prefetch (resume determinizmi:
son tüketilen batch'in RNG durumu checkpoint'e yazılır; üretici
hataları ana thread'e taşınır). Birleşik flag'ler + kesintili
resume testleri geçti (60 ilgili test). Ternary adım 2.350'deyken
2.000-adım checkpoint'i atomik yazılmıştı (optimizer/RNG/batcher
durumu dahil); ek GPU bütçesi harcanmadı, eğitime sinyal
gönderilmedi. Faz 0 betiği `scripts/colab_perf_phase0.py` hazır;
deney sırası ve kaynak araştırması (Flex/CE/CUDA Graphs/compile)
`docs/perf-plan.md` §6-7'de.

**Faz 0 onayı + başlangıç koşulu (2026-12-15):** Profiling planı
onaylandı ancak ternary sürerken ve bakiye yetersizken koşulmayacak:
ternary adım ~2.800/35.000 (%8), bakiye ~6,4 CU (~40 dk) — koşu
kendi checkpoint'inden (her 2.000 adım, atomik) devam edebilecek
şekilde bırakıldı, ek GPU bütçesi harcanmadı. GPU'suz tamamlanan iş:
Liger CE'ye completion-only uyumu (`ignore_index=-100` ile maskeli
ortalama; eski yasak kaldırıldı, CPU eşdeğerlik testi yeşil),
benchmark'a chunked_ce ablasyonu (gövde derli). Faz 0, ternary
oturumu sona erip yeterli bütçe sağlanınca script ile koşulacak;
50M ölçeği zaman kalmazsa sonraki faza kalacak.

**HPLT ile 10B TR hedefi aşıldı (2026-12-15):** Bin-10 (170,6K
doküman, +1,81B) ve bin-9 iki dilimi (285K doküman, +1,30B)
sonrası TR havuzu **10,146B token** (genel 4.175M, kültür
1.352M, tarih 4.615M, matematik 2,9M); toplam corpus **18,65B**
(TR 10,15B / EN 8,51B). EN tarafında ~1,5B açık için HPLT EN
bin-10 akışı başlatıldı (ilk dilim 200K doküman hedefi).
Türkçe matematik hâlâ yalnızca 2,9M token — hedefli kaynak
arama sürüyor. EN bin-10 ilk dilimi işlendi: 84.640 doküman
indirildi (bağlantı erken koptu), 83.479 kabul → **+415M token;
EN 8,92B** (~4.970 tok/doküman). Kalan ~1,08B için ikinci dilim
(240K hedef) indiriliyor.

**10B+10B hedefi tamamlandı; ternary oturumu sona erdi
(2026-12-15):** EN bin-10 ikinci dilimi (240K doküman, 230.507
kabul) **+1,18B token** ekledi → EN **10,101B**, toplam corpus
**20,25B** (TR 10,146B / EN 10,101B). Ternary tarafında bakiye
0'a ulaştıktan sonra bile eğitim bir süre sürdü; süreç adım
~11.850 civarında sona erdi ve oturum sonlandı — VM'deki son
checkpoint (adım 10.000) oturumla birlikte kayboldu, koşu
tamamlanamadı. Kayıtlı ara değerler: validation adım 10.000'de
2,7558, 11.000'de 2,7419 (FP v5 ile aynı adımda ~0,17-0,19 nat
geride; anneal adım 8.750'de bitti). Yeni GPU bütçesi sağlanırsa
ternary baştan veya Faz 0 ile devam edilebilir; Faz 0 şartı
(oturum sonu ✓ / bütçe ✗) bütçe bekliyor.

**V6 araştırma raporu (2026-12-15):** `docs/v6-research.md`
yazıldı (onay bekliyor; mimari implementasyonu/V6 eğitimi yok,
GPU harcanmadı). V5 kök nedeni: SFT validation metriği maskesizdi
(tiny testte train 0,05/val 7,38) — plumbing sağlam, SFT bütçe/LR
yetersizdi; 0/150 ve MC şans seviyesinde veri biçimi + bilgi
eksikliği birlikte rol oynuyor (varsayım değil, ölçüm). Corpus
denetimi: 59,4M kayıtta yinelenen anahtar 0; 160 uzun eval
ifadesinde kontaminasyon 0 eşleşme; TR matematik yalnız 2,9M.
Aday mimariler (eşit-param): kontrol, loop2, recurrent-depth
(d1024×10 unique, loop3, 137,9M), deep-narrow (d512 L44, 141,9M),
wide-shallow (d1280 L6, 134,9M), MTP2 (143,4M). Kalıcı checkpoint
altyapısı kodlandı+testlendi (mirror+sha256+retention+auto-resume,
varsayılan kapalı). Faz 0 GPU bütçesi bekliyor.

**V6 hazırlık aşaması (2026-12-15):** SFT validation masking
düzeltildi (validation artık completion maskesiyle — tiny entegrasyon
testinde maskeli validation kaybı düştü); checkpoint seçim metriği
maskeli loss oldu. Marker sınırı: çekirdek arama + ayraç token
kümeleriyle sağlamlaştırıldı (birleşik token durumları testli).
Öğretmensiz programatik veri üretimi (`scripts/gen_synthetic_math.py`):
doğrulanabilir aritmetik/word/sequence/logic/algoritma şablonları,
exact dedup (üretim içi + havuz math), eval deseni koruması;
TR matematik 2,9M → **26,7M**, EN matematik +6,7M token. Deney
protokolü `docs/v6-experiment-protocol.md`'ye yazıldı (P0/P1 aşamalı
eleme, 4 eşitlik ekseni, MTP faktöriyeli). Mirror geçici-dizin
uyarısı eklendi. Mimari implementasyonu yok, GPU harcanmadı.

**V6 teknik hazırlık (2026-12-15):** Veri görevleri dataset ajanına
devredildi (`docs/dataset-agent-handoff.md`). Mimari adayların
parametre/FLOP/KV sayıları kodla doğrulandı
(`docs/v6-architecture-designs.md`): loop2 2,08G tok FLOP,
recurrent 2,97G, deep-narrow aktivasyonu ~1,54× (b32 sığmaz),
wide-shallow 0,53×; eşit-FLOP pilot adımları hesaplandı.
Faz 0 betiği güncel API ile uyumlu (CPU smoke yeşil), SFT yolları
denetlendi, mirror'a checksum-doğrulamalı otomatik geri yükleme
eklendi (birincil kayıpsa en yeni geçerli ayna). 135M sınıfı
literatür özeti `docs/v6-small-models.md`'de (SmolLM/SmolLM2/
MobileLLM/GPT-X2.5; öğretmenli filtre/sentetik kullandıkları
ayrımı işaretli). GPU harcanmadı, mimari değişmedi.

## Yolculuk günlüğü: nelerle karşılaştık?

Bu bölüm "ne yaptık"tan çok "ne yaşadık"ı kayda geçirmek için var;
ileride aynı hataları tekrar etmemek için yazıldı.

![Yolculuk zaman çizelgesi](figs/timeline.svg)

### İlk koşu: kayıp düştü, konuşma öğrenilmedi

İlk deneme (C filtre/tokenizer + 13 katmanlı PyTorch transformer,
157K adım, ~1,29B token) düzenli iyileşen bir validation kaybıyla
bitti ama üretim kalitesi düzelmedi: model "Türkiye'nin başkenti"
sorusuna Bolu/Tokat diyordu. 100K adımdan sonra kayıp platoya
oturmuştu. İlk koşunun kodu, verisi ve checkpoint'leri silindi;
elimizde yalnızca bu döküman ve dersler kaldı. Bu deney projenin
ana kuralını koydu: **kayıp tek başına kalite değildir**, üretim
probları ve görev-temelli ölçüm şarttır.

### Veri duvarı

- İlk derlemin kalitesi yapısal filtreden geçse de anlamsal olarak
  zayıftı (spekülatif kozmoloji yazıları, eski forum kayıtları).
  Filtreye dil/kopya/uzunluk denetimleri ve kaynak bazlı kalite
  disiplini sonradan eklendi.
- TR verisi her aşamada darboğazdı: havuz ilk 869M token'dı.
  Fine-News'un ikinci toplu örneklemesi %67 örtüşme çıkardı;
  dedup olmadan eklemek, aynı haberleri tekrar eğitmektir.
  (İkinci genişletmede örtüşme %40'a indi; TR 2,545B oldu.)
- The Stack shard'larında Windows Defender iki kez birer
  reverse-shell örneğini karantinaya aldı: veri taraması artık
  rutin işlemin parçası ve klasörler için dışlama tanımlı.

### Hız ve altyapı duvarları

- FP8 yolu TorchAO+compile altında 2. adımda NaN verdi (A100'de
  native FP8 tensor çekirdeği de yok) — konu kapandı.
- Chunked LM-head deneyi compile'ı baypas edip yavaşladı, geri alındı.
- Adım-başı `.item()` senkronları hızı fark edilir biçimde yiyordu;
  sonluluk kontrolleri log/checkpoint anına taşındı.
- Colab A100 tahsisi aralıklı 503 verdi; zip yükleme ve `liger`
  kurulumu ilk v3 denemesinde patladı, başlatıcı betik bunu
  kendiliğinden halledecek şekilde düzeltildi.
- Pilot koşusunda exec bağlantısı koptu ama süreç VM'de koşmaya
  devam edip tamamladı — çıktıları indirirken bunu doğrulamak şart.

### Negatif sonuçlar (ve kurtaran fikirler)

- **Loop:** eğitimsiz tam-tekrar holdout kaybını 2,575'ten 2,924'e
  bozdu. Literatürdeki sönümlü alt-adım (RK) varyantı bozulmayı
  ~0'a indirdi ama LM kazancı vermedi — hat kapatıldı.
- **SGF-lite:** yerel testlerde kazanç çıkmadı (park edildi).
- **MTP:** yardımcı başlık kaybı ana kaybı pilotda +0,077 nat
  kötüleştirdi ve adımı %65 yavaşlattı — tarife girmedi.
- **Ternary:** ternary++ şemaları 131M tokenda 5,7 bandında felaket
  çıktı. Kurtaran fikir **anneal takvimi** oldu: düz asym2'de
  nicemlemeyi ilk yarıda kademeli devreye almak farkı +0,09'a indirdi.
- **SFT:** format öğretmen ama bilgi öğretmen değil; 6 epoch
  overfit etti (validation 1,038 → 1,351) ve olgu cevapları
  (Paris→Castellaneta, Ankara→Pekin) düzelmedi.

### Bağımsız denetim kazaları

- Holdout'un yanlışlıkla eğitim verisiyle çakışması, TR manifestinde
  555 satır `record=0` hatası, resume'da batcher RNG'sinin
  kaybolması ve bir pilot kolunun yarı token bütçesiyle koşması
  dış denetimde bulundu ve düzeltildi. "Ölçüm güvenilirliği"
  koşulardan önce gelir kuralı buradan doğdu.

### Bütçe ve platform gerçekliği

- Kaggle entegrasyonu tamamen iptal edildi (hesap açma/CLI/token
  dahil her şey kaldırıldı).
- Evren (72× H200) umudu fiyatlandırmayla söndü: 130 kredi ≈ 1 saat
  8-GPU düğüm; 1B koşusu bakiyenin ~14 katı kredi istiyor.
- Colab bakiyesi (≈72 CU) her kararı token bütçesinden önce
  belirledi: 150M'de tam Chinchilla yerine bütçe-güvenli 2,29B
  token seçildi ve periyodik checkpoint yedekleri devreye alındı.
  (Oturumun açık kalıp kredi yakması korkusu da bu disiplinden
  doğdu: iş bitince oturum kapatılır, yedekler alınır.)

### Araçların dili sorunu

Python ile yazılan subset builder 40+ dakikaya yaklaşırken paralel
sürüm MemoryError ile öldü. Aynı iş Rust'ta tek geçiş + paralel
hash ile 363 saniyede bitiyor ve birebir aynı seçimi üretiyor.
Ders: ağır veri işi başından Rust'ta yazılır; Python yalnızca
orkestrasyonda kalır.

**Kod denetimi düzeltmeleri (2026-12-15):** Bağımsız derin kod
denetiminin doğrulanan bulguları giderildi ve Colab CPU'da 168
test yeşil: learn_scale+lattice kurulum sırası çakışması, sym13
learn-scale'in 5 seviyeye düşmesi, adapt bit-maliyeti hesabı,
anneal sırasında debias ölçeklemesi, EMA'nın forward dışına
alınması (checkpointing/accumulation etkileşimi), init_from'a
tokenizer parmak izi kontrolü, resume ayar doğrulaması,
validation batcher'ın tembel kurulumu, eğitim penceresi ile
model bağlamının ayrılması, log_alpha'nın yanlış optimizer
grubuna girmesi, stream örneklem ağırlıklarının pencere
sayısıyla düzeltilmesi, sözlük doğrulaması, beam search'ün
canlı ışınları da havuza alması ve cache kopyasında dilim-önce
sıralama. Ertelenenler: static KV'de yerel pencere ring-buffer'ı,
gerçek düşük-bit çıkarım motoru, SGF/latent yollarındaki
riskler (park halinde), audit aracının RAM ölçeği.

## Hâlâ eksik olanlar

- Ham derlemin kaynakları ve lisansları `research/corpus-plan.md`'de
  belgeli; makalede kaynak başına atıf ve lisans tablosu eklendi
  (`docs/paper.md` §3.2). HF sürümünde yeniden gözden geçirilecek.
- Kurum yok: yazar bağımsız araştırmacı olarak belirtildi (1-2 kişi).
- Makale şekilleri tamam: kayıp eğrisi, mimari şema
  (`docs/figs/architecture.svg`), veri hattı şeması
  (`docs/figs/pipeline.svg`).
- Üretim kalitesini ölçecek insan değerlendirmesi ya da Türkçe alt-görev seti yok.

Bu döküman ilk koşunun kaydıdır. İlerledikçe yeni bulgular buraya, aynı sade dille
eklenecek.
