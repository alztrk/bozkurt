# Bozkurt: Tek GPU ile Sıfırdan Yaklaşık 50 Milyon Parametreli Bir Dil Modeli Geliştirme Deneyimi

**Alican Öztürk**
Öğrenci — [TBD: kurum]

## Özet

Bu çalışmada tek bir tüketici sınıfı grafik işlem birimi (RTX 3060, 12 GB) kullanılarak
yaklaşık 50 milyon parametreli, yalnızca kod çözücü (decoder-only) bir dil modelinin
sıfırdan geliştirilmesi sırasında edinilen deneyimler belgelenmektedir. Model; özgün
bir transformer uygulaması, BPE yerine en uzun eşleşmeli bayt n-gram sözlüğüne dayalı
özel bir belirteçleyici (tokenizer), yerel olarak derlenen paralel C araçlarıyla
filtrelenmiş bir metin derlemi ve PyTorch tabanlı bir eğitim hattından oluşmaktadır.

157.000 eğitim adımında ve yaklaşık 1,29 milyar işlenmiş belirteçte doğrulama kaybı
3,27'ye (şaşkınlık ≈ 26,3) inmiştir. Bununla birlikte nitel inceleme, kayıptaki
iyileşmenin kullanılabilir metin üretimine dönüşmediğini ortaya koymuştur. Bu nedenle
çalışmanın temel katkısı, elde edilen modelin kalitesinden çok, süreç boyunca
karşılaşılan sorunların ve alınan kararların ölçümlere dayalı kaydıdır: Windows
ortamında FlashAttention kurulumu, paylaşılan bir GPU üzerinde güvenilir kıyaslama
koşullarının sağlanması, model verimliliği hesabında seyrek tepe değerinin yanlışlıkla
yoğun değer yerine kullanılması, doğrulama kümesinde yakın-kopya kirlenmesi, uzun
bağlamda döner konum kodlamasının (RoPE) ekstrapolasyon çöküşü ve ölçekleme yöntemi
(YaRN) ile kısmi toparlanma, son olarak da derlem kalitesinin model davranışına etkisi
bu kaydın ana başlıklarıdır.

**Anahtar sözcükler:** dil modeli eğitimi; tek GPU; sıfırdan transformer; belirteçleme;
kıyaslama yöntemi; veri denetimi; döner konum kodlaması; bağlam uzatma

## 1. Giriş

Büyük dil modelleri üzerine yapılan çalışmalarda çoğu zaman görünmez kalan pratik
sorunlar — ortam kurulumu, bellek sınırları, ölçüm gürültüsü ve veri kalitesi —
küçük ölçekli, tek donanımlı bir geliştirmede belirleyici hâle gelmektedir. Bu yazı,
Bozkurt projesinin ilk eğitim koşusunda yaşananları bir deneyim ve ölçüm kaydı olarak
sunmaktadır. Amacımız bir üstünlük iddiası ileri sürmek değil; hangi kararın hangi
kanıtla alındığını, hangi kanıtların yetersiz kaldığını ve hangi hedeflere
ulaşılamadığını açıkça ortaya koymaktır.

Projenin hedefi, Türkçe ağırlıklı ve tutarlı metin üretebilen küçük bir dil modeli
geliştirmekti. Bu hedefe ilk koşuda ulaşılamadığı bulgusu, sonuçların ayrılmaz bir
parçasıdır: yaklaşık 100.000 adımdan sonra doğrulama ölçütleri plato yapmış, sabit
rastgele tohumlu Türkçe istemler tutarlı ve olgusal olarak doğru devamlar üretememiştir
(Bölüm 6).

Yazının geri kalanı şu biçimde düzenlenmiştir: Bölüm 2 veri hattını, Bölüm 3 mimariyi
ve eğitim düzeneğini, Bölüm 4 donanım kıyaslamalarını, Bölüm 5 uzun bağlam deneylerini,
Bölüm 6 eğitim eğrisini ve üretim kalitesi bulgusunu, Bölüm 7 derlem kalite denetimini
ve Bölüm 8 karşılaşılan sorunlar ile çıkarılan dersleri sunmaktadır. Bölüm 9
sınırlılıkları, Bölüm 10 ise sıfırdan yeniden kurulacak bir sonraki koşunun planını
özetlemektedir. Makalede bildirilen sayıların tamamı proje içindeki ölçüm günlüklerinden
doğrulanmıştır; ham günlükler ve kronolojik deney kayıtları ek dosyalarda saklanmaktadır.

## 2. Veri Hattı

### 2.1 Derlem ve filtreleme

Ham derlem, her biri tek bir metin dosyası (shard) içeren 191 dosyada toplam 4,62 GiB
büyüklüğündedir. [TBD: ham derlemin kaynağı ve lisans bilgisi — yayın öncesi
belgelenmelidir.] Filtreleme, `filter.c` programı ile derlenen ve birden çok iş
parçacığıyla çalışan bir C aracı kullanılarak yapılmıştır. Kural kümesi yalnızca
yapısaldır: en az 200 bayt ve 30 kelime; geçerli UTF-8; harf ve rakam oranının en az
%55 olması; kontrol karakteri oranının en fazla %1 olması; tek bir karakterin
baskınlığının en fazla %45 olması; normalize edilmiş tam kopyaların elenmesi; ayrıca
1 MiB kayıt boyutu üst sınırı. Kopya arama tablosu 256 ayrı kilitli bölüme ayrılmıştır;
shard'lar eşzamanlı işlenirken kayıt sırası korunur. Filtre raporunda 1.622 kayıt
reddedilmiştir: 1.554 tam kopya, 31 az kelimeli kayıt, 30 çok kısa kayıt, 6 kontrol
karakteri gürültülü kayıt ve 1 tekrarlı karakterli kayıt. Filtrelenmiş çıktı 4,61 GiB
büyüklüğündedir.

Bu aşamanın temel sınırlılığı baştan belirtilmelidir: söz konusu filtre, kaynak
itibarını, dil dengesini ya da anlamsal kaliteyi değerlendirmemektedir. Elle yapılan
nokta kontrollerde, uzun ve spekülatif kozmoloji metinlerinin ve eski canlı maç forumu
kayıtlarının filtreyi geçerek derleme dâhil olduğu görülmüştür (Bölüm 7).

### 2.2 Belirteçleyici

Standart bayt çifti kodlaması (BPE) yerine, en uzun eşleşmeye dayalı bir bayt n-gram
sözlüğü kullanılmıştır. Tasarım gerekçeleri hız ve kayıpsızlıktır: 0–255 bayt
kimlikleri her girdiyi temsil edebildiğinden kodlama ve çözme her zaman kayıpsızdır;
256 ile 259 arasındaki kimlikler sırasıyla BOS, EOS, PAD ve UNK özel belirteçleri için
ayrılmıştır. 16.384 girişli sözlük; her shard'dan deterministik bir konumdan eşit bayt
bütçesi (shard başına 256 KiB) örneklenerek, `sıklık × (bayt uzunluğu − 1)` sezgisiyle
sıralanan 2–8 baytlık alt dizilerden oluşturulmuştur.

Bu yaklaşımın bilinen zayıf yönleri şunlardır: BPE birleştirme sıralaması bulunmadığından
üretilen belirteç sayısı en küçük değerde değildir; her shard'a eşit örnekleme yapılması
diller arası denge anlamına gelmez — mevcut derlemin shard'ları dil etiketi taşımadığından
İngilizce ile Türkçe arasındaki oran doğrulanamamıştır; dil dengeli sözlük eğitimi için
araçta ağırlıklı grup örneklemesi sağlayan bir kip bulunmasına karşın bu kip, ilk koşuda
kullanılmamıştır.

### 2.3 Belirteç biçimi ve eğitim/doğrulama bölünmesi

Eğitim girdisi, BTID v2 biçiminde, küçük-uçlu 16 bitlik belirteç akışlarıdır: ilk 20
baytta biçim sürümü, sözlük boyutu ve sözlüğün 64 bitlik parmak izi tutulur; eğitim
başlamadan önce bu parmak izi doğrulanır. Her doküman BOS ve EOS belirteçleriyle
sınırlanır; boş satır ayırıcıları akışa dâhil edilmez. Toplam 190 dosya 2,56 GiB yer
kaplar ve yaklaşık 1,373 milyar belirteç içerir. Doğrulama ayrımı shard düzeyinde
yapılmıştır (her 20 shard'dan biri); buna göre 1.167.564 eğitim ve 58.069 doğrulama
dokümanı elde edilir.

### 2.4 Doğrulama kümesinde kirlenme denetimi

Eğitim sürerken yapılan denetimde tam-kopya kirlenmesine rastlanmamıştır. Ancak
13 belirteçlik parçacıkların (shingle) örneklenmesine dayalı yakın-kopya taramasında
25 aday saptanmış; bunlardan 6'sının tek bir eğitim dokümanıyla en az %80 oranında
örtüştüğü, kaynak metin incelemesi ve tam parçacık karşılaştırmasında 0,815 ile 0,974
arasında Jaccard benzerlikleriyle doğrulanmıştır. Bu 6 doküman çıkarılarak ayrı bir
"temiz" doğrulama kopyası üretilmiş; yeniden denetimde hiçbir aday eşik değerin üzerinde
kalmamıştır. Bu olay, shard düzeyinde yapılan bölünmenin belge düzeyindeki kopyaları
engellemediğini ve periyodik denetimin gerekliliğini göstermiştir (Bölüm 8).

## 3. Mimari ve Eğitim Düzeneği

### 3.1 Model mimarisi

| Ayar | Değer |
| --- | --- |
| Parametre sayısı | 50.148.864 |
| Transformer bloğu sayısı | 13 |
| Gizli genişlik | 512 |
| Dikkat başlığı sayısı | 8 (baş başına 64) |
| İleri beslemeli katman genişliği | 1.408 (SwiGLU) |
| Konum kodlaması | Döner konum kodlaması (RoPE), taban 10.000 |
| Normalizasyon | Ön-normalizasyon RMSNorm, ε = 1e-5 |
| En uzun sıra uzunluğu | 1.024 belirteç |
| Gömme | Giriş ve çıkış ağırlıkları paylaşımlı; doğrusal katmanlarda yanlılık yok |

Artık (residual) projeksiyonlar, derinliğe duyarlı ölçek ile, standart sapması
`0,02 / √(2 · katman sayısı)` olacak biçimde başlatılır. Yapılandırma katmanı ayrıca
bir dizi deneysel seçeneği desteklemektedir: gruplu sorgu dikkat için anahtar-değer
başlığı sayısı, kayan pencereli ve genel dikkat karışımı, nedensel evrişim katmanları ve
çok-token tahmini başlıkları. Bununla birlikte eğitilen ana model bu seçeneklerin
hiçbirini kullanmaz; söz konusu kod yolları birim testlerle doğrulanmış olmakla birlikte
bu koşunun sonuçlarına dâhil değildir.

Sorgu ve anahtar vektörlerine RMSNorm uygulanması, literatürdeki kararlılık iddiasına
dayanarak denenmiş ve reddedilmiştir: aynı tohum ve aynı veriyle 100 adımda doğrulama
kaybı 8,5909'dan 8,5973'e çıkarken verim saniyede 51.804 belirteçten 47.215 belirtece
düşmüştür. Tek tohumlu kısa bir pilot, genel bir yargı için yetersizdir; karar, gözlenen
kalite kazancının yokluğu ve yaklaşık %8,9 verim kaybı üzerinden verilmiştir.

### 3.2 Eğitim düzeneği

Eğitim; bellek-eşlemeli (mmap) belirteç dosyalarından sabit uzunluklu pencereler
örnekler. BF16 otomatik karışık hassasiyeti, kaynaşmış AdamW iyileştiricisi, gradyan
kırpma ve ısınma ile kosinüs öğrenme hızı çizelgesi (başlangıç değeri 3×10⁻⁴)
kullanılır. Denetim noktaları (checkpoint) atomik olarak yazılır; kaldığı yerden devam
etme, iyileştirici durumunu ve rastgele durumları geri yüklerken, uyumlu ağırlıklardan
yeni bir aşamaya (örneğin bağlam uzatma) geçmek de mümkündür. Her koşu; adım süresi,
saniyedeki belirteç sayısı, gradyan normu, öğrenme hızı, GPU kullanımı ve bellek tepe
değerlerini JSONL biçimindeki günlük dosyasına kaydeder.

Pencere örneklemesi için iki kip sağlanmıştır: varsayılan `stream` kipi, paketlenmiş
belirteç akışında doküman sınırlarını kesen pencerelere izin verir; `document` kipi ise
her pencerenin tek bir doküman içinde kalmasını sağlar. İki kip arasındaki 100'er adımlık
pilot karşılaştırma sonuçsuz kalmıştır (doğrulama kaybı 3,275'e karşı 3,269); bu nedenle
ana koşu varsayılan kip ile sürdürülmüş ve bu soru açık bırakılmıştır.

### 3.3 Koşunun özeti

| Aşama | Adım | İşlenen belirteç sayısı |
| --- | --- | --- |
| İlk koşu | 10.000 | 81,9 milyon |
| Devam koşusu | 100.000 | 819,2 milyon |
| İkinci devam koşusu | 157.100 | 1.287 milyar |

Koşular tohum 17, yığın boyutu 8, sıra uzunluğu 1.024, BF16 hassasiyeti ve
FlashAttention arka ucuyla gerçekleştirilmiştir. Son adımda öğrenme hızı
1,8×10⁻⁶ değerine inmiştir ve işlenen belirteç sayısı, derlemin toplam belirteç
sayısının yaklaşık %94'üne karşılık gelmektedir; koşu fiilen yaklaşık bir tam
dönüş (epoch) sürmüştür. Bu noktada, küçük örneklemli periyodik doğrulama kaybı
3,183 (şaşkınlık 24,13) olarak ölçülmüştür; aynı checkpoint'in daha büyük, sabit
örneklemli değerlendirmedeki karşılığı yaklaşık 3,27'dir. İki ölçümün birbirinin
yerine kullanılmaması, bu çalışmada metrik disiplini açısından yinelenen uyarılardan
biridir.

## 4. Donanım ve Kıyaslama Bulguları

Ölçümler, model ve kayıp hedefinin birlikte derlendiği, gerçek veri pencerelerinin
kullanıldığı ve her ölçümden önce üç ısınma adımının bırakıldığı bir düzende alınmıştır.

**Yığın boyutu taraması.** 120 ölçümlü adımda yığın boyutu 8 için saniyede 52.346
belirteç (2,82 GiB ayrılmış / 3,05 GiB rezerve), 24 için 56.105 belirteç (7,06/7,47 GiB),
28 için 56.671 belirteç ve 36 için 56.668 belirteç ölçülmüştür. Verim kazancı plato
yaparken bellek gereksinimi artmaktadır; bu nedenle düşük bellek kullanımına karşın
saniyede 50.000 belirteci aşan yığın boyutu 8, ana koşuda kullanılmıştır.

**Dikkat uygulamaları.** Aynı koşullarda doğrudan FlashAttention 2 uygulaması, PyTorch
SDPA uygulamasına karşı iki bağımsız tekrarın ikisinde de yaklaşık %8 daha hızlı
bulunmuştur (saniyede 52.492'ye karşı 48.391 belirteç ve 52.183'e karşı 48.355 belirteç);
bellek kullanımı iki uygulama için de aynıdır. Windows tekerleklerinde yerleşik Flash
SDPA çekirdeği bulunmadığından FlashAttention, resmî olmayan bir topluluk tekerleğiyle
yalıtılmış bir ortamda denenmiştir. Bu kırılgan kurulum, ortamın proje kökünde
sabitlenmesine ilişkin kararın gerekçelerinden biridir (Bölüm 8).

**Derleme kipleri.** Model ve kaybın birlikte derlenmesi, sentetik yığınlarda verimi
saniyede 49,7 bin belirteçten 52,4 bin belirtece çıkarmış ve rezerve belleği
4,32 GiB'den 3,05 GiB'ye indirmiştir. CUDA grafiği kullanan `reduce-overhead` kipi %1'in
altında kazanç sağlamış ve varsayılan yapılmamıştır. Dört adımlık CUDA profillemesinde,
FlashAttention ileri çekirdeği öz-zamanın yalnızca %3,7'sini oluşturmuştur; bu durum,
dikkat çekirdeğine yönelik mikro iyileştirmelerin tavanının sınırlı olduğunu, ileri
beslemeli katman ve sözlük projeksiyonu çarpımlarının öncelikli adaylar olduğunu
göstermektedir.

**Ölçüm kirliliği.** Paylaşılan masaüstü GPU'su, kıyaslamaları sessizce bozabilmektedir.
Boşta %25 GPU kullanımı gözlenirken yığın boyutu 36 için ölçülen verim, 56,7 bin
belirteç/sn değerinden 20,2 bin belirteç/sn değerine düşmüş ve toplam aygıt belleği
12.079/12.288 MiB düzeyine ulaşmıştır. Buradan çıkarılan kural şudur: büyük yığın
boyutu ölçümleri yalnızca boşta bir GPU üzerinde ve yinelenerek alınmalıdır.

**Model verimliliği hesabı uyarısı.** Yaygın olarak alıntılanan "101 TFLOP" değeri,
destekli seyrek Tensör Çekirdeği yolunun tepe değeridir. Yoğun BF16 tavanı; 28 işlem
birimi, saat başına birim başına 512 yoğun çarpma-toplama işlemi ve 1,78 GHz referans
saati üzerinden türetildiğinde yaklaşık 51,0 TFLOP/sn bulunur. Seyrek tepe değerinin
yoğun eğitimde payda olarak kullanılması, verimlilik oranını yaklaşık iki katına
şişirir. Bu çalışmada verimlilik, yaklaşık işlem sayacı üzerinden tahminî olarak
raporlanmış ve paydası açıkça belirtilmiştir.

## 5. Uzun Bağlam Deneyleri

Model yalnızca 1.024 belirteç uzunluğuyla eğitildiği için 4.096 ve 8.192 belirteçli
bağlamlarda elde edilen sonuçlar, sıfırdan ekstrapolasyondur; eğitilmiş uzun bağlam
kalitesine ilişkin kanıt değildir. 100.000 adımlık checkpoint üzerinde, aynı
deterministik pencerelerde elde edilen karşılaştırma aşağıdadır:

| Bağlam uzunluğu | RoPE düzenlemesi | Kayıp | Şaşkınlık | Belirteç doğruluğu |
| --- | --- | --- | --- | --- |
| 1.024 | Ölçeksiz | 3,294 | 26,95 | %36,38 |
| 4.096 | Ölçeksiz | 4,941 | 139,86 | %17,92 |
| 4.096 | YaRN (4×) | 3,478 | 32,40 | %33,71 |
| 8.192 | Ölçeksiz | 5,352 | 211,12 | %13,33 |
| 8.192 | YaRN (8×) | 3,502 | 33,18 | %33,59 |

YaRN düzenlemesi, 4.096 belirteçte kaybı %29,6, 8.192 belirteçte %34,6 azaltmış;
ölçülen bellek kullanımı değişmemiştir. Çalışma zamanı bedeli yaklaşık %1,4 olarak
ölçülmüştür. Aynı eğilim 28.000, 34.000 ve 70.000 adımlık checkpoint'lerde de gözlenmiştir
(4.096 belirteçte şaşkınlık yaklaşık 137'den yaklaşık 38'e inmiştir). 1.024 belirteçte
gözlenen küçük kötüleşme kabul edilebilir bulunmuştur.

Sabit 512 belirteçlik kayan pencere için, tam dikkatle eğitilmiş modele sonradan pencere
uygulanan bir ablasyon, 4.096 belirteçte şaşkınlığı yaklaşık %4,1 artırırken değerlendirme
verimini yaklaşık %18,9 artırmıştır. Bu sonuç, pencereyle eğitilmiş bir modelin beklenen
kalitesi değildir; yalnızca bir başlangıç sinyalidir.

## 6. Eğitim Eğrisi ve Üretim Kalitesi Bulgusu

Sabit 524.288 belirteçlik temiz doğrulama örnekleminde, aynı tohum ve pencerelerle yapılan
değerlendirmeler:

| Adım | Kayıp | Şaşkınlık | Belirteç doğruluğu |
| --- | --- | --- | --- |
| 70.000 | 3,338 | 28,17 | %35,76 |
| 80.000 | 3,317 | 27,57 | %36,07 |
| 100.000 | 3,294 | 26,95 | %36,38 |
| 120.000 | 3,283 | 26,66 | %36,51 |
| 148.000 | 3,273 | 26,38 | %36,69 |
| 156.000 | 3,270 | 26,32 | %36,72 |

İyileşme düzenli olmakla birlikte azalan getirili bir eğri izlemiştir; son 56.000 adımda
kayıp yalnızca 0,068 azalmıştır. Bununla birlikte sabit tohumlu 32 belirteçlik Türkçe
istemler ("Türkiye'nin başkenti", selamlama ve astronomi konulu istemler) bütün aşamalarda
tutarsız ve olgusal bakımdan yanlış devamlar üretmiştir; başkent sorusuna Bolu, Tokat ve
Göztepe ile ilgili, konuyla ilgisiz devamlar verilmiştir. Dolayısıyla
**sonraki-belirteç metriğindeki kazanç, bu ölçekte ve bu veriyle, kullanılabilir metin
üretimine dönüşmemiştir.** Bu uyumsuzluk, yalnızca kayıp değerini raporlayan çalışmaların
gözden kaçırabileceği bir risk olarak kayda geçirilmiştir.

## 7. Derlem Kalite Denetimi

Koşunun sonunda yapılan elle incelemede, yapısal filtrenin anlamsal kaliteyi de eleyeceği
varsayımının yanlış olduğu görülmüştür: spekülatif kozmoloji metinleri ve eski canlı maç
forumu kayıtları, filtrelenmiş derlemin içinde yer almaktaydı. Ayrıca derlemin dil
dağılımı shard'lar arasında etiketli değildir; sözlük eğitimindeki eşit örnekleme, dillerin
dengeli olduğu anlamına gelmemektedir. Bu bulgular, üretim kalitesindeki başarısızlığın
olası — ancak kanıtlanmış olmayan — açıklayıcıları arasında değerlendirilmiştir.
Nedensellik iddiası kurulmamış; bu sorunun, dil etiketli ve kalite bakımından filtrelenmiş
bir derlemle yapılacak karşılaştırmalı koşuda sınanması planlanmıştır.

## 8. Karşılaşılan Sorunlar ve Alınan Dersler

1. **Windows üzerinde FlashAttention.** Ana ortamda derlenmiş SDPA flash çekirdeği
   bulunmadığından, yalıtılmış bir sanal ortamda topluluk tekerleği kullanılmıştır.
   Ancak bu ortam proje dışında, silinen bir klasör altında tutulmaktaydı ve kurulum
   kaybolmuştur. Ders: ortam ve bağımlılıklar proje kökünde sabitlenmeli; silinebilir
   klasörlere dayanılmamalıdır.
2. **Kıyaslama gürültüsü.** Paylaşılan GPU ve arka plan yükü, sonuçları oran olarak
   önemli ölçüde değiştirebilmektedir. Tek ölçümle karar verilmemeli; ısınma adımları,
   yinelemeler ve boşta GPU koşulu sağlanmalıdır.
3. **Verimlilik paydası tuzağı.** Seyrek tepe değeri, yoğun eğitimde payda olarak
   kullanılamaz.
4. **Doğrulama kirlenmesi.** Shard düzeyinde bölünme, belge kopyalarını engellememiştir.
   Parçacık denetimi koşu ortasında eklenmiş ve temiz bölünme üretilmiştir.
5. **Ölçüm karıştırma.** Periyodik küçük doğrulama ile büyük sabit değerlendirme farklı
   büyüklüklerdir; aynı değerlendirme tablosunda birbirinin yerine kullanılmamalıdır.
6. **Uzun bağlamda ekstrapolasyon çöküşü.** Ölçeksiz RoPE ekstrapolasyonu, 4.096
   belirteçte şaşkınlığı yaklaşık 140 düzeyine taşımıştır. YaRN düzenlemesi bunu
   yaklaşık 32 düzeyine indirmiştir; ancak bu sonuç, uzun bağlam yeteneğinin kanıtı
   değildir.
7. **Plato ve üretim kalitesi arasındaki uyumsuzluk.** Kaybın azalması, üretimin
   düzelmesi anlamına gelmez. Sabit istem örnekleri, her aşamada nitel bir denetim
   aracı olarak kullanılmıştır.
8. **Ortam kırılganlığı.** Mutlak dosya yolları dokümantasyona sızmıştı; kodun kendisi
   taşınabilirdi. Koşu sonrası temizlikte bütün yollar göreli hâle getirilmiştir.

## 9. Sınırlılıklar

Bu çalışma tek bir donanım üzerinde (RTX 3060), tek bir ana koşu ve çoğunlukla tek bir
tohum ile yürütülmüştür; ablasyonların bir kısmı kısa pilotlarla sınırlıdır.
Değerlendirme, sonraki-belirteç ölçütleri ve az sayıda elle okunan örnekle sınırlı olup
Türkçe alt-görev kıyaslaması ya da insan değerlendirmesi içermemektedir. Ham derlemin
kaynağı ve lisansına ilişkin bilgilerin yayın öncesi belgelenmesi gerekmektedir.
Kuantizasyon (yapım hâlindeki 4 bit taban ve 2 bit üçlü artık kodlama ile Triton
çekirdeği), kayan pencereli ve genel dikkat karışımı, nedensel evrişim katmanları ve
çok-token tahmini gibi genişletmeler kod düzeyinde mevcut ve test edilmiştir; ancak ana
modele dâhil değildir ve bu yazıda bunlara ilişkin kalite ya da hız iddiası ileri
sürülmemektedir. Matris temsili seçeneklerinin (2:4 seyrekliği, üçlü ağırlıklandırma,
düşük rütbe çarpanlama vb.) ayrıntılı karşılaştırması ayrı bir araştırma notunda
tutulmaktadır.

## 10. Sonraki Koşu Planı

Bir sonraki adım, bu çalışmanın negatif bulgusunu sınayacak biçimde, her şeyin
sıfırdan yeniden kurulmasıdır:

1. Dil etiketli (Türkçe ve İngilizce ayrılmış) ve anlamsal kalite denetimine sahip bir
   derlem oluşturmak; sözlüğü dil dengeli örneklemeyle eğitmek.
2. Mimari de dâhil olmak üzere tüm bileşenleri sıfırdan, adım adım yeniden yazmak;
   her aşamayı birim testlerle doğrulamak.
3. Doküman sınırlı pencere örneklemesini, daha uzun bir pilotla karara bağlamak.
4. YaRN ile 4.096 belirteçlik bir ince ayar aşaması ve uzun-doküman doğrulaması yapmak;
   böylece ekstrapolasyon yerine eğitilmiş uzun bağlam kalitesi ölçülebilecektir.
5. Türkçe üretim kalitesi için sabit bir istem kümesi ve küçük bir insan değerlendirme
   protokolü tanımlamak; kaybı tek başına başarı ölçütü olarak kullanmamak.
6. Bulut GPU ortamında yinelenebilir bir koşu gerçekleştirmek ve ortamı proje içinde
   sabitlemek.

## Ek A. Yinelenebilirlik Komutları

```
python -m unittest discover -s model -p "test_*.py" -v
python -m model.train --steps 10000 --batch-size 8 --compile --attention-backend flash
python -m model.benchmark --batch-size 8 --sequence-length 1024 --steps 120 \
    --compile --attention-backend flash --data datasets/tokenized_16k_v2
py -3.12 -m model.data_audit datasets/tokenized_16k_v2 --context-length 4096
```

## Kaynakça

[TBD: Biçim, kullanılacak yayın şablonuna göre düzenlenecektir. Çalışma sırasında
başvurulan başlıca kaynaklar aşağıdadır.]

1. Qwen3 Teknik Raporu. https://arxiv.org/abs/2505.09388
2. B. Peng ve ark., *YaRN: Efficient Context Window Extension of Large Language Models*.
   https://arxiv.org/abs/2309.00071
3. Gemma 4 Teknik Raporu. https://arxiv.org/abs/2607.02770
4. S. Ma ve ark., *The Era of 1-bit LLMs: All Large Language Models Are in 1.58 Bits
   (BitNet b1.58)*. https://arxiv.org/abs/2402.17764
5. NVIDIA, RTX 3060 teknik özellikleri; NVIDIA Ampere GA10x mimari beyaz kitabı
   (Bölüm 4'teki verimlilik türetiminin kaynağı).
6. Proje içi kayıtlar: kronolojik deney günlüğü, metrik günlük dosyaları ve matris
   temsili seçeneklerine ilişkin araştırma notu.

## Ek B. Yayın Öncesi Kontrol Listesi

- [ ] Ham derlemin kaynağı ile lisans ve kullanım haklarının belgelenmesi
- [ ] Kurum bilgisinin eklenmesi
- [ ] Şekillerin hazırlanması: model mimarisi, veri hattı akışı ve kayıp eğrisi
  (metrik günlüklerinden üretilecektir)
- [ ] İnsan değerlendirmesi ya da Türkçe alt-görev sonuçlarının eklenmesi
- [ ] Kod ve metrik günlüklerinin yayımlanacağı deponun bağlantısının eklenmesi
