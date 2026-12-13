# Derlem Planı: İki Dil, Beş Kategori, MIT Lisansı

**Tarih:** 2026-12-13
**Kararlar:** Yalnızca MIT lisanslı Hugging Face veri setleri; Türkçe ve
İngilizce token sayısı eşit; her dilde beş kategori (kod, matematik, tarih,
kültür & edebiyat, genel). Kategori payları: genel %40, kültür %20, tarih %15,
kod %15, matematik %10 (görülen token üzerinden). Matematik biçimi karışık:
problem+çözüm ve ders anlatımı birlikte. Lisanslar bu not yazılırken HF API
kartlarından tek tek doğrulandı (2026-12-13).

## 1. Düzen

```
data/raw/
├── tr/{code,math,history,culture,general}/
└── en/{code,math,history,culture,general}/
    shard_00000.txt ...
```

Filtre her dil+kategori dizinine ayrı koşulur; dil etiketleri
`language_manifest.csv` ile taşınır. Tokenizer, manifest üzerinden iki dili
eşit bayt bütçesiyle örnekler.

Kategori tanımları ve sınır kuralı (öncelik: kod > matematik > tarih >
kültür > genel):

- **kod:** kaynak kod dosyaları ve teknik dokümantasyon. Soru-cevap ve blog
  yazıları genel kategorisine gider.
- **matematik:** problem+adım adım çözüm ve ders anlatımı metinleri (karışık
  biçim). Ham sayısal diziler/tablolar hariç.
- **tarih:** tarihsel olaylar, dönemler, tarihi biyografiler. Güncel haber hariç.
- **kültür:** edebiyat, sanat, gelenekler, yaşam biçimi, güncel biyografiler.
- **genel:** haber, web ve gündelik ansiklopedik metin; yukarıdakilere
  girmeyen her şey.

Kategori kotaları eğitim karışımında hedeflenir (bire bir derlem oranı
değil): genel %40, kültür %20, tarih %15, kod %15, matematik %10. Matematik
kaynakları küçük olduğu için kotası tekrarla (oversampling) karşılanır;
derlem tarafında kopya üretilmez. Kaynağı kategorisiz genel metinde tarih ve
kültür, anahtar-kelime sezgisiyle etiketlenir (TR/EN listeleri hazırlık
adımında); kaynak kategorili ise etiket kaynaktan gelir.

## 2. Doğrulanmış adaylar

### İngilizce

| Kategori | Veri seti | Lisans | Boyut | Not |
| --- | --- | --- | --- | --- |
| matematik | `openai/gsm8k` (train 7.473) | **MIT** ✓ | ~4 MB | Soru+çözüm metni olarak yazılır |
| matematik | `EleutherAI/hendrycks_math` (train ~7.500) | **MIT** ✓ | ~10 MB | Alan bazlı config'ler |
| genel | `segyges/OpenWebText2` | **MIT** ✓ | 35 GB tar | Tümü indirilmez; ilk N kayıt akışla alınır |
| kod | `bigcode/the-stack` | ⚠ `other` (izin veren lisanslarla filtreli içerik, kapılı erişim) | 6 TB | Tamamı **indirilmez**; streaming + karıştırma ile örneklem (faz-1 kodu ~0,6 GB metin) |
| tarih | — | — | — | Ayrı MIT tarih derlemi bulunamadı; genel web metninden anahtar-kelime etiketlemesiyle ayrıştırma planı |

### Türkçe

| Kategori | Veri seti | Lisans | Boyut | Not |
| --- | --- | --- | --- | --- |
| genel | `NumanKaanKaratas/turkish-sentences` | **MIT** ✓ | 1,98M satır, ~102 MB | Cümle kayıtları; hazırlıkta ~600 karakterlik belgelere birleştirilir. ⚠ İlk kayıtların denetimi: metin doğal korpus değil, eşanlamlılık/morfoloji alıştırması görünümünde yapay cümleler ("Dişi aslanın dişi kırıldı…"). Kalite denetimi (örneklem insan gözüyle) indirmeden önce şart; uygun bulunmazsa TR genel için lisans esnetme kararı gerekir |
| matematik | `BILGEM-AI/GSM8K-TR` | **MIT** ✓ | 8,5K örnek | EN orijinali de içeriyor; yalnız TR alanları kullanılır |
| matematik (yedek) | `berhaan/Turkish-gsm8k` | **MIT** ✓ | ~8,5K | Topluluk çevirisi; BILGEM tercih edilir |
| kod | — | — | — | MIT'li Türkçe kod derlemi bulunamadı |
| tarih | — | — | — | Genel Türkçe metin yokluğu (bkz. §3) |

Dışlananlar: `HuggingFaceTB/finemath` lisansı **ODC-BY** (MIT değil, elendi);
`metehan777/cc-turkish-fulltext...` içerik değil yalnız URL indeksi (kullanılamaz);
`Skylion007/openwebtext` **CC0** (MIT değil; istenirse istisna kararı gerekir).

## 2b. Uygulamada TR Faz-1 Derlemi (2026-12-13)

İlk gerçek TR derlemi indirildi ve filtrelendi (limitler: genel 80.000 makale/
haber hedefi, tarih/kültür 5.000'er, matematik tamamı). Makaleler filtrede
paragraflara bölündüğü için kayıt sayısı makale sayısından büyüktür.

| Kategori | Kaynak | Kabul edilen kayıt | Boyut | Dil dağılımı |
| --- | --- | ---: | ---: | --- |
| matematik | GSM8K-TR (MIT) | 8.712 | 4,6 MB | tr ağırlıklı |
| tarih | Wikipedia-TR anahtar-kelimeli | 54.082 | 38,8 MB | tr 53.367 |
| kültür | Wikipedia-TR anahtar-kelimeli | 45.573 | 31,7 MB | tr 44.842 |
| genel | Wikipedia-TR + Fine-News TR | 267.288 | 214,9 MB | tr 261.453 |
| **toplam (ara koşu)** | | **375.636** | **289,9 MB** | ~%98 tr |

Tahmini benzersiz token: ~85M (290 MB / ~3,4 bayt/token) — tokenizer
verimliliğiyle netleşecek. Faz-1 hedefi (dil başına 500M) için bir sonraki
ölçek adımı Wikipedia-TR'nin tamamı (~630K makale) + Fine-News TR
genişletmesidir; kod kategorisi TR'de yok (bkz. §3-3).

**Toplu koşu (2026-12-13, nihai):** Genel + haber havuzları tekilleştirilerek
bir kez filtrelendi (küresel dedup), kayıtlar anahtar kelimeyle
tarih > kültür > genel önceliğiyle ayrıldı:

| Kategori | Kayıt | Boyut |
| --- | ---: | ---: |
| genel | 889.946 | 712,9 MB |
| tarih | 477.184 | 622,9 MB |
| kültür | 195.108 | 199,3 MB |
| matematik | 8.712 | 4,6 MB |
| **toplam** | **1.570.950** | **1.539,7 MB** |

Dil dağılımı: tr 1.537.199 (%97,9), en 16.378, other 16.477, und 896.
Tahmini benzersiz token ~450M — 500M hedefinin yakınında (net sayı
tokenizer verimliliğiyle ölçülecek). **Not:** Tarih payı (%40) hedefi (%15)
aşıyor; "tarih/dönem" gibi yaygın kelimeler genel metinlerde de geçiyor.
Sınıflandırma inceltilmeli (birden çok farklı anahtar kelime şartı veya
başlık ağırlığı) — filtreleme sonrası iyileştirme işi olarak kayıtlıdır.
Kod kategorisi TR'de yok (bkz. §3).

**Tokenizer ve tokenize havuz (2026-12-13):** Sözlük, TR+EN birleşik
manifestiyle dengeli örneklemeyle eğitildi (16.384 giriş, 58,6 sn).
Tokenize havuz: **743,7M token** (TR 468,4M, EN 275,3M; EN büyütmeyle
güncel sayı §2d'de). Fertility ölçümü
(`scripts/fertility.py`): TR 2,58 token/kelime (3,00 karakter/token),
EN 2,77 token/kelime (3,07 karakter/token) — iki dilde de dengeli;
16K sözlük faz-1 için yeterli, büyütme kararı ölçüm tekrarıyla verilecek.

**Toplu indirme güncellemesi (2026-12-13):** Wikipedia-TR'nin tamamı
(534.987 makale, 918 MB → `raw/tr/general/`) ve Fine-News TR'den 300.000
haber belgesi (754 MB → `raw/tr/general-news/`) indirildi. Kategori
dizinleriyle birlikte ham TR metin toplamı ~1,75 GB'dır; ~500M token
hedefi ham hacim olarak karşılanmıştır (net benzersiz token, kategori
çakışmaları ve filtre kayıpları sonrası tokenizer/alt-küme adımında ölçülecek).
Tarih/kültür dizinleri Wikipedia-TR'nin anahtar-kelimeli alt kümeleridir
(aynı makaleler genel havuzunda da vardır; nihai derlem dedup'lanacak).
Filtreleme toplu indirme sonrası, toplu olarak yapılacaktır.

## 2c. Uygulamada EN Faz-1 Derlemi (2026-12-13)

Aynı tarif İngilizceye uygulandı (limitler: genel 80.000 belge, tarih/kültür
20.000'er anahtar-kelimeli belge, kod 120.000 dosya, matematik tamamı):

| Kategori | Kaynak | Kabul edilen kayıt | Boyut |
| --- | ---: | ---: | ---: |
| matematik | GSM8K + Hendrycks MATH (MIT) | 16.680 | 8,9 MB |
| tarih | OpenWebText2 anahtar-kelimeli | 233.990 | 122,9 MB |
| kültür | OpenWebText2 anahtar-kelimeli | 212.332 | 110,3 MB |
| genel | OpenWebText2 | 625.213 | 345,1 MB |
| kod | The Stack (Python, lisans filtreli) | 646.451 | 506,3 MB |
| **toplam** | | **1.734.863** | **1.093,5 MB** |

Dil etiketi dağılımı: en ~1.580.000, other ~160k (kod ağırlıklı), tr ~3.100.
Tahmini benzersiz token ~270M (1,09 GB / ~4 bayt). TR+EN faz-1 havuzu
toplam ~2,63 GB metin / ~720M token tahminidir.

**Çakışma notu:** EN tarih/kültür belgeleri genel havuzun da içindedir
(aynı akıştan anahtar kelimeyle seçildiler); kod kayıtları dosya içi
parçalardır. Nihai derlemde tokenize öncesi küresel dedup şarttır;
kategori ataması tek kayıtta tek kategoriyle sonuçlanmalıdır.

## 2d. EN Büyütme (2026-12-13)

Genel havuz 80.000 → **320.000 belge**, kod 120.000 → **250.000 dosya**
indirildi; filtre + tek-havuz ayrımı yeniden koşuldu:

| Kategori | Kabul edilen kayıt | Token (v2 sözlük) |
| --- | ---: | ---: |
| genel (tek-havuz öncesi) | 2.276.376 | — |
| genel | 1.383.892 | 180.392.304 |
| tarih | 386.425 | 92.576.268 |
| kültür | 506.059 | 89.289.275 |
| kod | 1.289.459 | 316.499.237 |
| matematik | 16.680 | 3.716.012 |
| **EN toplam** | **3.582.515** | **682.473.096** |

TR havuzu değişmedi (468.449.957 token). **Toplam tokenize havuz:
1.150.923.053 token** (eskisi 743,7M). Sözlük v2 korundu (TR tokenları
bozulmasın diye EN yeniden tokenize edildi). Alt kümeler yeniden kuruldu:
50M unique 546,4M / 2 epoch; 150M unique 818,8M / 4 epoch; 300M-1B unique
1.092,6M (havuzun holdout-hariç tamamı) / 4 epoch.

**Defender olayı:** Kod filtresinde `raw/en/code/shard_00444.txt` Windows
Defender tarafından `Trojan:Python/ReverseShell.SA` olarak karantinaya
alındı (Stack'teki gerçek bir reverse-shell örneği; çalıştırılmadı,
filtre yarıda kesildi ve kod manifesti yazılamadı). Kalan ham kod temiz
tarandı, filtre yeniden koşuldu. Benzer kesintileri önlemek için veri
dizinlerine Defender exclusion'ı yükseltilmiş PowerShell'den eklenmeli:
`Add-MpPreference -ExclusionPath D:\projects\bozkurt\data\filtered,D:\projects\bozkurt\data\tokenized,D:\projects\bozkurt\data\subsets`
(metin verisi hiçbir zaman çalıştırılmıyor).

`build_en_corpus.py` ayrıca idempotent yapıldı (havuz zaten ayrılmışsa
mevcut birleşik manifesti koruyup yalnız math+kod satırlarını tazeler).

## 3. Kararlar (2026-12-13 verildi)

1. **Wikipedia-TR (CC BY-SA) onaylandı** — TR genel/tarih/kültürün bel kemiği;
   lisans makalede şeffafça belirtilecek, atıf şartı karşılanacak.
2. **The Stack istisnası onaylandı** — izin-veren içerikli, kapılı erişim
   HF üzerinden açılacak; kod kategorisi buradan örneklenir.
3. **Fine-News TR dahil edildi** — lisans etiketsizliği makalede not edilecek;
   tarih/kültür anahtar-kelimeli taramada ikincil kaynak.

Kalan tek açık nokta: TR kod kategorisi ayrı kaynaktan doldurulmayacak;
kod `en/code` altında toplanır, TR token eşitliği genel/tarih/kültür
paylarıyla tutturulur.

## 3b. Eski karar bekleyen noktalar (kayıt amaçlı)

Üç eski açık nokta:

1. **Kod kategorisi (EN):** The Stack içerik olarak izin veren lisanslı
   (MIT/Apache/BSD) kodlardan filtreli ama HF etiketi `other` ve kapılı
   (e-posta + şart kabulü). Katı MIT kuralı istenirse alternatif küçük
   MIT kod derlemleri aranmalı; esnetilirse The Stack'ten akışla örnekleme
   (örn. ilk ~2 GB Python dosyası) yeterlidir.
2. **Türkçe genel metin kıtlığı:** Katı MIT altında TR kültür/tarih için tek
   hazır aday `turkish-sentences` (kalite denetimi şart). Daha güçlü bir TR
   metni istenirse lisans kuralının esnetilmesi gerekir (örn. CC BY / CC BY-SA
   Wikipedia-TR) — bu kullanıcı kararıdır, varsayılan MIT kalır.
3. **Kodun dili:** Kod çoğunlukla İngilizce yorum/içerik taşır. Tasarım
   önerisi: kod kategorisi `en/code` altında toplanır; TR tarafının token
   eşitliği, kültür/tarih payı artırılarak tutturulur. Alternatif: kod iki
   dile de sayılır ama TR kod kotası Türkçe yorumlu dosya taramasıyla doldurulur.

## 4. Hedef büyüklük (1. faz)

- Toplam tekil token hedefi: ~1 milyar (dil başına ~500M), 50M modelin
  Chinchilla bütçesine uygun; büyük boyutlar aynı derlemi çoklu dönemle
  tekrarlayacak ya da derlem genişletilecek.
- Kategori token payları (dil başına ~500M üzerinden): genel ~200M,
  kültür ~100M, tarih ~75M, kod ~75M, matematik ~50M (küçük kaynaktan tekrarla).

## 5. İndirme scripti

`scripts/download_corpus.py` (bağımlılık: `requirements-corpus.txt`):

- Kayıt defteri yalnızca lisansı doğrulanmış ve etkin adayları içerir;
  kapılı/esnetme bekleyenler `enabled=False` işaretli ve açıklayıcı hata verir.
- Matematik: "Soru/Cevap" (TR) ve "Question/Answer" (EN) metin biçimi.
- Cümle derlemi: ardışık cümleler ~600 karakterlik belge hâline birleştirilir.
- Shard yazımı ~4 MB'da bir dönüşümlü (`shard_00000.txt`...), kayıtlar boş
  satırla ayrılır (filtre/tokenizer sözleşmesiyle aynı).

## 6. Kaynaklar

HF API kartları (2026-12-13 doğrulaması): `openai/gsm8k`, `EleutherAI/hendrycks_math`,
`segyges/OpenWebText2`, `bigcode/the-stack`, `NumanKaanKaratas/turkish-sentences`,
`BILGEM-AI/GSM8K-TR`, `berhaan/Turkish-gsm8k`, `HuggingFaceTB/finemath` (elendi).
