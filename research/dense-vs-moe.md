# Dense mi MoE mi? — Bozkurt boyutları için ayrıntılı araştırma

**Tarih:** 2026-12-13
**Güncelleme:** Aynı gün proje kararı verildi: MoE kolu tamamen iptal, tüm boyutlarda tam dense ilerlenecek (bkz. `docs/proje.md`, "Dense mi MoE mi?" bölümü). Bu dosya araştırmanın kaydı olarak duruyor.
**Soru:** 50M, 150M, 300M, 500M, 750M ve 1B boyutlarındaki modeller dense mi
(yoğun) yoksa MoE (Mixture of Experts, uzman karışımı) olarak mı eğitilmeli?
**Kısa cevap:** Ana hat dense. MoE, bu ölçeklerde de — doğru tasarlanıp yeterli
token ile eğitilirse — dense'i geçebiliyor; fakat bizim koşullarımızda (birkaç
milyar token mertebesindeki derlem, tek GPU'da bellek sınırı, adım adım sıfırdan
yazma hedefi) MoE'nin kazanç koşulları henüz sağlanmıyor. (Ara karar MoE'nin
750M/1B'de deney kolu olarak açılmasıydı; aynı gün tamamen iptal edildi.)

Bu not, literatürün ne söylediğini, çelişkili görünen bulguların neden çeliştiğini
ve bu bulguların bizim sayılara nasıl oturduğunu kaydeder.

## 1. MoE nedir, iki sayı neden önemli?

MoE'de ileri beslemeli (FFN) katman, tek bir blok yerine paralel uzman bloklarının
bir havuzuyla değişir. Küçük bir yönlendirici (router), her token için hangi
uzmanların çalışacağını seçer (tipik olarak top-8). İki parametre sayısı vardır:

- **Toplam parametre:** diskte ve bellekte tutulan her şey (optimizer durumu da
  buna göre büyür).
- **Aktif parametre:** token başına gerçekten çalışan kısım (hesap maliyeti buna göre).

Dense modelde ikisi aynıdır. MoE'nin vaadi: toplam kapasiteyi büyütürken token
başına hesabı küçük tutmak. Bedeli: router eğitimi, yük dengeleme ve toplam
parametrelerin hepsinin bellekte durmasıdır.

## 2. Literatür ne diyor?

### 2.1 Clark ve ark. (2022) — azalan getiri

Yönlendirilmiş modeller için ölçekleme yasaları çıkaran bu çalışma, sabit 130 milyar
token ile eğitilen geniş bir model ailesinde uzman sayısını artırmanın getirisinin
azaldığını gösterdi. Sınırlılıkları önemlidir: token sayısı sabit tutulduğu için
MoE'nin "daha uzun eğitilince toparlanır" davranışı görülmez. Sonraki çalışmaların
kendi eleştirisi de tam buradadır.

### 2.2 Ludziejewski ve ark. (2024) — ince taneli MoE ölçekleme yasaları

Bu çalışma, uzman boyutunu da bir ayar değişkeni ("granularity") yaparak yasaları
yeniden kurdu. Bulgular:

- Hesap-bütçesi açısından en uygun ayarlanmış MoE, dense'i her ölçekte geçiyor;
  fark bütçe büyüdükçe açılıyor (öngörü: 10²⁰ FLOP bütçede aynı kalite için
  dense'in yaklaşık 20 katı daha az hesap).
- Uzmanları dense FFN ile aynı boyda yapmak neredeyse hiçbir bütçede optimal değil;
  daha küçük uzmanlar ve daha fazla aktif uzman (top-k büyütme) daha iyi.
- MoE'nin rekabetçi olması için daha uzun eğitim gerekiyor; kısa eğitimde dense
  üstün görünebilir. Clark ve ark.'nın bulgusuyla çelişki buradan kaynaklanır:
  sabit token ile kısa eğitilen MoE, uzun eğitilenin gerisinde kalır.

### 2.3 DeepSeekMoE (2024) — tasarımın iki ilkesi

İnce taneli uzman bölme (daha çok, daha küçük uzman; k büyür) ve paylaşılan uzman
ayırma (her token'ın geçtiği ortak bilgi yolu) birlikte, aynı toplam ve aktif
parametrede klasik GShard MoE'yi belirgin geçti. 2B model 100 milyar token ile,
16B model 2 trilyon token ile eğitildi. Ders: MoE kazancı mimari tasarıma bağlı;
kaba top-2/8-uzman tasarımı eski sonuçlara mahkûm.

### 2.4 FLAME-MoE (2025) — bizim ölçeğimizde kanıt

CMU'nun açık platformu, tam da bizim boyut aralığımızda yedi model yayınladı:
64 uzman, top-8, 2 paylaşılan uzman; 38M aktif / 100M toplamdan 1,7B aktif /
10,3B toplama. Aynı FLOP bütçesindeki dense bazlara karşı altı görevde ortalama
1,8–3,4 puan kazanç bildirdi. Kritik sayı token bütçeleridir:

| Model (aktif/toplam) | Token | Token / aktif parametre |
| --- | --- | --- |
| 38M / 100M | 4,4 milyar | ~116 |
| 98M / 349M | 5,0 milyar | ~51 |
| 115M / 459M | 8,7 milyar | ~76 |
| 290M / 1,3B | 11,4 milyar | ~39 |
| 419M / 2,2B | 11,9 milyar | ~28 |
| 721M / 3,8B | 18,4 milyar | ~26 |
| 1,7B / 10,3B | 23,1 milyar | ~14 |

Yani küçük MoE bile 5–12 milyar token görmeden bu sonuçlar alınamıyor. Dense
Chinchilla oranı (~20 token/parametre) ile karşılaştırınca MoE'nin token açlığı
görülüyor; oran aktif parametreye göre hesaplandığı için toplam parametreye
göre çok daha düşüktür ama mutlak token sayısı yine büyüktür.

### 2.5 Ludziejewski ve ark. (2025) — bellek kısıtı altında MoE

"Joint MoE Scaling Laws" çalışması, sabit bellek bütçesinde MoE'nin dense'i
geçebildiğini gösteriyor (280'den çok deney, 2,7B aktif / 5B toplam parametreye
kadar). Kural özeti: toplam parametre bütçesi sabitse, E ≤ 8 uzmanlı MoE, dense'in
E katı token ile eğitilirse kazanabiliyor. Yani bellek duvarı MoE'yi otomatik
elemiyor; ama bedel yine token sayısı. Bizim kısıtlarımızda token (derlem büyüklüğü
ve duvar saati eğitimi) en kıt kaynak olduğu için bu takas bizim lehimize değil.

### 2.6 Eşit kaynak altında MoE (2025)

Aynı toplam parametre ve aynı hesap bütçesinde MoE'nin dense'i geçebildiğini
gösteren çalışma, sabit bir "optimal aktivasyon oranı" (~%20) bulunduğunu ve veri
yeniden kullanımının (data reuse) MoE'nin ek token ihtiyacını kısmen karşıladığını
bildiriyor. Bu, az veriyle MoE kapısını tamamen kapatmıyor; çok dönemli (multi-epoch)
eğitimin MoE'de dense'den daha az cezalandırıldığını ima ediyor. Yine de bu, henüz
tek çalışma ve bizim ölçeğimizde doğrulanmış değil.

### 2.7 Eğitimde MoE'nin bedelleri

Literatürde tutarlı tekrarlanan pratik sorunlar:

- **Yönlendirici çökmesi:** router birkaç favori uzmana yığılır, diğerleri eğitilmez.
  Yük dengeleme kaybı gerekir (Switch Transformer'da katsayı 0,01; ST-MoE'de 0,001);
  katsayı küçükse çökme, büyükse uzmanlaşma kaybı. DeepSeek-V3 bunu yardımcı kayıpsız
  yanlılık düzeltmesiyle aştı — ek tasarım ve ayar yükü demek.
- **İzleme şarttır:** uzman yük dağılımı, router entropisi gibi göstergeler koşu
  boyunca takip edilmezse verim kaybı sessizce yaşanır.
- **İnce ayar kırılganlığı:** dağıtım kayması router dengesini bozabilir; uzmanların
  %10–30'u hızla kullanılamaz hâle gelebilir (ince ayar deneyimlerinden).
- **Tek GPU'da verim:** uzman paralelliği yokken kazanç yalnızca seyrek hesap;
  küçük yığınlarda (bizde 8×1024 = 8192 token/adım) gruplu GEMM verimi dense matris
  çarpımlarının gerisinde kalabilir.

## 3. Bizim sayılara uygulanırsa

### 3.1 Bellek (yerel 12 GB kart varsayımı)

Eğitim belleğinin sabit kısmı, parametre başına yaklaşık 16 bayttır (fp32 ağırlık +
gradyan + AdamW'nin iki durumu; aktivasyonlar hariç). Dense için:

| Boyut | Ağırlık+gradyan+optimizer | Durum |
| --- | --- | --- |
| 50M | 0,75 GiB | yerelde rahat |
| 150M | 2,23 GiB | yerelde rahat |
| 300M | 4,46 GiB | yerelde rahat |
| 500M | 7,49 GiB | yerelde sıkı |
| 750M | 11,14 GiB | yerelde olmaz, bulut gerekir |
| 1B | 15,05 GiB | bulut gerekir |

MoE'de bu tablo aktif parametreye değil toplam parametreye göredir. Örneğin
"toplam 1B, aktif 290M" bir MoE (FLAME oranlarıyla kabaca 1B sınıfı), bellekte
dense 1B ile aynı yeri kaplar. Hesap tasarrufu belleğe yansımaz; bizim asıl
duvarımız da bellek ve duvar saatidir.

### 3.2 Token bütçesi

Yeni derlemin büyüklüğü henüz belli değil; ilk koşu 1,37 milyar benzersiz token
içeriyordu. FLAME-MoE'nin küçük modelleri bile 4,4–12 milyar token kullandı.
Bizim 150M dense için Chinchilla oranı ~3 milyar token isterken, FLAME oranlarıyla
benzer aktif büyüklükteki bir MoE 5–9 milyar token ister. 300M+ için fark büyür:
MoE kolu ancak derlem ~10 milyar token mertebesine çıkarsa (ya da çok dönemli
eğitim bilinçli kabul edilirse) adil bir yarışa girer.

### 3.3 Karmaşıklık ve adım adım yazma hedefi

Proje, transformer dahil her şeyi adım adım, test ederek yeniden yazıyor. MoE bu
hedefe üç yeni bileşen ekler: router ve dengeleme kaybı, uzman gruplama/seçme
mantığı, router izleme metrikleri. Dense hat bunlardan bağımsız, stabil bir temel
kurar; MoE kolu sonra bu temelin üzerine deney olarak biner. Baz çizgi olmadan MoE
sonucunun yorumu da yapılamaz.

## 4. Karar

**Güncellenmiş karar (2026-12-13): MoE kolu tamamen iptal; tüm boyutlarda tam
dense ilerlenecek.** Aşağıdaki maddeler asıl araştırmadaki ara karardır
(dense ana hat + büyük boyutlarda deney kolu); proje sahibi aynı gün
sadeleştirme isteğiyle kolu tamamen kaldırdı. Gerekçeler (token bütçesi,
bellek, karmaşıklık) aynen geçerlidir; değişen, deney kolunun da açılmayacak
olmasıdır. Güncel kayıt: `docs/proje.md`.

1. (Ara karar) Tüm boyutlarda ana hat dense; MoE kolu 750M/1B'de baz çizgiler
   sonrası açılacaktı — **iptal edildi**.
2. (Ara karar) MoE tasarımı ince taneli + paylaşılan uzman olacaktı —
   **iptal edildi** (kol yok).
3. Karşılaştırma eksenleri ilkesi (eşit toplam parametre / eşit hesap) genel
   deney disiplini olarak korunur.
4. Config esnek tutulur ilkesi korundu; ancak uzman alanları yerine GQA,
   hibrit dikkat ve MTP alanları eklendi.
5. Yeniden değerlendirme tetikleyicileri **iptal edildi**; MoE bu projede
   yeniden açılmayacak.

Bu karar, "MoE küçük ölçekte kazanamaz" genellemesine dayanmıyor; literatür bunun
aksini, yeterli token ve doğru tasarımla gösteriyor. Karar, bizim token, bellek ve
karmaşıklık bütçemize ve "tam dense ilerle" sadeleştirmesine dayanıyor.

## 5. Kaynaklar

1. Clark ve ark., *Unified Scaling Laws for Routed Language Models*, 2022.
   https://arxiv.org/abs/2202.01169
2. Ludziejewski ve ark., *Scaling Laws for Fine-Grained Mixture of Experts*, 2024.
   https://arxiv.org/abs/2402.07871
3. Dai ve ark., *DeepSeekMoE: Towards Ultimate Expert Specialization in
   Mixture-of-Experts Language Models*, 2024. https://arxiv.org/abs/2401.06066
4. Kang ve ark., *FLAME-MoE: A Transparent End-to-End Research Platform for
   Mixture-of-Experts Language Models*, 2025. https://arxiv.org/abs/2505.20225
5. Ludziejewski ve ark., *Joint MoE Scaling Laws: Mixture of Experts Can Be
   Memory Efficient*, 2025. https://arxiv.org/abs/2502.05172
6. *Can Mixture-of-Experts Surpass Dense LLMs Under Strictly Equal Resources?*,
   2025. https://arxiv.org/abs/2506.12119
7. Fedus ve ark., *Switch Transformers*, 2021. https://arxiv.org/abs/2101.03961
8. Artetxe ve ark., *Efficient Large Scale Language Modeling with Mixtures of
   Experts*, 2021. https://arxiv.org/abs/2112.10684
