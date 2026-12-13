# Bozkurt için matris temsili ve çarpım seçenekleri

**Tarih:** 4 Aralık 2026  
**Kapsam:** 50,15M parametreli, decoder-only Bozkurt modeli; birincil eğitim ortamı Colab, yerel alternatif RTX 3060 12 GB (Ampere, SM 8.6). Bu not mimari araştırmasıdır; eğitim veya model kodu değiştirilmemiştir.

## Kısa sonuç

Ternary, “daha iyi matris” arayışının tek seçeneği değil. RTX 3060 için donanımla en doğrudan eşleşen temsil **2:4 yapılandırılmış seyrekliğe sahip BF16/FP16 veya INT8 ağırlıklar**: GPU’nun Ampere Sparse Tensor Core yoluna uygundur. Ancak bu destek tek başına mevcut PyTorch eğitim döngüsünü hızlandırmaz; biçime uyan ağırlıklar, desteklenen kütüphane/kernel ve ileri-geri geçiş entegrasyonu gerekir. NVIDIA cuSPARSELt’in güncel uyumluluk tablosu SM 8.6’yı listeliyor; TensorRT de 2:4 desenini destekliyor ve her biçimde seyrek yolun yoğun yoldan hızlı olmayabileceğini belirtiyor. [cuSPARSELt](https://docs.nvidia.com/cuda/cusparselt/), [TensorRT veri biçimleri ve seyrek tensörler](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/data-formats-tensors.html)

**Eğitim hızında en düşük riskli seçenek hâlâ mevcut BF16 yoğun matris çarpımları ve onları besleyen derlenmiş/fused yürütme.** Bu modelde BF16, FlashAttention 2 ve derlenmiş model-kayıp yolu zaten ölçüldü. Yakın zamanda kaydedilen sonuçlar batch 8’de yaklaşık 52,4K token/s, batch 24’te yaklaşık 56,5K token/s; daha büyük batch’lerde artış plato yapıyor. Dolayısıyla 60–70K token/s için yeni bir sayı biçiminin otomatik çözüm olacağı söylenemez.

BitNet tarzı **W1.58A8** (ternary ağırlık, int8 aktivasyon) ciddi bir araştırma kolu olabilir; fakat hız kazancı özel CUDA kernel’ine ve eğitimde bu hesap biçimini kullanabilmeye bağlı. BitNet’in kalite ve hız sonuçları 50M parametre/RTX 3060 koşullarında kanıtlanmış değil. Makalede kalite eşleşmesi 3B ve üstü deneylerde raporlanıyor; sonraki 2B raporu da özel kernel ile çıkarımı anlatıyor. [BitNet b1.58](https://arxiv.org/abs/2402.17764), [BitNet b1.58 2B4T teknik raporu](https://arxiv.org/abs/2504.12285)

## Önce üç farklı soruyu ayıralım

“Matris temsili” üç ayrı kararı kapsayabiliyor:

1. **Sayı biçimi:** BF16, FP16, INT8, ternary veya ikili ağırlıklar.
2. **Yapı:** yoğun, 2:4 seyrek, blok seyrek, düşük-rank/faktörlü veya uzmanlara bölünmüş matris.
3. **Hesap yolu:** Tensor Core, özel CUDA/Triton çekirdeği, unpack/dequantize, aktivasyon füzyonu.

Bir matrisin dosyada daha az bit tutması hesaplamayı kendiliğinden hızlandırmaz. Paketlenmiş ağırlığı açmak, ölçekleri uygulamak, indeksleri takip etmek veya küçük matrisler için özel çekirdek çağırmak kazancı yiyebilir. Hız ölçütü modelin tamamındaki ileri, geri, gradyan ve optimizer adımlarını kapsamalı.

## Seçeneklerin karşılaştırması

| Yöntem | Ne değişir? | Eğitim hızı potansiyeli | Kalite / uygulama riski | Bu proje için görüş |
|---|---|---|---|---|
| **BF16 yoğun** | 16-bit kayan nokta ağırlık ve aktivasyon | RTX 3060 Tensor Core ve mevcut yol ile iyi | Düşük; mevcut temel çizgi | Varsayılan kıyas noktası olarak kalsın |
| **FP16 yoğun** | BF16 yerine 16-bit FP | Benzer donanım yolu; fark modele ve çekirdeğe bağlı | BF16’dan daha dar üs aralığı nedeniyle taşma/ölçek hassasiyeti | BF16 ölçümü belirgin sorun göstermedikçe öncelikli değil |
| **INT8 W8A8** | Ağırlık ve aktivasyonlar 8 bit | Uygun Tensor Core GEMM’inde umut verici; eğitimde QAT/ölçek yönetimi gerekir | Kuantalama hatası, outlier, ölçekleme ve backward entegrasyonu | 2:4’ten sonra ölçülecek aday; yalnız çıkarım faydasını eğitim hızı sanmamak gerek |
| **INT4/3/2 ağırlık-only** | Ağırlıklar grup ölçeğiyle düşük bit, aktivasyonlar genelde daha geniş | Büyük modellerde çıkarım belleği/bant genişliğine yardımcı olabilir; eğitim optimizer’ı ve aktivasyonları aynı oranda küçültmez | Dequant/lookup çekirdeği, küçük modelde işlem yükü ve kalite kaybı | Bu 50M modelin eğitim hızı için zayıf aday; ileride dağıtım için anlamlı olabilir |
| **Ternary W1.58** | Ağırlık −1/0/+1; aktivasyonlar örneğin int8 | Çarpımlar toplama/çıkarma ve sıfır atlamaya indirgenebilir, fakat özel paketleme ve çekirdek gerekir | Baştan eğitim reçetesi, ölçekleme/kuantalama, geri yayılım ve küçük modelde kalite belirsiz | Ayrı deney kolu olarak değerli; mevcut modele sonradan dökmek uygun değil |
| **Binary** | Ağırlıklar −1/+1; çarpım işaret değişimine dönebilir | Özel bit çekirdeklerinde çok düşük işlem maliyeti | Ternary’den de kaba; sıfır ağırlık ve ince ağırlık seviyeleri yok | 50M akıcı dil modeli için kalite riski yüksek |
| **{0,1} ikili** | Ağırlıklarda yalnız sıfır ve pozitif değer | Basit bit işlemleri ancak değerli hız için aktivasyon/çekirdek de uyumlu olmalı | İşaretli ağırlık dağılımını temsil edemez; ciddi ifade gücü kaybı | Önerilmez; signed binary veya ternary daha anlamlı araştırma noktaları |
| **2:4 yapılandırılmış seyrek** | Her dört ağırlığın ikisi sıfır, kalan ikisi BF16/FP16/INT8 olabilir | Uyumlu Sparse Tensor Core GEMM’inde teorik olarak 2 kata kadar matris işlem kapasitesi; uçtan uca hız garanti değil | Duyarlılığı korumak için budama ve yeniden eğitim gerekebilir; şekil/çekirdek seçimi kritik | RTX 3060’a en donanım-uyumlu yeni matris deneyi |
| **Blok / keyfi seyrek** | Bloklar veya tekil elemanlar atlanır | Sıfırlar donanımın beklediği desen değilse indeksleme maliyeti ağır basabilir | Kernel desteği ve doluluk oranına çok bağlı | Ancak ölçümler belirli katmanda büyük sıfır blokları gösterirse |
| **Düşük-rank faktörizasyon** | W matrisi yaklaşık A×B olarak saklanır ve çarpılır | Seçilen rank yeterince küçükse FLOP azalır | Rank küçüldükçe kalite kaybı; iki küçük GEMM ek çağrı maliyeti getirir | FFN’de kontrollü deneme yapılabilir; d_model=512’de kazanç varsayılmamalı |
| **Vektör kuantalama / codebook** | Ağırlıklar kod kitabındaki vektörlerle gösterilir | Saklama iyi; çıkarım hızı lookup ve özel çekirdeğe bağlı | Eğitim/backward daha karmaşık; küçük matrislerde decode maliyeti | Eğitimden ziyade ağırlık saklama/çıkarım konusu |
| **Kronecker, circulant, Fourier, butterfly/Monarch benzeri yapılandırılmış dönüşüm** | Serbest matris kısıtlı cebirsel yapı ile temsil edilir | Teoride yoğun çarpım maliyetini azaltabilir | İfade gücü, kernel olgunluğu ve şekle uyum riski; 512/1408 boyutlarında özel benchmark şart | Araştırma fikri, ilk uygulanacak seçenek değil |
| **MoE / uzman matrisleri** | Her token az sayıda FFN uzmanına yönlenir | Büyük modellerde etkin hesap/token’ı düşürebilir | Router, token dağıtımı, küçük matrisler; toplam model parametresi/eğitim karmaşıklığı artar | 50M ölçeğinde ve tek GPU’da gereksiz karmaşıklık |

### 2:4 seyrekliğin özel durumu

2:4, “rastgele sıfırları atalım” demek değildir. Donanımın belirli dört elemanlık gruplarda iki elemanı atlayabileceği kısıtlı bir desendir. NVIDIA TensorRT, matris çarpımlarında bu deseni tanıyor; aynı doküman seyrek taktiğin bazı şekillerde daha yavaş olabileceğini ve zorlanan seyreklik deseninin doğruluğa zarar verebileceğini söylüyor. Yeniden eğitim kaliteyi toparlayabilir. [TensorRT](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/data-formats-tensors.html)

NVIDIA cuSPARSELt belgeleri 50% 2:4 seyrek matris çarpımını, RTX 3060’ın SM 8.6 mimarisini ve Windows x86_64 platformunu listeliyor. Bu, 3060 için gerçek bir destek yolu olduğuna dair güçlü işaret; fakat mevcut Bozkurt PyTorch backward yolunun bu kütüphaneyi kullanacağı anlamına gelmiyor. Uçtan uca eğitim için ileri ve gradyan çekirdeklerini ayrıca doğrulamak gerekir. Dokümanda FP8/FP4 desteklerinin daha yeni compute capability’lerle başladığı da görülüyor; bu yüzden RTX 3060’ta FP8/FP4’ü yerel hızlı yol varsaymak doğru değil. [cuSPARSELt destek tablosu](https://docs.nvidia.com/cuda/cusparselt/)

## Ternary neden her zaman daha hızlı değil?

−1/0/+1 ağırlıklar az bit kaplar ve çarpımı basitleştirir. Fakat GPU’nun yoğun BF16 matris motoru zaten çok iyi optimize edilmiştir. Ternary hız kazanımı için değerlerin sıkı paketlenmesi, aktivasyonların uygun ölçeğe getirilmesi, paket açmanın bellek/register maliyetinin sınırlanması ve GEMM’in tüm matris boyutlarında verimli tile’lara bölünmesi gerekir. Geriye yayılım da ternary ağırlıklı ileri geçişten otomatik olarak aynı kazancı almaz; bazı yöntemler latent/master ağırlıkları ve optimizer durumlarını daha geniş biçimde tutar.

BitNet b1.58 çalışması ternary `BitLinear` ve absmean kuantalama yaklaşımını, belirli büyük ölçekli modellerde değerlendirdi. 2B4T raporu 2B parametreyi 4T token üzerinde sıfırdan eğittiğini ve özel GPU kernel’inde dört ternary ağırlığı bir int8 içine paketleyip açtığını anlatıyor. Bunlar yaklaşımın uygulanabilir olduğunu gösterir; 50M modelde aynı kaliteyi veya RTX 3060’ta daha yüksek eğitim token/s değerini kanıtlamaz. [BitNet b1.58](https://arxiv.org/abs/2402.17764), [BitNet b1.58 2B4T](https://arxiv.org/abs/2504.12285), [Microsoft BitNet GPU kernel notları](https://github.com/microsoft/BitNet/blob/main/gpu/README.md)

BitNet’in 1.58 biti de gerçek depolama hesabında dikkat ister: üç sembolün teorik entropisi `log2(3) ≈ 1,585` bit; pratik paketleme çoğunlukla 2-bit yuvalar, ölçekler ve bazı yüksek hassasiyetli parçalar kullanır. Ayrıca modelin her ağırlığını ternary yapmak zorunlu değildir; embedding, norm veya çıktı tarafı daha yüksek hassasiyette tutulabilir ama bu karma temsilin ek maliyeti olur.

## Mevcut modelde bellek ve hız açısından anlamı

50.148.864 parametrenin BF16 ağırlıkları yaklaşık **95,7 MiB** tutar (ölçekleme ve hizalama ek yükleri hariç). İdeal 2-bit yuvalama teorik olarak yaklaşık **12 MiB** ağırlık depolamasına iner. Bu büyük dosya farkı gibi görünse de eğitim belleğine optimizer durumları, gradyanlar, aktivasyonlar, geçici tensörler ve embedding’ler eklenir. Dolayısıyla “ağırlıklar sekizde bire indi, VRAM sekizde bire inecek” sonucu çıkmaz. Model README’sindeki batch 8 BF16 ölçümünde tepe ayrılmış bellek yaklaşık 2,82 GiB; ağırlıklar bunun küçük bir kısmı.

Üstelik model 50M olduğundan, özel düşük-bit çekirdeğin sabit maliyeti büyük modellerdekinden daha görünür olabilir. BitNet/QuIP#/AWQ gibi yayınlardaki büyük model çıkarım sonuçlarını bu eğitim şekline doğrudan aktaramayız. Örneğin QuIP# 2/3/4-bit ağırlık kuantalama ve Hadamard dönüşümleri ile ağırlık kalitesini/çıkarımı hedefliyor; bu, ileri-geri eğitim için hazır bir hızlı kernel olduğu anlamına gelmiyor. [QuIP#](https://arxiv.org/abs/2402.04396)

W8A8 için SmoothQuant ve LLM.int8 gibi araştırmalar ağırlık ve aktivasyon int8 matris çarpımlarının büyük dil modellerinde kullanılabildiğini gösteriyor. Bunların ana hedefi kuantalı çıkarım ve bellek/latency; 50M modelin tam eğitim döngüsünü RTX 3060’ta hızlandıracağı ayrıca ölçülmeli. [SmoothQuant](https://arxiv.org/abs/2211.10438), [LLM.int8()](https://arxiv.org/abs/2208.07339)

## Önerilen deney sırası

### 1. BF16 referansını sabitle

Mevcut benchmark protokolünü ve aynı veri pencerelerini kullanarak GPU arka planı düşükken batch 8 ve batch 24 için tekrar ölçüm alın. Sabit seed, ısınma adımları, aynı compile/FlashAttention ayarı ve en az birkaç tekrar kullanılsın. README’deki tarihsel 52–56K token/s sonuçları iyi referans; farklı yük/ısınma koşullarında alınan tek ölçümlerle yeni temsil karşılaştırılmasın.

### 2. 2:4 BF16 seyrek kolunu doğrula

Önce kütüphane/kernel tarafında RTX 3060 SM 8.6’da gerçekten hangi matris şekillerinin desteklendiği ve backward yolunun bulunup bulunmadığı netleştirilsin. Sonra ayrı bir model/deney kolunda 2:4 budama ile ince ayar veya eğitim sırasında desen koruma denenebilir. Başarı yalnız mikrobenchmark ile değil; tam eğitim step token/s, tepe VRAM, sabit doğrulama loss/perplexity ve örnek üretimle değerlendirilmelidir. TensorRT çıkarım hızını eğitim hızı diye raporlamamak gerekir.

### 3. Ternary/W1.58A8’i bir araştırma prototipi olarak ele al

50M şekillerine yönelik gerçek CUDA/Triton ileri ve backward çekirdeği olmadan temsil değişikliğine girmeyin. Önce kernel mikrobenchmark’i BF16 GEMM ile aynı boyutlarda karşılaştırılsın. Sonra küçük, ayrı bir sıfırdan eğitim pilotu; aynı token bütçesi/seed ile loss eğrisi, doğrulama perplexity ve Türkçe örnekler üzerinden BF16’ya karşı değerlendirilsin. Başlangıçta checkpoint’i ternary’ye dönüştürmek, BitNet’in sıfırdan eğitim tarifini sınamaz.

### 4. Düşük-rank FFN ve INT8’i sonraki seçenek yap

FFN parametrelerinin hangi projeksiyonlarında düşük-rank faktörleme kaliteyi koruyor, tek tek ölçülebilir. Düşük rank ile daha az FLOP beklenir ama iki ardışık GEMM nedeniyle gerçek gecikme artabilir. Literatürde büyük ölçekli FFN düşük-rank parametrizasyonuyla hız/parametre kazancı raporlanmıştır; bu 50M, d=512 için doğrudan sonuç değildir. [Low-rank FFN çalışma örneği](https://arxiv.org/abs/2407.09835)

INT8 ise 2:4’ten bağımsız bir ikinci format deneyi olabilir. Kalibrasyon/kuantalama ve backward desteği ile end-to-end kazanım kanıtlanmadıkça sadece çıkarım sonucu olarak tutulmalı.

### Karar kapısı

Yeni bir temsil ana eğitim yoluna ancak aynı eğitim adımında, tekrarlı ölçümlerde anlamlı token/s veya VRAM kazanımı sağlıyor ve belirlenmiş kalite sınırını koruyorsa alınmalı. Pratik başlangıç kapısı olarak **en az %5 tekrarlanabilir uçtan uca hız artışı** ve sabit doğrulama kümesinde kabul edilebilir loss/perplexity farkı belirlenebilir. Bu eşik bir ölçüm önerisidir; mevcut sonuç değildir.

## Son değerlendirme

Bu donanım ve ölçek için olasılıkları şu sıraya koyuyorum:

1. **Düşük risk / hemen uygulanabilir:** BF16 yolundaki fused ve derlenmiş işlemleri koruyup darboğazı profil ile bulmak.
2. **Matris yapısında en iyi donanım eşleşmesi:** RTX 3060 SM 8.6 üzerinde 2:4 yapılandırılmış BF16/INT8 seyreklik prototipi.
3. **En iddialı düşük-bit araştırması:** sıfırdan W1.58A8 BitNet-benzeri eğitim ve özel kernel.
4. **Orta riskli hesap azaltma:** FFN düşük-rank faktörleme.
5. **Daha çok çıkarıma yönelik:** INT8/INT4/3/2 ağırlık-only ve vektör codebook.
6. **Şimdilik dışarıda:** yalnız `{0,1}` ağırlıklar, keyfi seyrekliği doğrudan hız sanmak, RTX 3060’ta native hızlı FP8/FP4 varsaymak.

Yani ternary’den daha iyi bir seçenek olabilir; “daha iyi” hedefe göre değişir. **RTX 3060 eğitiminde ilk araştırılacak seçenek 2:4 seyrek BF16/INT8**, en düşük riskli eğitim yolu ise şimdilik BF16. Ternary, depolama ve özel çıkarım kernel’i için çok güçlü; fakat bu 50M modelin eğitim token/s değerini artırıp artırmadığı ölçülmeden birincil çözüm sayılamaz.
