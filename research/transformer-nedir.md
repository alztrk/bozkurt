# Transformer Nedir? — Sıfırdan Tasarım Öncesi Araştırma

**Tarih:** 2026-12-13
**Amaç:** Bozkurt transformer'ını baştan tasarlamadan önce bileşenleri tek tek
anlamak ve her birinin neden var olduğunu bilmek. Bu not, uygulanacak sürümlerin
(version) de planını içerir; kod bu plandaki sırayla yazılacaktır.

## 1. Tek cümlede transformer

Transformer, bir diziyi (örn. token dizisini) ardışık adımlarla değil, **her
konumun diğer tüm konumlara aynı anda bakmasına** izin vererek işleyen bir sinir
ağıdır. Klasik tekrarlı ağların (RNN) en büyük sorunu, bilginin uzun mesafelerde
unutulması ve eğitimin adım adım sıralı yapılmak zorunda olmasıydı. Transformer
bunu, dikkat (attention) mekanizmasıyla kaldırdı: model, hangi konumun hangi
konumla ilişkili olduğuna kendisi karar vererek bakabiliyor ve bütün dizi GPU'da
paralel işlenebiliyor. 2017'de Vaswani ve ark.'nın "Attention Is All You Need"
makalesiyle tanıtıldı; bugün GPT, Llama gibi büyük dil modellerinden çeviri
modellerine kadar her şeyin temeli bu mimaridir.

## 2. Dikkat mekanizması (self-attention)

Her konum için üç vektör üretilir:

- **Sorgu (Q):** "Ben ne arıyorum?"
- **Anahtar (K):** "Ben ne sunuyorum?"
- **Değer (V):** "Seçilirsem ne aktaracağım?"

Dikkat, her sorgunun bütün anahtarlarla benzerliğini ölçer, bu benzerlikleri
yumuşak bir ağırlık dağılımına (softmax) çevirir ve değeri ağırlıklı ortalama
olarak toplar:

```
Attention(Q, K, V) = softmax( Q·Kᵀ / √d_k ) · V
```

Buradaki `√d_k` ölçeği süs değildir: `d_k` büyüdükçe nokta çarpımın varyansı
büyür, softmax keskinleşir ve gradyanlar kaybolur. Ölçek, varyansı sabit tutar.

Dil modellemesinde bir de **nedensel maske** vardır: bir konum yalnızca kendinden
öncekilere bakabilir, sonrakilere bakamaz. Çünkü görev sonraki token'ı tahmin
etmektir; geleceği görürse model cevap anahtarına bakmış olur. Bu, mimariye
eklenen bir bilgi değil, eğitimin dürüstlüğünü sağlayan bir kuraldır.

**Çok başlılık (multi-head):** Tek bir dikkat, tek bir ilişki türünü öğrenebilir.
Aynı hesabı paralel başlıklara bölüp her başlığa kendi izdüşümünü vermek, modelin
aynı katmanda sözdizimi, anlam, konum gibi farklı ilişkileri aynı anda öğrenmesini
sağlar. Başlıklar birleştirilip tek bir doğrusal katmandan geçirilir.

## 3. Konum bilgisi sorunu ve RoPE

Dikkat, tanımı gereği sırayı görmez: cümlenin token'larını karıştırsanız dikkat
sonucu da karışır ama aynı ağırlıklarla hesaplanır — yani transformer tek başına
"sıra" kavramına kördür. 2017'deki özgün tasarım, girdilere sinüs/kosinüs desenli
sabit vektörler ekliyordu. Sonra öğrenilen mutlak konum gömmeleri geldi (GPT-2).
İkisinin de zayıf yanı vardı: mutlak konumlar, eğitimde görülmeyen uzunluklara
genelleşmiyor.

Bugünün varsayılanı **RoPE** (döner konum kodlaması): sorgu ve anahtar vektörleri,
konuma göre çift çift döndürülür. Böylece iki vektörün çarpımı, mutlak konumlara
değil konumların **farkına** (göreli mesafeye) bağlı hâle gelir. Bizim
yapılandırmamızda da RoPE var; bağlam uzatılacaksa sonradan YaRN gibi ölçekleme
katmanları bunun üstüne biner.

Unutulmaması gereken pratik sonuç: dikkat sırayı görmediği için konum kodlaması
bir "ekstra özellik" değil, modelin dizi kavramını taşıyan tek kanaldır.

## 4. Bir blok nasıl çalışır?

Transformer, aynı temel bloğun tekrarıyla büyür. Modern (decoder-only) blok
şöyledir:

```
x ─→ RMSNorm ─→ Dikkat (nedensel) ─┐
└────────── artık (+ ekle) ◄───────┘
h ─→ RMSNorm ─→ FFN (SwiGLU) ──────┐
└────────── artık (+ ekle) ◄───────┘
```

İki alt katman var: **dikkat** (konumlar arası bilgi toplar) ve **ileri beslemeli
katman / FFN** (her konumu tek başına, doğrusal olmayan biçimde işler). Dikkat
bilgiyi yatayda taşır, FFN dikeyde ("derinlikte") hesap yapar.

2017 tasarımı ile bugünkü arasında dört önemli fark vardır:

| Bileşen | 2017 özgün | Bugünkü genel kabul | Neden değişti |
| --- | --- | --- | --- |
| Normalizasyon konumu | Son-norm (eklemeden sonra) | Ön-norm (alt katmandan önce) | Derin yığınlarda gradyan akışı ve kararlılık; ısınma duyarlılığı azalır |
| Normalizasyon türü | LayerNorm (ortalama + varyans) | RMSNorm (yalnızca ikinci moment) | Ortalamayı çıkarmak genelde gerekmez; daha ucuz, kalite benzer |
| FFN etkinliği | ReLU, 4× genişleme | SwiGLU, ~2,75× genişleme | Kapılı (gated) yapı aynı parametre bütçesinde daha kaliteli |
| Konum | Sinüs ekleme | RoPE (sorgu/anahtarı döndürme) | Göreli konum, uzunluk genellemesi |

Ön-normun kritik detayı: artık (residual) yol tertemiz bir kimlik yolu olarak
kalır; normlar yalnızca alt katmana giden dalı ölçekler. Derin modellerde
gradyanlar bu otoyoldan kesintisiz akar. Artık projeksiyon ağırlıklarının küçük
başlatılması (bizim config/canlı kodda `0,02/√(2L)`) bu yolla birlikte düşünülür.

**RMSNorm:** `x / sqrt(mean(x²) + ε) · γ`. Ortalama çıkarmadığı için LayerNorm'dan
ucuzdur; deneysel olarak da genellikle eşdeğer kalite verir.

**SwiGLU:** FFN üç matrisle kapılı çalışır:
`aşağı( silu(gate(x)) ⊙ up(x) )`. Çarpımsal kapı, modelin bilgiyi seçici biçimde
geçirmesini sağlar. Üç matris kullandığı için parametre bütçesini eşit tutmak
adına genişlik genelde ~2,67–2,75 katında tutulur; bizim ailede 2,75 sabittir.

**Çıkış:** Son bloktan sonra bir final norm uygulanır, ardından paylaşımlı gömme
matrisiyle çarpılarak her konuma sözlük üzerinden logit üretilir ve sonraki token
üzerinde çapraz entropi kaybı hesaplanır. Eğitim girdisi ile hedef aynı dizidir;
hedef bir konum sola kaydırılmıştır ("bir sonrakini tahmin et").

## 5. Neden yalnızca kod çözücü (decoder-only)?

Özgün mimari çeviri içindi: kodlayıcı girdiyi okur, kod çözücü de çapraz dikkatle
kodlayıcıya bakarak çıktıyı üretir. Dil modellemesinde girdi ve çıktı aynı dizidir;
GPT geleneği bu yüzden çapraz dikkatsiz, yalnızca nedensel öz-dikkatli hâli aldı.
Sonraki token tahmini göreviyle birebir örtüşür, eğitim basittir (tek kayıp) ve
üretim doğal biçimde devam eder. Bizim model de bu hatta olacak.

## 6. Hesap ve bellek sezgisi

- Eğitimde bütün dizi paralel işlenir; dikkat maliyeti uzunlukla yaklaşık
  karesel artar (sıra × sıra çarpımı), bu yüzden bağlam büyütmek pahalıdır.
- Üretimde ise tokenlar tek tek üretilir; her adımda geçmiş anahtar/değerlerin
  saklanması gerekir (**KV önbelleği**). Bu, üretimi eğitimin aksine diziyi
  yeniden işlemekten kurtarır ama bellek ister. Büyük modellerde KV önbelleğini
  küçültmek için gruplu sorgu dikkati (GQA) gibi varyantlar vardır; ilk sürümde
  buna gerek yok.
- Parametrelerin ana kısmı FFN'dedir (bizim ailede blok başına yaklaşık üçte
  ikisi). Bu yüzden MoE gibi seyrek yöntemler hep FFN'i hedefler
  (bkz. `research/dense-vs-moe.md`).

## 7. Şekillerle bir geçiş (50M örneği, yığın=2, uzunluk=2048)

Bağlam uzunluğu boyuta göre ölçeklenir (50M için 2048; bkz. `config.py`).

```
token kimlikleri        [2, 2048]
gömme (16.384 × 512)    [2, 2048, 512]      (konum bilgisi RoPE ile dikkatte)
┌─ blok ×13:
│   RMSNorm             [2, 2048, 512]
│   QKV izdüşümü        [2, 2048, 1536] → başlıklara böl: 8 baş × 64
│   RoPE + nedensel dik. [2, 8, 2048, 2048] ağırlıklar (hesap anında)
│   çıkış izdüşümü      [2, 2048, 512]    + artık
│   RMSNorm             [2, 2048, 512]
│   SwiGLU (1408)       [2, 2048, 1408]   + artık
└─ final RMSNorm        [2, 2048, 512]
paylaşımlı çıkış çarpımı [2, 2048, 16384]  → logitler → kayıp (hedefler kaydırılmış)
```

Bu şekil takibi, kodu yazarken her katmanın testinde kullanılacak referanstır.

## 8. Bozkurt transformer sürüm planı

Mimari sürümler hâlinde, her sürüm bir öncekini bozmadan ve testlerle yazılacak:

| Sürüm | Kapsam | Doğrulama kapısı |
| --- | --- | --- |
| **v0.1** | Tokene gömme, ön-norm RMSNorm blokları, nedensel çok başlıklı öz-dikkat (MHA, başlık boyutu 64), RoPE, SwiGLU FFN, final norm, paylaşımlı çıkış. Yalnızca ileri geçiş (forward). — **tamamlandı** | Parametre sayısı altı boyutun analitik sayılarıyla birebir; nedensellik testi (geleceği değiştirmek geçmiş logitleri değiştirmemeli); sonlu gradyanlar |
| **v0.2** | KV önbelleği ve token üretimi (greedy / sıcaklık-örnekleme) — **tamamlandı** (statik cache, beam search ve sol-padding desteğiyle) | Önbellekli ve önbelleksiz üretimin aynı sonucu vermesi |
| **v0.3** | Eğitim uyumu: SDPA/flash arka ucu seçimi, derleme ile uyumluluk, RoPE ölçekleme seçeneği (örn. YaRN) — **kısmen tamamlandı** (YaRN var; doğrudan Flash yolu Linux/Colab adımında) | Küçük adım sayısı eğitim smoke testi; backend'ler arası yakın sonuç |
| **v0.4** | GQA seçeneği (KV başlığı sayısı config'e) — büyük boyutlarda üretim belleği için; ~%90 azaltma hedefinin bileşimi burada ölçülür — **tamamlandı** (yerel/global hibrit ve çift RoPE tabanıyla birlikte) | Parametre sayımının GQA formülüyle güncellenmesi ve testi; KV/token tablosu |
| **v0.5** | Bağlam uzatma aşamaları: YaRN/NTK ölçekleme + kademeli ince ayar (örn. 2048 → 8192 → 32k → 128k), uzun dokümanlı devam eğitimi | Her kademede perplexity + uzun bağlam geri çağırma (iğne) testi; claim edilen değil ölçülen bağlam |
| **v1.0** | Çıkarım hızlandırma kolu: MTP başlıkları ve DFlash tarzı blok difüzyon taslağı (ayrı araştırma dosyası); MoE kolu iptal edildi, tüm boyutlar dense | Kabul uzunluğu ve duvar saati hızlanması; kayıpsız doğrulama ile birebir aynı çıktı |

Versiyonlar arası geçişte `config.py`'deki boyut tanımlarının parametre sayıları
hiçbir zaman sessizce değişmeyecek; değişirse testler bunu yakalar.

## 9. İki dil desteği mimariyi nasıl etkiler?

Kısa cevap: neredeyse hiç. Transformer mimarisi dilden bağımsızdır; Türkçe ve
İngilizce aynı bloklarla, aynı dikkat ve FFN ile işlenir. İki dillilik bu
projede üç yerde yaşar:

1. **Veride:** Belgeler dil etiketi taşır ve iki dilin oranı bilinçli seçilir.
   Etiketsiz harmanlanmış veri, ilk koşunun hatalarından biriydi.
2. **Tokenizer'da:** Paylaşılan tek sözlük iki dilden dengeli örneklemeyle
   eğitilir. Ortak Latin alfabesi ve bayt fallback'i avantajdır; buna karşın
   Türkçe'nin eklemeli morfolojisi daha çok alt-kelime birimi isteyebilir.
   Denge ölçütü, dil başına token verimliliğidir (kelime başına token sayısı);
   sözlük boyutu bu ölçüme göre gerekirse büyütülür.
3. **Değerlendirmede:** Kayıp ve şaşkınlık dil başına ayrı izlenir. Tek karışık
   metrik, bir dildeki bozulmayı gizler.

MoE kolu iptal edildiği için uzmanlaşma sorusu bu projede sorulmayacak; dil
etiketleri yine de değerlendirme ve veri dengesi için gereklidir.

## 10. Kaynaklar

1. Vaswani ve ark., *Attention Is All You Need*, 2017. https://arxiv.org/abs/1706.03762
2. Su ve ark., *RoFormer: Enhanced Transformer with Rotary Position Embedding*, 2021.
   https://arxiv.org/abs/2104.09864
3. Zhang & Sennrich, *Root Mean Square Layer Normalization*, 2019.
   https://arxiv.org/abs/1910.07467
4. Shazeer, *GLU Variants Improve Transformer*, 2020. https://arxiv.org/abs/2002.05202
5. Ainslie ve ark., *GQA: Training Generalized Multi-Query Transformer Models
   from Multi-Head Checkpoints*, 2023. https://arxiv.org/abs/2305.13245
6. Touvron ve ark., *LLaMA: Open and Efficient Foundation Language Models*, 2023.
   https://arxiv.org/abs/2212.10505
7. Dao ve ark., *FlashAttention: Fast and Memory-Efficient Exact Attention with
   IO-Awareness*, 2022. https://arxiv.org/abs/2205.14135
8. Proje içi: `docs/proje.md` (dense kararı ve ilk koşu dersleri),
   `research/dense-vs-moe.md` (FFN seyrekliği araştırması).
