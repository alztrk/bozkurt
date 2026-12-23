# Bozkurt: Tek GPU ile Sıfırdan İki Dilli (Türkçe–İngilizce) Küçük Dil Modelleri

**Alican Öztürk**
**Mehmet Arda Süzer**
Bağımsız araştırmacılar (kurum bağımsız, 1–2 kişilik çalışma)

## Özet

Türkçe ve İngilizce için sıfırdan eğitilen, 50M–1B parametre aralığı için tasarlanmış
(bu çalışmada 50M ve 150M eğitildi; 1B konfigürasyonu hazırdır) yoğun (dense) ve
yalnızca nedensel (decoder-only) bir dil modeli ailesi olan Bozkurt'u sunuyoruz.
Model, tokenizer, veri filtresi, alt küme seçimi ve paketleme dahil hattın tüm
bileşenleri tarafımızca geliştirilmiş, hesaplama yoğun veri araçları Rust ile
uygulanmıştır. Mimari, yerel katmanlarda GQA ve kayan pencere, küresel katmanlarda
tam dikkat kullanan hibrit bir düzen (Hybrid FP) ile satır bazlı ikinci moment
normalizasyonu kullanan Muon varyantı (NorMuon) üzerine kuruludur; her iki tasarım
kararı da eşit token bütçeli pilotlarla sınanmıştır. Nihai gerçek-BPE 16.384
tokenizer'ı ile ölçülen 38,16 milyar tokenlık iki dilli derlemde (Türkçe 16,52B,
İngilizce 21,64B; 30B hedefi aşılmıştır) 50M model, ~100 token/parametre aşırı
eğitimle holdout kaybını ve Türkçe dilbilgisi yeterliliğini belirgin biçimde
iyileştirmiştir. Sistematik minimal çift testleri, Türkçe dilbilgisindeki 2. şahıs
uyumu zayıflığını haber metninin 3. şahıs ağırlığına bağlamaktadır.

Eşit token bütçeli pilotlarda NorMuon, AdamW'ye göre 0,389 nat daha düşük kayıp
vermiş; Newton–Schulz'un kübik yaklaşımı bu kazancı koruyarak adım süresini
kısaltmıştır. 50M modelde token bütçesinin 1,96B'den 5,0B'ye çıkarılması holdout
kaybını 2,187'den 2,085'e düşürmüş, en büyük kazanç Türkçe genel alanda (−0,387)
gözlenmiştir. Buna karşılık çok-token tahmini (MTP) ana kaybı kötüleştirmiş,
ternary++ şemaları kısa bütçede belirgin biçimde başarısız olmuş ve eğitim-zamanı
olmayan döngü kaybı bozmuştur; bu olumsuz sonuçlar da aynı protokolle belgelendiği
için raporlanmıştır. 107 çiftlik Türkçe minimal çift testinde model 91 çifti doğru
sıralamış, hatalar neredeyse tamamen 2. şahıs uyumunda toplanmıştır. Referans
karşılaştırmasında Türkçe bits/byte değerinde en iyi referansın önünde, İngilizce ve
kodda gerisindedir; farkın ana kaynağı parametre sayısından çok token bütçesidir.

**Anahtar kelimeler:** dil modeli; Türkçe doğal dil işleme; Muon;
hibrit dikkat; veri hattı; Rust

### Abstract (EN)

We introduce Bozkurt, a family of dense decoder-only language models
(50M–1B parameter family; 50M and 150M are trained here) for Turkish and English,
trained from scratch on a single GPU. All components of the pipeline - model, tokenizer, corpus
filter, subset selection and packaging - are our own, with the
compute-intensive data tools implemented in Rust. The architecture
combines hybrid attention (local GQA with a sliding window and periodic
global attention; Hybrid FP) with a NorMuon variant that applies row-wise
second-moment normalisation, and both design choices were validated in
equal-token ablation pilots. On a 38.16B-token bilingual corpus measured
with the final real-BPE 16,384 tokenizer (Turkish 16.52B, English 21.64B;
the 30B target is exceeded), the 50M model, overtrained to about 100
tokens per parameter, substantially reduces holdout loss and improves
Turkish grammatical competence. Systematic minimal-pair tests isolate a
second-person agreement weakness that is consistent with the
third-person skew of news text. In equal-budget pilots, NorMuon improves
over AdamW by 0.389 nats, and the cubic Newton–Schulz approximation
preserves this gain while shortening the step. Increasing the token
budget of the 50M model from 1.96B to 5.0B lowers holdout loss from
2.187 to 2.085, with the largest gain in Turkish general text (−0.387).
Multi-token prediction and non-annealed ternary schemes are measured and
rejected under the same protocol. On the 107-pair Turkish minimal-pair
benchmark the model orders 91 pairs correctly. Against reference models
we lead on Turkish bits/byte but trail on English and code, a gap driven
mainly by token budget rather than parameter count.

## 1. Giriş

Küçük dil modelleri, tek GPU ile eğitilebilir olmaları ve çıkarım
maliyetlerinin düşüklüğü nedeniyle araştırmada özel bir yere sahiptir.
Bununla birlikte Türkçe, büyük modellerin eğitim derlemlerinde görece
az temsil edilir; mevcut iki dilli modellerin çoğu İngilizce-ağırlıklı
ön-eğitim üzerine ince ayarlanır. Bozkurt projesi bu boşluğa, modeli ve
veri hattını sıfırdan yazarak ve her tasarım kararını eşit bütçeli
pilotlarla ölçerek yaklaşır.

Katkılarımız şunlardır:
1. Tamamen yeniden üretilebilir bir eğitim/veri hattı: Rust ile uygulanmış
   tokenizer, filtre, alt küme ve paketleme araçları; ölçülen hızlanmalar §3.3'te.
2. Hibrit FP mimarisi ve kübik Newton–Schulz'lu NorMuon'un eşit-token
   pilotlarıyla değerlendirilmesi.
3. Türkçeye özgü 107 çiftlik dilbilgisi minimal-çift testi ve tokenizer-bağımsız
   bits/byte ölçümüyle referans modeller (SmolLM2, Pythia, GPT-2) karşısında
   konumlandırma.
4. Küçük ölçekte "kayıp düşerken konuşma öğrenilmiyor" gözleminin kök neden
   analizi (veri kalitesi ve tür dağılımı) ve aşırı eğitimle kısmi düzeltme.

Küçük modellerde kayıp eğrisinin iyileşmesi, üretim yeteneğinin kazanıldığı anlamına
gelmez: projenin ilk koşusunda validation kaybı düzenli olarak düşerken üretim
çıktısı bozuk kaldı. Bu nedenle Bozkurt'ta mimari kararlar yalnızca kayba
dayandırılmadı; her aday (hibrit dikkat, NorMuon, MTP, ternary şemalar, döngü) aynı
token bütçesi, aynı veri ve aynı zamanlamayla koşulan pilotlarla değerlendirildi ve
üretim probları ayrıca incelendi. Veri tarafında, aynı kaynağın iki bağımsız
örneklemesinin %67'ye varan oranda örtüşebildiği görüldü; bu nedenle bir büyüme
iddiası ileri sürülmeden önce örtüşme ölçülüp düşülmektedir. Altyapı tarafında ise
9 milyar tokenlık bir havuzun seçimi, paketlenmesi ve sayımı Python'da saatler
alırken Rust uygulamalarında dakikalar mertebesine indi; veri hattı, model kadar
projenin parçasıdır.

Bu makale şu sırayla ilerliyor: §2 ilgili çalışmaları ve bizim
konumumuzu özetler; §3 mimariyi, veriyi ve Rust hattını tanımlar;
§4 deneysel protokolü (eşit bütçe pilotları, üç katmanlı
değerlendirme) açıklar; §5 sonuçları pilotlardan ana koşulara,
referans karşılaştırmasından gramer analizine kadar sunar;
§6–7 tartışma ve sınırlılıklarla kapanır.

Bu çalışmayı yönlendiren araştırma soruları şunlardır:
**S1.** Hibrit dikkat (yerel GQA+pencere / küresel tam dikkat),
base mimariye göre eşit token bütçesinde kalite/hız dengesini
iyileştirir mi? **S2.** NorMuon ve cubic varyantı, AdamW'ye göre
küçük ölçekte tutarlı kazanç sağlar mı? **S3.** Asimetrik ternary
nicemleme, anneal takvimiyle FP kalitesine yaklaşabilir mi?
**S4.** Token bütçesini artırmak (overtraining) Türkçe gramer
ve üretim kalitesini ölçülebilir biçimde iyileştirir mi?
**S5.** SFT, pretraining bilgisini davranışa çevirebilir mi,
yoksa bilgi tavanı pretraining ölçeğine mi bağlıdır?
Bulgular bu sorulara tek tek cevap verecek şekilde §5'te
düzenlenmiştir.

Kapsam dışı bırakılanlar da bilinçlidir: karışık uzman (MoE)
mimarisi baştan elendi — tek GPU'lu, az parametreli ve şeffaf
bir aile hedeflendi. Sohbet davranışı ilk aşamada hedef değildir;
önce ham metin tamamlama kalitesi ölçülür, yönerge uyumu ayrıca
ve sonra ele alınır. Kod ve matematik, genel yetenekle birlikte
izlenir ama ilk koşularda baskın hedef değildir. Bu kısıtlar
makalenin iddiasını daraltır: Bozkurt, "tek GPU ile sıfırdan
iki dilli küçük model eğitilebilir mi ve hangi bileşenler
gerçekten işe yarar?" sorusuna ölçümlü cevaplar üretir.

Hedef kitle iki gruptur: Türkçe için sıfırdan model eğitmek
isteyen araştırmacılar ve küçük ölçekte tekrar üretilebilir
araştırma disiplini kurmak isteyen geliştiriciler. Bu yüzden
makale yalnızca sonuçları değil, ölçüm protokollerini ve
hata kayıtlarını da aktarır. Kod, veri hattı araçları ve
sürüm bilgisi kamuoyuna açıktır; checkpoint'ler ve metrikler
değerlendirme betikleriyle birlikte yayınlanacaktır.

## 2. İlgili çalışmalar

- **Ölçek yasaları:** Chinchilla'nın compute-optimal token bütçesi
  (~20 token/parametre); veri-kısıtlı rejimde tekrar cezası ve 4
  epoch'a kadarki tekrarın taze veriyle neredeyse eşdeğer oluşu
  (arXiv:2605.01640) tasarım kararlarımızı yönlendirdi.
- **Muon ailesi:** NorMuon (arXiv:2510.05491) ve ucuz ortogonalleştirme
  için relaxed cubic Newton–Schulz (arXiv:2606.00371).
- **Hibrit dikkat:** kayan pencere + küresel katman kombinasyonları,
  GQA ile KV önbellek azaltma.
- **Nicemleme:** BitNet b1.58 ve asimetrik ternary şemalar; deadzone
  takılma sorunu (Tequila, arXiv:2509.23809).
- **Bounded KV cache:** IndexMem (arXiv:2605.25475), TRIM-KV
  (arXiv:2512.03324), KVSlimmer (arXiv:2603.00907), KeepKV
  (arXiv:2504.09936), CCA (arXiv:2510.04476), PickPack
  (arXiv:2612.01902), SkyLadder (arXiv:2503.15450) — uzun bağlam
  hattımız için tarandı; bu çalışmanın kapsamı dışındadır.

Bu başlıkların Bozkurt'la ilişkisini kısaca not edelim. Ölçek
yasaları açısından Chinchilla'nın ~20 token/parametre optimumu
başlangıç noktasıdır; ancak çıkarım maliyeti sabit bir model ailesi
için daha uzun eğitim (overtraining) pratikte avantajlıdır ve
veri-kısıtlı rejimde tekrarın cezası ancak birkaç epoch'tan sonra
belirginleşir — bütçe kararlarımızı bu çerçevede verdik. Optimizer
tarafında klasik AdamW, Muon'un ortogonalleştirilmiş momentum
fikrine evrildi; NorMuon satır-ikinci-moment normalizasyonuyla bu
fikri sağlamlaştırdı ve cubic Newton–Schulz, ortogonalleştirmenin
tam polar çözüme gerek duymadığını gösterdi. Dikkat tarafında
GQA ve kayan pencere, KV önbelleğini kısarken küresel katmanların
serpiştirilmesi uzun menzili korur; bizim Hybrid FP bu iki
ucun ortasındadır ve HLT (latent KV) alternatifiyle aynı pilot
protokolünde karşılaştırılmıştır. Nicemleme tarafında 1,58-bit
ternary şemalar ve asimetrik izgara varyantları, anneal takvimiyle
birlikte giderek FP'ye yaklaşır; deadzone davranışı (Tequila)
teşhis aşamasında kaldı. Spekülatif çıkarım (MTP başlıkları,
DFlash blok-diffusion taslağı) bu makalede ana tarifin dışında,
gelecek iş olarak ele alınır; çünkü kazançları ancak kabul oranı
ölçümüyle anlamlıdır.

Spekülatif çıkarım tarafında tablo farklıdır: çok-token tahmini
başlıkları (MTP) ve blok-diffusion taslakları (DFlash), hedef
model dondurulduğunda ucuzca eğitilebilir; ancak kabul oranı
hedef modelin kalitesine bağlıdır ve küçük modellerde kazanç
sınırlıdır. Bu çalışmada MTP'nin entegre eğitimi ölçülmüş ve
reddedilmiştir; taslak amaçlı sonradan eğitimi gelecek iş
olarak (§7) işaretlenmiştir. Bounded-KV literatürü (öğrenilmiş
eleme, asimetrik birleştirme, kalıcı latent bellek) uzun bağlam
hattının adaylarıdır; hibrit pencere tasarımı bu hatta köprü
kurar: yerel katmanların önbelleği zaten pencereyle sınırlıdır.

## 3. Yöntem

### 3.1 Mimari

Decoder-only transformer: RMSNorm, RoPE (katman-bazlı taban), SwiGLU
(fused gate/up), bağlı gömme (tied embeddings), sözlük 16.384.
Hybrid FP presetinde yerel katmanlar GQA-4 + 512 pencereli dikkat,
her 3. katman tam MHA'lı küresel katmandır.

| Boyut | Gizli | Katman | Başlık | FFN | Bağlam | Parametre |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 50M | 512 | 13 | 8 | 1408 | 2048 | 50.148.864 |
| 150M | 768 | 19 | 12 | 2112 | 2048 | 149.894.400 |
| 300M | 1024 | 22 | 16 | 2816 | 4096 | 299.414.528 |
| 500M | 1280 | 24 | 20 | 3520 | 4096 | 502.723.840 |
| 750M | 1536 | 25 | 24 | 4224 | 8192 | 747.778.560 |
| 1B | 2048 | 19 | 32 | 5632 | 8192 | 1.009.858.560 |

Şekil 1 — Hybrid FP mimarisi (50M örneği, d=512):

![Mimari şema](figs/architecture.svg)

#### Mimari döküm

Her blok ön-normludur (sandwich norm kapalı):

```
x = x + Attn(RMSNorm(x))
x = x + SwiGLU(RMSNorm(x))
```

- **Norm:** RMSNorm, ε=1e-5, yalnızca ölçek ağırlığı; katman başına 2,
  sonda 1 adet.
- **Dikkat:** Q projeksiyonu d → n_heads·64; K/V projeksiyonları katman
  türüne göre değişir: yerel katmanlarda n_kv = n_heads/2 (grup=2'li GQA),
  küresel katmanlarda n_kv = n_heads (tam MHA). Yerel katmanlar geriye
  dönük **512 token** pencereyle sınırlıdır; `(katman+1) % 3 == 0`
  olan katmanlar küresel (sınırsız) dikkat uygular. Eğitimde pencere
  FlexAttention ile, çıkarımda dinamik/statik KV cache ile işlenir.
- **Konum:** RoPE, taban 10.000, head_dim'in tamamına uygulanır
  (rope_fraction=1,0); öğrenilmiş konum gömmesi yoktur. QK-norm,
  gated attention ve logit softcap ana tarifte kapalıdır.
- **FFN:** SwiGLU — birleşik gate/up projeksiyonu (d → 2·ffn),
  `SiLU(gate) ⊙ up`, çıkış projeksiyonu (ffn → d);
  ffn = 11d/4 (ör. d=512 → 1408).
- **Çıkış:** son RMSNorm sonrası bağlı (tied) gömme matrisiyle LM head.
- **Dropout yok:** düzenlileştirme yalnızca weight decay ve veri
  çeşitliliğinden gelir.

Parametre hesabı (katman başına, n_kv katman türüne göre):
`dikkat = (n_heads + 2·n_kv)·64·d + d²`, `FFN = 3·d·ffn`, `norm = 2d`;
toplam gömme (vocab·d) ve son norm (d) eklenir. Hybrid FP 50M'de
47.789.568 parametredir (base 50.148.864).

KV önbellek: yerel katmanlarda saklanan anahtar/değer yalnızca pencere
(512 token) ile sınırlı olduğundan 128K bağlamda önbellek neredeyse
tamamen küresel katmanlardan oluşur: 50M'de ~1,08 GB (base MHA'ya göre
~%69 azalma; karşılığı base 3,49 GB).

Deneysel kollar (latent KV, ternary, MTP) ana tarifte kapalıdır;
pilot sonuçları §5'tedir.

Bileşenler ve kaynakları:

| Bileşen | Ne işe yarar | Burada kullanımı | Kaynak |
| --- | --- | --- | --- |
| RMSNorm | aktivasyonları ölçekle normalize eder (ortalama merkezlemeden) | ön-norm: blok başına 2 + final, ε=1e-5 | Zhang & Sennrich (arXiv:1910.07467) |
| RoPE | konum bilgisini Q/K vektörlerine döndürme kodlar | θ=10.000, başlığın tamamına | Su vd. (arXiv:2104.09864) |
| MHA / SDPA | içerik-benzerliğine göre token karıştırma | çekirdek dikkat; FlashAttention çekirdekleri | Vaswani vd. (arXiv:1706.03762); Dao vd. (arXiv:2205.14135) |
| GQA | KV başlarını gruplar, önbellek ve hesabı azaltır | yerel katmanlarda baş/2 KV başı | Ainslie vd. (arXiv:2305.13245) |
| Kayan pencere | dikkati son W tokenla sınırlar | yerel katmanlarda W=512 | Beltagy vd. (arXiv:2004.05150) |
| SwiGLU FFN | kapılı ileri besleme (SiLU(gate)⊙up) | fused gate/up, ffn=11d/4 | Shazeer (arXiv:2002.05202) |
| Tied embedding | giriş gömme = çıkış head; parametre paylaşımı | vocab×d matrisi tek kez | Press & Wolf (arXiv:1608.05859) |
| AdamW | ayrışık weight decay'li Adam | gömme/norm/skaler parametre grubu | Loshchilov & Hutter (arXiv:1711.05101) |
| NorMuon | momentumu ortogonalleştirip satır ikinci momentiyle ölçekler | 2B matris parametreleri; muon-lr 0,002 | Jordan vd. 2024 (blog); arXiv:2510.05491 |
| Cubic Newton–Schulz | polar çarpana ucuz yaklaşık ortogonalizasyon | 5 adım, 10 baskın matmul | Huang (arXiv:2606.00371) |
| bf16 autocast + compile | düşük kesinlik + otomatik derleme hızı | Liger fused CE ile birlikte ~308K tok/sn (50M) | Ansel vd., PyTorch 2 (arXiv:2404.06450); Liger-Kernel projesi |
| BPE tokenizer | metni sözlük parçalarına böler | 16.384 girdi, gerçek BPE (nihai; fingerprint 7704091608306739673) | Sennrich vd. (arXiv:1508.07909) |

Tasarım gerekçesi: başlık boyutu tüm ailede 64'te sabit tutuldu;
büyüyen şey başlık sayısıdır. Bu, GQA oranının boyutla ölçeklenmesini
(yerel baş/2) ve KV hesabının şeffaf kalmasını sağlar. FFN oranı
11/4, 2,75×d'ye denk gelir; SwiGLU'nun gate/up projeksiyonları
birleşik GEMM olarak uygulanır. Dropout kullanılmaz: veri hattı
zaten filtreli ve dedup'lu olduğundan düzenlileştirme weight decay
ve veri çeşitliliğine bırakılmıştır. Bağlam uzunluğu boyuta göre
artar (50M/150M: 2048 … 1B: 8192); kısa bağlamlı küçük modellerde
eğitim hızı, büyük modellerde ise ekstrapolasyon olgunluğu
önceliklidir.

### 3.2 Veri

Derlem: 38,158B token (TR 16,516B / EN 21,643B; nihai BPE-16K ile ölçüldü). Kategoriler: genel %40,
kültür %20, tarih %15, kod %15, matematik %10 hedef paylarıyla.
Kaynaklar ve lisanslar: Wikipedia TR/EN (CC BY-SA), Fine-News TR,
OpenWebText2, The Stack (izin-veren içerik), GSM8K/MATH ve
open-web-math türevleri (ODC-By). Alt kümeler doküman-duzeyi
hash ile iç içe (nested) seçilir; ilk %5'lik dilim global holdout'tur.

| Kaynak | Dil | Lisans | Not |
| --- | --- | --- | --- |
| Wikipedia TR/EN | TR/EN | CC BY-SA | genel/kültür/tarih |
| Fine-News TR (`ksolovev/fine-news`) | TR | etiketsiz | haber metinleri; proje kapsamında istisna |
| OpenWebText2 (`segyges`) | EN | MIT | genel/kültür/tarih |
| The Stack (Python, izin-veren) | EN | dosya-bazlı permissive | kod; kapılı küme, lisans filtreli |
| GSM8K + Hendrycks MATH | EN | MIT | matematik |
| Turkish GSM8K | TR | MIT | matematik |
| open-web-math türevleri | EN | ODC-By | matematik |

SFT verisi: `databricks/databricks-dolly-15k` (CC BY-SA 3.0) ve
Marian çevrimi (Helsinki-NLP/opus-mt-tc-big-en-tr, CC BY 4.0).

Kategori bazında token sayıları (aşağıdaki tablo v5 dönemi 16K-v2 tokenizer
anlık görüntüsüdür; güncel kesin havuz 38,158B ve nihai BPE-16K ile ölçüldü,
ayrıntı `docs/dataset-expansion.md`):

| Dil | Genel | Kültür | Tarih | Kod | Matematik | Toplam |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TR | 4.175,2M | 1.352,2M | 4.615,3M | — | 2,9M | **10.145,6M** |
| EN | 3.638,7M | 2.415,0M | 2.741,2M | 614,6M | 691,6M | **10.101,1M** |

Tokenizer: 16.384 girdilik gerçek BPE (nihai; fingerprint 7704091608306739673,
byte fallback 256/256). Fertility: TR 1,974 token/kelime, EN 1,667 (ölçülen örneklem).

Veri hattı ilkeleri: (i) ham kaynak asla değiştirilmez, filtreleme
ayrı bir aşamadadır; (ii) her kayıt dil ve kategori etiketi taşır,
inse manifestler denetim izi bırakır; (iii) iki ayrı indirme/örnekleme
asla körü körüne birleştirilmez — örtüşme önce ölçülür (Fine-News'da
%67 ve %40 bulunmuştur), sonra normalize-hash dedup ile düşülür;
(iv) alt kümeler deterministik hash ile iç içedir, böylece küçük
modelin verisi büyüğünün alt kümesidir ve holdout hiçbir alt
kümede yer almaz. Kategori etiketleme anahtar-kelime kuralına
dayanır (tarih > kültür > genel önceliğiyle); bu kaba bir
sınıflandırmadır ancak görev-paylaşımını denetlenebilir tutar.

Filtre kriterleri tekrarı engellemek için tasarlandı: kayıt
boyutu (200B–1MB), kelime sayısı (≥30), harf oranı (≥%55),
kontrol karakteri oranı (≤%1) ve tek karakter baskınlığı (≤%45)
denetimleri kaliteli metni eler; normalize-hash kopya denetimi
aynı kaydın ikinci görünümünü düşürür. Bu kurallar anlamsal
kaliteyi ölçmez — konu dışı ama iyi biçimlenmiş metin geçebilir.
Kategori etiketi için anahtar kelime kuralı bilinçli olarak
kaba tutuldu: tarih > kültür > genel önceliği, denetlenebilir
ve ucuzdur; etiketi iyileştirmenin yolu daha fazla kural değil,
kaynak-bazlı ayrımdır (ör. haber başlıkları, ansiklopedi
makaleleri). TR matematik ve TR kod payları hedef altında
kaldığından, eksik kategorilerde paylaşım açığı diğer
katmanlara dağıtılır; tablo bunu şeffafça gösterir.

### 3.3 Rust veri hattı

| Araç | İş | Hızlanma (Python'a göre) |
| --- | --- | --- |
| `filter` | kalite + dil + dedup filtreleme | paralel Rust |
| `tokenizer` | BPE eğitimi + doküman kodlama | 79,8 sn → 7,6 sn (paralel) |
| `subset` | hash'li iç içe alt küme seçimi | seri Python >40 dk → **363 sn** |
| `pack`/`unpack` | zlib paketleme | paralel, Python ile birebir uyumlu |
| `fertility` | token/kelime sayımı | 922 sn → 100,7 sn (**9,2×**) |
| `classify_append` | anahtar-kelime kategori ekleme | 29,2 sn → 8,3 sn (**3,5×**) |
| `hash_scan` | normalize SHA-256 hash taraması (.txt/.bin) | Python 24,6 MB/s → **100,1 MB/s (4,1×)** |
| `encode_docs` | uzunluk-önekli kayıt akışı → BTID + sayım | pack uçtan uca 26,6 s → **20,0 s (1,33×)**, manifest birebir |
| `btid_zstd` | BTID+zstd paralel sıkıştırma/doğrulama | 18,9 MB/s → **59,4 MB/s (3,14×)**, 2,02× oran |
| `btid_manifest` | SHA-256 bütünlük manifesti üret/doğrula | bozulma tespiti; 4 worker paralel |
| `verify_arith` | aritmetik zincir + birim doğrulama | 6,40 s → **2,32 s (2,76×)**, sonuçlar birebir |
| `subset_view` | manifest tabanlı mantıksal subset (verify/index) | 50M: 17.676.727 tekil doküman fiziksel kopyayla birebir |
| `bozkurt_native` (PyO3) | sözlük ve subset indeksi Python'a | encode 0,098 s → **0,004 s (23,84×)**; indeks yükleme 1,06 s → **0,21 s (5,0×)** |

Araçların ortak ilkesi: işi shard/doküman seviyesinde paralelleştir,
determinizmi koru (aynı girdi → aynı çıktı), çıktıyı yazarken
doğrulama yap (BTID magic/sürüm, sözlük parmak izi). Filtre;
boyut, kelime sayısı, harf oranı, kontrol karakteri, tekrar
karakteri ve normalize-hash kopya denetimlerini uygular, kabul
edilen kayıtlara dil manifesti yazar. Tokenizer BPE sözlüğünü
küme-dengeli örneklemeyle eğitir; alt küme seçimi bakiyenin
paylaşım hesabını katman boyutu tablosuyla birlikte yapar.
Paketleme zlib ile ~1,5× sıkıştırma sağlar ve Python tarafıyla
birebir uyumludur; VM'e aktarım bu paketler üzerinden yapılır.

Araç detayları: Filtre, kayıt başına boyut (>1MB ve <200B elenir),
kelime sayısı (en az 30), harf oranı (≥%55), kontrol karakteri
oranı (≤%1) ve tekrar karakteri (≤%45) denetimlerini ve normalize
hash ile tam kopya elemeyi uygular; kabul edilen kayıtlara dil
manifesti (TR/EN, güven) yazar. Tokenizer, küme-dengeli
örneklemeyle iki dilden eşit bütçede BPE girdileri toplar ve
16.384 girdilik sözlüğü bir kez eğitip dondurur — sözlük değişimi
tüm checkpoint'leri geçersiz kılacağı için proje boyunca
korunmuştur. Alt küme seçimi, katman başına havuz sayımını ve
paylaşım hedeflerini (genel %40, kültür %20, tarih %15, kod %15,
matematik %10) iki geçişte çözer; aynı hash semantiği Python ve
Rust uygulamalarında birebir aynıdır ve test vektörleriyle
doğrulanmıştır.

### 3.4 Eğitim tarifi

Kanıtlanmış tarif: bf16 autocast + `torch.compile` + Liger fused CE,
seq 2048, batch 32, lr 3e-4 cosine (son değerin %10'una), warmup 100,
NorMuon (muon-lr 0,002; cubic-NS5). A100 (40 GB) üzerinde 50M'de
~308K token/sn, 150M'de ~118K token/sn ölçülmüştür
(efektif ~118-127 TFLOPS).

Güncel üretim tarifi (V7, Aralık 2026) bu v4/v5 koşularından sonradır ve
farklıdır: Schedule-Free AdamW + native CUDA adım çekirdeği + √d gömme
ölçeği, harici LR zamanlaması yok (SF ortalamayı kendi tutar); A100 80GB'ta
`torch.compile` ile 16K token/adım batch'inde 303K token/sn (compile'sız
170K). Bağlam 512'den 2048'e aşamalı uzatılır. Ayrıntı ve ölçümler §5.8'de.

Eğitim dinamikleri tarafında üç karar öne çıkar. Birincisi,
karışık kesinlik (bf16 autocast + fp32 ana ağırlıklar) derleme
(`torch.compile`) ve Liger fused cross-entropy ile birlikte
kullanılır; bu üçlü 50M'de ~308K tok/sn verir. İkincisi, zamanlama
cosine olup son değer başlangıcın %10'udur; kısa pilotlarda dahi
zamanlama koşu uzunluğuna tamamlanır, böylece hiçbir kol
"erken kesildiği" için cezalandırılmaz. Üçüncüsü, checkpoint'ler
yalnızca ağırlıkları değil optimizer durumunu, batcher RNG'sini
ve veri parmak izini de taşır; yarım kalan bir koşu kaldığı
adından birebir sürdürülebilir. Uzun koşularda periyodik
checkpoint kopyaları VM dışına alınır — oturum kaybı artık
sonuç kaybı değildir.

Veri akışı eğitimde akış (stream) moduyla belgeleri art arda
dizerek sıralar; sequence sınırları doküman ortasında kesilebilir,
bu yüzden BOS/EOS işaretleri modelin doküman sınırlarını
öğrenmesinde tek sinyaldir. Her 1000 adımda bir, eğitimde
görülmemiş holdout diliminden validation ölçülür; checkpoint
aralığı bu ölçümle hizalıdır. Tohum ve veri parmak izi her
checkpoint'e yazılır; farklı sözlükle resume reddedilir.
Bu disiplin, uzun bulut koşularında kesinti sonrası birebir
devamı ve sonuçların denetlenebilirliğini sağlar.

## 4. Deneysel kurulum

- **Eşit bütçe pilotları:** tüm kollar aynı token bütçesi (131M),
  aynı veri, aynı zamanlama ile koşulur; ince ayar/distilasyon
  kestirmeleri kullanılmaz.
- **Holdout değerlendirmesi:** eğitimde hiç görülmemiş %5'lik dilimde
  dil×kategori bazında kayıp.
- **Referans karşılaştırması:** aynı metinlerde tokenizer-bağımsız
  **bits/byte**; SmolLM2-135M/360M, Pythia-160M/410M, GPT-2.
- **TR gramer:** doğru/bozuk minimal çiftlerde ortalama token NLL
  karşılaştırması (107 çift: şahıs/zaman çekimleri, ünlü uyumu,
  hâl ekleri, iyelik, soru eki).
- **Üretim probları:** kısa+uzun bağlam promptlarında greedy üretim
  ve tekrar metriği (4-gram tekrar oranı).

Hiperparametreler ve donanım:

Hesap maliyeti, Colab'ın kredi birimiyle (CU — compute unit)
ölçülür: A100 40 GB oturumu saatte yaklaşık 9,59 CU yazar; A100 80 GB
High-RAM oturumunda Aralık 2026'da 13,10 CU/saat ölçülmüştür. Metindeki
"~47 CU" gibi ifadeler yaklaşık 4,9 saatlik bulut GPU süresi
demektir; dolar karşılığı dönemsel aboneliğe göre değişir.

| Kalem | Değer |
| --- | --- |
| Donanım | Colab A100 40 GB (tek GPU) |
| Kesinlik / derleme | bf16 autocast + `torch.compile` + Liger fused CE |
| Bağlam / batch | seq 2048, batch 32 (65.536 token/adım) |
| Öğrenme hızı | 3e-4, cosine → %10'u, warmup 100 |
| Optimizer | NorMuon, muon-lr 0,002, cubic-NS5, WD 0,01 |
| v4 süresi | 5,0B token, ~308K tok/sn, ~4,6 saat |
| v5 süresi | 2,29B token, ~118K tok/s, ~5,4 saat (tamamlandı) |
| v7 süresi (A100 80GB) | 1,0B token, ~303K tok/s, ~55 dk (Schedule-Free + native kernel + compile) |

Değerlendirme protokolünün gerekçesi: tek metrik hiçbir koşuda
yeterli olmadı. (i) Holdout kategori kaybı, modelin hiç görmediği
metinde dil/kategori kırılımını verir; (ii) bits/byte,
tokenizer'lar arası karşılaştırmayı adil kılar (farklı sözlükler
token başına kaybı anlamsızlaştırır); (iii) gramer minimal
çiftleri, kaybın sakladığı yapısal yeterliliği doğrudan ölçer —
doğru cümle bozuk ikizinden daha olası mıdır? (iv) Üretim probları
greedy ve örneklemeli üretimde tekrar, olgu ve akıcılığı gözle
denetler. Pilotlar yalnızca (i) ile sıralandı; ana koşular
dördüyle birlikte raporlanır.

Pilot protokolünün adilliği için dört koşul sabit tutulur:
aynı token bütçesi (2000 adım × 65.536), aynı veri alt kümesi,
aynı tohum ve aynı zamanlama eğrisi. Yalnızca incelenen bileşen
değişir. Değerlendirme verisi (holdout) hiçbir pilotun eğitim
verisinde yoktur; hash temelli %5'lik dilim tüm alt kümelerden
önce ayrılır. Bits/byte hesabında her model kendi tokenizer'ıyla
kodlar; toplam negatif log-olabilirlik, toplam UTF-8 baytına
bölünür. Gramer çiftleri sistematik şablonlarla üretilir:
şahıs×zaman çekim tabloları (geçmiş, şimdiki, gelecek, aorist,
olumsuz geçmiş, duyulan geçmiş), ünlü uyumu ekleri, hâl ekleri,
iyelik ve soru eki — her çiftte doğru cümle, tek bir ek
bozulmasıyla eşleştirilir.

## 5. Sonuçlar

#### Sonuçları okuma kılavuzu

Sayıların ne anlama geldiği için üç çıpa veriyoruz. (i) **Kayıp:**
16.384 girdilik sözlükte rastgele tahminin kaybı ln(16384) ≈ 9,70
nat'tır (ppl 16.384). Bizim holdout ortalamamız 2,085 nat
(ppl ≈ 8,0) demektir: model, doğru sonraki tokena ortalama
~%12 olasılık verir — şansın (%0,006) yaklaşık 2.000 katı.
Pilotlardaki 3,5 bandı ise ppl ≈ 34 demektir; farklar bu
ölçekte bile anlamlıdır. (ii) **Bits/byte:** rastgele bayt
tahmini 8 bits/byte verir; güçlü İngilizce modeller metinde
~1,0 bandına iner. Bizim TR değerimiz 1,26, EN değerimiz
1,47'dir (50M). (iii) **Gramer:** şans eşiği 107 çiftte
53-54 doğrudur (%50); %85 (91/107) bu eşiğin açıkça üstündedir.

### 5.1 Pilotlar (2000 adım, final validation)

| Kol | Kayıp | Süre |
| --- | --- | --- |
| Base | 3,516 | 425 sn |
| **NorMuon (quintic)** | **3,127** | 490 sn |
| NorMuon (cubic) | 3,123 | — |
| MTP (derinlik 1, w=0,3) | 3,593 | 698 sn |
| Ternary++ asym2 | 5,780 | 536 sn |
| Ternary++ sym15 | 5,699 | 511 sn |
| Düz asym2 + anneal (tamamı) | 3,518 | 591 sn |

WD=1,0 kolu tek epoch'ta 3,151 (varsayılan WD=0,01'e +0,024).

Pilot tablosunun okuması: NorMuon'un kazancı (base'e −0,389)
bu projenin en büyük bileşen kazancıdır ve cubic varyantta
korunur; üstelik cubic adım maliyeti daha düşüktür. MTP'nin
bedeli çift yönlüdür: kayıp +0,077 artar ve adım süresi %65
uzar — yardımcı kayıp bu ölçekte/bütçede taşınamaz. Ternary
tablosu iki aşamalı bir ders verir: annealsız ternary++
felakettir, anneal takvimi ise farkı kapatır; yani sorun
şemanın kendisinden çok nicemlemeye giriş tempodur. Düz
asym2'nin ternary++'ı geçmesi, EMA/SubLN/debias paketinin
kısa bütçede fayda değil yük olduğunu gösterir.

Cubic-NS5'in paritesi tek başına küçük bir kazanç değildir:
adım maliyetinin beşte birini götüren NS rutininin üçte bir
kısmını siler; uzun koşularda biriken süre, aynı bütçeyle daha
fazla token demektir. WD kolu tek epoch'ta hafif cezalandırır;
ancak literatürdeki tekrar cezası azaltımı çok-epoch'lu
rejimlerde aranmalıdır — bu yüzden 150M sonrası koşularda
WD varyantı yeniden açılacaktır. Anneal deneyleri ayrıca
nicemleme başlangıcının zamanlamasının şemanın kendisinden
daha önemli olduğunu gösterir: FP'den kademeli geçiş, STE
dinamiklerini kararlı tutar.

### 5.2 Ana koşular (holdout kategori kaybı)

| Grup | v3 (1,96B tok) | v4 (5,0B tok) | v5 150M (2,29B tok) |
| --- | --- | --- | --- |
| en/code | 1,101 | 1,034 | **1,137** |
| en/culture | 2,566 | 2,501 | 2,548 |
| en/general | 1,211 | 1,175 | 1,224 |
| en/history | 2,655 | 2,584 | 2,638 |
| en/math | 2,649 | 2,583 | 2,640 |
| tr/culture | 2,414 | 2,417 | 2,464 |
| tr/general | 2,462 | 2,075 | 2,134 |
| tr/history | 2,441 | 2,306 | 2,355 |
| **Ortalama** | 2,187 | **2,085** | 2,143 |

v5 (150M, 35.000 adım, final validation 2,297) bu tabloya
ölçekten çok bütçe sınırı olarak girer: 142M parametreye rağmen
yalnızca 2,29B token gördüğü için 50M/v4'ün (5,0B token) gerisinde
kaldı; kategori sıralaması v3/v4 ile aynıdır (en/code ve en/general
en düşük, kültür/tarih/matematik en yüksek). Kapasite artışı,
token bütçesi eşitlenmeden tek başına kazanç değildir.

Şekil 2b — v5 (150M) eğitim kayıp eğrisi (ara ölçüm, adım ~19.650):

![v5 kayıp eğrisi](figs/v5-loss-curve.png)

Şekil 2c — Üç koşunun validation eğrileri (eğriler `scripts/plot_curves.py` ile üretilir):

![Birleşik validation eğrileri](figs/all-runs-validation.png)

v3→v4 farkının anatomisi: token bütçesi 2,56 katına çıktı ve
havuzdaki TR payı üç katına yaklaştı. En büyük düzelme TR
genelde (−0,387) görülür; TR kültür plato yapar (−0,003),
çünkü kültür metinleri havuzda görece az ve tekrarı yüksektir.
İngilizce kategorilerin tümü −0,04…−0,07 iyileşir: 50M ölçeğinde
İngilizce zaten doygunluğa yakındır, ek token getirisi azalmıştır.
Bu tablo, sonraki ölçekte (150M) getirinin TR verisinden
çok model kapasitesinden geleceğini düşündürür.

### 5.3 Referans benchmark (bits/byte, düşük iyi)

| Model | tr/gen | tr/hist | en/gen | en/code |
| --- | --- | --- | --- | --- |
| Bozkurt v3 | **1,349** | **1,259** | 1,466 | 1,164 |
| SmolLM2-360M | 1,840 | 1,801 | **1,037** | **0,763** |
| Pythia-410M | 1,693 | 1,621 | 1,104 | 0,873 |
| SmolLM2-135M | 2,157 | 2,152 | 1,155 | 0,865 |
| GPT-2 | 3,052 | 3,057 | 1,235 | 1,422 |

Referans tablosunun okuması: Türkçe bits/byte'ta farkımız
(%22-30) dil payından gelir; İngilizcede SmolLM2-360M'ın
üstünlüğü, 360M parametre ve trilyonlarca tokenlık bütçesinin
doğal sonucudur. GPT-2'nin Türkçe'deki çöküşü (3,05) ve
üretimdeki karakter döngüleri, İngilizce-tek-dilli ön-eğitimin
Türkçe'ye aktarım sınırını gösterir. Kodda SmolLM2 ailesinin
üstünlüğü, pay ve bütçe kombinasyonunun ürünüdür; bizim
kod payımız %8,3 ile hedeflenen %15'in altındadır.

Bits/byte ölçeğini şöyle okuyun: 8,0 rastgele demektir; 2,0
zayıf ama metni tanıyan bir model; 1,0–1,5 güçlü model bandıdır.
SmolLM2-360M'ın EN'deki 1,037'si bu bandın alt ucudur, bizim
TR 1,259'umuz aynı bandın içindedir. Farklar 0,1 bits/byte
mertebesinde bile anlamlıdır, çünkü metnin toplam baytına
çarpıldığında büyük olasılık farkına karşılık gelirler.

### 5.4 Türkçe gramer (107 çift)

v2: 89/107, v3: 90/107, v4: 91/107 (%85,0), **v5 final: 99/107
(%92,5)**. Referanslar 22'lik ilke kümesinde ≤14/22. Sistematik
zayıflık her sürümde 2. şahıs uyumudur (v5'in 8 hatasının 6'sı
"sen" özneli şimdiki/aorist çiftleri + 1. çoğul geçmiş zaman);
ünlü uyumu çiftleri neredeyse eksiksiz geçilmektedir. v5'in
kazancı ölçekten gelirken 2. şahıs kör noktası bütçeden
bağımsız sürmektedir: diyalog verisi olmadan düzelmesi beklenmez.

Hata deseninin dökümü (v4, 16 kaçırılan çift): 2. tekil şahıs
(senin/geliyorsun/yapmışsın/öğretmensin) 8 çift, 2. çoğul şahıs
gelecek zamanı (-acaksınız) 3 çift, 1. çoğul aorist (-iz yerine
-siniz seçimi) 3 çift ve yönelme hâli (garaja) 1 çift. Ünlü
uyumu çiftlerinin tamamı geçilmiştir. Bu dağılım, morfolojik
bilginin var olduğunu ama sık olmayan çekimlerin güven
eşiğini aşamadığını söyler: haber dili 3. şahıs anlatımıdır,
2. şahıs ancak alıntı ve yönergelerde belirir. Çözüm yolu
diğer kategorilerde olduğu gibi veri çalışmalarına çıkar:
diyalog ve soru-cevap üslubundaki Türkçe metinlerin havuza
katılması, sentetik çekim verisi yerine doğal metindir.

### 5.5 SFT dersi

50M base üzerine Dolly (EN + Marian ile TR çeviri, 30K doküman)
SFT'si formatı öğretmiş (soru tekrarı kalktı, dil eşleşiyor) ancak
olgu doğruluğunu düzeltmemiştir; 6 epoch overfit etmiştir
(validation 1,038 → 1,351). Sonuç: bilgi pretraining ölçeğinden
gelir; SFT 150M sonrasında 1-2 epoch + checkpoint seçimiyle uygulanacak.

Şekil 2 — v3/v4 validation eğrileri: [docs/figs/v3-v4-validation.png](figs/v3-v4-validation.png).

Şekil 3 — Veri hattı (kaynaklardan eğitime):

![Veri hattı şeması](figs/pipeline.svg)

SFT ayrıntısı: veri, Dolly'nin 15.011 kaydı ve Marian ile
Türkçe'ye çevrilmiş ikizleridir; şablon
`### Instruction / ### Response` biçimindedir ve kayıp tüm
tokenlar üzerindedir (tamamlanma-maskeleme yok). Altı epoch
koşusunda validation kaybı 500. adımda 1,038 ile en iyi
değerine ulaşıp sonra yükselir; üretim probları formatın
öğrenildiğini ama olguların yanlışlandığını gösterir
(başkent sorularında yanlış ülkeler, aritmetikte örüntü
döngüsü). İki çıkarım: (i) epoch sayısı ve checkpoint seçimi
SFT kalitesini belirler — 1-2 epoch aralığı doğrudur;
(ii) maskeli kayıp ve daha kaliteli Türkçe yönerge verisi,
sonraki sürümün kaldıraçlarıdır. Yine de olgu tavanı
pretraining ölçeğinden gelir; SFT bunu aşamaz.

v5 SFT'si (150M base; aynı Dolly+Marian verisi, completion-only
maske, lr 1e-4, 349 adım ≈1x ve 698 adım ≈2x token bütçesi) bu
dersi tersine çevirdi: eğitim kaybı 2,89 → 2,40 (1x) ve 1,94'e
(2x) indi ancak ayrı tutulan SFT validation kaybı iki koşuda da
~3,15'te düz kaldı; 10 probluk kontrolde iki checkpoint de
**0/10 katı doğru** verdi (soru tekrarı ve döngü baskın, olgular
yanlış). Yani bu bütçe ve öğrenme hızında format bile
genelleştirilememiş, kayıp yalnızca eğitim örneklerinin
ezberlenmesiyle düşmüştür. v4'teki 6-epoch sonucuyla birlikte
okunduğunda SFT'nin davranışı bütçeye duyarlıdır ve ara bölge
(2-4 epoch, daha yüksek lr pilotu, held-out completion kaybıyla
erken durdurma) V6'da ölçülecektir; olgu tavanı yine pretraining
ölçeğindedir.

### 5.6 Hata analizi (üretim problarından)

| Hata türü | Örnek | Gözlem |
| --- | --- | --- |
| Tekrar döngüsü | soru cümlesini aynen tekrarlama | greedy'de en yaygın; repetition penalty kısmen kırıyor |
| Olgu hatası | başkent/sembol sorularında yanlış olgu | bilgi pretraining ölçeğine bağlı; SFT düzeltmiyor |
| Kod çöküşü | `def fibonacci` sonrası boş/karakter tekrarı | kod payı ve tek-satır prompt koşulu |
| Matematik | sonucu yerine örüntüyü sürdürme (`5+3 => 6+3…`) | aritmetik bu ölçekte güvenilir değil |
| Dil-içi savrulma | sampling'de varlık salatası | düşük sıcaklıkta daha az, T=0,8'de belirgin |

#### v5 ara ve final checkpoint insan değerlendirmesi

Ara checkpoint (adım 26.000, 1,70B token) ve final checkpoint
(adım 35.000, 2,294B token, 142,2M parametre) CPU'da aynı 150
soruluk küme (15 kategori × 10, kolay/orta/zor) ile değerlendirildi;
ara ham çıktılar `docs/v5-eval-raw.md`, final ham çıktılar
`docs/v5-final-eval-raw.md` dosyasındadır. Katı puanlamayla
(doğru ve tutarlı cevap = 1) greedy başarı iki checkpoint'te de
**0/150**'dir: model soruyu tekrarlıyor, EOS ile boş dönüyor
(finalde toplam 15/150 boş; EN dil bilgisi 4/10, yaratıcı 5/10)
veya konu dışı haber üslubuyla sürüyor. Kısmi bilgi yalnızca
bağlam tekrarında görünür (köpek isimleri doğru aktarılıyor ama
cevap cümlesi kurulmuyor). Sampling de olgusal doğruluk
üretmiyor. LR'ın düşüşü ve ek 8.000 adım davranışı değiştirmedi:
sorun geçici değil, base modelin soru-cevap biçimine ve olgu
bilgisine erişememesidir. CPU çıkarımı ~35 tok/sn ölçülmüştür.

#### Çoktan seçmeli test: neden şans seviyesinde?

60 soruluk likelihood testinde ara checkpoint 13/60 (%21,7),
final checkpoint 17/60 (%28,3) verdi; şans beklentisi ~15,3/60'tır
(59 soru × 1/4 + 1 soru × 1/2). İki skor da şansın gürültü
bandının içindedir: "şansın altında kalma" istatistiksel olarak
kurulmamıştır. Kategori dökümü (final): TR kültür 2/10, EN kültür
3/10, matematik 0/10, mantık 2/10, bilim 5/10, dil bilgisi 5/10.
Bilim ve dil bilgisinin %50'si, sembol/zaman gibi kalıplaşmış
ilişkilerin öğrenildiğini gösterir.

Dört mekanizma şans seviyesini açıklar:

1. **Tasarım yanlılığı:** doğru cevap indeksi dengesizdir
   (indeks 1: 34/60, indeks 3: 1/60). Matematikte doğru cevap
   8/10 indeksi 1'dir; model bu kategoride indeksi 1'i hiç
   seçmemiştir (çoğu maddede fark 1 natın altında, iki maddede
   3+ nattır). Skor, bilgiden çok konum ve sıklık önceliğini
   ölçmektedir.
2. **Token-sınırı hipotezi reddedildi:** seçeneklerin ayrı
   kodlanması yerine prompt+seçenek birlikte kodlanarak
   (joint) iki puanlama (ortalama/toplam logprob) koşuldu;
   sonuçlar 15/60 ve 14/60 ile eski yöntemden (17/60) iyi değil.
3. **Sinyal yokluğu:** çoğu maddede doğru seçenek ile en iyi
   yanlış seçenek arasındaki fark ortalama token başına 1
   natın altındadır; model "Cevap:" devamında doğru olguyu
   ayırt edememekte, insan değerlendirmesindeki tekrar
   davranışıyla tutarlı biçimde en sık/şablon cevaba kaymaktadır.
4. **Ölçek:** n=60'ta %28 ile %25 arasındaki fark anlamlı
   değildir; kategori başına 10 soru alt küme hükmü vermez.

Sonuç: test, bu ölçekte ayırt edici değildir; V6'da konum
dengeli, daha büyük (≥200 madde) ve joint puanlamalı bir küme
kullanılacaktır. Öğrenme sürüyor mu sorusunun yanıtı burada
değil, holdout kaybı ve gramerdeki (+8 çift) net iyileşmededir.

### 5.7 Yorum

Üç desen öne çıkıyor. Birincisi, optimizasyon kazancı mimari
kazançtan büyüktür: NorMuon'un −0,39 nat'ı, Hybrid FP'nin base'e
farkının (−0,08) yaklaşık beş katıdır. İkincisi, token bütçesi
grameri bilgiden daha hızlı düzeltir: v3→v4 arasında gramer
yalnızca +1 çift iyileşirken TR genel kaybı −0,39 düzelmiştir;
yani kayıp, üretim kalitesinin tam karşılığı değildir.
Üçüncüsü, negatif sonuçlar da bilgi taşır: MTP'nin zararı ve
ternary++'nın çöküşü, kısa bütçede yardımcı kayıpların ve
nicemlemenin bedelini gösterir; anneal takvimi bu bedeli
büyük ölçüde geri alır. Referans karşılaştırmasında Türkçe
avantajı, İngilizce geriliğin aynasıdır: toplam token bütçesi
aynı kaldığında dil payı birini öne geçirir.

Bütünsel değerlendirme: Bozkurt, küçük ölçekte "ne işe yarar,
ne yaramaz" sorusunu tek GPU ve sınırlı bütçeyle cevaplayan bir
deney düzenidir. En güvenilir kazanımlar optimizasyon (NorMuon),
token bütçesi (overtraining) ve veri disiplininden (dedup,
holdout, eşit bütçe) gelmiştir. Mimari yenilikler mütevazıdır;
asıl değer, her kararın ölçülebilir olması ve hata kayıtlarının
şeffaflığıdır. Bu çerçeve, 150M ve ötesi için de aynı disiplinin
sürdürüleceğini garanti eder.

### 5.8 V7 üretim fazı (Aralık 2026): Schedule-Free, A100 ve bağlam uzatma

V7 derlemi (sözlük fingerprint 14006730773891962284) üzerinde yürütülen üretim
fazının ölçülmüş özeti aşağıdadır; ayrıntılar `docs/production-configs.md`,
`docs/gpu-optimization.md` ve `docs/a100-optimization-inventory.md` dosyalarındadır.

**Optimizer.** Eşit bütçeli P3 pilotunda (50M, 4M token, tek tohum) Schedule-Free
AdamW 6,3008 nat ile en iyi, AdamW/WSD 6,8191, SCALE 7,4051 ve Schedule-Free+
8,2616 aldı. Üretim tarifi: Schedule-Free AdamW + native CUDA adım çekirdeği
(backend sessizce PyTorch'a düşmüyor; koşuda `native` doğrulandı, 80/80 çağrı) +
√d gömme ölçeği, harici LR zamanlaması yok.

**A100 hızı.** 50M, bf16, A100-SXM4-80GB: `torch.compile` 16K token/adım batch'te
170,4K → **303,4K token/sn** (+%78). Batch taraması (compile'sız) 8K/16K/32K/65K
için 153,7K/170,4K/172,6K/163,1K; compile ile 32K 298,2K ve 65K 262,0K kaldı -
hız 32K'da doyuyor, en iyisi 16K. LR pilotu (62M token/kol): 1e-3, 1,5e-3 ve 2e-3
için holdout kaybı 2,943 / **2,910** / 2,916.

**1B token koşusu.** 61.035 adım, ortalama 301,6K token/sn, son eğitim kaybı
1,97, gradyan normu ortalama 0,24 (maks 1,53), tepe VRAM 6,8 GiB, NaN/Inf yok.

**Bağlam uzatma (midtraining).** Düşük LR'li (3e-4) 200M token'lık faz ile bağlam
512'den 2048'e uzatıldı (config sınırı 2048; YaRN gerekmez). Holdout (en/general,
8×4 pencere): seq 512 kaybı 2,799 → 2,800 (değişmedi), seq 2048 kaybı
**4,413 → 3,293** (ppl 82,5 → 26,9). Model uzun bağlamı kullanmayı öğrenirken
kısa bağlamı korumuştur.

**Değerlendirme (1B checkpoint, 12 doküman/grup).** Bits/byte: EN 1,09-1,42;
TR 2,52-2,93. Gramer minimal çift testi 55/107 (%51; şans ~%50). Üretim
problarında İngilizce akıcı ama olgu zayıf, Türkçe ise tekrara düşmektedir.
SFT verisi (Dolly-15k, V7) 3,35M token'dır ve TR talimat verisi havuzda yalnız
~93K tokendır - Türkçe talimat yeteneği için veri sınırı gerçektir.

**SFT.** Completion-only SFT (kayıp yalnız cevap tokenlarında) mid
checkpoint'ten başlatıldı. 2 epoch'ta bile "###" tekrarı biter ve cevap
biçimi öğrenilir; 6 epoch'ta gramer 66/107 (%61,7) ve basit olgu yanıtı
("The capital of France is Paris") elde edilir. Türkçe talimatlar hâlâ
zayıftır: havuzdaki TR talimat verisi ~93K token'la sınırlıdır.

**5B token devam koşusu.** Aynı checkpoint'ten seq 2048, lr 3e-4, SF + native
kernel, compile ile 76.294 adıma kadar koşuldu: toplam 6,0B token, ortalama
235,3K token/sn, son eğitim kaybı 1,99. Nihai checkpoint değerlendirmesi
(12 doküman/grup): BPB EN ~1,38, TR 2,41-2,82; gramer 60/107 (%56). Yani
5B ek token TR/EN kaybını düşürdü ama gramer şans düzeyinden belirgin
ayrılmadı - 50M ölçeğinde kapasite ve SFT sınırı korunuyor.

**Checkpoint benchmark eğrisi.** Her 5.000 adımda bir checkpoint vLLM
üzerinden puanlandı (kural tabanlı, yargıç LLM yok; `runs/bench_vllm/`).
Toplam puan 47,8 → 48,8: en iyi dil modelleme 91,8, bağlam 100, gramer 58,9,
bilgi 40; matematik (20-35), mantık (6,7-20) ve kod (25-41,7) küçük görev
setlerinde yüksek varyansla dalgalandı. Bu eğri bir eğilim göstergesidir,
mutlak skor değil.

**FLASH Attention ölçümü.** FA2 yalnızca bf16'da kullanılabilir; bf16 A/B'de
(3060) uçtan uca fark seq 2048'de ~%0,45, seq 512'de gürültü sınırındadır ve
loss dört backend'de birebirdir. Attention adımın küçük bir kısmı olduğundan
FA2 üretim tarifine alınmadı; varsayılan mem-efficient yolu korunur
(`docs/fa2-a100-notes.md`).

**Dürüst okuma.** §5.4'teki eski sürüm skorları (v5: 99/107) farklı sözlük, veri
karışımı ve ölçekle ölçülmüştür; bu satırlarla doğrudan karşılaştırılamaz. 1B
token, bir değerlendirme kilometre taşıdır, kapasite sınırı değil: TR tarafında
gramer ve üretim henüz zayıftır; çözüm daha fazla token, SFT ve diyalog
verisinden geçer.

### 5.9 V7 veri aktarımı, plato, resume ve SFT bulguları (Aralık 2026)

**Veri transferi.** tokenized_v7 (33,25 GB, 16.481 BTID shard) tek tar arşivi
olarak `zstd -9` ile 18,20 GB'a sıkıştırıldı (oran 0,547; 5,5 dk) ve HF private
dataset reposuna (`alztrk/bozkurt-v7-tokenized`) yüklendi. VM'den indirme
hızları (30 sn'lik koşularla ölçüldü):

| Yol / ayar | Hız | Not |
| --- | ---: | --- |
| HF xet (varsayılan) | 282,6 MB/s | |
| xet + `HF_XET_NUM_CONCURRENT_RANGE_GETS=32` + `HF_XET_HIGH_PERFORMANCE=1` | **331,5 MB/s** | en yüksek |
| SSH/scp | ~2,7 MB/s | ~1,5 saat |
| colab upload API | ~2 MB/s | |

Uçtan uca: indirme 65 sn + `zstd -d -T0 | tar x` 95 sn = ~2,7 dk; açılan
16.481 shard doğrulandı.

**Pretrain platosu.** Holdout kaybı step 314.000'de 0,7488, step 322.000'de
0,7494: 8.000 adım sonra kayıp değişmedi. Bu noktada 5,14B token işlendi
(veri havuzunun ~%31'i).

**Resume dersleri.** (a) checkpoint-mirror'daki dosyalar yalnız yanlarında
`.pt.sha256` varsa geri yüklenir; yan dosyasız checkpoint sessizce atlanır.
(b) `/content/work/150m_pretrain.pt` mevcutsa auto-resume mirror'a hiç bakmadan
onu yükler; eski bir düşük adımlı checkpoint bu dosyada kalırsa eğitim yanlış
yerden sürer. (c) Schedule-Free'de metrics'e yazılan loss y (gradyan) noktasına
aittir; checkpoint'ler x (eval) noktasında saklanır, bu yüzden log loss'u
checkpoint kalitesini yansıtmayabilir. Artık `loss_x` alanı da yazılıyor
(`src/bozkurt/train.py`).

**SFT durumu.** 150M SFT, step 322.000 checkpoint'inden başlatıldı; 828M
tokenlık karışım, completion-only maske ve 2048 bağlamla 50.000 adım
hedefleniyor. Karışım: OpenHermes 311,9M + OpenOrca 477,3M + orca_ext 221,9M +
Türkçe setler ~581M (zahide 33,5M, InstrucTurca 263,4M, barandinho 141,4M,
tascib 91,6M, zonay 34,6M, TFLai 5,3M, sentetik 1,7M) + Dolly EN 3,4M. Step
24.800'de `torch.compile` ile ~76,5K token/sn ölçüldü.

### 5.10 Çekirdek optimizasyonu, SFT benchmark'ı ve plato LR taraması (Aralık 2026)

**Çekirdek optimizasyonu (A100).** Native SF AdamW adım çekirdeğine float4
vektörleştirme eklendi (commit 20b646d): 5 adım sonrası çıktı farkı 0,000e+00,
yani bit düzeyinde eşitlik korundu; 50M parametrede python döngüsüne karşı
6,55× hızlanma ölçüldü (A100). Medyan native adım ~%10 daha hızlı (RTX 3060
ölçümü gürültülü). Fused RoPE fwd+bwd CUDA çekirdeği (native/cuda/fused_rope,
commit b24cfc1) mikro-benchmark'ta ileri geçişte 4,6-5,1×, fwd+bwd'de 2,2-2,3×
verdi (A100); blok profilinde RoPE grubu 8,46 ms'den ~1,2 ms/adıma indi ve
toplam çekirdek süresi 50,6 → 43,8 ms/adım (-%13,4) oldu.

RMSNorm tarafında iki deneme kazanç vermedi: vec4 varyantı bf16 fwd+bwd'de
0,175 → 0,232 ms (%33 gerileme) verdiği için geri alındı; özel RMSNorm
çekirdeği de A100'de torch F.rms_norm'dan yavaş kaldı (0,237 vs 0,170 ms),
bu yüzden torch yolu korunuyor. `enable_gqa` seçeneği (BOZKURT_SDPA_GQA,
commit 728378c) A100'de GQA şekilleriyle fwd+bwd'yi 0,517 → 0,304 ms (1,7×)
kısaltır; ancak 150M modeli MHA olduğu için bu modelde etkisizdir ve RTX
3060'ta enable_gqa hâlâ math backend'e düşer (5,93 vs 0,36 ms). Seçenek bu
yüzden varsayılan kapalıdır, A100 fırlatmalarında açılır. Native SwiGLU
engine A100'de derlendiğinde SwiGLU grubu 4,88 → 0,75 ms/adıma indi.

**Blok profili (A100, 150M, B8 S512, eager).** Çekirdek toplamı 50,6 →
42,9 ms/adım. En büyük kalan gruplar: Gate/Up %16,8, QKV %15,9, Dikkat
%10,5, RMSNorm %10,2.

**SFT benchmark (v2).** Benchmark v2 (repeat 2, bootstrap 2000, yargıç yok)
SFT step 50000'de ham toplam 63,02/100, normalize 0,4883 verdi; %95 güven
aralığı [58,88-67,15], gürültü tabanı 0,0. Pretrain step 314000 (53,33) ile
kategori kıyası:

| Kategori | Pretrain 314K | SFT 50K |
| --- | ---: | ---: |
| language | 88,34 | 100,00 |
| grammar | 67,50 | 83,75 |
| knowledge | 37,50 | 45,83 |
| math | 27,50 | 17,50 |
| logic | 21,88 | 25,00 |
| code | 54,17 | 62,50 |
| generation | 48,70 | 66,56 |
| context | 50,00 | 72,22 |
| instruction | 43,75 | 56,25 |
| **Toplam (ham)** | 53,33 | **63,02** |

Tek gerileyen kategori matematiktir. TR/EN kırılımı (pretrain → SFT):
TR BPB 3,226 → 1,425, EN BPB 1,243 → 1,316; TR gramer %42,5 → %77,5, EN
gramer %92,5 → %90,0; TR bilgi %29,2 → %50,0, EN bilgi %45,8 → %41,7.
Türkçe SFT'den en çok kazanan taraftır, ama TR gramer hâlâ EN'in altındadır
(%77,5 vs %90).

**TR üretim döngüsü.** 4-gram tekrar (repeat4): TR 0,628 (pretrain) →
0,521 (SFT), EN 0,138 - TR'de tekrar hâlâ yüksektir. repetition_penalty A/B
(SFT checkpoint, 10 TR istem):

| penalty | repeat4 (TR) |
| --- | ---: |
| 1,0 | 0,52 |
| 1,1 | 0,16 |
| 1,2 | 0,02 |
| 1,3 | 0,00 |

**SFT yapılandırması.** SFT koşusunun `--embedding-scale sqrt_d` ve
`--rope-cache` olmadan yapıldığı fark edildi (pretrain sqrt_d kullanıyordu);
`sft_150m.py` düzeltildi.

**Plato LR taraması.** step 322.000'den 3000 adım × 16384 token (A100),
sabit değerlendirme dilimi; baseline 1,7568:

| lr | Değerlendirme kaybı |
| --- | ---: |
| 3e-4 | 0,82832 |
| **1e-3** | **0,77761** |
| 3e-3 | 0,79795 |

Yorum: plato "LR çok düşük" kaynaklı değildir; mevcut 1e-3 zaten en iyi
değerdir ve kapasite sınırı hipotezi güçleniyor. Not: değerlendirme dilimi
eğitim verisiyle örtüşmektedir (kısmen ezberleme ölçülür); göreli kıyas
anlamlıdır.

## 6. Tartışma

Küçük ölçekte en büyük kazançlar optimizasyondan (NorMuon, −0,39 nat)
ve token bütçesinden (2,56× token → −0,10 nat holdout) gelmiştir.
Mimari farklar (Hybrid FP) daha küçük ama tutarlıdır. Ternary
nicemleme, anneal takvimi ortada bitirilip düz şemayla kullanıldığında
FP'ye yaklaşmaktadır (+0,09); ternary++ paketi bu bütçede geride
kalmıştır. Üretimde greedy döngüler 400M altı tüm modellerde
yaygındır; tekrar cezası geçici bir merhem, kök çözüm veri
çeşitliliği ve ölçekdir.

Tartışmayı üç eksende toplayabiliriz. **Ölçek:** 50M'de aşırı
eğitim akıcılığı belirgin iyileştirir ama olgu bilgisini tavanına
ulaştırmaz; 150M ve üzeri, bilgiyi satın almanın yoludur ve
bütçe disiplini (periyodik checkpoint yedekleri, tamamlanabilir
adım hedefi) bunu gerçekçi kılar. **Veri:** en ucuz kazanç artık
miktarda değil kalitededir — near-duplicate temizliği, şablon
boilerplate'in atılması ve 2. şahıs içeren metinler (diyalog,
sorü-cevap üslubu) gramer zayıflığını doğrudan hedefler.
**Ölçüm:** Holdout kaybı ile üretim kalitesi arasındaki makas,
yalnızca minimal-çift ve prob ölçümleriyle görünür olur; bu
üçlü denetim ileride de korunmalıdır.

Ekonomi tarafında not düşelim: koşuların tamamı tek A100
oturumunda, toplamı yaklaşık 150 CU'nun altındaki bir bütçeyle
tamamlandı. Bu ölçekte araştırma hızını belirleyen şey ham
FLOPs değil, ölçüm disiplinidir — her koşu bir öncekinin
üzerine yazılmadan, eşit bütçeyle ve denetlenebilir kayıtla
yapıldığında küçük bileşenler bile güvenle seçilebiliyor.
Negatif sonuçların (MTP, ternary++, loop) kayda geçmesi,
aynı deneylerin tekrarını önler ve bütçeyi korur.

Çıkarım perspektifi de tartışmaya değer: 50M–150M sınıfı modeller
tek GPU'da ve hatta uç cihazlarda çalışabildiği için, bu ölçekte
kazanılan her kalite birimi doğrudan hizmet kalitesine yansır.
Tersine, spekülatif çıkarım (MTP taslağı, DFlash) bu ölçekte
henüz net kazanç sunmuyor: taslak kabul oranı küçük modelin
kalitesiyle sınırlı. Bu yüzden yatırım sırası bilinçli olarak
pretraining kalitesi → SFT → çıkarım optimizasyonu biçimindedir.

Son bir gözlem: bu projenin en taşınabilir çıktısı model
ağırlıklarından çok ölçüm disiplinidir. Eşit bütçeli pilot,
denetlenebilir holdout ve çok katmanlı değerlendirme olmadan
küçük ölçekte bile yanlış kararlar verilebilir — ilk koşuda
olduğu gibi. Negatif sonuçların gizlenmemesi de bu disiplinin
parçasıdır: MTP ve ternary++'nın reddi, loop ve SGF'nin
elenmesi, tek bir cümlelik "denendi, olmadı"dan daha
bilgilendiricidir; çünkü koşulları (bütçe, ölçek, takvim)
ile birlikte belgelenir.

## 7. Sınırlılıklar ve gelecek iş

- 150M koşusu (2,29B token) tamamlanmıştır; tam Chinchilla bütçesi
  (3B token) mevcut bakiyeyi aşmaktadır.
- Uzun bağlam (seq 4096+), bounded-KV ve aşamalı bağlam müfredatı
  (SkyLadder) ayrı hat olarak planlanmıştır.
- Veri kalitesi sonraki kaldıraçtır: havuz-geneli near-duplicate
  (MinHash) temizliği ve 2. şahıs içeren diyalog metinleri.
- SFT: checkpoint seçimli, completion-maskeli sürüm.

Önemli sınırlılıklar açıkça kaydedilmelidir. (1) Değerlendirme
örneklemleri küçüktür: bits/byte 48 doküman, gramer 107 çift
üzerindedir; ±2 çift farklar gürültü bandındadır. (2) v3→v4
karşılaştırması hem tarifi hem veriyi değiştirdiği için saf
nedensellik taşımaz; kanıt pilotlardan gelir. (3) Türkçe
matematik verisi (1,5M token) kategori payının çok altındadır;
TR kod derlemi yoktur. (4) SFT verisi çeviri kaynaklıdır;
Marian çeviri hataları etikete karışır. (5) İnsan değerlendirmesi
ve standart görev kümeleri yoktur; üretim kalitesi prob
incelemesine dayanır.

Sayısal sınırlılıklar: pilotların tümü tek tohumla koşuldu;
±0,02 nat altı farklar gürültü sayılmalıdır. Bits/byte hesabı
48 dokümana, gramer hesabı 107 çifte dayanır; alt grup
farklarında güven aralıkları geniştir. v3→v4 karşılaştırması
tarif ve veriyi birlikte değiştirdiği için nedensel okuma
yapılamaz; AB karşılaştırmaları yalnızca pilotlardadır.
Veri sınırlılıkları: Fine-News lisansı etiketsizdir ve
kullanımı proje kapsamında istisna olarak işaretlenmiştir;
TR matematik ve TR kod payları hedefin altındadır; kategori
etiketleri anahtar-kelime kuralıyla üretilir ve gürültülüdür.
SFT verisi çeviri kaynaklıdır; çeviri hataları eğitime karışır.
Son olarak sözlük 16.384'te tutuldu (nihai gerçek BPE, fingerprint
7704091608306739673): TR fertility 1,974, EN 1,667 (ölçülen örneklem).
8K–64K arası çok-seed eşit-FLOP deneyleri 150M'da 16K'yı ortalama
en iyi buldu; eski checkpoint uyumluluğu artık korunmuyor ve model
sıfırdan eğitilecektir.

Gelecek iş sırası deneysel değere göre dizilmiştir:
(1) 150M sonucunun holdout/gramer/prob üçlüsüyle kapanışı,
(2) SFT'nin 1-2 epoch checkpoint seçimiyle tekrarı,
(3) düz asym2 uzun pilotu (anneal %25, 8000 adım),
(4) havuz-geneli near-duplicate temizliği ve TR diyalog
verisiyle 2. şahıs açığının kapatılması, (5) seq4096
eğitimiyle uzun bağlam ve YaRN ekstrapolasyon ölçümü.
Her adımda aynı disiplin geçerlidir: eşit bütçe, ayrı
holdout, gramer ve üretim denetimi.

Kod denetimi düzeltmeleri (2026-12-15): Bağımsız derin kod
denetiminin doğrulanan bulguları giderildi — learn-scale/lattice
kurulum sırası, sym13 learn-scale yuvarlama sırası (13 seviye
korunuyor), adapt bit-maliyeti, anneal sırasında debias
ölçeklemesi, EMA'nın optimizer adımına taşınması, init-from ve
resume'da tokenizer/ayar doğrulaması, tembel validation kurulumu,
eğitim penceresi-baglam ayrımı, log_alpha gruplaması, beam
search'de canlı ışınların havuza dahil edilmesi, stream
örnekleme ağırlıklarının pencere sayısıyla düzeltilmesi, sözlük
ve token kimliği doğrulaması. Ek olarak NaN/Inf durumunda
optimizer adımı atlanıyor (sonlu-olmayan adım state'i zehirlemez)
ve completion-only SFT kaybı geçerli token sayısına göre
normalize ediliyor. Chunked CE artık backward'da parça
checkpoint'i kullanır; packed export debias katsayılarını saklar
ve learn-scale eşdeğerliği sayısal doğrulamadan geçer.
168 birim testi yeşildir (Aralık 2026 itibarıyla 372).

İkinci denetim turu (2026-12-15): Rust çekirdeği ve veri hattı
satır satır yeniden denetlendi. Öne çıkan düzeltmeler: subset
yazıcısında bayat-shard temizliği ve çıktı=master koruması,
build betiklerinde silme için `--force` zorunluluğu, BTID token
değer doğrulaması, encoder azami uzunluğunun sözlükten türetilmesi
(BPE girdilerinin bayt uzunluğuna erişilebilirliği; eski
shard/checkpoint'ler geçerli kalır), filtrenin deterministik
iki-fazlı dedup'ı, akışlı (bellekte biriktirmeyen) sözlük eğitimi,
exact/MinHash dedup denetim aracı ve classify-append'e hedef-havuz
dedup koruması. TR havuzunda exact kopya oranı %0,21 ölçülmüştür;
MinHash adayları şablon haber metinlerinde yoğunlaşır.

### Ertelenen işler ve tetikleyicileri

Kod denetiminde bulunup bilinçli ertelenen maddeler ve yeniden
ele alma koşulları:

- **Gerçek batched decode (sol padding + cache):** üretim şu an
  satır satır çalışır. Çok kullanıcılı servis gereksinimi doğmadan
  büyük bir çıkarım motoru işidir; tek kullanımlı araştırma
  kullanımında kazancı yoktur.
- **SGF eğitim/çıkarım tutarlılığı ve GPU senkronları:** SGF kapalı
  ve park hâlindedir (yerel testlerde kazanç vermedi). Chunk ile
  token-token birleştirme zamanlamalarının eşitlenmesi, özellik
  yeniden canlandırılırsa yapılacak bir yeniden tasarımdır.
- **Latent KV'de tam absorption:** incremental projekte-KV cache
  O(T²) yeniden projeksiyonu kaldırır; ancak latent + projekte KV
  birlikte saklanır. Gerçek MLA absorption bellek kazancını korur
  ama RoPE'lu anahtar bölünmesi ve GQA gruplamasıyla dikkatli
  uygulama ister; HLT hattı canlanırsa yapılacaktır.
- **Gerçek düşük-bit çıkarım çekirdeği:** paketli export biçimi
  hazırdır (ternary/sym13/sym15); özel matmul çekirdeği yalnızca
  ternary checkpoint'ler servis edilecekse anlamlıdır.
- **Üretimde çıktı kopyalama ve EOS senkronu (3.3):** uzunluk
  semantiğini değiştirme riski karşısında kazanç küçüktür;
  profil baskın çıkarsa ele alınır.
- **NS'in FP32 maliyeti (5.2):** eğri doğru ve ölçüldü; bf16 ya da
  toplu-matmul varyantları ancak optimizer adımı darboğaz
  olursa (300M+) gündeme gelir.

Veri genişletme planı (onay bekliyor): Hedef, EN'i azaltmadan
TR'yi ~10B tokene çıkarmaktır (mevcut açık ~7,45B). İlk pilot
uygulandı: Temiz OSCAR 2301'in ilk 1,5M kaydı akışla indirilip
filtrelendi ve hedef-havuz dedup'ıyla eklendi (pilot **+1,09B**, kalan 4,9M kayıtla birlikte toplam **+4,49B TR token**; TR toplamı 7,03B). HPLT 3.0 (CC0, WDS sıralı) bin-10 diliminin tamamı (170,6K doküman) **+1,81B token** daha ekledi (filtre kabulü ~%99,9; hedef-havuz exact çakışması 0); bin-9 dilimleri (285K doküman) **+1,30B** ile **10B TR hedefini aştı (10,15B)**. İngilizce tarafında HPLT EN bin-10 iki dilimi (314K kabul) **+1,60B token** ekledi; **EN 10,10B ile 10B hedefini de aştı** (toplam 20,25B). Aday kaynaklar:
HPLT 3.0 Türkçe (CC0, kalite-sıralı 228GB; üst kalite dilimleri
alınacak), Temiz OSCAR 2301 (2,19B kelime, temizlenmiş), CulturaX
/ Temiz mC4 TR (21B kelime, 168GB; lisans zinciri mC4/OSCAR/CC0),
OpenSubtitles TR (diyalog; lisans incelemesi gerekli). Her kaynak
önce sürümlü staging havuzunda filtreden geçer, exact + doğrulanmış
MinHash near-duplicate temizliğinden sonra ana havuza eklenir;
büyük indirme öncesi disk ve lisans onayı kapıdır.

## Ek: Yeniden üretilebilirlik

```bash
# Rust araçları (native/)
cargo build --release            # filter, tokenizer, subset, pack, unpack, fertility
./target/release/subset data/tokenized data/subsets/data50m4 150m 16 0
./target/release/pack data/subsets/data50m4 data/subsets/data50m4.packed 4 6

# Eğitim (v4 tarifi; v5 için --model-size 150m, adım 35000)
python -m bozkurt.train \
  --data data/subsets/data50m4 --output checkpoints/bozkurt-50m-v4.pt \
  --model-size 50m --steps 76300 --batch-size 32 --sequence-length 2048 \
  --learning-rate 3e-4 --warmup-steps 100 \
  --hybrid-fp --optimizer normuon --muon-lr 0.002 --muon-ns cubic \
  --compile --fused-ce

# Referans benchmark ve gramer testi
python scripts/ref_benchmark.py eval
```

V7 üretim tarifi (A100 80GB; Schedule-Free + native CUDA kernel + compile):

```bash
python -m bozkurt.train \
  --data data/tokenized_v7 --vocab data/v6_tokenizer/final_bpe_16k.vocab \
  --model-size 50m --steps 61035 --batch-size 32 --sequence-length 512 \
  --optimizer schedule_free --native-sf --embedding-scale sqrt_d \
  --learning-rate 1.5e-3 --sf-beta1 0.9 --sf-beta2 0.998 --warmup-steps 1000 \
  --rope-cache --compile
```

## Ek: Hesap bütçesi

| Koşu | Token | Süre (yaklaşık) | Not |
| --- | --- | --- | --- |
| Pilotlar (6 kol × 2000 adım) | 131M × 6 | ~1 sa | NorMuon/MTP/ternary ayrıştırması |
| Cubic + WD pilotları | 131M × 2 | ~20 dk | parite ve WD teşhisi |
| v4 (50M akıcılık) | 5,0B | ~4,6 sa | ~47 CU (blok toplamı) |
| SFT denemesi | 35M işlenen | ~25 dk | ~6 CU (denemeler dahil) |
| Ternary teşhis pilotları | 131M × 2 | ~25 dk | anneal + deadzone ölçümü |
| v5 (150M) | 2,29B | ~5,4 sa | tamamlandı |

Toplam bakiye yönetimi: her koşu öncesi kalan CU, adım hedefini
belirler; hedef, bakiyeyi aşmayacak şekilde seçilir ve periyodik
checkpoint yedekleri ilerlemeyi güvenceye alır.

## Terimler ve Kısaltmalar

| Terim | Anlamı |
| --- | --- |
| CU (compute unit) | Colab hesaplama kredisi; A100 oturumu ~9,59 CU/saat |
| tok/sn | saniyede işlenen token sayısı (hız ölçüsü) |
| TFLOPS / MFU | saniyedeki trilyon işlem; donanım kapasitesinin kullanım oranı |
| Token / sözlük | metnin model girdisine çevrildiği en küçük parça; sözlük bu parçaların listesidir (16.384 girdi) |
| Holdout | eğitimde hiç kullanılmayan, yalnızca ölçüm için ayrılan veri dilimi (%5) |
| Perplexity (şaşkınlık) | exp(loss); modelin tahmin belirsizliğinin üstel karşılığı |
| Nat | doğal logaritma cinsinden ortalama kayıp birimi |
| Bits/byte | tokenizer'dan bağımsız kayıp: toplam NLL ÷ metin baytı; düşük iyi |
| Shard | aynı biçimdeki dosyaların bölündüğü tek dosya parçası |
| BTID | projenin ikili token dosyası biçimi (20 bayt başlık + uint16 tokenlar) |
| Checkpoint | eğitim durumunun (ağırlık + optimizer + RNG) kaydedilmiş anlık görüntüsü |
| Epoch | veri kümesinin baştan sona bir kez gösterilmesi |
| Fertility | kelime başına düşen token sayısı; düşük iyi (daha verimli bölme) |
| Minimal pair | tek ek/farkla bozulan cümle çifti; doğru olanın daha olası olması beklenir |
| Greedy decoding | her adımda en olası tokeni seçen üretim (rastgelelik yok) |
| Pretraining / SFT | genel metinle ön-eğitim / yönerge verisiyle ince ayar |
| Overtraining | Chinchilla optimumunun üzerinde token görmek (küçük modelde çıkarım ekonomisi için) |
| KV cache | çıkarımda geçmiş anahtar/değerlerin saklandığı bellek; dikkat maliyetini belirler |
| GQA / MHA | grup sorgulu dikkat / çok başlıklı dikkat (KV başı sayısı farkı) |
| RoPE | dönüşlü konum kodlaması; mesafe bilgisini açılara gömer |
| BPE | bayt çifti birleştirme ile sözlük öğrenimi |
| Dedup | yinelenen kayıtların elenmesi (exact ve yakın-kopya) |
| Cosine schedule | öğrenme hızını kosinüs eğrisiyle düşüren zamanlama |
| bf16 / autocast | 16-bit beyin kayan nokta; ileri geçişin otomatik düşük kesinlikle hesaplanması |
| VM | bulut makinesi (Colab sanal makinesi) |

## Kaynakça (seçme)

- Hoffmann vd., Chinchilla (arXiv:2203.15556).
- Jordan vd., Muon (2024). NorMuon (arXiv:2510.05491).
- Huang, How Much Orthogonalization Does Muon Need?
  (arXiv:2606.00371).
- Muennighoff vd., Scaling Data-Constrained Language Models;
  Prescriptive Scaling Laws (arXiv:2605.01640).
- Wang vd., BitNet b1.58 (arXiv:2402.17764).
- Tequila: Trapping-Free Ternary Quantization (arXiv:2509.23809).
- SkyLadder (arXiv:2503.15450). PickPack (arXiv:2612.01902).
- SmolLM2 / Pythia / GPT-2 model kartları (Hugging Face).
- Veri kaynakları: Wikimedia (CC BY-SA), databricks/databricks-dolly-15k
  (CC BY-SA 3.0), Fine-News, OpenWebText2, The Stack, GSM8K,
  EleutherAI MATH, open-web-math (ODC-By).

**Temel mimari ve konum**
- Vaswani vd., Attention Is All You Need (arXiv:1706.03762).
- Su vd., RoFormer: Rotary Position Embedding (arXiv:2104.09864).
- Zhang & Sennrich, Root Mean Square Layer Normalization
  (arXiv:1910.07467).
- Shazeer, GLU Variants Improve Transformer (arXiv:2002.05202).
- Ainslie vd., GQA: Training Generalized Multi-Query Transformer
  Models from Multi-Head Checkpoints (arXiv:2305.13245).
- Beltagy vd., Longformer (arXiv:2004.05150).
- Dao vd., FlashAttention (arXiv:2205.14135); Dao & Gu,
  FlashAttention-2 (arXiv:2305.08280).

**Ölçek ve küçük modeller**
- Kaplan vd., Scaling Laws for Neural Language Models
  (arXiv:2001.08361).
- Touvron vd., LLaMA (arXiv:2302.13971).
- Jiang vd., Mistral 7B (arXiv:2310.06825).
- DeepSeek LLM (arXiv:2401.02954); MiniCPM (arXiv:2406.06104):
  küçük modellerde aşırı eğitim pratiği.

**Nicemleme ve sıkıştırma**
- Ma vd., The Era of 1-Bit LLMs (BitNet, arXiv:2310.11417).
- Lee vd., Network Quantization with Element-wise Gradient
  Scaling (EWGS), CVPR 2021.

**Spekülatif çıkarım (gelecek iş)**
- Leviathan vd., Fast Inference from Transformers via Speculative
  Decoding (arXiv:2211.17192).
- Chen vd., Accelerating Large Language Model Decoding with
  Speculative Sampling (arXiv:2304.01318).
- Gloeckle vd., Better & Faster Large Language Models via
  Multi-token Prediction (arXiv:2404.19708).
- Li vd., EAGLE (arXiv:2406.16858).
- Chen vd., DFlash (arXiv:2602.06036).

**Veri ve tokenizer**
- Sennrich vd., Neural Machine Translation of Rare Words with
  Subword Units (BPE, arXiv:1508.07909).
- Kudo & Richardson, SentencePiece (arXiv:1808.06292).
- Cobbe vd., Training Verifiers to Solve Math Word Problems
  (GSM8K, arXiv:2110.14168).
- Hendrycks vd., MATH (arXiv:2103.03874).
- Schweter & Stahl, BERTurk (dbmdz/bert-base-turkish-cased):
  Türkçe önceden eğitilmiş model örneği.
