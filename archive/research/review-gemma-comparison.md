# Bozkurt v0.1 ile güncel Gemma ailesi (Gemma 3 / Gemma 4) karşılaştırması

**Tarih:** 13 Aralık 2026
**Kapsam:** Bozkurt v0.1 transformer'ı (`src/bozkurt/model/*.py`, `src/bozkurt/config.py`,
`docs/proje.md`) ile Google DeepMind'ın güncel Gemma mimarisi — Gemma 3 (Mart 2025),
Gemma 3n (Haziran 2025, PLE kökeni için) ve Gemma 4 (Nisan 2026).
**Yöntem notu:** Her Gemma iddiası önce teknik rapora, belirsiz kalan sayılar (başlık boyutu,
pencere, softcap değerleri) resmi koda (`google-deepmind/gemma` deposundaki yapılandırma)
ve Hugging Face `config.json` alanlarına dayandırıldı. Kaynakça sonda; metindeki atıflar
oradadır. Kendi hesaplarımız açıkça "bizim hesabımız" diye işaretlendi.

**Güncellik kontrolü:** Gemma 4, 31 Mart / 2 Nisan 2026'da duyuruldu (E2B, E4B, 26B-A4B MoE,
31B Dense); 12B Unified Haziran 2026'da eklendi ve Temmuz 2026'da teknik rapor
(arXiv:2607.02770) yayımlandı [1][2][3]. Resmi sürüm sayfasına göre Aralık 2026 itibarıyla
**Gemma 5 duyurulmadı**; en yeni genel amaçlı nesil hâlâ Gemma 4'tür [4]. Yani karşılaştırma
"varsa güncel sürüm" sorusunu Gemma 4 ile kapatır.

---

## 1. Özet

- **Aynı çekirdek, farklı kuyruklar.** İki taraf da decoder-only transformer, RMSNorm,
  RoPE, GQA (bizde v0.1'de henüz MHA, v0.4'te GQA planlı), kapılı FFN ve paylaşımlı
  (tied) gömme kullanıyor. Fark çekirdekte değil; Gemma'nın uzun bağlam ve cihaz-içi
  (edge) dağıtım için eklediği katmanlarda: yerel+küresel hibrit dikkat, pencere başına
  ayrı RoPE tabanı, QK-norm, ön+son (sandwich) norm, küçük modellerde katman başına
  gömme (PLE) ve KV-cache paylaşımı.
- **En büyük yapısal fark dikkat hibriti.** Gemma 3/4'te katmanların 5/6'sı (E2B'de 4/5'i)
  512–1024 token'lık kayan pencereli yerel dikkat, kalanı tam bağlamlı küresel dikkat;
  Bozkurt v0.1'de bütün katmanlar tam (global) MHA. Gemma'nın kendi ablasyonu, bu
  hibritin şaşkınlığı pratikte değiştirmeden 32k'da KV-cache yükünü %60 seviyesinden
  <%15'e indirdiğini gösteriyor [5]. Bu, bizim ~%90 KV bellek hedefimizle birebir aynı
  cephe; proje dokümanında 32k+ kademelerinde hibrit zaten "zorunlu aday" olarak yazılı.
- **KV maliyeti tarafında Gemma bizden bir adım önde ama aynı yolda.** Bizim planımız
  GQA (kv=2'de 1B için 16×) + KV nicemleme ile %93–96 bandı [6]. Gemma hibrit+pencereyle
  aynı işi mimarinin içine gömüyor; Gemma 4 üstüne küresel katmanlarda K=V özdeşliği,
  p-RoPE (p=0,25) ve katmanlar arası KV paylaşımıyla küresel KV'yi ayrıca %37,5 küçültüyor [1].
- **Ölçekler uyuşmuyor, dikkat.** Gemma'nın "küçük" modelleri 270M–1B (Gemma 3) ve
  2,3B–4,5B etkin (Gemma 4 E2B/E4B); Bozkurt 50M–1B. Gemma 3 1B bile 2 trilyon token
  görmüş [5]; bizim token bütçemiz birkaç milyar mertebesinde. Gemma'nın birçok tercihi
  (128k bağlam, PLE tabloları, öğretmen distilasyonu) bu bütçeyle alınmış kararlar;
  aynen kopyalamak yerine **mekanizmayı** alıp **ölçeği** bizim bütçemize uyarlamak gerek.
- **Bizim en net üstünlüklerimiz:** 16.384'lük sözlük (Gemma'da 262.144) sayesinde gömme
  parametresi 50M'de 8,4M / 1B'de 33,6M (Gemma 3 1B'de 302M); boyutlar arası değişmeyen
  basit ölçekleme kuralı (head_dim=64, FFN=2,75·d); bağlamın parametreyle orantılı
  büyümesi (2k→8k). Bunlar küçük ölçek + az token rejiminde doğru tercihler.
- **Temkinli olunması gereken tek Gemma önerisi QK-norm:** Gemma 3'te ikinci nesil
  softcap'in yerini aldı ve Gemma 4'te de sürüyor; ama proje dokümanımız ilk koşuda
  Q/K normunun kaybı kötüleştirdiğini ve hızı %9 düşürdüğünü, bu yüzden kaldırıldığını
  kaydediyor. Kanıt orada zayıf (kısa pilot) ama yok da değil; öyleyse QK-norm ancak
  eşit-token A/B pilotuyla geri gelir.

---

## 2. Bileşen bileşen karşılaştırma

| Eksen | Onlar ne yapıyor (Gemma 3 / Gemma 4) | Biz ne yapıyoruz (Bozkurt v0.1) | Farkın bizim için anlamı |
|---|---|---|---|
| **Dikkat yapısı (hibrit)** | Yerel+küresel hibrit: Gemma 3'te 5 yerel : 1 küresel (ilk katman yerel) [5]; Gemma 4'te E2B'de 4:1, diğerlerinde 5:1 ve **son katman her zaman küresel** [1][3]. Gemma 2'de oran 1:1, pencere 4096 idi [7]. | Bütün katmanlar tam dikkat (MHA, `is_causal=True` SDPA). Kayan pencere yok; proje dokümanı 32k+ kademelerinde hibriti "zorunlu aday" sayıyor. | Hibrit, uzun bağlamda hem eğitim hesabını hem KV'yi sınırlar. Ablasyon: 7:1'e kadar oran değişiminin şaşkınlığa etkisi minimal; pencere 1024'e kısaltılınca da öyle [5]. Bizim 2k–8k bağlamlarda kazanç küçük, asıl kazanç 32k+ hedefinde. |
| **Pencere boyutu** | Gemma 3 raporu yerel span'i **1024** olarak verir [5]; resmi kodda 270M/1B'de **512**, 4B ve üzerinde 1024'tür [8]. Gemma 4: E2B/E4B **512**, 12B/26B/31B **1024** [1][3][9]. | Pencere kavramı yok (tam dikkat). | Küçük modellerde bile 512 pencere yeterli görülmüş; bizim 50M–150M için 512, büyüdükçe 1024 mantıklı başlangıç. Not: rapordaki "1024" tek sayı değil, boyuta göre değişiyor. |
| **Dikkat başlıkları / GQA** | GQA baştan beri: Gemma 3 270M/1B'de 4 sorgu başlığına **1 KV başlığı** (fiilen MQA), 4B'de 8'e 4 [5][8]. Gemma 4 yerel katmanlarda başlık başına 2 sorgu; küresel katmanlarda 8 sorguya 1 KV ve küresel `head_dim` iki katına (256→512) çıkarılıp telafi edilir [1][9][10]. | v0.1: saf MHA, QKV tek projeksiyonda, `n_heads = d_model/64`. GQA v0.4'e planlı (`attention.py` yorumu). | Bizim `%90` hedefinin en büyük tek çarpanı GQA (1B: kv=2 → 16×). Gemma küçük modellerde kv=1 kullanıyor; bizde kv=1–2 arası denenmesi gereken aralık. Küresel başlık boyutunu büyütme hilesi bizde (head_dim=64 sabit) yok — istersek ayrıca deneyebiliriz ama varsayılan ölçek kuralını bozar. |
| **Konum kodlaması (RoPE)** | Katman tipine göre **çift taban**: yerel 10k, küresel **1M** [5][8][9]. Gemma 4 küresel katmanlarda üstüne **p-RoPE (p=0,25)**: yalnızca en hızlı frekansların %25'i döndürülür, kalan boyutlar dönmez [1]. Gemma 3'te uzun bağlam ayrıca kademeli ölçeklemeyle (32k eğit → sonda RoPE ölçeği ×8 ile 128k) açılır [5]. | Tek RoPE, taban 10.000 sabit, `rotate_half` düzeni, tüm katmanlarda ve tüm boyutlarda aynı (`rope.py`, `config.py`). 4k/8k'da denenen YaRN ekstrapolasyonu ilk koşuda raporlu. | Çift taban neredeyse bedava (katman listesine bir alan). Ama 1M tabanı ancak uzun bağlamda anlamlı; 2k–8k'da konum çözünürlüğünü düşürür, şimdi değil hibritle birlikte gelmeli. p-RoPE'un asıl rolü Gemma 4'te K=V ile birleşip saklama alanı kısmak [1]; tek başına kanıtı zayıf (bkz. §5). |
| **Normalizasyon** | Katman başına **4 RMSNorm** (dikkat öncesi + sonrası, FFN öncesi + sonrası; "sandwich"), final norm ve her şeyde eps=1e-6 [5][11]. Ayrıca Q ve K'ya RoPE'den **önce** başlık başına RMSNorm (**QK-norm**, Gemma 4'te ölçekli) [5][9]. Gömme √d ile çarpılır [11]. | Katman başına **2 RMSNorm** (yalnız ön-norm, eps=1e-5), final norm; QK-norm yok; gömme ölçeği yok (`block.py`, `norm.py`, `transformer.py`). | Sandwich norm parametre/hesap maliyeti ihmal edilebilir, kararlılık için ucuz sigorta; pilotlamaya aday. QK-norm'da durum farklı: bizde kısa pilot olumsuz sonuç verdi (kayıp kötü, hız −%9) — Gemma kanıtı güçlü ama bizim ölçümümüz de var; bkz. §4-3. Gömme √d ölçeği tek satırlık, diğer Gemma kalıplarıyla birlikte denenebilir. |
| **softcap geçmişi** | Gemma 2: dikkat logit'lerine 50, final logit'lere 30 softcap (`c·tanh(z/c)`) [7]. Gemma 3: **ikisi de kaldırıldı**, yerine QK-norm geldi; Google bunu daha hızlı ve daha isabetli diye duyurdu [5][12]. Gemma 4: dikkat softcap'i yine yok (`attn_logits_soft_cap=None`), ama **final logit softcap 30 geri geldi** [9][11]. | Softcap yok, QK-norm da yok; klasik 1/√d ölçekli SDPA. | Ders: dikkat softcap'i geri gelmiyor, Gemma bile bıraktı — biz de eklemeyiz. Final softcap 30 ise ayrı konu: Gemma 4'ün yapılandırmasında duruyor; maliyeti tek tanh, ama 16k sözlükte logit ölçeği farklı, öncelik düşük. İki softcap'i karıştırmamak gerek. |
| **FFN** | Kapılı (gated) GeGLU, `gelu_pytorch_tanh`: Gemma 4'te gizli genişlik `4·d_model` [9][1]; Gemma 3 1B'de 6·d (6912/1152), 270M'de ~3,2·d — boyuta göre oynuyor [8]. | SwiGLU (SiLU), gizli genişlik sabit `2,75·d`, tüm boyutlarda aynı (`ffn.py`, `config.py`). | GeGLU↔SwiGLU farkı ikinci dereceden; değiştirmek için kanıt yok, SwiGLU kalır. Asıl fark oran: Gemma daha geniş FFN kullanıyor ama bunu 262k sözlük + head_dim 256 gibi başka tercihlerle dengeliyor. Bizde 2,75 sabit kural; oran değişimi ancak parametre-sabit A/B ile anlamlı. |
| **Gömme stratejisi** | Paylaşımlı (tied) ana gömme + √d ölçeği [11]. Küçük Gemma 4 modelleri (E2B/E4B) üstüne **PLE**: her katmanın kendi 256 boyutluk token gömmesi; tablo E2B'de 262.144×35×256 ≈ 2,34B parametre — ama yalnızca bakılan satırlar yüklenip gerisi CPU/flash'te tutulduğu için "etkin" parametre 2,3B sayılıyor [1][3][13]. PLE Gemma 3n'den miras [14]. Gemma 3'te PLE yok. | Tek paylaşımlı gömme (giriş=çıkış), sözlük 16.384 (bayt+özel), ölçek yok. PLE yok. | PLE'nin faturası sözlükle büyür; bizde sözlük 16 kat küçük olduğu için tablo ucuzlar (bizim hesabımız: ple_dim=64'te 50M için 13,6M, 1B için 19,9M parametre). Ama eğitimde AdamW durumu her parametreye ~16 bayt ister; 50M'de tablo modelin %27'si eder. Üstelik Gemma'da kazanç "cihaz belleği"nden, bizde darboğaz o değil. Sonraki deney kolu adayı, ana hatta değil. |
| **Bağlam uzunluğu** | Gemma 3: 128k (1B ve 270M'de 32k). Gemma 4: E modeller 128k, büyükler 256k [3][5]. Uzun bağlam sıfırdan değil, aşamalı RoPE ölçeklemesiyle açılıyor [5]. | 2048 (50M/150M) → 4096 (300M/500M) → 8192 (750M/1B); bağlam parametre sayısını etkilemiyor [6]. | Gemma'nın 128k'sı 2T token'lık bütçenin ürünü. Bizim orantılı bağlam kuralı token bütçemizle uyumlu; 128k hedefini şimdi kopyalamak yerine proje dokümanındaki "kısa bağlamda ucuz öğren, uzun bağlamı sonda öğret" sırasını korumak doğru. |
| **KV cache maliyeti** | Hibrit+pencere en büyük payı alıyor: 32k'da "yalnız küresel"de %60 olan bellek yükü, 1:3 + sw=1024 ile <%15 [5]. Gemma 4 ekstraları: küresel K=V (E modeller hariç), p-RoPE ve E2B/E4B'de katmanlar arası KV paylaşımı (20/35, 18/42 katman) → küresel KV'de %37,5'e varan ek düşüş [1]. | v0.1'de KV cache yok (v0.2). Hedef mimari: GQA + FP8/INT4 KV nicemleme (~%90–96) [6]. Bizim hesabımız (fp16, 128k): MHA'da 1B ≈ 19 GiB; GQA kv=2 → 1,19 GiB; üstüne 5:1 hibrit (sw=1024) → ~0,2 GiB. | İki yol çarpımsal birleşiyor. Bizim GQA+nicemleme planımız Gemma'nın hibritinden bağımsız kazanç verir; hibriti de eklersek hedef fazlasıyla tutar ama her bileşenin kalite bedelini ayrıca ölçmek gerek. K=V / KV paylaşımı / p-RoPE üçlüsü en karmaşık yol; ancak hibrit+GQA oturduktan sonra. |
| **Küçük ölçek (50M–1B) uygulanabilirlik** | En yakın kıyas Gemma 3 270M/1B: d=640/1152, 18/26 katman, **head_dim=256** (d_model'den bağımsız), 4 sorgu başlığı, 1 KV başlığı, FFN ~3,2–6·d, sözlük 262k — 1B'de gömme 302M (%30) [5][8]. Gemma 4'ün en küçüğü bile 2,3B etkin. | 50M–1B aile: d=512–2048, head_dim=64 sabit, başlık sayısı d ile büyür, FFN=2,75·d, sözlük 16.384, gömme %3–17. | Gemma'nın küçük modelleri **çok geniş başlıklı, çok dar başlıklı-sayımlı**: Q projeksiyonu d_model'ü aşıyor, KV başlığı tek. Bu, az başlık + tek KV rejiminde iyi çalışıyor ama bizim "d/64 başlık" kuralımızdan farklı bir ölçek felsefesi; aynen almak koşu değişkenini bozar. Bizim sözlük küçüklüğümüz bu rejimde net avantaj: aynı nominal bütçede gövdeye daha çok parametre. |
| **TODO/ekstralar (Gemma 4)** | Çok modlu varyantlar (görme 150M/550M, ses 305M; 12B'de kodlayıcısız birleşik mimari), MoE 26B-A4B (3,8B etkin), MTP taslak başlığı (spekülatif çözümleme), "thinking" modu (eğitim sonrası davranış) [1][3]. | Metin-only TR+EN; dense ana hat (MoE 750M/1B'de ölçüm sonrası deney kolu) [6]. | Bunların hiçbiri v0.1 mimari kararını değiştirmiyor. MTP ancak üretim hızı aşamasında konuşulur; çok mod/insan dili disiplini (140+ dil) bizim TR+EN sözlük ölçümümüzün konusu. |

---

## 3. Güçlü taraflarımız

1. **Sözlük ekonomisi.** 16.384'lük bayt sözlüğüyle gömme, 1B'de toplamın yalnızca
   %3,3'ü (33,6M) ve 50M'de %17'si (8,4M). Gemma 3 1B'de bu pay %30 (302M), 270M'de
   %60'ın üzerinde [5][8]. Aynı nominal bütçede gövdeye (dikkat+FFN) çok daha fazla
   kapasite ayırabiliyoruz; bayt tabanlı sözlük Türkçe karakterlerde OOV üretmez.
   (Risk: fertility — tokenizer adımında ölçülecek; mimari kararı değil, veri kararı.)
2. **Değişmez ölçek kuralı.** head_dim=64 ve FFN=2,75·d tüm ailede sabit; parametre
   sayıları analitik hesaplanıp testlerle sabitlenmiş durumda. Gemma'nın küçük
   modellerindeki boyuta göre oynayan oranlar (FFN 3,2×–6×, başlık 256 sabit) her
   boyut için ayrı ayarı gerektirir, bizim kural tek formülün parametresiz ilerlemesini sağlar.
3. **Bağlamı bütçeye bağlamak.** 2k→8k orantılı bağlam, token bütçemizle tutarlı;
   Gemma'nın 128k'sı 2 trilyon token'lık (1B) eğitim bütçesinin [5] ve aşamalı
   RoPE-ölçekleme hattının ürünü. Biz uzun bağlamı sonda, kısa aşamalı eklemeyle
   açmayı planlıyoruz — aynı fikir, bizim ölçeğimizde.
4. **Dense ana hat kararı kanıtla uyumlu.** Gemma 4'ün küçük modelleri de dense
   (MoE yalnızca 26B'de) [1]. Proje dokümanındaki gerekçe (toplam parametre bellek
   duvarı + token yetersizliği) bu ölçeklerde hâlâ geçerli.
5. **Sade, denetlenebilir baz.** 2 norm/katman, düz MHA, tek RoPE tablosu: v0.1 bir
   "ölçüm tabanı" olarak doğru. GQA/hibrit gibi bileşenlerin her birini tek değişkenle
   A/B yapabileceğimiz temiz bir başlangıç — Gemma'nın kalabalık tarifini toplu almak
   yerine parçalı doğrulayabiliriz.

---

## 4. Almayı düşünebileceklerimiz (öncelik sırasıyla)

### 1. GQA + yerel/küresel hibrit dikkati config'e birlikte işlemek
- **Ne:** `layer_types` alanı (5 yerel : 1 küresel, son katman küresel), yerel pencereler
  512 (50M–150M) / 1024 (büyükler), KV başlığı sayısı config'den (kv=1 ve kv=2 denenebilir).
  GQA zaten v0.4 planında; hibrit aynı refactor'da gelirse KV cache tasarımı baştan genişletilebilir.
- **Gerekçe:** Gemma 3 ablasyonu hibritin şaşkınlık bedelinin neredeyse sıfır olduğunu,
  KV yükünü %60 → <%15'e indirdiğini gösteriyor [5]; proje dokümanı da 32k+ için hibriti
  zorunlu aday sayıyor. Bizim hesabımızla 1B'de @128k: MHA 19 GiB → GQA(kv=2) 1,19 GiB →
  üstüne hibrit ~0,2 GiB.
- **Maliyet:** Orta. Dikkat + KV-cache refactor'ü, pencere maskesi/ring-buffer, kayıp
  tarafında uzun-aralıklı geri çağırma testleri. 2k–8k bağlamlarda kazanç az; asıl
  ödeme uzun-bağlam aşamasında. Bu yüzden "şimdi tasarla, v0.4'te uygula, kaliteyi ölç" sırası.

### 2. Katman tipine göre çift RoPE tabanı (yerel 10k / küresel 1M)
- **Ne:** Hibritle birlikte, küresel katmanlarda tabanı 1M yapmak (Gemma 3/4 deseni [5][9]).
- **Gerekçe:** 1M tabanı uzak konum ayrımını korur; yerel katmanda 10k kısa-menzil
  çözünürlüğünü bırakır. Kod maliyeti: katman tipine göre ikinci RoPE tablosu.
- **Maliyet:** Düşük (kod), ama **zamanlaması kritik**: 2k–8k bağlamlarda bunu şimdi
  yaparsak konum çözünürlüğü gereksiz yere düşer. Yalnızca 32k+ hedefiyle birlikte.

### 3. QK-norm'u eşit-token pilotuyla yeniden denemek (koşullu)
- **Ne:** RoPE öncesi başlık başına RMSNorm (Gemma deseni, eps düzeltmesiyle) [5][11].
- **Gerekçe (lehte):** Gemma 3 softcap'i bununla değiştirdi, Gemma 4'te sürüyor ve ölçekli
  varyantıyla birlikte geliyor [5][9]. **Gerekçe (aleyhte):** Kendi kaydımız: ilk koşuda
  Q/K norm kaybı kötüleştirdi, hız %9 düştü ve kaldırıldı. İki kanıt çelişiyor; kısa pilot
  zayıf kanıt ama sıfır da değil.
- **Maliyet:** Düşük parametre, küçük hız bedeli. Karar ancak 50M'de aynı token bütçesiyle
  A/B koşulup kayıp dil-başına bakılırsa verilebilir. Pilot olumsuzsa konu kapanır.

### 4. Sandwich (ön+son) norm
- **Ne:** Dikkat ve FFN çıkışlarına da RMSNorm (toplam 4/katman), Gemma 2/3/4 deseni [5][11].
- **Gerekçe:** Eğitim kararlılığı sigortası; derinlik/LR marjı açar. Maliyet ihmal edilebilir.
- **Maliyet:** Çok düşük. Pilotla doğrulanırsa kalıcı; doğrulanmazsa da zararı yok denecek kadar az.

### 5. Gömme √d ölçeği
- **Ne:** Gömme çıktısını √d_model ile çarpma (Gemma standardı [11]).
- **Gerekçe:** Girdi ölçeğini katman sayısından bağımsız sabitler; tek satır.
- **Maliyet:** Yok denecek kadar az; 0,02'lik init ile birlikte A/B.

### 6. (Araştırma kolu) PLE — yalnızca büyük boyutlarda
- **Ne:** Katman başına küçük gömme (bizim sözlüğümüzle ple_dim=32–64 makul aralık).
- **Gerekçe:** Token kimliğini gövdenin taşıma yükünden kurtarır; Gemma bunu cihaz
  belleği için kullanıyor [13][14]. Bizde sözlük küçük olduğu için tablo ucuz:
  1B'de ple_dim=64 → ~20M parametre (%2).
- **Maliyet:** Orta-yüksek (kapı+projeksiyon yolları, eğitimde AdamW durumu, checkpoint
  boyutu). 50M'de tablo bütçenin %27'si eder — küçük boyda anlamsız. En erken 500M+'da
  ayrı deney kolu olarak; ana hatta ancak ölçülmüş kazançla.

### 7. (İleri aşama) Küresel K=V + p-RoPE + KV paylaşımı
- **Ne:** Gemma 4 üçlüsü [1].
- **Gerekçe:** Küresel KV'de ek %37,5 [1].
- **Maliyet:** Yüksek karmaşıklık; p-RoPE'un tek başına kalite kanıtı zayıf (Barbero vd.
  ablasyonunda p=0,25 tam RoPE'tan kötü: Wiki 4,53'e karşı 4,46, tek koşu) ve asıl değeri
  K=V saklama hilesiyle birlikte [15]. Hibrit+GQA+nicemleme hedefi tutturursa gerek kalmayabilir.

---

## 5. Almayacaklarımız ve nedeni

| Öneri | Neden almıyoruz |
|---|---|
| **Dikkat softcap (50)** | Gemma bile bıraktı; Gemma 3 yerine QK-norm koyduğunu ve bunun daha hızlı/isabetli olduğunu duyurdu [5][12]. |
| **262k sözlük / Gemma tokenizer'ı** | 140+ dil hedefiyle seçilmiş; bizde TR+EN dengesi ve fertility ölçümü sözlüğü belirler. 262k, 1B bütçenin %30'unu gömmeye gömerdi (Gemma 3 1B kanıtı). |
| **head_dim=256 + az başlık rejimi** | Q projeksiyonunun d_model'ü aştığı ayrı bir ölçek felsefesi; sabit head_dim=64 kuralımızı ve analitik sayımımızı bozar. Gerekirse ayrı A/B konusu, defaults'umuz değil. |
| **GeGLU'ya geçiş** | SwiGLU↔GeGLU farkı için anlamlı kanıt yok; mevcut SwiGLU hattı kalır. FFN oranı (2,75×) ancak parametre-sabit A/B ile konuşulur. |
| **128k bağlamı şimdi hedeflemek** | Gemma 3 1B 2T token + aşamalı RoPE ölçeklemeyle buna ulaştı [5]. Bizim token bütçemizde erken bağlam uzatmak gövde öğrenmesini aç bırakır. |
| **MoE'yi ana hatta almak** | Proje kararı sürüyor: bellek toplam parametreyle, kazanç uzun eğitimle geliyor; Gemma'da da MoE ancak 26B'de [1][6]. |
| **PLE'yi (şimdilik) ana hatta almak** | Kazanç cihaz belleği senaryosunda; bizde darboğaz eğitim belleği + token bütçesi. Küçük boyda tablo bütçeyi şişirir. (Deney kolu adayı olarak §4-6'da duruyor.) |
| **Çok mod (görme/ses), MTP taslağı, MatFormer** | Proje kapsamı metin; MTP üretim hızı konusu (mimari v0.1 değil); MatFormer Gemma 4 raporunda mimari bileşen olarak anılmıyor (3n'e ait). |
| **p-RoPE'u tek başına almak** | Kanıtı 2B/8k tek-koşu ablasyonunda tam RoPE'un gerisinde [15]; değeri K=V saklama hilesiyle sınırlı. Üçlü birlikte §4-7. |

---

## 6. Kaynakça

**Birincil (Gemma teknik raporları ve resmi kod):**

1. Gemma Team (Google DeepMind), *Gemma 4 Technical Report*, arXiv:2607.02770 (Tem 2026).
   Hibrit oranları (E2B 4:1, diğerleri 5:1), küresel K=V (E2B/E4B hariç), p-RoPE p=0,25,
   RoPE tabanları 1M/10k, KV paylaşımı 20/35 ve 18/42, %37,5 küresel KV düşüşü, PLE,
   MoE 26B-A4B, çok mod: https://arxiv.org/abs/2607.02770 (HTML: https://arxiv.org/html/2607.02770v2)
2. Google DeepMind, "Gemma 4: Our most capable open models to date" (2 Nis 2026),
   boyutlar ve 128k/256k bağlam: https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/
3. Gemma Docs, *Gemma 4 model card* — boyut/katman/pencere/bağlam tablosu (E2B/E4B 512,
   12B 48 katman 256k, 31B 60 katman), PLE açıklaması:
   https://gemma.ai/models/gemma-4/model-card/
4. Gemma Docs, *Gemma model releases* — sürüm geçmişi; Aralık 2026 itibarıyla Gemma 5 yok:
   https://gemma.ai/models/releases/
5. Gemma Team (Google DeepMind), *Gemma 3 Technical Report*, arXiv:2503.19786 (Mar 2025).
   5:1 hibrit, pencere 1024 (rapor dili), çift RoPE tabanı 1M/10k, softcap yerine QK-norm,
   128k/32k bağlam, 1B'de 2T token, ablasyonlar (oran/pencere/KV %60→<%15), aşamalı
   uzun bağlam (RoPE ×8): https://arxiv.org/abs/2503.19786
6. Proje içi: `docs/proje.md` (dense kararı, ~%90 KV hedefi, TR+EN, ilk-koşu Q/K-norm
   deneyi, YaRN kayıtları), `research/kv-cache-context-memory.md` (GQA+nicemleme
   bileşimi hesapları) — Bozkurt tarafındaki tüm iddialar buradandır.
7. Gemma Team, *Gemma 2 Technical Report*, arXiv:2408.00118 — 1:1 hibrit, pencere 4096,
   dikkat softcap 50 / final 30: https://arxiv.org/abs/2408.00118
8. google-deepmind/gemma resmi kodu, `gemma/gm/nn/_gemma.py` (Gemma 3 yapılandırmaları:
   270M d=640/18 katman/512 pencere, 1B d=1152/26 katman/512, head_dim=256, kv=1,
   `final_logit_softcap=None`, `attn_logits_soft_cap=None`):
   https://github.com/google-deepmind/gemma/blob/main/gemma/gm/nn/_gemma.py
9. google-deepmind/gemma resmi kodu, `gemma/gm/nn/gemma4/_gemma4.py` (Gemma 4
   yapılandırmaları: `_FFW_HIDDEN_RATIO=4`, head_dim=256, `final_logit_softcap=30.0`,
   `attn_logits_soft_cap=None`, `qk_norm_with_scale=True`, yerel/küresel tabanlar
   10k/1M, `global_rope_proportion=0.25`, pencereler 512/1024, E2B/E4B PLE ve KV paylaşımı):
   https://github.com/google-deepmind/gemma/blob/main/gemma/gm/nn/gemma4/_gemma4.py
10. Gemma Docs, *A Visual Guide to Gemma 4* — yerel 2:1 / küresel 8:1 sorgu-KV oranları,
    küresel başlık boyutunun iki katına çıkarılması, son katmanın hep küresel olması:
    https://gemma.ai/tutorials/visual-guides/gemma-4/
11. Hugging Face Transformers, `modeling_gemma4.py` — 4 RMSNorm/katman, QK-norm,
    gömme √d ölçeği, tied embeddings, final softcap uygulaması:
    https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma4/modeling_gemma4.py

**PLE / p-RoPE kökenleri:**

12. Google Developers Blog, "Gemma explained: What's new in Gemma 3" (30 Nis 2025) —
    "No softcapping": QK-norm'un softcap yerine geçmesi ve hız/isabet iddiası:
    https://developers.googleblog.com/gemma-explained-whats-new-in-gemma-3/
13. Google Developers Blog, "Introducing Gemma 3n: The developer guide" (26 Haz 2025) —
    PLE'nin cihaz belleği gerekçesi ve CPU/flash'te tutma fikri:
    https://developers.googleblog.com/en/introducing-gemma-3n-developer-guide/
14. Gemma Docs, *Gemma 3n model overview* — PLE caching, etkin parametre kavramı:
    https://gemma.ai/models/gemma-3n/
15. Barbero vd., *Round and Round We Go! What makes Rotary Positional Encodings useful?*,
    arXiv:2410.06205 (ICLR 2025) — p-RoPE tanımı ve 2B/8k ablasyonu (p=0,25: Wiki 4,53;
    tam RoPE 4,46; tek koşu): https://arxiv.org/abs/2410.06205

**Yerel kaynaklar (Bozkurt tarafı):**
`src/bozkurt/config.py`, `src/bozkurt/model/{norm,rope,attention,ffn,block,transformer}.py`,
`docs/proje.md`, `research/kv-cache-context-memory.md`.
