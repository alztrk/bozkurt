# Bozkurt v0.1 ile Güncel Qwen Ailesi Karşılaştırması

**Tarih:** 13 Aralık 2026  
**Kapsam:** Bozkurt v0.1 transformer'ı; Qwen3, Qwen3-Next, Qwen3.5 ve açık ağırlıklı
Qwen4-35B-A3B mimarileri.  
**Yerel kaynaklar:** `src/bozkurt/model/{norm,rope,attention,ffn,block,transformer}.py`,
`src/bozkurt/config.py`, `docs/proje.md`.  
**Not:** Bu dosyada kod değiştirilmedi; karşılaştırma yalnızca araştırma notudur.

---

## 1. Özet

Bozkurt v0.1, bilerek sade bir decoder-only transformer'dır: ön-norm RMSNorm,
tam çok-başlıklı dikkat (MHA), yarısı döndürülen tam RoPE, SwiGLU FFN, bağlı
(tied) gömme ve yandanlıklı olmayan doğrusal katmanlar. Aile 50M-1B aralığında
tasarlandı; sözlük (16.384), başlık boyutu (64) ve FFN oranı (2,75×d_model)
sabittir, büyüme gizli genişlik, katman sayısı ve bağlamla olur (2048-8192).

Güncel Qwen çizgisi üç kuşağa ayrılır ve bu ayrım önemlidir, çünkü "Qwen
mimarisi" tek bir tariftir demek artık doğru değildir:

1. **Qwen3 (klasik kuşak, arXiv:2505.09388):** Qwen2.5 tarifinin devamı —
   GQA + SwiGLU + RoPE + pre-norm RMSNorm; yenilikler QKV yanlılığının
   kaldırılması ve QK-Norm eklenmesi. Tam softmax dikkat, dense ve MoE
   modeller (0,6B-235B).
2. **Qwen3-Next'ten itibaren hibrit kuşak:** Katmanların %75'i Gated DeltaNet
   (GDN, doğrusal/recurrent dikkat), %25'i kapılı tam dikkat (gated
   attention). Bu desen Qwen3.5 (0,8B-397B) ve Qwen3.6 boyunca korundu.
3. **Qwen4 (açık model: Qwen4-35B-A3B, 4 Ara 2026):** Aynı hibrit iskelet;
   tam dikkat katmanları Qwen Sparse Attention'a (QSA) dönüştü, üstüne
   gated residual (4 dal), n-gram gömmeler ve çok-adımlı MTP geldi.
   Mimarinin teknik raporu Qwen3.8-Flash-Next üzerinden yayımlandı
   (arXiv:2608.30320).

**Ana sonuç:** Temel blok düzeyinde (pre-norm RMSNorm + SwiGLU + RoPE +
yanlılıksız projeksiyon + tied gömme + 0,02 başlatma aralığı) Bozkurt, Qwen3
kuşağıyla zaten aynı ailedendir; fark "tarif"te değil üç yerde büyür:
(a) KV maliyetini azaltan dikkat (GQA → hibrit → seyrek dikkat),
(b) bağlam uzunluğu felsefesi (2K-8K yerel eğitim ↔ 32K-1M yerel kütüphane),
(c) ölçek ekonomisi (MoE seyrekliği, MTP, yardımcı ölçekleme yolları).

Bozkurt'un ~%90 KV bellek hedefi, Qwen'in bu üç kuşağında izlediği yolun
kendisidir; ancak Qwen bu hedefe GQA + hibritleşme + seyrek dikkat ile
*katman katman* gitti, tek bir hileyle değil. Bizim için en ucuz ve en
güvenli sıralama da aynıdır: önce GQA (zaten planlı, v0.4), sonra küçük
stabilite deneyleri (QK-norm'un kontrollü tekrar denemesi, sıfır-merkezli
RMSNorm), uzun bağlamda kısmi RoPE + YaRN hazırlığı; hibrit GDN yalnızca
32K+ hedefi gerçek olursa ve dense baz çizgi ölçüldükten sonra deney kolu
olarak (§4-5).

---

## 2. Bileşen Bileşen Karşılaştırma

Aşağıdaki tabloda "Qwen" sütunu kuşağa göre ayrılmıştır; tek bir satırda
birden çok kuşak varsa belirtilmiştir. KV sayıları bf16, tek örnek
(batch=1) için hesaplanmıştır.

| Eksen | Onlar ne yapıyor | Biz ne yapıyoruz | Farkın bizim için anlamı |
|---|---|---|---|
| **Dikkat yapısı** | Qwen3: tam GQA (örn. 0,6B'de 16 Q / 8 KV başlığı, 32B'de 64/8) [1]. Qwen3-Next/Qwen3.5: 3:1 hibrit — %75 Gated DeltaNet + %25 kapılı tam dikkat [2][3]. Qwen4: 3 GDN katmanına 1 Qwen Sparse Attention (mikro-blok indeksleyici, en fazla 512 blok/2048 token seçimi) [4][5]. | v0.1: saf MHA, her katmanda tam softmax dikkat, KV önbelleği yok; GQA v0.4'te eklenecek (`attention.py` belgesi). | En büyük mimari fark. MHA bugün için doğru bir başlangıç (sadelik, tam geri çağırma) ama 128K hedefinde KV duvarına çarpar (§2.1). Yol sırası GQA → (gerekirse) hibrit olmalı; QSA gibi indeksleyici karmaşıklığı 1B altında erken. |
| **Konum kodlaması** | Qwen3: tam RoPE, θ=1.000.000, head_dim=128 [1][6]. Qwen3-Next/Qwen3.5: kısmi RoPE — yalnızca ilk %25 boyut (256'lık başlıkta 64 boyut) döndürülür, kalanı konumsuz (NoPE kanalları); θ=10.000.000; Qwen3.5'te metin omurgası M-RoPE düzenini de taşır [2][3][7]. | Tam RoPE: başlığın tamamı, θ=10.000, rotate-half düzeni (`rope.py`). | θ farkı tek başına bağlam davranışını değiştirir; proje.md'deki ilk koşuda 1024→4096 çöküşü ve YaRN toparlaması bu eksende yaşandı. Kısmi RoPE, uzun bağlam ekstrapolasyonunu ucuzlatmak için Qwen'in bilinçli seçimi; bizde 50M/150M'de yapılacak ucuz bir deney adayı (§4). |
| **Normalizasyon / QK-norm** | Her kuşakta pre-norm RMSNorm (ε=1e-6). Qwen3'ten itibaren başlık başına QK-Norm var [1]. Qwen3-Next: sıfır-merkezli RMSNorm (`1+w`, w=0 başlatılır) + norm ağırlıklarına weight decay; ayrıca dikkat çıkışı kapısı [2]. | Pre-norm RMSNorm (ε=1e-5; kazanç 1 başlatılır), QK-norm yok. Proje.md: ilk koşuda Q/K norm denendi, kayıp kötüleşti ve hız %9 düştü, bu yüzden kaldırıldı. | QK-norm bizde kanıtlanmış bir kayıp değil, tek koşuda reddedilmiş bir adaydır; Qwen'in gerekçesi (eğitim kararlılığı, logit büyümesinin sınırlanması) bizde hâlâ test edilebilir bir hipotez. Sıfır-merkezli varyant neredeyse bedava ve kilo çürümesini (weight decay) güvenli hâle getirir (§4). |
| **FFN / MoE** | Dense: SwiGLU, yanlılıksız. Qwen3 MoE: 128 ince taneli uzman, token başına 8 aktif, paylaşılan uzman yok, global-batch yük dengeleme [1]. Qwen3-Next: 512 uzman + 1 paylaşılan, 10 aktif (aktiflik ~%3,7); Qwen3.5 MoE: 256-512 uzman, 8-10 yönlendirilmiş + 1 paylaşılan; Qwen4-35B-A3B: 256 uzman, 8+1 aktif [2][3][4][5]. | Bütün boyutlarda dense SwiGLU, FFN=2,75×d_model; MoE kapısı 750M/1B'de dense baz çizgi ölçüldükten sonra deney kolu olarak açık (`docs/proje.md`). | Çizgiler uyumlu: ikimiz de önce dense'i standart alıyoruz. Ama dikkat: Qwen'in MoE'si 15-36 trilyon token ölçeğinde çalışıyor; bizim birkaç milyar tokenlik derlememizde aynı uzman sayıları aç kalır. Proje.md'deki "token bütçesi" argümanı Qwen ölçeğiyle daha da keskinleşiyor (§5). |
| **Bağlam uzunluğu + uzatma** | Qwen3: 32K (0,6B/1,7B) - 128K native; YaRN ile 128K+. Qwen3-Next/Qwen3.5: 262.144 native, YaRN ile ~1.010.000 [2][3][6]. Qwen4-35B-A3B: 1.048.576 native [4]. Uzatma esas olarak native eğitim + sonradan YaRN yapılandırma değişikliği. | 2048 (50M/150M) → 4096 (300M/500M) → 8192 (750M/1B); parametre sayısından bağımsız. İlk koşu: 1024 ile eğitilmiş modelde YaRN ekstrapolasyonu kurtardı ama uzun bağlam eğitimi sayılmaz (proje.md). Planda: kısa bağlamda ucuz öğrenme, sonda kısa uzun aşamalar. | Qwen'in bağlamı "sonradan yama" değil, baştan eğitilmiş bir özelliktir; YaRN yalnızca ince ayar. Bizim asimetrimiz ölçekten gelir, mimari kusurdan değil: 8K üstü hedef gerçekse mimari karar (GQA/hibrit) bağlam kararından önce verilmeli (§4-5). |
| **Çok-token tahmini (MTP)** | Qwen3'te yok. Qwen3-Next'ten itibaren yerleşik: 1 katmanlık MTP (ardışık `num_nextn_predict_layers`), çok-adımlı eğitim, spekülatif çözmede taslak olarak kullanılır; Qwen3.5'te "MTP: trained with multi-steps", Qwen4'te ayrıca 2B parametrelik MTP modülü ve güncellenmiş çıkarım yolu belgelenir [2][3][4]. | Yok. Eğitim hedefi standart tek-token kayıp; `forward` yalnızca logit döner, kayıp eğitim tarafının işi. | MTP bizde mimari değil, eğitim/çıkarım yatırımı olarak değerlendirilmeli: önce üretim hattı (KV cache + sampler) olmadan faydası ölçülemez. Gelirse 1 katmanlık, ana gövdeyle paylaşılan gömmeli küçük bir kafa; kabul oranı ölçülmeden spekülatif çözme kurulmaz (§4). |
| **Başlatma** | `config.json`'larda `initializer_range = 0.02` (Qwen3-0.6B, Qwen3.5-4B) [6][7]; Qwen3-Next'te ek olarak: norm kazançları sıfırdan (`1+w`), GDN'nin A_log/dt_bias özel başlatması, MoE router'ının dengeli başlatılması [2]. Artık projeksiyonlarına özel ölçekleme rapor edilmez. | Tüm Lineer/gömme: N(0, 0,02); artı artık projeksiyonlar (attention-out, FFN-down) 0,02/√(2·katman) ile küçültülür (GPT-2 tarzı) (`transformer.py`). | 0,02'de zaten aynıyız. Farkımız artık-ölçekleme bizim ek sigortamız — Qwen'den çalınacak bir şey yok; tersine norm başlatması (sıfır-merkezli) ve router başlatması, MoE kolu açılırsa hazır listedir. |
| **Ölçek felsefesi** | Küçük dense TÜKENMEDİ: Qwen3'te 0,6B ve 1,7B dense; Qwen3.5'te hibrit dense 0,8B/2B/4B/9B/27B de var — yani en küçük hibrit model 0,8B'dir [3][8]. Buna karşılık amiral gemileri hep MoE ve çok modlu; sözlük 151.936 (Qwen3) → 248.320 (Qwen3.5/Qwen4) [1][3][4]. | 50M-1B arası yalnızca dense, tek mod, iki dil (TR+EN); sözlük 16.384 bayt tabanlı; büyüme yalnızca d_model/katman/bağlam ile. | 50M-150M bandında Qwen'in doğrudan emsali yok; en yakın işaret 0,6B (Qwen3) ve 0,8B (Qwen3.5) modelleri. Bizim ölçekte kazanacak olan mimari süs değil veri kalitesi ve token ekonomisi (proje.md'nin ilk koşu dersi). 248K sözlük bizim bayt sözlüğümüzün TR verimliliğini bozar (§5). |
| **KV cache maliyeti** | Qwen3-0.6B: 28 katman × 8 KV × 128, 32K bağlamda ≈ 3,5 GiB. Qwen3.5-0.8B: yalnızca 6 tam-dikkat katmanı × 2 KV × 256, 262K'da ≈ 3 GiB (diğer 18 katman sabit durum tutar). Qwen4-35B-A3B: yalnızca 10 QSA katmanı KV tutar; vLLM 1M bağlamda NVFP4 ile ≈ 8 GiB bildirir, bf16 tam dikkat eşdeğeri ≈ 80 GiB olurdu [4][9]. | 1B model MHA: 19 katman × 32 KV × 64 → 8192'de ≈ 1.216 MiB, 128K'da ≈ 19 GiB (proje.md'nin "~19 GiB" hesabıyla birebir). GQA-8 olsaydı 128K ≈ 4,75 GiB (4 kat azalma). | Hedefimiz (%90 azaltma) Qwen'in katman katman yaptığı şeyin aynısı: önce KV başlığı sayısı, sonra hibrit katman oranı, sonra kuantizasyon. Hesap §2.1'de. |

### 2.1 KV hesabı (doğrulama)

Token başına KV baytı (bf16) = `2 (K+V) × katman × KV başlığı × head_dim × 2 bayt`.

- Bozkurt 1B (MHA, 32 KV başlığı): 8.192 bağlamda 1.216 MiB; 131.072'de 19 GiB.
- Aynı model GQA-8 ile: 131.072'de 4.864 MiB (%75 azalma), FP8 KV ile
  ~2,4 GiB, INT4 KV ile ~1,2 GiB — yani %90 hedefi GQA-8 + nicemleme ile
  *hibritleşmeden* de tutturulabilir. Bu, proje.md'deki çarpımsal bileşim
  fikrinin sayısal karşılığıdır.
- Qwen4 vLLM notu da aynı mantığı doğrular: 40 katmanın 30'u GDN olduğu için
  yalnızca 10 katman büyüyen cache taşır; NVFP4 ile 1M bağlam ≈ 8 GiB [9].

### 2.2 Dikkat ailesinin özeti

- **MHA (biz, v0.1):** en basit, en çok KV. Öğrenme/baz çizgi için doğru.
- **GQA (Qwen3'ün tamamı; bizim v0.4 planımız):** KV'yi başlık oranıyla
  böler, tam softmax geri çağırmayı korur. 2-4 aralığı Qwen'in küçük
  modellerinde bile kullanılıyor (0,6B'de 2:1, 1B üstünde 4:1 ila 16:1).
- **Hibrit GDN + kapılı dikkat (Qwen3-Next, Qwen3.5):** 3:1 deseninde
  %75 katman sabit boyutlu recurrent durum tutar; tam dikkat katmanları
  hassas geri çağırmayı üstlenir. GDN formülü, durumun alfa (unutma) ve
  beta (delta güncellemesi) kapılarıyla güncellenmesidir
  (`S_t = α S_{t-1} + β (v_t − α S_{t-1} k_t) k_tᵀ`) [10][2].
- **QSA (Qwen4):** Tam dikkat katmanlarının kendisi de seyrekleşir;
  hafif bir indeksleyici 4 tokenlık mikro-blokları puanlar, en fazla
  512 blok seçilir [4][5].

---

## 3. Bizim Açımızdan Güçlü Taraflarımız

1. **Sadelik ve tekrarlanabilirlik.** Her bileşen tek dosyada, standart
   PyTorch ile, özel kernel olmadan çalışır. Qwen3.5'in GDN yolu
   `fla` ve `causal-conv1d` paketlerine bağımlıdır; biri yoksa sessizce
   yavaş referans uygulamaya düşer [7]. Proje.md'deki FlashAttention ortam
   kaybı dersi, bu bağımlılık riskinin bizde zaten yaşanmış hâlidir.
2. **Ölçeğe uygunluk.** 50M-1B ve birkaç milyar token bütçesinde, tam
   dikkatli dense modelin bilinen ve ölçülebilir davranışı vardır.
   Qwen'in hibrit/MoE kazançları 15T+ token ve 0,8B+ ölçeklerde
   raporlanır; bizim bütçemizde bu kazançların kanıtı yoktur.
3. **Sözlük ekonomisi.** 16.384'lük bayt tabanlı sözlük, gömme
   parametresini küçük tutar ve TR+EN dengesini ölçülebilir kılar
   (fertility). Qwen'in 152K-248K sözlüğü çok dilli kapsama içindir;
   bizim iki dilimizde gömme yükü büyür, kazanç belirsizdir.
4. **Sabit başlık boyutu (64) ve basit ölçek kuralı.** head_dim'in
   d_model'den ayrık olması (Qwen'de 128/256) Qwen'e esneklik verir ama
   bizim ailemizde tek boyut kuralı, karşılaştırmalı deneyleri
   temiz tutar: değişen tek şey derinlik/genişlik/bağlamdır.
5. **Açık hedef mimarisi.** ~%90 KV azaltma hedefi baştan yazılı;
   GQA + nicemleme yolu hibritleşmeden de sayısal olarak tutturulabilir
   (§2.1). Yani Qwen'in en pahalı yeniliğini (GDN) almadan hedef
   yakalanabilir durumdadır.
6. **Veri odaklı dersler.** İlk koşunun bulguları (anlamsal filtre,
   dil etiketi, doğrulama kümesi sızıntısı, boşta GPU ölçümü) mimari
   seçimden önce gelir; Qwen ölçeğinde bile bu kalemler aynıdır.

---

## 4. Onlardan Almayı Düşünebileceklerimiz (Öncelik Sırasıyla)

Her madde gerekçe + maliyet içerir. "Maliyet" kod/deney yükü olarak
verilmiştir; hiçbiri v0.1'e yama olarak önerilmez, hepsi planlı sürüm
veya deney kolu olarak düşünülmelidir.

### 1. GQA — KV başlıklarını azaltma *(zaten planlı, v0.4)*

- **Gerekçe:** 1B'de 128K KV'sini 19 GiB → 4,75 GiB (GQA-8) indirir;
  FP8/INT4 ile birleşince ~%90 hedefi tutar. Qwen3'ün bütün dense
  ailesi GQA kullanır; 0,6B'de bile 2:1 oranındadır [1].
- **Maliyet:** Düşük. `attention.py`'de QKV projeksiyonunun KV kısmını
  daraltmak + SDPA'ya grup yayınını vermek yeterli. Risk: geri çağırma
  kalitesinde olası düşüş; bu yüzden 2:1, 4:1, 8:1 oranları ayrı pilotlarla
  ölçülmeli (kayıp + küçük geri çağırma görevi). Parametre sayısı analitik
  formülü (`config.py`) güncellenmeli.

### 2. Sıfır-merkezli RMSNorm + norm kazancına weight decay

- **Gerekçe:** Qwen3-Next, QK-Norm kazançlarının anormal büyümesini
  gidermek için `1+w` (w=0 başlatılan) formunu ve norm ağırlıklarına
  weight decay uygulamasını getirir; kazanç sıfıra değil bire çekilir
  [2]. Bizim RMSNorm'umuz kazancı 1 başlatıp weight decay dışında
  tuttuğu için bu, mevcut hâle en küçük dokunuşla eklenebilir.
- **Maliyet:** Çok düşük (birkaç satır + optimizer parametre grubu
  ayarı). Tek başına kazancı ölçmek zor; QK-norm denemesiyle birlikte
  A/B yapılmalı.

### 3. QK-Norm'un kontrollü tekrar denemesi

- **Gerekçe:** Qwen3'ten itibaren standart hâle geldi; gerekçesi logit
  büyümesini sınırlayıp eğitimi kararlaştırmak [1]. Proje.md'deki
  "kayıp kötüleşti, %9 yavaşladı" sonucu tek kısa pilotundur ve
  genellenemez; ancak somut kazanç da görülmedi.
- **Maliyet:** Düşük kod yükü, orta deney yükü. Doğru test: aynı
  token/veri ile, kazançlı ve kazançsız (sıfır-merkezli) iki varyant;
  logit maksikumu ve kayıp sivri noktaları izlenerek. Hız cezası
  (%9) küçük modelde sorun değil ama kabul için kalite kazancı
  gösterilmeli. Aksi hâlde tekrar kaldırılmalı.

### 4. Kısmi RoPE ve daha büyük rope_base deneyi

- **Gerekçe:** Qwen3 θ=1e6, hibrit kuşak θ=1e7 ve %25 kısmi RoPE
  kullanır; kısmi döndürme uzun bağlam ekstrapolasyonunu iyileştirme
  gerekçesiyle seçildi [2][3][6]. Biz θ=1e4 ile tam döndürme yapıyoruz;
  8K üstü hedeflerde bu, YaRN'suz ekstrapolasyonun en zayıf halkası.
- **Maliyet:** Düşük-orta. `rope.py`'ye `partial_rotary_factor` benzeri
  bir parametre + θ deneyi (1e4 / 1e6 / 1e7). 64'lük başlıkta %25 = 16
  boyut döndürme demektir; kısa bağlamda kalite kaybı olup olmadığını
  ölçmek gerekir. Bu, YaRN uygulamasından önce ucuz bir hazırlıktır.

### 5. Uzun bağlamı eğitimle öğretme + YaRN hazır tutma

- **Gerekçe:** Qwen bağlamı native eğitir, YaRN ile yalnızca 4 katına
  kadar uzatır [3]; proje.md de aynı ayrımı yapar (YaRN ekstrapolasyonu
  kurtarır, uzun bağlam eğitimi sayılmaz). Bizim planımız (kısa → sonda
  uzun aşamalar) bu desenle uyumlu.
- **Maliyet:** Orta-yüksek (veri hattı + eğitim süresi). Kod tarafında
  YaRN uygulanabilir ama asıl iş, 32K+ için hazırlanmış dil-etiketli
  uzun belge verisidir. Mimari tarafında bağlam 8K'yı aşarken
  GQA/hibrit kararı ön koşuldur.

### 6. Dikkat çıkışı kapısı (gated attention, sade sürüm)

- **Gerekçe:** Qwen3-Next, dikkat çıktısına sigmoid kapı eklemenin
  attention sink ve massive activation sorunlarını azalttığını
  bildirir [2]. Qwen3.5'te kapı, q_proj'un çıktısını bölerek üretilir —
  ek parametre maliyeti düşüktür.
- **Maliyet:** Orta. QK-norm ile birlikte test edilmeli; tek başına
  etkisi literatürde koşullu. Öncelik, QK-norm'dan sonra gelir.

### 7. MTP (1 katman) — üretim hattı kurulduktan sonra

- **Gerekçe:** Qwen3-Next'in MTP'si hem ön-eğitime katkı hem spekülatif
  çözmede yüksek kabul oranı verir; çok-adımlı eğitim bunu korur [2].
  Qwen3.5 ve Qwen4'te de sürer [3][4].
- **Maliyet:** Orta-yüksek. Önce KV cache + üretim + kabul oranı
  ölçümü gerekir; MTP birimi tek başına anlamsızdır. Eğitimde küçük
  pozitif etki ihtimali var ama bizim ölçeğimizde spekülatif çözme
  kazancı batch=1 üretimde sınırlıdır. Sıralama: v0.2 üretim → MTP
  deneyi.

### 8. Hibrit GDN deney kolu (750M/1B, dense baz çizgi sonrası)

- **Gerekçe:** 32K+ bağlam hedefi gerçek olursa, sabit boyutlu durum
  KV duvarını kökten kaldırır; Qwen bunu 0,8B'de bile uygular [8].
  Ancak kazanç, tam dikkat katmanlarının geri çağırma gücüne ve
  chunked/recurrent kernel kalitesine bağlıdır.
- **Maliyet:** Yüksek. FLA/causal-conv1d bağımlılığı veya kendi
  chunked uygulamamız gerekir; proje kökü dışına taşan ortam riski
  (proje.md dersi) mutlaka yönetilmeli. Bu yüzden ana hat değil,
  ayrı bir deney kolu olarak ve yalnızca 32K+ hedefi somutlaşırsa.

### 9. (MoE kolu açılırsa) Qwen'in ince taneli + paylaşılan uzman deseni

- **Gerekçe:** Qwen3-Next/Qwen3.5, kaba top-k yerine çok sayıda ince
  uzman + 1 paylaşılan uzman ve dengeli router başlatmasını raporlar
  [2][3]. Proje.md de MoE kolunun bu desenle açılacağını söyler.
- **Maliyet:** Yüksek; yalnızca proje.md'deki koşullar (derlem ~10B
  token, A100 sınıfı erişim) oluşursa. Şimdi sırası değildir.

---

## 5. Açıkça Almayacaklarımız

| Almayacağımız şey | Neden |
|---|---|
| **Ultra seyrek MoE (256-512 uzman, 10B+ toplam)** | Token bütçemiz yetersiz; bellek toplam parametreyle hesaplanır, aktif parametreyle değil (proje.md). Qwen'in 15T tokenlik koşusundaki desen, birkaç milyar tokenle tekrarlanamaz. |
| **Qwen Sparse Attention (QSA) indeksleyicisi ve gated residual (4-dal) katmanı** | Qwen4'e özgü, 35B+ ölçekte ve 1M bağlam hedefinde anlamlı [4][5]. 1B altında indeksleyici maliyeti ve karmaşıklığı, kazandıracağı KV tasarrufundan önce gelir. Önce GQA (ve gerekirse hibrit) aynı işi daha basit yapar. |
| **N-gram gömmeler (10M-51B ek parametre, host offload)** | Ek kapasiteyi hesapla değil bellekle büyütür; bizim duvarımız zaten bellektir. Ayrıca TR eklemeli yapısında n-gram tablosunun getirisi belirsizdir. Qwen'in kendi raporu da loss ile downstream doğruluğunun ayrıştığını not eder [5]. |
| **Çok modluluk (görme kulesi, M-RoPE, erken kaynaşma)** | Hedef TR+EN metin; görme eklemek veri hattı ve modeli aynı anda büyütür. M-RoPE'nin metin yolu da bu yüzden bize gereksiz karmaşıklık getirir [3]. |
| **248K sözlük / 152K sözlük** | Gömme yükü 1B modelde payı büyütür, iki dil için gereksizdir, bayt sözlüğümüzün avantajını (fertility ölçümü, sınırsız kapsama) kaybettirir [1][3]. |
| **1M bağlamı native eğitme ve trilyon-token ölçeği** | Kaynak ve token bütçesi yok; ayrıca bu ölçekte kazançlar RL/distilasyon hattıyla birlikte gelir, mimariden tek başına gelmez [1]. Bizim bağlam planımız 32K kademeli hedefiyle sınırlı kalmalıdır. |
| **Thinking/non-thinking ikili modu, RL ve damıtma hattı** | Bunlar mimari değil, eğitim sonrası stratejilerdir; baz model (pretrain) aşamasında yeri yoktur. Qwen3 raporundaki kazançların önemli kısmı buradadır ama sırası pretrain sonrasıdır [1]. |
| **Muon'u şimdi varsayılan optimizer yapmak** | Qwen3.8-Next raporu Muon'un optimum öğrenme hızı/batch boyutunu kaydırdığını söyler [5]; proje.md zaten "8-bit Adam ve Muon aynı düzende karşılaştırılacak" der. Karşılaştırma yapılmadan varsayılan değiştirmek, erken karardır. |

---

## 6. Kaynakça

Yerel kaynaklar:

- `src/bozkurt/model/norm.py`, `rope.py`, `attention.py`, `ffn.py`,
  `block.py`, `transformer.py` — v0.1 bileşenleri doğrulandı.
- `src/bozkurt/config.py` — 50M-1B aile, head_dim 64, FFN 2,75×,
  bağlam 2048-8192.
- `docs/proje.md` — dense ana hat kararı, ~%90 KV hedefi, TR+EN
  iki dil, ilk koşu dersleri (QK-norm denemesi, YaRN, ortam kaybı).

Qwen kaynakları (doğrulananlar):

1. Qwen Team, "Qwen3 Technical Report", arXiv:2505.09388, 14 May 2025.
   GQA, SwiGLU, RoPE, pre-norm RMSNorm; QKV yanlılığının kaldırılması
   ve QK-Norm eklenmesi; dense tablosu (0,6B-32B) ve MoE tablosu
   (128 uzman, 8 aktif, paylaşılan uzman yok). \
   https://arxiv.org/abs/2505.09388
2. Qwen Team, "Qwen3-Next: Towards Ultimate Training & Inference
   Efficiency" (resmi blog, 10 Sep 2025) ve Qwen3-Next-80B-A3B model
   kartı. 3:1 hibrit (GDN + gated attention), başlık boyutu 256,
   kısmi RoPE (%25), sıfır-merkezli RMSNorm, MTP, ultra seyrek MoE. \
   https://qwen.ai/blog?id=qwen3-next \
   https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct
3. Qwen Team, Qwen3.5 model kartları (örn. Qwen3.5-27B, Qwen3.5-4B,
   Şubat 2026): 3:1 hibrit düzen, gated attention (16 Q / 4 KV,
   head_dim 256, RoPE boyutu 64), MTP, 262.144 native bağlam ve
   YaRN ile ~1,01M. \
   https://huggingface.co/Qwen/Qwen3.5-27B \
   https://huggingface.co/Qwen/Qwen3.5-4B
4. Qwen Team, "Qwen4-35B-A3B" model kartı (4 Ara 2026): 35B toplam /
   ~3B aktif, 40 katman (3 GDN + 1 QSA motifi ×10), adresleyici
   (indeksleyici) yapısı, n-gram gömmeler, gated residual, 1 katman
   MTP, 1.048.576 native bağlam. \
   https://huggingface.co/Qwen/Qwen4-35B-A3B \
   https://github.com/QwenLM/Qwen4
5. Qwen Team, "On the Design of Qwen3.8-Next Architecture:
   Evaluation, Efficiency, and Training Stability",
   arXiv:2608.30320, 31 Aug 2026. QSA, gated residual, n-gram
   embedding ve Muon merkezli tasarım ablasyonları. \
   https://arxiv.org/abs/2608.30320
6. Qwen3-0.6B `config.json`: head_dim=128, rope_theta=1_000_000,
   initializer_range=0.02, rms_norm_eps=1e-6, vocab=151_936,
   intermediate=3072, max_position_embeddings=40960. \
   https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json
7. Qwen3.5-4B `config.json` ve HF Transformers `qwen3_5` belgeleri:
   full_attention_interval=4, head_dim=256, partial_rotary_factor=
   0.25, rope_theta=10_000_000, attn_output_gate, mtp katmanları;
   GDN yolunun `fla`/`causal-conv1d` bağımlılığı notu. \
   https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/config.json \
   https://huggingface.co/docs/transformers/main/en/model_doc/qwen3_5
8. Qwen3.5-0.8B model kartı: en küçük hibrit dense model (0,8B,
   24 katman, 6×(3 GDN + 1 gated attention)); küçük dense
   modellerin Qwen'de sürdüğünün kanıtı. \
   https://huggingface.co/Qwen/Qwen3.5-0.8B
9. vLLM Blog, "Qwen4-35B-A3B on vLLM: Day-0 Support", 4 Ara 2026:
   yalnızca 10 QSA katmanının KV cache tuttuğu, NVFP4 ile 1M
   bağlamda ≈8 GiB cache bildirimi (bf16 tam dikkat karşılığı
   ≈80 GiB hesabıyla birlikte). \
   https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b
10. Yang, Kautz & Hatamizadeh, "Gated Delta Networks: Improving
    Mamba2 with Delta Rule", arXiv:2412.06464 (ICLR 2025).
    Delta kuralı ve kapılı durum güncellemesinin kaynağı. \
    https://arxiv.org/abs/2412.06464

### Doğrulama notu

- Qwen4'ün açık ağırlıklı tek modeli (Qwen4-35B-A3B) ile kapalı
  Qwen4-Max (API) ayrıdır; bu dosyadaki Qwen4 iddiaları açık modele
  ve Qwen3.8-Flash-Next teknik raporuna dayanır [4][5].
- Qwen3.5 kuşağında bağımsız bir arXiv teknik raporu yerine resmi
  blog/model kartları ve `config.json` dosyaları esas alınmıştır;
  bu yüzden tarihler model kartı tarihleridir.
- Bozkurt KV sayıları §2.1'deki formülle yeniden hesaplanmış ve
  proje.md'nin 128K/1B "~19 GiB" değeriyle doğrulanmıştır.
