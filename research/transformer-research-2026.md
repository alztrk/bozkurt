# Güncel Transformer Mimarisi Gelişmeleri (2024–2026) — Bozkurt v0.1'e Uygulanabilirlik

**Tarih:** 2026-12-13
**Kapsam:** 2024–2026 arasında dikkat, konum kodlama, normalizasyon, hibrit
mimariler, çok-token tahmini ve optimizer tarafında doğrulanabilir gelişmeler;
her iddianın arXiv kaydı ve tarihi kontrol edildi.
**Bağlam:** Bozkurt v0.1 (`src/bozkurt/model/`: RMSNorm, RoPE, nedensel MHA+SDPA,
SwiGLU, pre-norm bloklar, tied embedding; `src/bozkurt/config.py`: 50M–1B,
bağlam 2048–8192, sözlük 16.384, başlık boyutu 64). Proje kararları: ana hat
**dense** (MoE yalnızca 750M/1B'de deney kolu), KV-cache belleğinde ~%90 azaltma
hedefi, iki dil (TR+EN). Bu rapor kod değiştirmez; v0.4 ve sonraki adımlar için
tasarım girdisidir.

---

## 1. Özet

v0.1'in omurgası (pre-norm RMSNorm + RoPE + SwiGLU + tied embedding) 2024–2026
literatürünün hâlâ "standart gövde" olarak kullandığı çekirdektir; sorun
çekirdekte değil, v0.1'de henüz olmayan üç eklentidedir:

1. **KV başlığı azaltma (GQA) ve katman deseni (yerel/küresel hibrit, NoPE).**
   2024–2025'in açık ağırlıklı modelleri (Gemma 3, Llama 4, Qwen3, SmolLM3,
   Qwen3-Next) MHA'yı fiilen terk etti: GQA varsayılan oldu, katmanların çoğu
   yerel (kayan pencere / chunked) veya lineer durumda çalışıp az sayıda katman
   küresel dikkat yapıyor. Bu, Bozkurt'un %90 KV hedefiyle birebir örtüşür ve
   **tasarım aşamasında config'e girmesi gereken** tek karardır; sonradan
   yamamak pahalıdır.
2. **Kararlılık katmanı:** başlık başına QK-norm ve SDPA sonrası sigmoid kapı
   (gated attention) artık Gemma 3 / Qwen3 gibi üretim modellerinde varsayılan.
   Ancak Bozkurt'un ilk koşusu QK-norm'da kayıp kötüleşmesi ve ~%9 hız kaybı
   yaşamıştı (`docs/proje.md`) — literatürdeki OLMoE ölçümü de ~%10 verim
   kaybı bildiriyor. Yani bu bir "koşulsuz ekle" değil, **opsiyonel bayrak +
   pilot A/B** konusudur (bkz. §2.3, §2.7).
3. **Eğitim verimliliği:** çok-token tahmini (MTP) seyrek veride eğitim sinyalini
   yoğunlaştırıyor; Muon, AdamW'ye göre hesap-başına ~2× verim iddiasını büyük
   ölçekte doğruladı. İkisi de Bozkurt'un kıt token bütçesine doğrudan hitting
   eden iyileştirmelerdir ve pilot ölçekte ucuzca denenebilir.

Hibrit SSM/lineer dikkat (Mamba-2, Gated DeltaNet) tarafında 2025 kanıtları
güçlü: saf lineer modeller geri-çağırmada zayıf, **3:1 lineer:küresel hibrit**
hem kalitede hem verimde saf mimarileri geçiyor. Yine de bu, dense baz çizgi
ölçülmeden açılması gereken bir kol değildir; 500M–1B'de MoE koluyla aynı
muamele (ayrı deney kolu) önerilir.

## 2. Gelişmeler (gerekçe + kanıt)

### 2.1 Hibrit mimariler: SSM / lineer dikkat + küresel dikkat

**Gerekçe.** Saf softmax dikkat bağlamla karesel büyür ve KV-cache sınırdır;
saf SSM/lineer modeller sabit boyutlu durumda çalıştığı için uzun bağlamda
ucuzdur ama metin-içi geri çağırma (induction / copying) görevlerinde geri
kalır. Çözüm, katmanların çoğunu ucuz karıştırıcıda (SSM veya lineer dikkat),
azını küresel dikkati çalıştıran hibrittir.

**Kanıtlar.**

- **Mamba-2 / SSD** (Dao & Gu, arXiv:2405.21060, 31 Mayıs 2024): yapılandırılmış
  durum-uzay ikiliği ile Mamba'nın 2–8× hızlandırılmış hâli; dikkat
  ailesiyle teorik akrabalık kurar.
- **NVIDIA Mamba karşılaştırması** (arXiv:2406.07887, 12 Haziran 2024): aynı
  veriyle 8B ölçekte saf Mamba/Mamba-2 kopyalama ve bağlam-içi öğrenmede
  Transformer'ın gerisinde; katman bileşimi %43 Mamba-2, %7 dikkat olan hibrit
  ise 12 görevde Transformer'ı geçiyor (+2,65 puan ortalama) ve çıkarımda
  ~8× hızlı öngörülüyor.
- **DeltaNet** (arXiv:2406.06484, 10 Haziran 2024): toplamsal bellek güncellemesi
  yerine delta kuralı (hatayı yazma) ile ilişkilendirici geri çağırma güçleniyor;
  1,3B/100B token'da Mamba ve GLA'yı geçiyor, kayan-pencereli/küresel hibritleri
  güçlü Transformer bazlarını geçiyor.
- **Gated DeltaNet** (Yang, Kautz & Hatamizadeh, arXiv:2412.06464,
  9 Aralık 2024; ICLR 2025): kapılı unutma + delta kuralını birleştirir;
  Mamba-2 ve DeltaNet'i dil modellemeden uzun bağlam geri çağırmaya kadar
  tutarlı geçiyor; kayan pencereyle hibritlenince eğitimi de hızlanıyor.
- **Hibrit lineer dikkat sistematik çalışması** (arXiv:2507.06457,
  8 Temmuz 2025): 340M (20B token) ve 1,3B (100B token) ölçeklerinde 72 model;
  dil modelleme oranı duyarlı değil ama geri çağırma, tam dikkat katmanı
  oranına duyarlı — **3:1 ile 6:1 arası lineer:küresel oranı**
  (GatedDeltaNet veya HGRN-2) öneriliyor.
- **Zamba2** (arXiv:2411.15242, 22 Kasım 2024): 1,2B/2,7B/7,4B Mamba-2 gövde +
  paylaşılan dikkat blokları; karşılaştırılabilir Transformer'a göre 6× daha
  az KV-cache ve %30–50 daha kısa ilk-token gecikmesi bildiriyor. (Sayılar
  yazarların kendi karşılaştırmasıdır; bağımsız doğrulama zayıf.)
- **Qwen3-Next** (Qwen ekibi teknik blogu, 10 Eylül 2025; arXiv kaydı yok):
  80B toplam / 3B aktif modelde **3:1 Gated DeltaNet : kapılı tam dikkat**
  düzeni; tam dikkat katmanlarında başlık boyutu 256, 16 Q başlığı / 2 KV
  başlığı, RoPE yalnızca boyutların ilk %25'ine. 15T token ön eğitimde
  Qwen3-32B'yi geçip <1/10 eğitim maliyeti ve 32k+ bağlamda >10× çıkarım
  verimi iddia ediliyor (blog sayıları; bağımsız tekrar yok).
- **Kimi Linear** (arXiv:2510.26692, 30 Ekim 2025): Gated DeltaNet'in kanal
  bazlı kapılı ince taneli hâli (KDA) + MLA'nın 3:1 hibriti; 3B aktif / 48B
  toplam, 1,4T token eğitimde tam MLA'yı aynı tarifle geçip KV-cache'i %75
  azaltıyor ve 1M bağlamda ~6× decode verimi bildiriyor. Ölçek Bozkurt'un çok
  üstünde; oran (3:1) ve "lineer katmanlar küresel katmanların KV'sini
  küçültür" dersi aktarılabilir, sayılar değil.

**Bozkurt'a ders.** Hibrit, %90 KV hedefinin ikinci ayağıdır (GQA'dan sonra):
lineer katman KV tutmaz, küresel katman sayısı 1/4–1/6'ya iner. Ama Gated
DeltaNet'in eğitilebilir çekirdekleri (chunkwise paralel algoritma) PyTorch'ta
yazılması en pahalı bileşendir; FLA kütüphanesi (Triton) gerekir. Bu yüzden
hibrit, dense baz çizgiden sonra açılacak deney koludur (§4, öneri 5 notu).

### 2.2 Dikkat varyantları: GQA durumu, MLA, kayan pencere hibritleri, NSA

**GQA/MQA durumu (2025 konsensüsü).** GQA artık istisna değil varsayılan:
SmolLM3 ekibi 3B modelde 100B token ile 4 gruplu GQA'nın MHA ile eş performans
verdiğini ablasyonla gösterdi (HF SmolLM3 blogu, 8 Temmuz 2025). Gemma 3 ve
Qwen3 serileri GQA kullanıyor; Qwen3-Next küresel katmanlarında 16:2
(Q:KV) oranı var (bkz. §2.1). MQA (tek KV başlığı) kalite bedeli nedeniyle
üretim modellerinde kullanılmıyor. Bozkurt tarafında: 50M'de 8 Q başlığına
2 KV başlığı = 4×, 1B'de 32'ye 2 = 16× KV azaltma (bkz.
`research/kv-cache-context-memory.md` §3.1). Süreç kararı zaten v0.4'te GQA
eklemekti; bu rapor, KV başlık sayısının **şimdiden** `ModelConfig`'e alan
olarak girmesini önerir (§4.1).

**MLA (Multi-head Latent Attention).** DeepSeek-V2 (arXiv:2405.04434,
7 Mayıs 2024): K ve V'yi ortak düşük ranklı bir gizil vektöre sıkıştırıp
yalnızca onu cache'lemek; yazarlar bir önceki yoğun 67B modellerine göre
KV-cache'te %93,3 azalma (deployment'ta FP8/6-bit nicemlemeyle birlikte
bildirilen bileşik sayı — tek başına MLA'nın payı değildir) ve 5,76× üretim
verimi bildiriyor. Donanım merkezli analiz (arXiv:2506.02523, 3 Haziran 2025)
MLA'nın bant genişliği darboğazını hafiflettiğini doğruluyor. Bedeller:
ayrışık RoPE anahtarı, matris emilimi ve özel çekirdek (FlashMLA) gerekir;
başlık boyutu 64 olan Bozkurt'ta gizil boyut seçimi (`d_c`), 512+ boyutlu
DeepSeek ayarlarından aktarılamaz. **Değerlendirme:** GQA + nicemleme bileşimi
%90 hedefini MLA'sız da tutturduğundan (`kv-cache-context-memory.md` §3.3),
MLA yalnızca GQA'nın kalite kaybı pilotda kabul edilemez çıkarsa açılmalıdır.

**Kayan pencere hibritleri.** Gemma 3 (arXiv:2503.19786, 25 Mart 2025):
katmanların 5'i yerel (pencere 1024), 1'i küresel; yazarların ablasyonu
1:1'den 7:1'e kadar yerel:küresel oranının ve 512–4096 pencere aralığının
perplexity'ye etkisinin asgari olduğunu gösteriyor. Ayrıca küresel
katmanlarda RoPE tabanı 10k→1M, yerel katmanlarda 10k bırakılıyor — konum
frekansı katman tipine göre ayrılıyor. Llama 4 (Meta blogu/HF yazısı,
5 Nisan 2025): RoPE katmanları 8192'lik chunked dikkat, her 4. katman NoPE +
tam küresel dikkat ("iRoPE", bkz. §2.4).

*Bozkurt hesabı (türetilmiş tahmin):* 1B, 19 katman, MHA bazında 128k'de
~19 GiB KV. 5:1 yerel:küresel desende küresel katmanlar ~1/6 → ~3–4 GiB
(%80'e yakın azalma); üstüne GQA kv=2 (küresel katmanlarda 16×) → ~0,25 GiB.
Yani kayan pencere hibriti ile GQA çarpımsal etki yapar; pencere bilgisi
yalnızca yerel katmanlardan düşer, küresel katmanlar uzun mesafe
geri çağırmayı korur.

**NSA (Native Sparse Attention).** (arXiv:2502.11089, 16 Şubat 2025; ACL 2025
en iyi makale): sıkıştırılmış + seçili + kayan üç kollu, uçtan uca eğitilebilir
seyrek dikkat; 27B/260B token iskeletinde tam dikkati genel ve uzun bağlam
görevlerinde eşliyor/geçiyor, 64k'da ileri 9×, geri 6×, decode 11,6× hız
bildiriyor. Bedeli: Triton çekirdekleri ve blok-seçim karmaşıklığı; Bozkurt'un
bağlamı (≤8192, sonra kademeli) ve tek GPU koşulları için erken bir hedef.
İzleme listesinde kalsın.

### 2.3 Normalizasyon yenilikleri: QK-norm, başlık başına norm, kapılı dikkat

**QK-norm nedir.** Q ve K projeksiyonlarından **sonra**, nokta çarpımından
önce (genelde başlık boyutu 64 üzerinde, başlık başına) RMSNorm/LayerNorm
uygulanır. Böylece dikkat logitleri ağırlık normlarından bağımsız sınırlanır;
softmax doygunluğu ve logit patlaması engellenir (köken: Dehghani ve ark.
2023, ViT ölçekleme; Henry ve ark. 2020).

**2024–2025 kanıtları çelişkili değil, koşullu:**

- *Kararlılık artısı:* Küçük-ölçek vekilleri çalışması (Wortsman ve ark.,
  ICLR 2024) QK-LN ile yüksek öğrenme hızlarında sapmanın kalktığını
  gösteriyor. Eğitim kararlılığı yöntemleri taraması (arXiv:2410.16682,
  22 Ekim 2024) QK-norm + softcap bileşiminin baz yaklaşıma göre 1,5× yüksek
  öğrenme hızını sapmasız taşıyabildiğini bildiriyor.
- *Üretimde varsayılan hâline geldi:* Gemma 3, Gemma 2'nin softcap'ini
  QK-norm ile değiştirdi (arXiv:2503.19786). Qwen3 ve Llama 4 Scout da
  başlık başına QK-norm/RMS kullanıyor.
- *Verim bedeli gerçek:* OLMoE raporu (ICLR 2025) QK-norm'un gradyan
  sıçramasını önleyip kaybı iyileştirdiğini ama **verimi ~%10 düşürdüğünü**
  bildiriyor — Bozkurt'un ilk koşusundaki ~%9 yavaşlama ölçümüyle birebir
  örtüşür.
- *Uzun bağlam bedeli:* "RoPE to NoPE and Back Again" (arXiv:2501.18795,
  30 Ocak 2025) QK-norm'un dikkat entropisini yükselttiğini (daha az keskin
  dikkat) ve uzun bağlam değerlendirmesinde üç varyant (RoPE, NoPE, QK-norm)
  içinde **en kötüsü** olduğunu bildiriyor.

**Kapılı dikkat (gated attention).** (arXiv:2505.06708, 10 Mayıs 2025):
SDPA çıktısına başlık başına sigmoid kapı eklemek; 1,7B yoğun ve 15B MoE
modellerde (3,5T token) 30 varyant arasında tutarlı iyileşme, daha yüksek
öğrenme hızı toleransı ve "attention sink" azalması bildiriyor. Qwen3-Next
küresel katmanlarında bu deseni benimsedi. Uygulaması tek doğrusal katman +
sigmoid'dir; QK-norm'dan ucuzdur.

**İzleme: Differential Transformer.** (arXiv:2410.05258, 7 Ekim 2024;
ICLR 2025 oral): iki softmax haritasının farkını alarak dikkat gürültüsünü
iptal eder; ~%65 model/token ile eş performans iddiası var ama üretim
modelinde benimsenmiş değil. Bozkurt için erken; yalnızca izleme.

**Bozkurt'a ders.** İlk koşu QK-norm'u kaldırdı ama o deneme kısa pilottu ve
muhtemelen katman-geneli norm + öğrenme hızı etkileşimiyle karıştırıldı.
Doğru yaklaşım: **başlık-başına RMS QK-norm'u config bayrağı olarak ekle,
varsayılan kapalı bırak; 50M pilotunda aynı token bütçesinde (a) kayıp
eğrisi, (b) maksimum dikkat logiti, (c) uzun bağlamda iğne testi ile A/B
yap.** Kapılı dikkat, QK-norm'dan önce denenebilecek daha ucuz kararlılık
koludur.

### 2.4 RoPE sonrası konum: NoPE hibritleri, kısmi RoPE, katman başına taban

**NoPE fikri.** Açık konum kodlaması olmadan, nedensel maske bile konum
bilgisi taşır; NoPE modelleri uzunluk genellemesinde RoPE'a göre daha az
çöküyor (Kazemnejad ve ark., arXiv:2305.19466, 2023). Saf NoPE'un kısa bağlam
perplexity bedeli var (arXiv:2501.18795), bu yüzden 2025 modelleri **hibrit**
kullanıyor:

- **SmolLM3** (HF blogu, 8 Temmuz 2025): her 4. katmanda RoPE yok (NoPE),
  oranı 3:1; yazarlar ablasyonla uzun bağlamda iyileşme, kısa bağlamda kayıp
  olmadığını bildiriyor. 64k eğitim + YaRN ile 128k çıkarım.
- **Llama 4 "iRoPE"** (5 Nisan 2025): 3 RoPE'lu chunked katman + 1 NoPE'lu tam
  küresel katman ve NoPE katmanlarına çıkarım anında dikkat sıcaklık
  ölçeklemesi; 256k ön eğitimle uzunluk genellemesi hedefleniyor.
- **SWAN-GPT** (arXiv:2504.08719, 11 Nisan 2025): küresel NoPE katmanları ile
  SWA-RoPE katmanlarını serpiştirir; eğitim uzunluğunun çok ötesinde ek
  uzun-bağlam eğitimi olmadan genelleme gösterdiğini ve mevcut modellerin
  az ek eğitimle dönüştürülebileceğini bildiriyor.

**Kısmi RoPE.** Qwen3-Next, RoPE'u yalnızca başlık boyutunun ilk %25'ine
uyguluyor (bkz. §2.1); kalan boyutlar NoPE gibi çalışır. Bu, ekstrapolasyonu
iyileştirirken yerel konum çözünürlüğünü korur.

**Katman tipine göre RoPE tabanı.** Gemma 3: yerel katmanlarda 10k, küresel
katmanlarda 1M (bkz. §2.2). Tek taban (10.000) varsayımı, hibrit desene
geçildiğinde yeniden düşünülmelidir.

**Bozkurt'a ders.** NoPE hibriti, **sonradan yamanamayacak** bir tasarım
kararıdır: hangi katmanın RoPE'lu olduğu eğitimden önce belirlenir. Maliyeti
sıfırdır (bir katmanda rotasyon atlanır) ve YaRN ekstrapolasyonuna olan
bağımlılığı azaltır — ilk koşuda 1024'ten 4096'ya çıkışta perplexity 140'a
fırlamıştı (`docs/proje.md`). Katman deseni config'de esnek tutulmalı
(örn. `rope_layers` listesi veya periyodu).

### 2.5 Çok-token tahmini (MTP)

**İki varyant var:**

1. **Paralel bağımsız başlıklar** (Gloeckle ve ark., arXiv:2404.19737,
   30 Nisan 2024): her konumda sonraki *n* token, paylaşılan gövde üstünde
   *n* bağımsız çıkış başlığıyla tahmin edilir. 13B modellerde HumanEval'de
   +%12, MBPP'de +%17 göreli iyileşme; yardımcı görev olarak eklenirse eğitim
   maliyeti aynı kalırken örnek verimliliği artıyor. Çıkarımda başlıklar
   atılabilir (maliyet aynı) ya da spekülatif decode için kullanılabilir.
2. **Seri MTP modülleri** (DeepSeek-V3, arXiv:2412.19437, 27 Aralık 2024):
   her derinlik bir Transformer bloğu + paylaşılan gömme/başlık ile bir
   sonraki token'ı tahmin eder; nedensel zincir korunur. Ablasyonlar çoğu
   görevde iyileşme gösteriyor; ikinci token kabul oranı %85–90. Bağımsız
   başlıklara göre daha pahalı ama spekülatif decode'a daha uygun.

**Bozkurt'a ders (özgül avantaj).** Sözlük yalnızca 16.384 olduğu için
paralel MTP başlığı ucuzdur: ek başlık = 16.384 × d_model matrisi, tied
embedding ile paylaşılırsa parametre maliyeti sıfırdır, yalnızca logit
hesabı ve kayıp belleği artar (parçalı cross-entropy zaten planlanıyor,
`research/training-memory-128k.md`). Derlem birkaç milyar tokenla sınırlı
olduğundan "yoğun sinyal" argümanı doğrudan işler: aynı metinden 2× (n=2)
denetim sinyali. Öneri: 150M pilotunda n=2 paralel başlığı A/B test et;
kazanç yoksa çıkarmak kolaydır çünkü gövde değişmez.

### 2.6 Optimizer: Muon (kısa değin)

**Temel fikir.** Muon, momentum matrisinin spektral (ortogonalize)
güncellemesini kullanır (Newton–Schulz iterasyonu). Moonlight çalışması
(arXiv:2502.16982, 24 Şubat 2025) ağırlık çürümesi + RMS-eşleştirilmiş
güncelleme ölçeği ile Muon'u büyük ölçeğe taşıyıp **AdamW'ye göre ~2×
hesap verimliliği** (hesap-optimal ölçekleme yasalarında) bildiriyor;
3B/16B MoE modeli (5,7T token) bu tarifle eğitildi.

**Kimi K2 / MuonClip.** (arXiv:2507.20534, 28 Temmuz 2025): Muon'un dikkat
logitlerini patlatması QK-clip ile giderilmiş; 15,5T token ön eğitimde sıfır
kayıp sıçraması bildiriyor. Muon'da QK-norm/softcap yetersiz kaldığı için
kırpma ağırlıkların kendisine uygulanıyor — §2.3'teki kararlılık araçlarıyla
birlikte düşünülmelidir.

**Bozkurt'a ders.** `docs/proje.md` zaten AdamW durumunun 1B'de (7,5 GiB)
8-bit Adam ve Muon ile karşılaştırılmasını planlıyor. Uygulamada gömme ve
norm parametreleri AdamW'da kalır, iki boyutlu matrisler Muon'a gider;
tied embedding bu ayrımda dikkat ister (gömme AdamW tarafında kalmalı).
Newton–Schulz maliyeti küçük modellerde göreli olarak yüksek olabilir;
50M pilotunda duvar saati ile birlikte ölçülmeli.

### 2.7 Eğitim kararlılığı pratikleri (mimariden bağımsız, ucuz)

- **Dikkat logiti izleme:** Maksimum dikkat logitini eğitim metriği olarak
  kaydetmek (§2.3, §2.6) sapmayı kayıptan önce gösterir. Maliyeti bir
  indirgeme (reduction) işlemidir.
- **Softcap yerine QK-norm geçişi:** Gemma 2→3 evrimi bu yönde (§2.3);
  ikisini aynı anda kullanmak gereksiz karmaşıklık doğurur (arXiv:2410.16682
  bileşimin yalnızca yüksek öğrenme hızında ek kazanç verdiğini bildiriyor).
- **Belgeler-arası dikkat maskeleme (intra-document masking):** Aynı eğitim
  dizisinde farklı belgelerin token'larının birbirine dikkat etmesini
  engellemek; SmolLM3 ve Llama 3'ün belgelendiği, uzun bağlam eğitiminde
  kararlılık ve hız kazandıran pratik (alt çalışma arXiv:2402.13991). Veri
  hattı paketleme (packing) yapıyorsa doğrudan uygulanır.
- **Kapılı dikkatin sink azaltması** (§2.3): kayan pencereli desenlerde
  ilk-token "dikkat çanağı" sorununun bir kısmını tasarım düzeyinde çözer.

## 3. Bozkurt v0.1'e uygulanabilirlik tablosu

Etki/çaba/risk Bozkurt ölçeğine (50M–1B, ≤8192 bağlam, tek GPU, birkaç milyar
token) görelidir. "Zamanlama" proje adımlarına göre verilmiştir (v0.4: GQA;
v0.5: uzun bağlam aşaması — bkz. `research/kv-cache-context-memory.md` §5).

| Gelişme | Beklenen etki (Bozkurt ölçeği) | Çaba | Risk | Zamanlama |
|---|---|---|---|---|
| **GQA** (kv başlık sayısı config'de) | Yüksek: KV'de 4×–16×; %90 hedefinin ana ayağı | Düşük: SDPA GQA'yı destekler, yalnızca projeksiyon boyutu değişir | Düşük–orta: kalite bedeli boyuta göre ölçülmeli; MQA'ya gitme | **Şimdi** (config alanı) + v0.4'te varsayılan |
| **Katman deseni: NoPE hibriti** (her 4. katman NoPE) | Orta–yüksek: uzunluk ekstrapolasyonu, YaRN bağımlılığını azaltır | Düşük: rotasyonu atla | Orta: saf NoPE perplexity bedeli; oran pilotla doğrulanmalı | **Şimdi** (config deseni) + pilotta A/B |
| **Kayan pencere / chunked hibrit** (5:1 yerel:küresel) | Yüksek (uzun bağlamda): KV büyümesini ~1/6'ya indirir; eğitim hesabını ucuzlatır | Orta: maske + katman tipi; SDPA pencereyi doğrudan desteklemezse FlexAttention gerekir | Orta: pencere dışına bilgi taşıma yalnızca küresel katmanlarda; iğne testiyle ölç | v0.5 öncesi, 300M+ |
| **Kısmi RoPE** (ilk %25 boyuta rotasyon) | Düşük–orta: ekstrapolasyon iyileşmesi | Çok düşük | Düşük | NoPE deseniyle birlikte |
| **Başlık başına QK-norm** (opsiyonel bayrak) | Orta (kararlılık): yüksek LR toleransı | Düşük: iki küçük RMSNorm | Orta: ilk koşuda kayıp kötüleşmesi + ~%9 hız; uzun bağlamda entropi bedeli (arXiv:2501.18795) | Pilotta A/B, varsayılan sonra |
| **Kapılı dikkat** (SDPA sonrası sigmoid kapı) | Orta: kararlılık + sink azalması | Çok düşük | Düşük: Qwen3-Next benimsemiş | Pilotta denenebilir |
| **MTP, paralel n=2 başlık** | Orta: seyrek veride sinyal yoğunluğu; sözlük küçük olduğu için ucuz | Düşük–orta: ek kayıp terimi, gövde değişmez | Düşük: kazanç yoksa başlık atılır | 150M pilotunda A/B |
| **Muon hibrit optimizer** (matrisler Muon, gömme/norm AdamW) | Yüksek (potansiyel): ~2× hesap verimliliği iddiası | Orta: optimizer + NS iterasyonu; tied embedding ayrımı | Orta: logit patlaması riski (QK-clip izlemesi ile) | 50M pilotunda karşılaştır (`proje.md` planı) |
| **Gated DeltaNet hibriti (3:1)** | Yüksek (uzun bağlamda): KV'yi küresel katmanlara indirir, kaliteyi korur | Yüksek: chunkwise çekirdek/FLA gerekir | Yüksek: yeni hata modları; geri çağırma A/B şart | Dense baz çizgiden sonra ayrı deney kolu (750M/1B+) |
| **MLA** | Yüksek (KV'de): ama GQA+nicemleme aynı hedefi ucuz tutturur | Yüksek: ayrışık RoPE, matris emilimi, özel çekirdek | Yüksek: hd=64'te gizil boyut seçimi desteksiz | Yalnızca GQA yetersizse |
| **NSA (seyrek dikkat)** | Orta (≤8192'de sınırlı): hız kazancı 64k'da belirgin | Yüksek: Triton çekirdekleri | Yüksek: blok seçim karmaşıklığı | İzleme listesi |
| **Differential attention** | Belirsiz: üretim çevresinde benimsenmedi | Orta | Yüksek | İzleme listesi |

## 4. Öncelikli öneriler

1. **GQA'yı ve katman desenini config'e şimdi ekle:** `ModelConfig`'e
   `n_kv_heads` alanı (varsayılan MHA ile eşdeğer) ve katman başına tip
   bilgisi (RoPE'lu/NoPE'lu, ileride yerel/küresel) girsin; böylece v0.4'te
   GQA "tasarım değişikliği" değil "config değeri" olur ve %90 KV hedefi
   mimari kararlardan türetilir.
2. **QK-norm'u opsiyonel, başlık başına RMSNorm bayrağı olarak ekle,
   varsayılanı kapalı bırak:** İlk koşudaki negatif sonuç (kayıp + ~%9 hız)
   ve OLMoE'nin ~%10 verim bedeli ciddiye alınmalı; karar 50M pilotunda
   kayıp eğrisi + maksimum dikkat logiti + iğne testiyle A/B sonucuna göre
   verilmeli, kapılı dikkati bundan önce/er ucuz kol olarak dene.
3. **NoPE hibritini (her 4. katman) + kısmi RoPE'u tasarım aşamasında hazırla:**
   Gemma 3/SmolLM3/Llama 4 deseni, uzun bağlam ekstrapolasyonunu eğitimden
   önce çözer; sonradan eklemek eğitimi sıfırlamayı gerektirir. Pilotda
   3:1 (RoPE:NoPE) deseni YaRN'sız ekstrapolasyon metriğiyle ölç.
4. **MTP'yi 150M pilotunda paralel n=2 başlıkla A/B test et:** 16.384'lük
   sözlük ek başlık maliyetini düşürür; gövde değişmediği için kazanç yoksa
   çıkarmak risksizdir. Seri DeepSeek varyantı ancak spekülatif decode
   gündeme gelirse değerlendirilmeli.
5. **Muon'u AdamW ile hibrit pilot karşılaştırmada ölç, hibrit DeltaNet kolunu
   ertele:** Matris parametrelerde Muon, gömme/normlarda AdamW; duvar saati
   ve maksimum dikkat logiti ile birlikte raporla (QK-clip izlemesi dahil).
   Gated DeltaNet hibriti, MoE kolu gibi davranılmalı: dense baz çizgiler
   ölçüldükten sonra 750M/1B'de ayrı deney kolu olarak açılmalı.

## 5. Kaynakça

1. Dao, T. & Gu, A. *Transformers are SSMs: Generalized Models and Efficient
   Algorithms Through Structured State Space Duality* (Mamba-2), 2024.
   arXiv:2405.21060 (31 Mayıs 2024). https://arxiv.org/abs/2405.21060
2. Waleffe ve ark. *An Empirical Study of Mamba-based Language Models*, 2024.
   arXiv:2406.07887 (12 Haziran 2024). https://arxiv.org/abs/2406.07887
3. Yang, S. ve ark. *Parallelizing Linear Transformers with the Delta Rule
   over Sequence Length* (DeltaNet), 2024.
   arXiv:2406.06484 (10 Haziran 2024). https://arxiv.org/abs/2406.06484
4. Yang, S., Kautz, J. & Hatamizadeh, A. *Gated Delta Networks: Improving
   Mamba2 with Delta Rule*, 2024 (ICLR 2025).
   arXiv:2412.06464 (9 Aralık 2024). https://arxiv.org/abs/2412.06464
5. *A Systematic Analysis of Hybrid Linear Attention*, 2025.
   arXiv:2507.06457 (8 Temmuz 2025). https://arxiv.org/abs/2507.06457
6. Glorioso, P. ve ark. *The Zamba2 Suite: Technical Report*, 2024.
   arXiv:2411.15242 (22 Kasım 2024). https://arxiv.org/abs/2411.15242
7. Qwen Ekibi. *Qwen3-Next: Towards Ultimate Training & Inference Efficiency*,
   2025 (teknik blog, arXiv kaydı yok).
   https://qwen.ai/blog?id=4074cca80393150c248e508aa62983f9cb7d27cd
8. Kimi Ekibi. *Kimi Linear: An Expressive, Efficient Attention Architecture*,
   2025. arXiv:2510.26692 (30 Ekim 2025). https://arxiv.org/abs/2510.26692
9. DeepSeek-AI. *DeepSeek-V2: A Strong, Economical, and Efficient
   Mixture-of-Experts Language Model* (MLA), 2024.
   arXiv:2405.04434 (7 Mayıs 2024). https://arxiv.org/abs/2405.04434
10. Geens, R. & Verhelst, M. *Hardware-Centric Analysis of DeepSeek's
    Multi-Head Latent Attention*, 2025.
    arXiv:2506.02523 (3 Haziran 2025). https://arxiv.org/abs/2506.02523
11. Gemma Ekibi. *Gemma 3 Technical Report*, 2025.
    arXiv:2503.19786 (25 Mart 2025). https://arxiv.org/abs/2503.19786
12. Meta. *The Llama 4 Herd* (iRoPE), 2025 (blog, arXiv kaydı yok).
    https://ai.meta.com/blog/llama-4-multimodal-intelligence/
13. Yuan, J. ve ark. *Native Sparse Attention: Hardware-Aligned and Natively
    Trainable Sparse Attention*, 2025 (ACL 2025).
    arXiv:2502.11089 (16 Şubat 2025). https://arxiv.org/abs/2502.11089
14. Yang, B. ve ark. *Rope to Nope and Back Again: A New Hybrid Attention
    Strategy*, 2025. arXiv:2501.18795 (30 Ocak 2025).
    https://arxiv.org/abs/2501.18795
15. Kazemnejad, A. ve ark. *The Impact of Positional Encoding on Length
    Generalization in Transformers*, 2023.
    arXiv:2305.19466. https://arxiv.org/abs/2305.19466
16. HuggingFace. *SmolLM3: smol, multilingual, long-context reasoner*, 2025
    (blog, 8 Temmuz 2025). https://huggingface.co/blog/smollm3
17. Puvvada, K. C. ve ark. *SWAN-GPT: An Efficient and Scalable Approach for
    Long-Context Language Modeling*, 2025.
    arXiv:2504.08719 (11 Nisan 2025). https://arxiv.org/abs/2504.08719
18. Qiu, Z. ve ark. *Gated Attention for Large Language Models: Non-linearity,
    Sparsity, and Attention-Sink-Free*, 2025.
    arXiv:2505.06708 (10 Mayıs 2025). https://arxiv.org/abs/2505.06708
19. *Methods of Improving LLM Training Stability*, 2024.
    arXiv:2410.16682 (22 Ekim 2024). https://arxiv.org/abs/2410.16682
20. OLMoE raporu, ICLR 2025 (QK-norm verim ölçümü).
    https://proceedings.iclr.cc/paper_files/paper/2025/file/9b224ace8963c9385ad5e2b5c9039b97-Paper-Conference.pdf
21. Ye, T. ve ark. *Differential Transformer*, 2024 (ICLR 2025 oral).
    arXiv:2410.05258 (7 Ekim 2024). https://arxiv.org/abs/2410.05258
22. Gloeckle, F. ve ark. *Better & Faster Large Language Models via
    Multi-token Prediction*, 2024 (ICML 2024).
    arXiv:2404.19737 (30 Nisan 2024). https://arxiv.org/abs/2404.19737
23. DeepSeek-AI. *DeepSeek-V3 Technical Report* (seri MTP), 2024.
    arXiv:2412.19437 (27 Aralık 2024). https://arxiv.org/abs/2412.19437
24. Liu, J. ve ark. *Muon is Scalable for LLM Training* (Moonlight), 2025.
    arXiv:2502.16982 (24 Şubat 2025). https://arxiv.org/abs/2502.16982
25. Kimi Ekibi. *Kimi K2: Open Agentic Intelligence* (MuonClip), 2025.
    arXiv:2507.20534 (28 Temmuz 2025). https://arxiv.org/abs/2507.20534
26. Proje içi: `docs/proje.md`, `research/dense-vs-moe.md`,
    `research/kv-cache-context-memory.md`, `research/training-memory-128k.md`.
