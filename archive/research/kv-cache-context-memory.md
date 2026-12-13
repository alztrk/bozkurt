# Context ve KV Cache Belleği: ~%90 Azaltma Araştırması

**Tarih:** 2026-12-13
**Hedef:** Bağlamdan kaynaklanan bellek kullanımını yaklaşık %90 azaltmak.
**Sıra kararı:** Önce transformer tasarlanacak (v0.1), context ve KV cache
öğrenilip örnek kodlar incelenecek; bellek verimli yapı, tasarımın üstüne
sonradan değil — tasarım kararlarının içine dahil edilerek kurulacak.

## 1. Context nedir?

Context (bağlam), modelin tek seferde görebildiği token sayısıdır. Bizim
boyutlarda bağlam parametre sayısıyla ölçekleniyor: 50M/150M için 2048,
300M/500M için 4096, 750M/1B için 8192 (bkz. `src/bozkurt/config.py`).
Eğitim sonrası bu değer kademeli olarak büyütülebilir (YaRN + kısa ince
ayar; bkz. `research/transformer-nedir.md` sürüm planı v0.5). 128k gibi
hedefler ancak bu kademeli yolla anlamlıdır.

## 2. KV cache neden var, neden bu kadar büyüyor?

Metin üretirken model her adımda yalnızca **yeni token'ı** işler; geçmiş
token'ların anahtar (K) ve değer (V) vektörleri her adımda yeniden hesaplanırsa
üretim karesel maliyetle yavaşlar. KV cache bu ara sonuçları saklar:
katman başına, geçmiş her token için bir K ve bir V vektörü tutulur.

Boyut formülü (MHA, bf16):

```
KV/token = katman × KV başlığı × başlık boyutu × 2 (K+V) × 2 bayt
toplam   = KV/token × bağlam × yığın
```

Bizim boyutlarda (yığın = 1):

| Boyut | Bağlam | KV/token | KV @ bağlam | KV @ 128k |
| --- | ---: | ---: | ---: | ---: |
| 50M | 2048 | 26 KiB | 0,05 GiB | 3,25 GiB |
| 150M | 2048 | 57 KiB | 0,11 GiB | 7,12 GiB |
| 300M | 4096 | 88 KiB | 0,34 GiB | 11,00 GiB |
| 500M | 4096 | 120 KiB | 0,47 GiB | 15,00 GiB |
| 750M | 8192 | 150 KiB | 1,17 GiB | 18,75 GiB |
| 1B | 8192 | 152 KiB | 1,19 GiB | 19,00 GiB |

İki ders: (1) Eğitim bağlamlarında KV mütevazı; sorun bağlam 128k'e
büyütüldüğünde patlıyor. (2) Büyümenin çarpanları katman, KV başlığı ve
bağlamdır — azaltma da bu çarpanlardan gelmeli. Not: Bu tablo **üretim**
belleğidir. Eğitimdeki aktivasyon belleği ayrıdır; FlashAttention dikkat
matrisini belleğe yazmadığı için eğitimde doğrusal ölçeklenir, asıl eğitim
duvarı Bölüm 3'teki act. parametre durumlarıdır.

## 3. Azaltma teknikleri

### 3.1 Mimari kararlar (eğitimden önce, tasarıma girer)

**GQA (Gruplu sorgu dikkati).** KV başlıklarını azaltmak en doğrudan çarpandır:
KV başlığı sayısı / toplam başlık oranı kadar küçülme sağlar. 32 sorgu başlığında
2 KV başlığı = 16× (=%93,8 azalma), 4 KV başlığı = 8×. GQA makalesi, ara
grupların MHA kalitesine çok yakın kaldığını, MQA'nın (tek KV başlığı) ise
kapasite kaybettiğini gösterdi. Llama 2/3, Mistral gibi modeller GQA-8'i standart
yaptı; 2025 tarihli "cost-optimal GQA" çalışması uzun bağlamda daha az KV
başlığının bile optimal olabileceğini savunuyor. Bizim için: 50M'de 8 sorgu
başlığına 2 KV başlığı = 4×; 1B'de 32'ye 2 = 16× (%93,8) — tek başına hedefi
tutturur ama kalite bedeli boyuta göre ölçülmeli.

**MLA (Çok başlıklı gizil dikkat, DeepSeek).** Her başlık için ayrı K/V tutmak
yerine tek bir sıkıştırılmış gizil vektör (d_c) saklanır; K ve V ihtiyaç anında
türetilir (matris emilimiyle sorguya da yedirilebilir). DeepSeek-V2, MHA
karşısında ~%93 KV azalması bildirdi; V3'te token başına ~70 KB (karşılaştırma:
Llama-3.1 405B'de ~516 KB). Bizim 1B için d_c=256 + ayrışık RoPE anahtarı 64
olursa token/katman 320 eleman kalır: MHA'nın 4096 elemanına karşı 12,8×
(%92,2). Gücü: paylaşım yapmadan sıkıştırır. Bedeli: en karmaşık tasarım;
tasarım aşamasında bilinçli seçilmezse sonradan eklenmez.

**Kayan pencereli dikkat.** KV yalnızca pencere boyutu (örn. 4096) kadar tutulur;
bellek bağlamdan bağımsız sabitlenir. 128k'da pencere 8192 ise KV %93,8 azalır
ama uzak bilgi pencereden düşer. StreamingLLM bulgusu: ilk birkaç token
"dikkat çanağı" (attention sink) olarak korunursa pencere kayması çökmez;
fakat pencere dışındaki bilgi geri getirilemez (iğne testi burada başarısız olur).
Yerel tutarlılık gereken akış senaryolarında güçlü, uzun mesafe geri çağırma
gereken yerde tek başına yetersizdir.

**Katmanlar arası KV paylaşımı.** KV'nin katman grupları arasında paylaşılması
(YOCO, katman paylaşımı gibi tasarımlar) ek çarpan getirir; literatürde küçük
kalite kaybıyla 2–4× raporlanıyor. Karmaşık ve yeni bir tasarım kararıdır;
ilk sürümlerde yok.

### 3.2 Çıkarım zamanı kararları (sonradan uygulanabilir)

**KV nicemleme.** Cache'i bf16 yerine düşük bit tutmak: FP8 = 2×, INT4 ≈ 4×,
INT2 ≈ 8× (ölçek faktörleriyle etkin ~3–5×). Kritik ayrıntı KIVI çalışmasından:
anahtarlarda kanal bazında aykırı değerler var, değerlerde token bazında;
ikisini de aynı şekilde nicemlerseniz kalite çöker. Doğru eşleştirme
(anahtar kanal-bazlı, değer token-bazlı) ile INT2'de bile kalite korunabiliyor.
Bedel önce uzun bağlam geri çağırmada görünür; perplexity tek başına yetmez,
iğne testiyle ölçülmeli.

**Seçme/budama (eviction).** H2O (ağır vurucular), SnapKV gibi yöntemler
dikkati çok alan token'ları tutup gerisini atar. Pencere yönteminin akıllı
hâlidir; ama atılan bilgi geri gelmez.

Bunlar mimariye sonradan eklenebilir; o yüzden v0.1'de KV cache tasarımının
nicemlemeye uygun arayüzle (ölçek grupları vb.) yazılması yeterli.

### 3.2b TurboQuant (Google Research, 2025/2026)

TurboQuant, KV nicemlemede KIVI'nin halefi sayılabilecek bir yöntemdir: bf16
yerine element başına 3–4 bit ile, ölçülebilir kalite kaybı olmadan ≥6× küçülme
bildiriyor (LongBench ve iğne testlerinde tam puan civarı; Gemma, Mistral ve
Llama-3.1-8B üzerinde). İki bileşeni var:

- **PolarQuant:** Vektör rastgele döndürülür (Hadamard rotasyonu); döndürülmüş
  koordinatlar kutupsal (polar) gösterime çevrilince açılar bilinen, dar bir
  dağılımda toplanır. Böylece klasik blok nicemlemenin her blok için sakladığı
  ölçek/ek yük (~1–2 bit/element) ortadan kalkar — asıl kazanç budur; yoksa
  "3 bit" dediğiniz şey ölçeklerle 5 bit olurdu.
- **QJL (1 bit artık):** İlk aşamanın artığına işaret-biti nicemleme uygulanır;
  bu, dikkat skorundaki yanlılığı giderir. Yani toplam bütçe ~3–4 bit:
  çoğunluğu PolarQuant, 1 biti QJL.

Teorik iddia güçlü: makale, TurboQuant'ın her bit genişliğinde alt sınıra yakın
optimal bozulma oranına ulaştığını kanıtlıyor (küçük sabit çarpan içinde).
Pratik anlamı bizim için: GQA gibi mimari bir çarpanla birleşince çarpımsal
kazanç büyür — örn. 1B'de GQA kv=4 (8×) + TurboQuant 4 bit (4×) = 32×
(19,0 GiB → ~0,6 GiB, %96,9). Dikkat: bu çarpım, rotasyonun başlık boyutu 64'e
uygulanabilirliğine ve bizim küçük modellerde iğne/perplexity ölçümlerimize
bağlıdır; blog sayıları 8B sınıfı modellerden. Yine de nicemleme kolunda
ilk denenecek yöntemlerden biri olmalı; çevrimiçi (streaming) çalıştığı için
KV cache'in token-token yazım düzenine de uygundur.

### 3.3 Birleşim: %90 hedefi nasıl tutar?

Azaltmalar çarpımsaldir. 1B @ 128k (baz: 19,0 GiB, MHA bf16) için örnekler:

| Kombinasyon | Çarpan | KV | Azalma |
| --- | ---: | ---: | ---: |
| GQA kv=2 (tek başına) | 16× | 1,19 GiB | %93,8 |
| GQA kv=4 + FP8 KV | 8×2=16× | 1,19 GiB | %93,8 |
| MLA (d_c=256) + FP8 KV | 12,8×2=25,6× | 0,74 GiB | %96,1 |
| Kayan pencere 8192 @128k | ~16× | 1,19 GiB | %93,8 (uzak bilgi kaybıyla) |

50M için de benzeri tutar: baz 3,25 GiB @128k; GQA kv=2 (4×) + INT4 KV
(~3,5× etkin) ≈ 14× → ~0,23 GiB (%93). Yani hedef, tek bir hileyle değil,
mimari seçim (GQA/MLA) + çıkarım seçimlerinin (nicemleme) bileşimiyle tutturuluyor.

## 4. Tasarım sırasında incelenecek kodlar

Sıfırdan yazarken şu referansları inceleyeceğiz (kopyalamak değil, davranışı
anlamak için):

- **PyTorch** `F.scaled_dot_product_attention` — SDPA çekirdeklerinin is_causal
  ve GQA desteği.
- **nanoGPT** (Karpathy) — eğitsel minimal GPT; our v0.1 iskeleti buna benzer
  saflıkta olacak ama kendi kodumuzla yazılacak.
- **Hugging Face Llama implementasyonu** — GQA + RoPE'un üretim sınıfı hâli;
  KV cache'in nasıl taşındığı.
- **llama.cpp / vLLM belgeleri** — KV cache'in sayfalanması ve nicemlenmiş
  saklama biçimleri (PagedAttention bellek parçalanmasını çözer, boyutu değil;
  karıştırılmamalı).

## 5. Sonuç ve sıralama

1. Transformer v0.1, KV cache'i en baştan "genişletilebilir" bir arayüzle yazılacak:
   KV başlık sayısı config'den gelecek (GQA hazır), nicemleme sonradan takılabilir.
2. v0.2 KV önbelleği yazılırken bellek ölçümü yapılacak: boyut başına KV/token
   tablosu testlerle sabitlenecek.
3. %90 hedefinin hangi bileşimle tutturulacağı, v0.4 (GQA) ve çıkarım
   nicemleme denemelerinin ölçümlerinde kararlaştırılacak. MLA, ancak GQA'nın
   kalite kaybı kabul edilemez çıkarsa gündeme gelecek daha iddialı bir koldur.

## 6. Kaynaklar

1. Ainslie ve ark., *GQA: Training Generalized Multi-Query Transformer Models
   from Multi-Head Checkpoints*, 2023. https://arxiv.org/abs/2305.13245
2. DeepSeek-AI, *DeepSeek-V2: A Strong, Economical, and Efficient
   Mixture-of-Experts Language Model*, 2024 (MLA). https://arxiv.org/abs/2405.04434
3. Liu ve ark., *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache*,
   2024. https://arxiv.org/abs/2402.02750
4. Xiao ve ark., *Efficient Streaming Language Models with Attention Sinks*, 2023.
   https://arxiv.org/abs/2309.17453
5. *Cost-Optimal Grouped-Query Attention for Long-Context Modeling*, 2025.
   https://arxiv.org/abs/2503.09579
6. Zandieh ve ark., *TurboQuant: Online Vector Quantization with Near-optimal
   Distortion Rate*, 2025. https://arxiv.org/abs/2504.19874
   (Google Research blogu: https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/)
7. Han ve ark., *PolarQuant: Quantizing KV Caches with Polar Transformation*,
   2025. https://arxiv.org/abs/2502.02617
8. Proje içi: `research/transformer-nedir.md`, `research/dense-vs-moe.md`.
