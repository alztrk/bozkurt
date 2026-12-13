# Eğitim Belleği ve 128k Bağlamda Hız

**Tarih:** 2026-12-13
**Ayrım:** `research/kv-cache-context-memory.md` çıkarım anındaki KV cache
belleğini ele alıyordu (TurboQuant dahil). Bu not **eğitim** belleğini ve
128k bağlamda eğitim hızını ele alır. İkisi farklı duvarlardır.

## 1. Eğitim belleği nerede bitiyor?

Eğitim anında bellekte dört kalem yaşar:

1. **Ağırlıklar + gradyanlar + optimizer durumu** — parametre başına sabit.
2. **Aktivasyonlar** — geri yayılım için saklanan ara sonuçlar; sıra uzunluğuyla
   ve yığınla büyür, 128k'da en büyük kalem budur.
3. **Logitler** — sözlük boyutu × sıra uzunluğu kadar dev bir matris.
4. **Dikkat ara sonuçları** — naive uygulamada sıra² matris; FlashAttention
   bunu ortadan kaldırır.

### 1.1 Optimizer durumu (parametre başına)

| Seçenek | Durum belleği | Not |
| --- | ---: | --- |
| AdamW (fp32 m+v) | 8 bayt/param | 1B'de 7,5 GiB |
| 8-bit Adam | ~2 bayt/param | 4× küçülme, kalite kaybı küçük raporlanıyor |
| Muon | ~2 bayt/param (tek momentum tamponu) | İkinci moment yok; hızlı yakınsama iddiaları var (Kimi-K2 Muon kullanıyor), gömme/norm gibi skaler parametreler Adam'da kalıyor |

1B için: AdamW durumu 7,5 GiB, 8-bit Adam veya Muon ~1,9 GiB. 500M'de fark
3,75 GiB'ye karşı ~0,94 GiB. Bellek duvarına dayanılan boyutlarda optimizer
seçimi, ağırlığın kendisinden daha çok yer kaplar.

### 1.2 Aktivasyonlar ve gradyan checkpointing

128k, batch=1 için tek bir ara tensör (sıra × d_model, bf16) bile 50M'de
0,12 GiB, 1B'de 0,5 GiB tutar. Katman başına ~10 ara sonuç saklanırsa
checkpointsiz toplam 1B'de ~95 GiB mertebesine çıkar — imkânsız.

**Gradient checkpointing (yeniden hesaplama)** katman sınırlarını saklar,
katman içini geri yayılımda yeniden hesaplar. Bedeli yaklaşık bir ileri
geçişin tekrarıdır (~%30'a varan ek hesap); kazancı aktivasyon belleğini
katman başına tek tensöre indirmektir. 1B @128k'da sınırlar toplamı
~9,5 GiB olur — hâlâ büyük ama A100 sınıfı karta sığar. Seçici checkpointing
(salnızca pahalı kısımları, örn. dikkati yeniden hesaplamak) bellek/hesap
dengesini ayarlamaya yarar.

### 1.3 Logit tuzağı ve parçalı kayıp

Sözlük 16.384 iken logit matrisi batch=1'de bile şöyle büyür:

| Sıra | bf16 logit | fp32 kopya (naive CE) |
| ---: | ---: | ---: |
| 2048 | 0,06 GiB | 0,12 GiB |
| 8192 | 0,25 GiB | 0,50 GiB |
| 32768 | 1,00 GiB | 2,00 GiB |
| 131072 | 4,00 GiB | 8,00 GiB |

128k'da yalnızca logitler + fp32 dönüşümü 12 GiB yer — modelden büyük.
Çözüm: hedefi parçalar hâlinde hesaplayan **chunked/fused cross-entropy**
(logitler hiç tam boyutta oluşmaz) ya da kayıp için yalnızca gerekli
konumların logitini tutmak. Bu, uzun bağlam eğitiminde ilk bakılacak yerdir.

### 1.4 Eğitim hesabı için örnek toplam (128k, batch=1, tahminî)

1B, A100 40 GiB varsayımı: ağırlık+gradyan ~8 GiB (bf16 grad + fp32 ana
ağırlık karma karışımına göre değişir) + AdamW durumu 7,5 GiB + checkpointli
aktivasyon ~10–14 GiB + parçalı CE ~0,5 GiB ≈ 26–30 GiB. Sığar ama nefes
payı azdır; 8-bit Adam/Muon ile ~6 GiB rahatlama olur. 12 GB yerel kartta
1B @128k eğitimi gerçekçi değildir; 50M ile 150M rahat, 300M sınırda.

## 2. 128k'ta hız: asıl sorun dikkatin karesel maliyeti

Eğitim FLOP tahmini: token başına yaklaşık `6N + 12·L·d·T`
(parametre terimi + tam dikkat terimi). Bizim boyutlarda dikkatin payı:

| Boyut | T=2048 | T=131072 (128k) |
| --- | ---: | ---: |
| 50M | %35 | **%97** |
| 150M | %29 | **%96** |
| 300M | %24 | **%95** |
| 500M | %20 | **%94** |
| 750M | %17 | **%93** |
| 1B | %14 | **%91** |

128k'da token başına maliyetin %90'dan fazlası dikkat. Buradan çıkan
strateji üç katmanlıdır:

1. **Müfredat (curriculum):** Uzun bağlamı en sonda, kısa bir aşamada öğret.
   Llama 3, 128k'e uzatmayı toplam tokenın küçük bir yüzdesiyle yapmıştır
   (ana aşama 8k, uzatma aşaması bunun yanında küçük kalır. DeepSeek-V3:
   4k → 32k → 128k iki aşama, tokens/adım sabit tutulur.
2. **Seyrek dikkatle eğitim:** Kayan pencere (örn. 4096) dikkat maliyetini
   `T/W` oranında böler (128k/4k = 32×). Katmanlar arası bilgi aktarımı
   pencere × katman ile büyür (bizde 13–25 katman ile 4k pencere bile
   kuramsal olarak 50k+ erişim menzili verir). Hibrit desen (çoğu katman
   yerel, seçili katmanlar genel) uzak erişimi korurken maliyeti düşük tutar.
   Bedeli: uzak geri çağırma pencere desenine bağlıdır; iğne testiyle ölçülür.
3. **Paketleme + doküman maskesi (varlen):** 128k'lık bir sırayı tek uzun
   dokümanla doldurmak yerine, kısa dokümanları blok-köşegen dikkatle
   paketlemek hesap maliyetini doküman uzunluklarının kareleri toplamına
   indirir ve padding israfını kaldırır. Ama dikkat: bu, uzun mesafe
   ilişkisini öğretmez — gerçek uzun dokümanlar da karışıma girmeli.

Çok GPU'lu ortamda sequence/ring parallelism de vardır; tek GPU'lu
Colab/yerel düzende uygulanabilir değildir, sonraki aşamaya not edilir.

## 3. Bizim sürüm planına yansıması

- **v0.3'e** eklenecekler: FlashAttention/SDPA arka ucu seçimi (zaten planda),
  gradient checkpointing anahtarı, parçalı cross-entropy. Bunlar mimariye
  dokunmadan eğitim tarafında açılır kapanır olmalı.
- **v0.5 (bağlam uzatma):** kademeli müfredat (2048 → 8192 → 32k → 128k),
  her kademede tokens/adım sabit. Kayan pencereli/hibrit desen, 32k+
  kademelerinde hız için zorunlu aday; önce 50M'de ölçülecek.
- **Ölçüm protokolü:** 50M'de T = 2048 / 8192 / 32768 için tokens/sn ve
  tepe VRAM tablosu; checkpointing açık/kapalı ve pencere açık/kapalı
  kırılımlarıyla. Bu tablo makalenin eğitim maliyeti bölümünün verisi olacak.
- **Optimizer:** AdamW ile başlanacak; bellek duvarına dayanıldığında
  8-bit Adam ve Muon aynı düzende karşılaştırılacak (durum belleği + kayıp).

## 3b. Ölçümler (2026-12-13)

Yerel RTX 3060 (Windows, SDPA math yolu): seq2048/batch8 26,6K token/sn,
tepe 8,5 GiB. Windows'ta `torch.compile` Triton eksikliğinden çalışmıyor
(v1'deki durumla aynı); bu ortamda compile kazancı ölçülemez.

Colab L4 (Linux, SDPA flash/mem-efficient çekirdekleri):

| Ayar | Token/sn | Tepe GiB |
| --- | ---: | ---: |
| seq2048 b8, derlemesiz | 39.053 | 8,7 |
| seq2048 b8, compile | 64.148 | 6,7 |
| seq1024 b8, derlemesiz | 47.115 | 4,8 |
| seq1024 b16, compile | 68.026 | 6,7 |

Compile tek başına +%64 hız ve daha az bellek verdi. T4 (Turing) bf16
desteklemediği için aynı ayarlarda OOM verdi — ücretsiz katman eğitim
ölçeği için yetersizdir; L4/A100 sınıfı gerekir. Tokenizer encode
paralelleştirmesi (16 işçi) 79,8 sn → 7,6 sn (10,5×) iyileşme sağladı.

**100K token/sn hedefi değerlendirmesi (L4, 50M):** Ayrı süreçte ölçülen
en iyi ayarlar: seq1024/b12 compile 70,2K, seq2048/b8 compile 65,3K token/sn.
Teorik hesap: seq2048'de token başına ~464M FLOP (6N + dikkat terimi) ile
100K token/sn ≈ 46 TFLOPS sürekli üretim ister — L4'ün yoğun bf16 tavanının
(mütevazı tahminle ~60 TFLOPS) ~%77'si verimlilik demektir, gerçekçi değildir.
seq1024'te ~382M FLOP/token → 100K ≈ 38 TFLOPS (%63) — yine çok iddialı.
Profil (seq1024/b16 compile): GEMM'ler baskın (%39 aten::mm + altında
bf16 GEMM çekirdekleri), flash-attention geri yayılımı ~%9, CE'nin float
kopyaları (`copy_`) ~%7. Kalan kaldıraçlar: LM-head'i parçalı hesaplayıp
logit materializasyonunu kaldırmak (fused/chunked CE + hidden üzerinden
kayıp), daha uzun ısınmayla `max-autotune` çekirdek seçimi. Bunlarla
~75–80K bandı gerçekçi hedeftir; 100K, A100 sınıfı kartta veya daha kısa
bağlam müfredatı fazlarında (örn. 512 token) denenebilir. Decode
(üretim) verimi batch'li çıkarımda ayrıca ve daha yüksek olur — hedef
eğitim adımıyla çıkarım akışı karıştırılmamalıdır.

**Chunked LM-head deneyi (negatif sonuç):** Hidden üzerinden parçalı
LM-head+CE uygulandı ve L4'te ölçüldü: seq1024/b12 71,6K → 46,5K,
seq2048/b8 63,3K → 41,7K token/sn (belirgin yavaşlama). Sebep:
`hidden_states()` derlenmiş forward'ı baypas edip gövdeyi eager çalıştırıyor
ve parça döngüsü ek çekirdek başlatma getiriyor. Doğru yol, derlenmiş
grafın içinde kalan Liger/Cut-CE benzeri fused kernel'dir; naif Python
chunking'i kazandırmıyor. Eğitim yolu bu yüzden tam-logit + chunked CE'ye
geri alındı (`hidden_states` ve chunked-from-hidden yardımcıları deney
amacıyla korundu).

## 4. Kaynaklar

1. Dao ve ark., *FlashAttention: Fast and Memory-Efficient Exact Attention
   with IO-Awareness*, 2022. https://arxiv.org/abs/2205.14135
2. Chen ve ark., *Training Deep Nets with Sublinear Memory* (gradient
   checkpointing), 2016. https://arxiv.org/abs/1604.06174
3. Keller Jordan ve ark., *Muon* (optimizer). https://github.com/KellerJordan/Muon
   ve PyTorch blogu: *Using Muon Optimizer with DeepSpeed*.
4. Beltagy ve ark., *Longformer* (kayan pencere + genel dikkat), 2020.
   https://arxiv.org/abs/2004.05150
5. SWAT — *Sliding Window Attention Training for Efficient Large Language
   Models*, 2025. https://arxiv.org/abs/2502.18845
6. Proje içi: `research/kv-cache-context-memory.md`,
   `research/turboquant-improvements.md`, `docs/proje.md`.
