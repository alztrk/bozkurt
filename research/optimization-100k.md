# 100K Token/sn Hedefi: Web Araştırması ve Kaldıraç Sıralaması

**Tarih:** 2026-12-13
**Hedef:** 50M modelde L4'te ~100K token/sn eğitim hızı.
**Mevcut en iyi (ölçüldü):** seq1024/b12 compile 71,6K; seq2048/b8 compile 63,3K
(bkz. `research/training-memory-128k.md` §3b).

## 1. Kaldıraçlar (literatür + bizim profilimiz)

### 1.1 FP8 eğitim (TorchAO) — en büyük potansiyel

L4 (Ada Lovelace) FP8 E4M3 tensor çekirdeklerine sahiptir; FP8 GEMM'leri
bf16'nın yaklaşık iki katı kuramsal hıza çıkar. TorchAO'nun rowwise/tensorwise
FP8 tarifleri, PyTorch ile bileşik çalışır ve büyük ölçeklerde 1,25–1,5×
uçtan uca hızlanma bildiriliyor (ölçülen fayda model boyutuyla büyür).

Bizim durum: Profil GEMM baskındı (aten::mm ~%39 + bf16 GEMM çekirdekleri).
50M gibi küçük modelde nicemleme çekirdeklerinin sabit maliyeti kazancı
yiyebilir; yine de denemeye değer en büyük kaldıraç budur. Riskler: FP8
ölçek yönetimi (rowwise dinamik ölçek iyidir), gömme/LM-head'in bf16'da
kalması gerekir, küçük gradyanlar için hata birikimi. Deney sırası: önce
yalnız FFN matrislerinde FP8, kayıp eğrisi bf16 ile aynı bütçede karşılaştırılır.

### 1.2 Fused linear + cross-entropy (Liger / Cut Cross Entropy)

Liger'ın fused-linear-ce'si ve Apple'ın Cut Cross Entropy'si logit
materializasyonunu kaldırır: LM-head GEMM'i parçalar hâlinde hesaplanır,
CE aynı çekirdekte birleşir; logit gradyanı da yazılmaz. Bildirilen kazançlar
büyük sözlüklerde belirgin (bizim 16K sözlükte pay daha küçük): logit yazma
+ float kopya + logsoftmax geri yayılımı bizim profilde toplamda ~%12'yi
buluyordu. Naif Python chunking'i denedik ve yavaşladı (bkz. training-memory
§3b) — doğru yol bu çekirdeklerin derlenmiş grafa girmesidir.
Liger kurulumu Linux'ta kolaydır, Colab'da denenebilir.

### 1.3 Doğrudan FlashAttention

SDPA, L4'te zaten flash backend kullanıyor (profillde
`_scaled_dot_product_flash_attention_backward` görüldü). Doğrudan
`flash_attn` paketi kazancı sınırlıdır; asıl fark compile'ın çekirdek
seçiminde. Öncelik düşük.

### 1.4 CUDA graphs / max-autotune

İkisi de ölçtük: max-autotune ve reduce-overhead, varsayılan compile'dan
hızlı çıkmadı (52–65K bandında kaldılar). Grafikler daha çok küçük
batch'li çıkarımda iş yapar.

### 1.5 Müfredat ile hız

Token başına maliyet bağlamla büyür (dikkat terimi). seq1024'te 71,6K,
seq2048'de 63,3K ölçtük; 512'de daha yüksek beklenir. Kısa bağlamda uzun
eğitim + sonda uzatma (zaten planımızdaki v0.5 kademeleri) ortalamada
100K bandına yaklaşmanın tek "ucuz" yoludur — ama bu, hedefi tanım
değiştirerek tutturmaktır, dürüstçe raporlanmalıdır.

## 1b. İlk FP8 Ölçümü (2026-12-13, Colab L4)

TorchAO rowwise FP8 (yalnız `nn.Linear`lar; gömme/LM-head bf16), seq1024/b12:

| Ayar | Token/sn | Final kayıp (30 adım, sabit batch) |
| --- | ---: | ---: |
| bf16, compile yok | 44.502 | 4,44 |
| bf16, compile | 72.610 | 4,28 |
| fp8, compile yok | 20.555 | 4,24 |
| fp8, compile | 79.214 | **NaN** |

Tanı koşusu: FP8 eager kayıpları adım adım sağlıklı azalıyor (9,80 → 8,68);
FP8+compile 2. adımda NaN'e düşüyor. Muhtemel neden: dinamik ölçek
tamponlarının derlenmiş graf altında yerinde güncellenmesi. Sonraki
deneme eksenleri: Float8LinearConfig varyantları (önceden hesaplanmış
çıktı vb.), derleme sırası, ya da manuel `scaled_mm` autocast yolu.
FP8 bu hâliyle kullanılabilir değildir; bf16+compile (72,6K) mevcut en iyi hâldir.

## 1c. A100 Ölçümü (2026-12-13, Colab A100-SXM4-40GB)

A100 tahsisi bu sefer başarılı oldu (önceki 503'ler geçici kapasite sorunuymuş):

| Ayar | Token/sn | Tepe bellek |
| --- | ---: | ---: |
| seq1024/b12 eager logits | 154.134 | 6,83 GiB |
| seq1024/b12 eager Liger | 162.441 | 5,22 GiB |
| seq1024/b12 compiled+Liger | 309.793 | 3,62 GiB |
| seq2048/b8 compiled+Liger | 297.703 | 4,51 GiB |
| seq2048/b16 compiled+Liger | 339.549 | 8,29 GiB |
| seq2048/b32 compiled+Liger | 363.421 | 15,85 GiB |
| seq1024/b32 compiled+Liger | 376.047 | 8,28 GiB |

100K tok/sn hedefi A100'de katbekat aşılıyor; 50M tam koşusu
(1,093 milyar görülen token) seq2048/b32'de kuramsal ~50 dakika,
eval/checkpoint payıyla gerçekte ~1 saat beklenir. L4'e kıyasla ~4-5× hız.

**Pilot koşu (2026-12-13, A100):** 50M, seq2048/b32, compile+Liger, LR 3e-4
(2000 adım cosine), gerçek 50M alt kümesi (131M token işlendi):
kayıp 50. adımda 8,15 → 2000. adımda 3,57 (validation 3,553, grad norm
0,68–0,76 sağlıklı), sürdürülebilir hız **350,5K tok/sn**, tepe VRAM
15,85 GiB. Tam koşu tahmini: 1,093 milyar token ≈ 52 dakika eğitim +
eval/checkpoint payı. Örnek üretimde TR cümle yapısı belirginleşmiş
(tekrar döngüleri var; 131M token / ~2,6 tok/parametre için beklenen).

## 2. Sıralı deney planı

1. **Fused CE (Liger) denemesi, Colab L4:** `liger-kernel` kur, chunked
   head olmadan fused-linear-ce ile aynı ayarları koş (seq1024/b12,
   seq2048/b8 compile). Beklenti: +%5–15.
2. **FP8 denemesi, Colab L4:** TorchAO rowwise FP8 yalnız Linear
   matmul'lerinde; aynı ayarlar + kayıp eğrisi karşılaştırması (500 adım).
   Beklenti: +%20–50 (GEMM payına göre), risk: kayıp sapması.
3. **Karışık müfredat ölçümü:** seq512/b16 compile hızı (hedef tanımı için referans).
4. Sonuçlar `training-memory-128k.md` ölçüm tablosuna işlenir; kazanç
   sağlamayan kaldıraçlar elenir.

## 3. Kaynaklar

1. TorchAO FP8 eğitimi ve hızlanma iddiaları (figshare/PyTorch blogları, 2024–2025):
   tensorwise/rowwise tarifler, 405B ölçeğinde 1,5×'e varan kazançlar.
2. Liger Kernel (arXiv:2410.10989): fused CE ~3× bellek, genel ~%20 verim.
3. Apple, *Cut Cross Entropy* (arXiv:2411.09009): logitleri materialize etmeden CE.
4. PyTorch CUDA graphs pratikleri (res overhead kazancı küçük batch'lerde).
5. Proje içi ölçümler: `research/training-memory-128k.md` §3b.
