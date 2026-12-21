# GPU Eğitim Performansı - Ölçüm Günlüğü

Donanım: RTX 3060 12GB, Ryzen 7 5700X, 48GB RAM. Yazılım: torch 2.11.0+cu128,
Windows, Triton yok, nsys/ncu yok (torch profiler kullanıldı).

## Metodoloji

- Her koşu sıralı (eşzamanlı GPU işi yok), 200-300 adım, `--log-interval 50`.
- İlk interval ısınma olarak atılır; kalan aralıkların medyanı raporlanır.
- 40 adımlık koşular güvenilmez: batch 8 için 28.406 tok/s verdi, 200 adımda
  aynı ayar ~25.600 tok/s. Isınma + termal sürüklenme kısa koşuyu şişiriyor.
  Kısa koşu sonuçları geri çekildi.

## Doğrulanmış başlangıç noktası (düzeltilmiş)

| Ayar | tok/s (medyan, 200+ adım) | VRAM |
|---|---|---|
| 50m, batch 8, seq 512, BF16 | ~25.600 | 2,99 GiB |
| 50m, batch 32, seq 512, BF16 | ~24.500 | 8,01 GiB |
| 150m, batch 8, seq 512, BF16 | 11.009 | 5,94 GiB |

Batch 8 vs 32 farkı gürültü içinde; batch 32 belirgin üstünlük vermiyor,
8 GiB VRAM harcıyor. MFU düzeltmesi: 25.600 tok/s -> 7,7 TFLOPS -> **%14,9**
(tepe varsayımı 51,8 TFLOPS). Önceki %16,5, şişmiş 28.406 değerine dayanıyordu.

## Uygulanan optimizasyonlar (ölçüldü)

| Değişiklik | 50m tok/s | Kazanç | VRAM |
|---|---|---|---|
| Temel | ~25.600 | - | 2,99 GiB |
| `--fused-rms-norm` | ~29.400 | ~+15% | ~2,99 GiB |
| `--fused-rms-norm --rope-cache` | **32.071** | **~+25%** | 2,99 GiB |

150m: temel 11.009 -> fused+rope-cache **12.480** tok/s (+%13), VRAM
5,94 -> 5,28 GiB. Fused RMSNorm iki dönüşümlü çiftte de daha hızlıydı
(termal etkiye karşı dönüşümlü ölçüm).

## Profil (50m, batch 8, 10 adım, torch profiler)

Self CUDA toplam 1,579 s (10 adım). Dağılım (CPU op toplamları):
`aten::mm` %38,4, `aten::mul` %14,8, `aten::copy_` %10,0, `aten::add_` %6,1,
mem-efficient attention backward %5,5, AdamW %4,8, `aten::cat` %3,9.
Adım başına ~900+ küçük kernel launch (4580 mul, 3420 copy, 1320 add,
1050 cat / 10 adım). Batch 32'de token başına CUDA süresi aynı (38,6 vs
38,5 ns) - düşük MFU'nun nedeni matmul dışı küçük kernel yükü.

## Başarısız / kullanılamayan yaklaşımlar (belgelendi)

- `torch.compile` / Inductor: **TritonMissing** (Windows'ta Triton yok).
- `--fused-ce`: liger-kernel gerekli, Linux/Colab'a özgü.
- `--precision fp16`: desteklenmiyor (yalnız bf16/fp32); Ampere'de BF16 ve
  FP16 tensor verimi zaten eşit.

## Ek ölçümler (Aşama 2)

| Deney | Sonuç | Yorum |
|---|---|---|
| CUDA Graphs (fwd+bwd+AdamW, capturable) | 150,26 -> 146,46 ms/adım, **1,03x** | Launch overhead asenkron örtüşüyor; darboğaz GPU'daki küçük kernel'lerin kendisi. Graf tek başına çözüm değil. |
| SDPA flash vs mem-efficient | 34.094 vs 34.180 tok/s | Fark gürültü; varsayılan mem-efficient zaten optimal. |
| seq 512 (batch 8, fused+rope) | ~34.100 tok/s, 2,99 GiB | En hızlı. |
| seq 1024 | 30.725 tok/s, 4,10 GiB | -%10 |
| seq 2048 | 23.177 tok/s, 6,79 GiB | -%32; uzun bağlam eğitimi maliyeti |

Gerçek attention backend'i (flash vs mem-efficient) değiştirmek kazanç vermiyor;
kalan kazanç alanı elementwise/copy kernel'lerinin birleştirilmesi (native CUDA)
ve daha büyük matmul'ler. Bu, PyTorch seviyesinde yapılabileceklerin sınırına
yakın olduğumuzu gösteriyor.

## Native CUDA (Ajan 1) - ilk sonuc

`native/cuda/fused_rmsnorm/` (izole, mevcut kod degismedi). CUDA 13.2 nvcc +
torch cu128 + MSVC 14.51 ile SM86'ya derlendi ve calisti. Ortaya cikan gercek
hatalar ve cozumleri: `/Zc:preprocessor` (MSVC), Windows basliklarinin `small`
makrosu -> CUDA basliklarindan once `#undef small/min/max`, `.cu` dosyasi torch
basligindan arindirildi.

Olcum (B=8, S=512, N=512, 50 warmup + 200 iter, CUDA event):
| dtype | yol | eager ms | fused ms | hizlanma |
|---|---|---|---|---|
| fp32 | forward | 0,5235 | 0,2208 | 2,37x |
| fp32 | fwd+bwd | 1,8598 | 0,4654 | **4,00x** |
| bf16 | forward | 0,2511 | 0,1325 | 1,89x |
| bf16 | fwd+bwd | 0,9593 | 0,3358 | **2,86x** |

Dogruluk fp32: dx 1,4e-06, dw 1,1e-04. bf16 farki cikis yuvarlamasindan
(goreli ~3,9e-03, ortalama 8,4e-04). Bu mikrobenchmark; uctan uca egitim
kazanci olarak sunulmuyor - entegrasyon ve A/B egitim olcumu henuz yapilmadi.

## Native fused residual+RMSNorm entegrasyonu ve A/B (Ajan 2)

`RMSNorm.forward_residual` (norm.py) residual toplama ile normu tek geçişte
birleştirir; `TransformerBlock` (block.py) bunu dikkat çıkışı + FFN ön-normu
sınırında kullanır (sandwich-norm açıkken sıra korunur, füzyon uygulanmaz).
Yol `BOZKURT_FUSED_RMSNORM` ile seçilir: `torch` (varsayılan, mevcut en hızlı
`F.rms_norm` yolu), `native` veya `auto`. Kernel yüklenemez/derlenemezse bir kez
uyarı verilip `torch` yoluna dönülür (CPU'da native hiç denenmez).

Doğruluk (eager fp32 birikimli referansa karşı, 6 şekil: batch 1/8/16, seq
256/512/1024, N 512/768; B=8, S=512, N=512 satırı):

| dtype | yol | y | dx | dres | dw |
|---|---|---|---|---|---|
| fp32 | norm | 4,8e-07 | 9,5e-07 | - | 9,2e-05 |
| fp32 | residual | 7,2e-07 | 9,5e-07 | 9,5e-07 | 6,1e-05 |
| bf16 | norm | 7,8e-03 | 1,6e-02 | - | 8,4e-05 |
| bf16 | residual | 3,1e-02 | 3,1e-02 | 3,1e-02 | 3,5e-01 |

Tüm şekillerde fp32 farklar <= ~4e-04 (dw), bf16'da y/dx 1,6e-02-3,1e-02
(ağırlığın bf16'ya yuvarlanması + bf16 çıktı) ve dw büyük şekillerde 0,8'e
ulaşır (satır sayısıyla biriken bf16 farkı); r çıktısı fp32 birikimden
yuvarlandığı için birebir aynı. Blok düzeyinde fp32 ileri/geri farkı
4,8e-07 (logit) ve en büyük gradyan farkı 6e-10.

A/B eğitim (batch 8, seq 512, bf16, aynı seed, ABBA sırası, 300 adım; ilk
50 adım ısınma atıldı, 250 ölçüm adımı; `--fused-rms-norm --rope-cache` her iki
kolda, eşzamanlı başka GPU işi yok):

| boyut | yol | koşu medyanları (tok/s) | havuz medyanı | oran | VRAM | son loss |
|---|---|---|---|---|---|---|
| 50m | torch (A) | 30.193 / 34.057 | 33.416 | - | 2,68 GiB | 7,360 |
| 50m | native (B) | 33.607 / 33.651 | 33.624 | 1,006x | 2,78 GiB | 7,381 |
| 150m | torch (A) | 14.232 / 13.835 | 14.197 | - | 5,27 GiB | 7,474 |
| 150m | native (B) | 14.056 / 13.953 | 14.018 | 0,987x | 5,50 GiB | 7,403 |

50m'de fark gürültü içinde (1,006x); 150m'de native %1,3 daha yavaş. VRAM
native'de +0,10 GiB (50m) / +0,23 GiB (150m): geri yayılım için fp32 `rr`
tamponu ve taşınan residual'ın kopyası. Loss farkları (2e-2 / 7e-2) bf16
sayısal gürültüsüdür, kalite farkı olarak yorumlanamaz. Sonuç: bu şekillerde
kernel uçtan uca kazanç sağlamıyor; bu yüzden varsayılan `torch` yolunda kaldı.

## Native CUDA Engine - SwiGLU (olculdu)

`native/cuda/engine` (ortak C ABI + workspace + stream). GPU kosusu yapildi:
- Dogruluk (eager referansa karsi, 32M eleman): fp32 max hata 9,5e-07;
  fp16 3,9e-03; bf16 3,1e-02 (depolama yuvarlamasi).
- Hiz (200 iter, 8192x4096):

| dtype | yol | eager ms | fused ms | hizlanma | bant genisligi |
|---|---|---|---|---|---|
| fp32 | forward | 2,0916 | 1,2475 | 1,68x | ~323 GB/s |
| fp32 | fwd+bwd | 8,3168 | 2,0903 | **3,98x** | - |
| bf16 | forward | 1,0452 | 0,6245 | 1,67x | ~645 GB/s |
| bf16 | fwd+bwd | 8,9885 | 1,0443 | **8,61x** | - |

Mikrobenchmark kazanci uctan uca egitim kazanci DEGILDIR; RMSNorm orneginde
mikro 2,86x'e ragmen uctan uca fark ~0 cikti. SwiGLU'nun uctan uca etkisi
henuz olculmedi.

## Blok duzeyi profil (50m/150m, fwd/bwd ayrimi, Amdahl)

`scripts/block_profile.py`: torch.profiler (CPU+CUDA, `record_shapes`), en hizli
mevcut ayar (native veri motoru, fused RMSNorm, RoPE cache, bf16 autocast, fused
AdamW, batch 8, seq 512), 20 isinma + 10 profil adimi, eszamanli GPU isi yok.
Cekirdekler baslatan CPU op'una gore gruplanir: fwd'te `record_function` bolgeleri,
bwd'de `fwdbwd` akis olaylari (geri dugumu ileri op'un grubunu miras alir),
optimizer'da bolge. Degerler adim basina ortalama self-CUDA (ms); pay toplam
cekirdek suresine gore; Amdahl = 1/(1-s).

### 50m - cekirdek toplami 121,7 ms/adim (fwd %28,3 / bwd %64,6 / optim %5,4)

| Islem grubu | fwd | bwd | optim | diger | toplam | pay | Amdahl |
|---|---|---|---|---|---|---|---|
| QKV projection | 3,8 | 13,9 | 0,0 | 0,0 | 17,6 | %14,5 | 1,17x |
| Attention cekirdegi | 1,9 | 9,2 | 0,0 | 0,0 | 11,0 | %9,1 | 1,10x |
| RoPE | 5,9 | 5,2 | 0,0 | 0,0 | 11,1 | %9,2 | 1,10x |
| Output projection | 1,4 | 2,9 | 0,0 | 0,0 | 4,3 | %3,5 | 1,04x |
| RMSNorm | 1,0 | 3,5 | 0,0 | 0,0 | 4,5 | %3,7 | 1,04x |
| Residual | 1,0 | 0,0 | 0,0 | 0,0 | 1,0 | %0,8 | 1,01x |
| Gate/Up projection | 6,9 | 13,9 | 0,0 | 0,0 | 20,8 | %17,1 | 1,21x |
| SwiGLU | 2,7 | 6,7 | 0,0 | 0,0 | 9,4 | %7,7 | 1,08x |
| Down projection | 3,7 | 7,2 | 0,0 | 0,0 | 10,9 | %8,9 | 1,10x |
| Embedding | 0,0 | 0,2 | 0,0 | 0,0 | 0,2 | %0,2 | 1,00x |
| Logits projection | 3,1 | 5,6 | 0,0 | 0,0 | 8,7 | %7,2 | 1,08x |
| Cross entropy | 3,3 | 10,4 | 0,0 | 0,0 | 13,7 | %11,2 | 1,13x |
| Optimizer (+grad clip) | 0,0 | 0,0 | 7,1 | 0,0 | 7,1 | %5,8 | 1,06x |
| Grad accumulation | 0,0 | 1,2 | 0,0 | 0,0 | 1,2 | %1,0 | 1,01x |
| Alloc/copy/dtype | 0,0 | 0,0 | 0,0 | 0,0 | 0,1 | %0,1 | 1,00x |

### 150m - cekirdek toplami 436,9 ms/adim (fwd %28,9 / bwd %64,0 / optim %7,0)

| Islem grubu | fwd | bwd | optim | diger | toplam | pay | Amdahl |
|---|---|---|---|---|---|---|---|
| QKV projection | 18,9 | 53,8 | 0,0 | 0,0 | 72,7 | %16,6 | 1,20x |
| Attention cekirdegi | 4,1 | 29,8 | 0,0 | 0,0 | 33,9 | %7,8 | 1,08x |
| RoPE | 16,1 | 14,3 | 0,0 | 0,0 | 30,4 | %7,0 | 1,07x |
| Output projection | 6,8 | 12,1 | 0,0 | 0,0 | 18,9 | %4,3 | 1,05x |
| RMSNorm | 2,2 | 10,3 | 0,0 | 0,0 | 12,5 | %2,9 | 1,03x |
| Residual | 4,1 | 0,0 | 0,0 | 0,0 | 4,1 | %0,9 | 1,01x |
| Gate/Up projection | 33,0 | 69,5 | 0,0 | 0,0 | 102,5 | %23,5 | 1,31x |
| SwiGLU | 8,8 | 21,0 | 0,0 | 0,0 | 29,8 | %6,8 | 1,07x |
| Down projection | 19,2 | 35,5 | 0,0 | 0,0 | 54,7 | %12,5 | 1,14x |
| Embedding | 0,0 | 0,2 | 0,0 | 0,0 | 0,3 | %0,1 | 1,00x |
| Logits projection | 7,4 | 13,1 | 0,0 | 0,0 | 20,5 | %4,7 | 1,05x |
| Cross entropy | 5,9 | 16,5 | 0,0 | 0,0 | 22,3 | %5,1 | 1,05x |
| Optimizer (+grad clip) | 0,0 | 0,0 | 30,3 | 0,0 | 30,3 | %6,9 | 1,07x |
| Grad accumulation | 0,0 | 3,9 | 0,0 | 0,0 | 3,9 | %0,9 | 1,01x |
| Alloc/copy/dtype | 0,1 | 0,1 | 0,0 | 0,0 | 0,2 | %0,0 | 1,00x |

### Amdahl oncelik sirasi (pay -> ust sinir)
- 50m: Gate/Up projection 1,21x > QKV projection 1,17x > Cross entropy 1,13x > RoPE 1,10x > Attention cekirdegi 1,10x > Down projection 1,10x
- 150m: Gate/Up projection 1,31x > QKV projection 1,20x > Down projection 1,14x > Attention cekirdegi 1,08x > RoPE 1,07x > Optimizer (+grad clip) 1,07x
- LM head + cross entropy birlikte: 50m %18,4 -> 1,23x; 150m %9,8 -> 1,11x
- Attention + RoPE birlikte: 50m %18,2 -> 1,22x; 150m %14,7 -> 1,17x
- Tum projeksiyon GEMM'leri (qkv+out+gate/up+down): 50m %44,1 -> 1,79x; 150m %56,9 -> 2,32x (olcekle projeksiyon payi buyuyor).

### GPU bos zamani (cekirdek toplami != duvar zamani)
- 50m: GPU adim araligi 125,5 ms, mesgul 122,0 ms, bos 3,7 ms (%3,0); CPU tarafi enqueue 56,3 ms/adim, veri bekleme 0,1 ms.
- 150m: aralik 460,9 ms, mesgul 434,9 ms, bos 26,7 ms (%5,8); enqueue 92,0 ms, veri bekleme 0,1 ms.
- Bos zamani kapatmanin Amdahl siniri: 50m 1,03x, 150m 1,06x. CPU enqueue GPU mesgulden
  kucuk oldugu icin adimlar GPU'ya bagli; bosluklar kisa launch/kuyruk araliklari.

### Olcumun sinirlari
- Tek GPU, tek kosu; paylar tutarli ama mutlak ms degerleri profiler ek yuku tasir
  ve eszamanli GPU yukune duyarlidir (ayni ayarla iki kosu arasinda ~1,7x fark goruldu;
  nihai kosular bos GPU'da, masaustu uygulamalari disinda eszamanli is yokken alindi).
- Kernel toplami ile duvar zamani ayridir: tek akista cekirdek toplami ~ mesgul
  (union); adim araligi (span) - mesgul = bos/bekleme. Fark CPU kuyrugu ve launch
  araliklaridir; pencere sinirlarinda cekirdekler komsu adima tasabildigi icin
  toplam ile span birebir kapanmaz.
- Atif: fwd modul bolgelerinden, bwd akis olaylarindan gelir; gorunum op.'larina
  baglanan akislar sekil kuraliyla cozulur. Checkpoint'li CE'nin bwd yeniden hesabi
  CE grubuna sayilir. 'Diger' 50m ve 150m'de %0,0 (tum cekirdekler atfedildi);
  atif hatalari buyuk ihtimalle kucuk gruplar arasinda kalir.
- Veri: v7 korpusundan 128 shard alt kumesi (ayni sozluk/fingerprint); tam tarama
  33 GB'in dogrulama okumasini gerektirir ve profil icin gereksizdir.

## CE ve RoPE A/B (olculdu)

- `--chunked-head` (hidden uzerinden parcali LM head + CE, tam logits yok):
  50m, 200 adim, ABBA - tam logits 35.369/35.358 vs chunked 34.870/34.865 tok/s
  (~%1,4 YAVAS), VRAM 2,68 -> 2,55 GiB. Hiz kazanci yok; varsayilan yapilmadi.
- Loss farki incelemesi: chunked CE tek adimda tam logits CE ile esdeger
  (fp32 |dloss| 9,5e-07, bf16 loss birebir; agirlik gradyaninda yalniz birikim
  sirasi farki 3e-05). 200 adimlik A/B'de adim 50'de dort kosu da ayni
  (8,3067-8,3072); fark sonradan ~0,01'e aciliyor ve ayni yapilandirmanin iki
  tekrari arasindaki farkla ayni mertebede -> bf16 matmul non-determinizmi +
  yorunge sapmasi, CE yolunun semantik hatasi degil.
- RoPE bos-`cat` kaldirma (rope_dim == head_dim): 34.965 vs 35.363 tok/s
  (gurultu icinde, kazanc yok). Kod temizligi olarak kaldi; 208 test gecti.

## Sonraki deneyler

1. CUDA Graphs (adım başına yüzlerce launch'ı tek grafa indirmek en büyük kaldıraç).
2. Attention backend karşılaştırması (flash vs mem-efficient; SDPA seçimi).
3. Seq uzunluğu taraması (512/1024/2048) ve gradient accumulation.
4. Kernel birleştirme (RoPE, residual, mask, cat azaltma) ve persistent buffer'lar.
5. 150m ölçeğinde batch/seq taraması; 85K/35K hedeflerine karşı ölçülmüş mesafe.

## GEMM roofline (ölçüldü: 50m/150m, b8 s512, fwd+bwd)

`scripts/gemm_roofline.py`: en iyi mevcut ayarla gerçek eğitim adımı (native veri,
fused RMSNorm, RoPE cache, bf16 autocast, varsayılan MHA yolu) torch.profiler
(`record_shapes=True`) ile iki kez koşulur: yalnız ileri ve tam adım. mm çekirdek
süreleri şekle göre toplanır; geri yayılım = tam - ileri. FLOP = 2·M·N·K.
ncu/donanım sayacı YOK: bu bir roofline TAHMİNİDİR, yalnız süre + FLOP muhasebesi.

**Tepe varsayımı: 51,8 TFLOPS BF16 tensor** (28 SM × 1024 FLOP/çevrim × 1,81 GHz).
Resmî spec değil, varsayım; ölçülen tepe değil. Tabloda adet = adım başına
çekirdek sayısı (katman sayısı), T = batch×seq = 4096. dgrad = (T, N, K),
wgrad = (N, T, K) (fwd şekli M×K×N'ye göre). "İzole", aynı şeklin tek başına
bf16 matmul'ü (medyan); adım içi/izole oranı 1'e yakınsa şekil kendi tavanında.

### 50m (d=512, 13 katman, ffn=1408)

| GEMM | faz | M | K | N | adet | ms | TFLOP/s | tepe % | izole TFLOP/s |
|---|---|---|---|---|---|---|---|---|---|
| qkv_proj | fwd | 4096 | 512 | 1536 | 13 | 3,59 | 23,3 | 45,0 | 21,7 |
| qkv_proj | dgrad | 4096 | 1536 | 512 | 13 | 3,80 | 22,0 | 42,5 | 21,6 |
| qkv_proj | wgrad | 1536 | 4096 | 512 | 13 | 3,92 | 21,4 | 41,3 | 21,8 |
| out_proj | fwd | 4096 | 512 | 512 | 13 | 1,27 | 22,1 | 42,6 | 22,8 |
| out_proj | dgrad | 4096 | 512 | 512 | 13 | 1,80 | 15,5 | 29,9 | 22,8 |
| out_proj | wgrad | 512 | 4096 | 512 | 13 | 1,38 | 20,3 | 39,1 | 19,1 |
| gate_up | fwd | 4096 | 512 | 2816 | 13 | 6,64 | 23,1 | 44,6 | 23,7 |
| gate_up | dgrad | 4096 | 2816 | 512 | 13 | 6,78 | 22,6 | 43,7 | 24,1 |
| gate_up | wgrad | 2816 | 4096 | 512 | 13 | 6,52 | 23,6 | 45,5 | 25,4 |
| down | fwd | 4096 | 1408 | 512 | 13 | 3,61 | 21,3 | 41,1 | 23,1 |
| down | dgrad | 4096 | 512 | 1408 | 13 | 3,86 | 19,9 | 38,4 | 21,4 |
| down | wgrad | 512 | 4096 | 1408 | 13 | 3,31 | 23,2 | 44,8 | 25,0 |
| logits | fwd | 4096 | 512 | 16384 | 1 | 3,43 | 20,0 | 38,7 | 24,6 |
| logits | dgrad | 4096 | 16384 | 512 | 1 | 2,96 | 23,2 | 44,8 | 24,8 |
| logits | wgrad | 16384 | 4096 | 512 | 1 | 2,76 | 24,9 | 48,0 | 24,8 |

Toplam 411+411+411 GFLOP; fwd 18,53 ms (22,2), dgrad 19,21 ms (21,4),
wgrad 17,88 ms (23,0), **tümü 55,63 ms → 22,1 TFLOP/s**.

### 150m (d=768, 19 katman, ffn=2112)

| GEMM | faz | M | K | N | adet | ms | TFLOP/s | tepe % | izole TFLOP/s |
|---|---|---|---|---|---|---|---|---|---|
| qkv_proj | fwd | 4096 | 768 | 2304 | 19 | 10,45 | 26,4 | 50,9 | 23,6 |
| qkv_proj | dgrad | 4096 | 2304 | 768 | 19 | 12,21 | 22,6 | 43,5 | 23,1 |
| qkv_proj | wgrad | 2304 | 4096 | 768 | 19 | 10,53 | 26,2 | 50,5 | 26,5 |
| out_proj | fwd | 4096 | 768 | 768 | 19 | 4,31 | 21,3 | 41,1 | 23,6 |
| out_proj | dgrad | 4096 | 768 | 768 | 19 | 4,02 | 22,8 | 44,1 | 23,6 |
| out_proj | wgrad | 768 | 4096 | 768 | 19 | 3,99 | 23,0 | 44,4 | 22,5 |
| gate_up | fwd | 4096 | 768 | 4224 | 19 | 21,02 | 24,0 | 46,4 | 26,8 |
| gate_up | dgrad | 4096 | 4224 | 768 | 19 | 19,67 | 25,7 | 49,6 | 25,9 |
| gate_up | wgrad | 4224 | 4096 | 768 | 19 | 21,52 | 23,5 | 45,3 | 24,2 |
| down | fwd | 4096 | 2112 | 768 | 19 | 11,33 | 22,3 | 43,0 | 23,0 |
| down | dgrad | 4096 | 768 | 2112 | 19 | 10,97 | 23,0 | 44,4 | 23,7 |
| down | wgrad | 768 | 4096 | 2112 | 19 | 10,51 | 24,0 | 46,4 | 23,3 |
| logits | fwd | 4096 | 768 | 16384 | 1 | 4,28 | 24,1 | 46,5 | 27,0 |
| logits | dgrad | 4096 | 16384 | 768 | 1 | 3,81 | 27,1 | 52,2 | 27,0 |
| logits | wgrad | 16384 | 4096 | 768 | 1 | 3,77 | 27,3 | 52,7 | 26,8 |

Toplam 1228+1228+1228 GFLOP; fwd 51,39 ms (23,9), dgrad 50,67 ms (24,2),
wgrad 50,32 ms (24,4), **tümü 152,38 ms → 24,2 TFLOP/s**.

**Yorum:**
- Bütün projeksiyon GEMM'leri 51,8 varsayımının %30-53'ünde (toplam: 50m %42,8, 150m %46,8).
  Fazlar dengeli (fwd ≈ dgrad ≈ wgrad): geri yayılım süresi 2/3, blok profilindeki bwd payıyla tutarlı.
- Adım içi ≈ izole (çoğu oran 0,9-1,1): bu şekillerde launch/kuyruk kaybı yok, GEMM kendi
  şekil tavanında. Tek belirgin istisna 50m out_proj dgrad (oran 0,68; çekirdek ~0,14 ms).
- En büyük aile gate_up (50m'de GEMM süresinin %36'sı, 150m'de %41'i) ama verimi diğerleriyle
  aynı; kazanç şekil ayarından değil, ancak daha az FLOP'tan (algoritmik) gelir.
- 51,8 ile ~24 arasındaki farkın kaynağı (BF16 donanım oranı mı, FP32 birikim mi) sayaçsız ayırt edilemez.

**Mimari durumu:** Kod zaten tek `qkv_proj` GEMM'i (attention.py:247) ve tek
`gate_up_proj` GEMM'i (ffn.py:24) kullanıyor; varsayılan eğitim yolunda ayrık
q/k/v veya gate/up yok. Gereksiz yeniden yazma yok. (Ayrık yol yalnız latent-KV
HLT preset'inde; bu ölçümlerde kullanılmadı.)

### Küçük ayarlar (ABBA, 200 adım, 50m, aynı seed)

`scripts/gemm_ablation.py`: her kol ABBA düzeninde iki kez, ayrı süreçte koşuldu.
Değer: log aralıklarından ilk (ısınma) aralık atılıp kalan 3'ün medyanı, sonra iki
koşunun medyanı. base = 10 koşunun medyanı. 200 adımda aralık içi saçılma büyük
(base koşuları 24,5k-34,9k), bu yüzden ±%10 fark gürültüdür.

| Kol | tok/s | base'e göre | VRAM |
|---|---|---|---|
| base (en iyi ayar) | 32.162 | - | 2,68 GiB |
| bf16 azaltılmış-hassasiyet redüksiyon kapalı | 31.384 | -%2 | 2,68 GiB |
| fp16 azaltılmış-hassasiyet redüksiyon kapalı | 29.640 | -%8 | 2,68 GiB |
| CUBLAS_WORKSPACE_CONFIG=:16:8 | 29.466 | -%8 | 2,66 GiB |
| CUBLAS_WORKSPACE_CONFIG=:4096:8 | 32.757 | +%2 | 2,72 GiB |
| batch 4 (seq 512) | 30.496 | -%5 | 1,68 GiB |
| batch 16 (seq 512) | 32.779 | +%2 | 4,10 GiB |
| seq 256 (batch 8) | 24.243 | -%25 | 1,68 GiB |

- İki redüksiyon bayrağı da fark yaratmadı (gürültü içinde); varsayılanlarda kalınmalı.
  Not: bu torch sürümünde `torch.backends.cublas` yok, bayrak `torch.backends.cuda.matmul` altında.
- cuBLAS workspace: `:4096:8` ≈ base, `:16:8` daha yavaş; ortam değişkenini boş bırakmak en iyisi.
- batch 4/16 belirgin kazanç vermiyor (gürültü); seq 256 net %25 yavaş (token başına sabit yük).
  Yani mevcut b8 s512 seçimi doğru.
- Tekrar turu (2. ABBA) çöpe atıldı: aynı anda başka bir süreç (`learn_eff_pilot.py`, PID 3228)
  GPU'yu kullanıyordu ve base dahil tüm kollar 15-18k tok/s'ye düştü. Süreç başka oturumun işi
  olduğu için durdurulmadı; ilk turun verisi temiz GPU'da alındı.

## GQA hizli yol duzeltmesi (olculdu, 2026-12-21)

Sorun: SDPA nable_gqa=True + yogun girdi bu PyTorch derlemesinde (Windows, flash
attention yok) math backend'e dusuyordu. Mikro olcum (RTX 3060, bf16, B8 H8 KV4 T512 D64):
math 5,78 ms vs KV genisletilmis 0,15 ms (~38x). Fused cekirdekler yogun girdide
q/k/v ayni bas sayisini istiyor; cozum kucuk KV genisletmesi (repeat_interleave).

Uctan uca mimari matrisi (50M, seq 512, 300 adim, 3 seed, bf16):
- duzeltme oncesi GQA: 4.364 tok/s (MHA 10.150)
- duzeltme sonrasi GQA: 8.619 tok/s, VRAM 1419 MB, KV 18,9 MB, val 7,8582
- MHA: 10.021 tok/s, VRAM 1522 MB, KV 37,7 MB, val 7,9145

Karar: GQA kalite esit ama egitimde ~%14 yavas (genisletme kopyasi attention
tasarrufundan buyuk); yalniz inference KV cache'ini yariya indiriyor. Kullanici
kuralina gore varsayilan MHA kalir; GQA n_kv_heads ile acilabilir.

## P2 batch taramasi ve P3 optimizer (RTX 3060, 50M, 4M token, tek seed, arm A)

P2 - batch token (seq 512, grad-accum 2):

| batch token | tok/s | VRAM GiB | val loss |
|---:|---:|---:|---:|
| 2.048 | 15.240 | 1,41 | 6,2985 |
| 4.096 | 20.365 | 1,96 | 6,3459 |
| 8.192 | 24.056 | 3,05 | 6,5612 |
| 16.384 | 23.517 | 4,64 | 6,9339 |

Okuma: hiz 8.192'de doyuyor; ayni tokenda buyuk batch = daha az optimizer adimi
oldugu icin kalite dusuyor. Secim "esit GPU suresinde kalite" ekseninde yapilmali;
kademeli buyuyen batch (progressive batch) henuz harness'ta yok.

P3 - optimizer (batch 4.096, her biri kendi LR'iyla):

| optimizer | LR | tok/s | VRAM GiB | val loss |
|---|---:|---:|---:|---:|
| AdamW WSD | 3e-3 | 21.152 | 1,96 | 6,8191 |
| Schedule-Free AdamW | 1e-3 | 20.834 | 1,97 | **6,3008** |
| SCALE | 1e-3 | 22.577 | 1,59 | 7,4051 |
| Schedule-Free+ | 2,5e-3 | 19.514 | 2,54 | 8,2616 |

Dürüst notlar: tek seed; SF+ LR taranmadi (2,5e-3 varsayim); SCALE CPU taramada
en iyi 1e-3'u bulmustu. SF+ belirgin kotu - daha uzun kosu/LR taramasi olmadan
elenmis sayilmaz ama oncelik hak etmiyor. SCALE'in VRAM avantaji var (1,59 GiB).
Schedule-Free loss avantaji onceki 3-seed sonuclariyla tutarli.

Duzeltmeler: harness'ta SF+ `function_value` ve SCALE parametre gruplari
(main/secondary/oned, col_dim) artik gercekten bagli.
