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
