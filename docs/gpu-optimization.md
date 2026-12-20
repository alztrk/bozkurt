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

## Sonraki deneyler

1. CUDA Graphs (adım başına yüzlerce launch'ı tek grafa indirmek en büyük kaldıraç).
2. Attention backend karşılaştırması (flash vs mem-efficient; SDPA seçimi).
3. Seq uzunluğu taraması (512/1024/2048) ve gradient accumulation.
4. Kernel birleştirme (RoPE, residual, mask, cat azaltma) ve persistent buffer'lar.
5. 150m ölçeğinde batch/seq taraması; 85K/35K hedeflerine karşı ölçülmüş mesafe.
