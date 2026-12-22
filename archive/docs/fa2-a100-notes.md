# A100'de FlashAttention-2 (FA2) - En İyi Ayarlar ve Ölçüm Notları

Tarih: 2026-12-22. Kaynaklar: Dao, FlashAttention-2 (arXiv:2307.08691) A100
benchmarkları, PyTorch SDPA belgeleri, PyTorch issue #208292.

## FA2 A100'de ne kadar hızlı (attention fwd+bwd, TFLOP/s)

Head dim 64, causal (bizim global katman profili):

| seq | PyTorch (math) | xformers/mem-eff | FA2 |
|---:|---:|---:|---:|
| 512 | 15 | 51 | **88** |
| 1k | 16 | 60 | **119** |
| 2k | 17 | 66 | **140** |
| 4k | 18 | 68 | **156** |
| 8k | 18 | 69 | **165** |

- FA2 causal'de ~%50, nedensellik yokken 132-176 TFLOP/s (A100 tepe ~312'nin %40-50'si).
- Causal maske FA2'de bedava değil ama blok atlama ile 1,7-1,8x kazanç sağlar.

## Ayar kuralları (A100 özelinde)

1. **`is_causal=True` kullan, açık maske verme.** SDPA'da dense `attn_mask`
   verildiği anda seçim sessizce mem-efficient'e kayar; FA2 yalnız causal'i
   natively işler. Global katmanlarımızın eğitim yolu zaten `is_causal=True`.
2. **Backend'i zorla ve doğrula:** `torch.nn.attention.sdpa_kernel([SDPBackend.FLASH_ATTENTION])`
   hata fırlatır, sessiz fallback yapmaz - ölçüm sırasında sessiz düşüşü engeller.
3. **Pencere maskesi için FlexAttention doğru araç.** FA2 keyfi pencere maskesini
   desteklemez; flex_attention blok maskesini füzyonlu kernelle çalıştırır
   (modelde pencere katmanları bu yolu kullanıyor).
4. **GQA'yı `enable_gqa=True` ile yeniden test et.** Eski GQA ölçümümüz (3060, %14
   yavaş) KV genişletme kopyasıyla yapılmıştı; FA2 gruplu başları yerinde okur.
   2048'de attention payı büyüdüğü için denge değişebilir.
5. **Hizalama:** seq 128'in katı (512/2048 ✓), head_dim 64 ✓, dropout 0 ✓.
6. **cuDNN attention üçüncü kol olarak ölçülmeli:** PyTorch issue #208292 kısa
   query boylarında FA2'nin cuDNN'den 2x'e kadar yavaş kalabildiğini gösteriyor.
7. FA3/FA4 API'si A100'e uygulanamaz (Hopper+); A100'de yerleşik FA2 kalır.

## Ölçüm planı

`scripts/colab_train/ab_flash_attention.py` tam model üzerinde fwd+bwd+step
döngüsüyle seq 512 ve 2048'de flash / mem-efficient / cuDNN(varsa) / varsayılan
kollarını ve isteğe bağlı GQA varyantını karşılaştırır.

## İlk ölçüm (RTX 3060, WSL, torch 2.14, 2026-12-22)

İlk koşu fp32'de yapıldı ve **geçersizdi**: FlashAttention yalnızca fp16/bf16'da
çalışır, fp32'de "No available kernel" döner (A100'de de aynı). Eğitim bf16
autocast kullandığı için A/B scripti de artık bf16 autocast ile koşar.

Geçerli ölçüm (bf16 autocast, batch 8, 30 adım):

| seq | FLASH | EFFICIENT | varsayılan |
|---:|---|---:|---:|
| 512 | 29.900 tok/s | 29.503 | 29.883 |
| 2048 | 27.885 tok/s | 26.051 | 27.760 |

- Loss dört backend'de birebir aynı - matematik değişmiyor.
- Flash'ın uçtan uca kazancı seq 2048'de ~%0,45, seq 512'de gürültü
  sınırında. Attention adımın yalnızca bir kısmı olduğundan bu beklenen
  büyüklük: FA2'yi üretim tarifine almanın ölçülebilir bir gerekçesi yok.
- A100'de ayrı ölçüm gerekirse aynı script bf16 ile koşulmalı; oturum
  kapatıldığı için ertelendi.

Dikkat: attention A100'de toplam adımın yalnızca bir kısmıdır (50M'de blok
profilinde %9); FA2 tabloları attention-izole TFLOPs'tir, uçtan uca kazancı
`ab_flash_attention.py` ölçer - ikisi karıştırılmamalı.
