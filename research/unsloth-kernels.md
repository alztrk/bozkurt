# Unsloth Kernelleri: Bozkurt'a Uygulanabilirlik İncelemesi

**Tarih:** 2026-12-13
**Kaynak:** github.com/unslothai/unsloth (Apache-2.0) — `unsloth/kernels/` dizini doğrudan incelendi.

## 1. Envanter (ilgili kerneller)

| Dosya | İş | Bizim karşılığı |
| --- | --- | --- |
| `cross_entropy_loss.py` | Parçalı (vocab-chunked) fused CE, softcap/scaling destekli | `chunked_cross_entropy` (train.py) |
| `rms_layernorm.py`, `fused_add_rms_layernorm.py` | RMSNorm (+ artık ekleme füzyonu) | `RMSNorm` (norm.py) |
| `rope_embedding.py`, `qk_norm_rope.py` | RoPE; QK-norm+RoPE füzyonu | `RotaryEmbedding`, `qk_norm` bayrağı |
| `swiglu.py` | SwiGLU kapı+çarpım füzyonu | `SwiGLU` (ffn.py) |
| `flex_attention.py` | FlexAttention sarmalayıcı | SDPA + maskelerimiz |
| `adam8bit_blockwise.py`, `adamw_4bit.py` | 8/4-bit Adam durumları | AdamW (fp32 durumlar) |
| `fp8.py` (+fp8_lora) | FP8 eğitim yığını | TorchAO FP8 deneyi (NaN sorunu) |

## 2. Bağımsız kullanılabilirlik

Kerneller tek dosya hâlinde okunabilir ancak kütüphane iç içe bağımlılıklara sahip:
`cross_entropy_loss.py` bile `unsloth_zoo` ve `transformers` import'larına
bağlı. İki yol var:

- **Tam kurulum:** `pip install unsloth` — transformers sürüm kısıtları ve
  kendi yamama katmanıyla gelir; bizim özel modelimize (HF sınıfı olmayan)
  yama katmanı zaten uygulanamaz. Colab torch sürümüyle uyum riski vardır.
- **Seçici vendoring:** İlgili kernel dosyalarını Apache-2.0 atfı korunarak
  projeye almak, import bağlarını temizlemek. CE çekirdeği bu açıdan en
  bağımsız olanı (temel arayüz: `fast_cross_entropy_loss(logits, labels,
  logit_softcapping, logit_scaling)`).

Çekirdeklerin çoğu Triton'dır; Windows'ta çalışmazlar (Linux/Colab varsayımı).

## 3. Bizim hatta beklenen kazanç

Mevcut hattımız: `torch.compile` (gövde) + Liger fused CE (87,6K token/sn
ölçüldü). Bu bağlamda:

- **RMSNorm/RoPE/SwiGLU kernelleri:** Inductor bunları zaten Triton'a
  indirgeyip kaynaştırıyor. Eager'a karşı kazançları büyütülebilir ama
  compile'lı hatta marjinal kazanç beklenir. QK-norm pilotu kazanırsa
  `qk_norm_rope` füzyonu ayrıca değerlendirilebilir.
- **Unsloth CE:** Logitler materialize edilmiş hâldeyken parçalı vocab
  bloğuyla CE hesaplar; float kopya ve ayrı log-softmax adımlarını kaldırır.
  Bizim chunked CE'ye göre hız kazancı sınırlı olabilir; Liger yolu
  (logit üretmeden) teorik olarak üstündür ve ölçtüğümüz de o yönde
  (+%21). Unsloth CE'nin avantajı: **derlenmiş forward'ı baypas etmeden**
  (logitler üzerinden) kullanılması ve softcap'i doğal desteklemesi.
- **8-bit Adam kernelleri:** 750M/1B'de optimizer belleği için alternatif;
  `bitsandbytes` 8-bit Adam ile aynı ailede, yeni bağımlılık gerekmezse
  bitsandbytes yolu daha standarttır.
- **FP8 yığını:** TorchAO'daki compile-NaN sorununa alternatif olarak
  izlenmeli; entegrasyon maliyeti yüksek (kendi yamama düzenine göre tasarlanmış).

## 4. Öneri

1. Önce **CE karşılaştırması** (Colab L4): mevcut compiled+Liger yolu vs
   compiled model + Unsloth CE (vendored tek dosya, atıflı). Kazanç yoksa konu kapanır.
2. QK-norm A/B pilotu kazanırsa `qk_norm_rope` füzyonu aday olur.
3. 8-bit optimizer ihtiyacı 750M+ koşularında belirirse önce bitsandbytes,
   Unsloth varyantı sonra.
4. Tam `unsloth` kurulumu projeye **alınmayacak** (HF yama katmanı bizim
   özel modelimizle uyumsuz ve bağımlılık yüzeyi geniş).

## 5. Kaynaklar

1. Unsloth kerneller dizini: https://github.com/unslothai/unsloth/tree/main/unsloth/kernels
2. `cross_entropy_loss.py` (Apache-2.0, Daniel Han-Chen & Unsloth team).
3. Unsloth blogu: *3x Faster LLM Training with Unsloth Kernels + Packing*.
4. Proje içi ölçümler: `research/training-memory-128k.md`, `research/optimization-100k.md`.
