# Alternatif Mimari ve Vocabulary Maliyeti Araştırması

Kaynak: paralel araştırma ajanı (salt okunur kod + literatür incelemesi), 2026-12-19.
Bağlam: 150M kontrol (d768, L19, 12 head, head_dim 64, FFN 2112, vocab 16.384,
tied gömme, 142,2M parametre). Gömme/LM-head payı: 16.384×768 = 12,58M (~%8,8).

## Koddan doğrulanan mevcut durum

- Zaten var: SwiGLU (`ffn.py`), GQA/MQA (`config.n_kv_heads`), sliding-window +
  global karışım (`attention_window_size`, `global_layer_interval`), chunked CE
  (`train.py: chunked_cross_entropy_from_hidden`), Liger fused CE yolu
  (`fused_ce`; yalnız Linux, softcap'siz), katman döngüsü (`loop_count`).
- Tokenizer bayt tabanlı öğrenilmiş BPE-benzeri; `u16` kimlik; parmak izi BTID
  shard'larında. Sözlük değişimi tüm corpus'un yeniden tokenize edilmesi demektir.
- MoE proje kararıyla 2026-12-13'te iptal (`research/dense-vs-moe.md`).

## Karşılaştırma

| Yöntem | Bellek / hesap etkisi | 150M + 3060 12GB beklentisi | Efor | Risk |
|---|---|---|---|---|
| Factorized giriş gömme | V·d → V·k + k·d; k=256: 12,58M → 4,39M (−8,2M) | Ağırlık/optimizer ~0,15–0,3GiB azalır (doğrulanmadı) | config + `transformer.py` + `train.py` CE | Tied uyum; nadir TR morfemlerinde kayıp |
| Factorized çıkış projeksiyonu | Head MAC 12,6M → ~8,8M (~%30) | Eğitime etkisi ~%1,5–2 (doğrulanmadı) | `_logits_from_hidden`, `_ce_hidden_chunk` | Düşük sıra tavanı; üretimde ek GEMM |
| Adaptive softmax | Head hesabı ~2× azalır | ~4–5M param, küçük hız kazancı; tail kalitesi düşer | logits + CE + generate | Küme tasarımı, tail kaybı |
| Hierarchical softmax | Hesap ~log V | Teorik en büyük kazanç ama 16K'da sınırlı | + ağaç yapısı | Bilinen kalite kaybı; beam zorluğu |
| Compositional / hash gömme | 8K tablo → ~6M tasarruf (%4) | Küçük bellek kazancı | gömme katmanı | Çakışma; bayt-tokenları korunmalı |
| Sözlük budama | 1024 token = 0,79M param (%0,55) | Küçük kazanç; tüm corpus yeniden tokenize | native + hat | Çok yüksek maliyet |
| Cut Cross Entropy (2411.09009) | CE belleği O(B·T·V) → O(B·T) | Bizde bellek kazancı sınırlı (chunk 4096 zaten ~256MiB); asıl kazanç çekirdek hızı (doğrulanmadı) | `train.py` CE; Triton/Linux | Windows'ta Triton; softcap; yeniden hesap |
| Fused linear CE (Liger, 2410.10989) | Head GEMM + CE tek çekirdek | Hız +%3–8, VRAM −0,5…−1,5GiB b8'de (hesap, doğrulanmadı) | Hazır (`fused_ce`), Linux/WSL | Softcap yok (kodda hata); Windows |
| Chunked CE (mevcut) | Parça başına fp32 logit + checkpoint | Zaten kullanılıyor; chunk boyu taranmamış | `chunk_tokens` | Küçük chunk → başlatma maliyeti |
| Gated MLP / SwiGLU | Kapılı FFN | Kontrolde zaten var | `ffn.py` varyantı | Düşük |
| MQA / GQA | KV cache'i n_heads/n_kv oranında azaltır | Eğitimde %2–5 hız (doğrulanmadı), çıkarımda büyük | Config hazır | kv=1 agresif |
| Sliding-window + global | Dikkat O(T²) → O(T·W) | Bağlamla artar; 2048'de orta | Config hazır | Dar pencere → uzun menzil kaybı |
| ALBERT-tipi paylaşım | `loop_count` ile hazır | Optimizer yükü düşer | Config | Kapasite çöküşü |
| MoE-lite | 2–4 uzman, top-1 | Bu token bütçesinde kazanç olası değil | Router + dengeleme | Karar ihlali |

## Bu hafta uygulanabilir 3 deney

1. **LM-head kayıp yolu ablasyonu** (chunk taraması × {checkpointing, Liger,
   saf parçalı}): 150M, b4×2048, 500 adım, aynı seed/veri/LR. Metrik: tepe
   VRAM, tokens/s, 500. adım BPB. Beklenen: +%3–8 hız, −0,3…−1,5GiB (doğrulanmadı).
2. **GQA + pencere/global taraması (yalnız config):** kv ∈ {12,4,2} × pencere
   ∈ {yok,512,1024} × global aralık ∈ {3,6}; 2000 adım eşit token. Metrik: BPB,
   tokens/s, VRAM, KV@2048.
3. **Factorized giriş + çıkış projeksiyonu (k taraması):** 50M proxy'de
   k ∈ {128,192,256} vs tied kontrol; iki kol: (a) saf parametre azaltma,
   (b) tasarrufu FFN'e yatırma (iso-param). 2000 adım eşit token. Metrik: BPB,
   VRAM, tokens/s, nadir-token holdout.

Not: tablodaki VRAM/FLOP türevleri analitik tahmindir; ölçümle doğrulanana kadar
"doğrulanmadı" sayılır.
