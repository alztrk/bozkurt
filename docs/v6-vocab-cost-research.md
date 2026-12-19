# Büyük Vocabulary Maliyetini Azaltma Yöntemleri (araştırma özeti)

Kaynak: paralel araştırma ajanı, 2026-12-19. Bağlam: 150M model, d=768, tied
embedding, RTX 3060 12GB, 16K–32K vocab, PyTorch 2.11 + CUDA.

Darboğaz parametre değil **logits aktivasyonu**: 32K token × 32K vocab × 4B
= 4,2 GiB (fp32); softmax çıktısı ve gradyanla birlikte 8–12 GiB → 12GB kartta
tek başına OOM nedeni olabilir.

| Yöntem | Ne yapar | Bellek/karmaşıklık | Kalite kanıtı | 12GB uygunluk |
|---|---|---|---|---|
| Factorized embedding (ALBERT, arXiv:1909.11942) | V×d → V×E + E×d | V=32K, E=128: 24,6M → ~4,2M parametre | NLU'da E=128 ihmal edilebilir kayıp; LM head etkisi doğrulanmadı | Yüksek |
| Factorized output projection | Düşük ranklı LM head (V×r) | Ağırlık/FLOP azalır; **logits aktivasyonu azalmaz** | Karışık (OpenReview R3yprv6MPE, VQ-Logits arXiv:2505.10202) | Orta; tek başına OOM çözmez |
| Adaptive softmax (arXiv:1609.04309) | Frekans kümeleri, O(V)→head+tail | Tail tabloları ve logits küçülür | Küçük vocab'de daha iyi; büyük V'de fark küçük | Orta-yüksek; hazır modern PyTorch paketi yok |
| Hierarchical softmax (Morin & Bengio 2005) | Ağaç yolu, O(log V) | Bellek düşük | Ağaca aşırı duyarlı, kayıp var | Düşük (sıralı yol GPU'ya uymaz) |
| Compositional / hash embedding (arXiv:1709.03933, FastText 1607.04606) | Paylaşılan tablo + ağırlıklar | Parametre düşer | Çarpışma gürültüsü; LM etkisi doğrulanmadı | Orta; **output head'i küçültmez** |
| Vocabulary pruning (arXiv:2309.08708, COMPACT 2509.06836) | Seyrek tokenları atar | Parametre + logits doğrusal azalır | Byte fallback ile ölçülebilir; TR eklerinde risk | Yüksek; tokenizer yeniden üretimi gerekir |
| **Cut Cross Entropy** (arXiv:2411.09009) | Logits materialize etmeden online log-sum-exp | Gemma-2 2B: loss 24GB→1MB, head 28GB→1GB | Hız/yakınsama kaybı raporlanmıyor | **Çok yüksek**; Triton gerekir (Windows'ta triton-windows, sm_86) |
| Fused linear CE (Liger, arXiv:2410.10989) | LM head GEMM + CE parçalı | [BT,V] hiç materialize edilmez | Liger: ~%20 throughput, ~%60 bellek azalması (paket geneli) | Çok yüksek; Triton gerekir |
| Chunked CE (kütüphanesiz) | LM head'i token parçalarıyla | 4 GiB yerine ~65 MB (512×32K fp32) | Matematiksel olarak aynı kayıp | **Yüksek, hemen uygulanabilir** |

## Bu projede ölçülen (chunked CE, küçük model)

Aynı koşu (tiny, 16K, 98 adım, eşit FLOP): BPB iki modda da birebir aynı
(EN 4,4084 · TR 2,8781). Peak VRAM 1.649,9 MB (naive) → **1.387,5 MB**
(chunked, −%16); eğitim süresi 6,0 s → 13,2 s (checkpoint yeniden hesaplaması).
Büyük vocab ve modelde bellek kazancı büyür; hız bedeli gerçek.

## Öncelikli 3 deney (araştırma ajanının önerisi)

1. **CE implementasyonu** (naive / chunked / CCE / Liger): aynı model, veri
   sırası, token/step ve seed; peak VRAM, tokens/s, 200M token sonrası BPB.
   OOM'u çözen ve kapasiteyi değiştirmeyen tek müdahale.
2. **Factorized embedding** E ∈ {128, 256, 768} (tied) + sabit CE: BPB,
   parametre, tokens/s.
3. **Vocabulary 16K vs 24K vs 32K**: aynı corpus/model/token bütçesi; BPB,
   tokens/s, peak VRAM.

İlk turda elenmesi önerilenler: adaptive/hierarchical softmax ve düşük-rank
head (mühendislik maliyeti/kazanç oranı kötü; kanıtlar zayıf/doğrulanmadı).
