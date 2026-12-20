# Bozkurt V7 Veri Altyapısı ve Native Eğitim Motoru - Nihai Rapor

Tarih: 20.12.2026. Tüm sayılar bu oturumda ölçülmüştür; ölçülmeyen
hızlanma gerçekleşmiş gibi raporlanmamıştır.

## 1. Tokenizer (nihai, kullanıcı kararıyla sabit)

- Toplam sözlük: **16.384** (16.124 öğrenilmiş + 260 özel bayt/temel).
- Fingerprint: `14006730773891962284`; byte fallback 256/256; Unicode OK.
- Fertility: TR 1,964 / EN 1,661.
- Rust (PyO3) ile Python encoder token ID düzeyinde **38/38 aynı**.
- Referans BPE (merge-rank) implementasyonu bağlı liste ile düzeltildi:
  greedy/referans uzunluk oranı **1,000** (önceki 2,326 hatalı ölçümdü).
  Segmentasyonlar farklı olabilir (greedy en uzun eşleşme), uzunluk eşdeğer.

## 2. Corpus ve holdout

- `data/tokenized_v7`: **16.624.835.643 token** (TR 8.220.720.197 / EN 8.404.115.446),
  62.785.792 doküman, BOS/EOS dahil.
- Holdout kimliği **korundu**: V6 holdout dokümanları V6 corpus içinde
  blake2b kimliğiyle bulundu (2.415.588/2.415.588 benzersiz doküman, token
  muhasebesi birebir) ve V7'de aynı konumlardan yazıldı.
- `data/subsets_v7/holdout`: **3.139.831 doküman / 832.350.636 token**,
  fingerprint doğru. 400/400 örnek doküman V6 ile aynı metne decode edildi.
- V6 ve V7 shard yolları birebir aynı (16.481/16.481, fark 0).

## 3. Exact dedup ve kontaminasyon

- Exact-dedup (holdout önceden dışlanmış): **45.888.914 tekil doküman**,
  13.757.047 kopya (**1.690.887.051 token**).
- Benchmark kontaminasyonu (13-gram, strong>=10, kapsama>=0,2, bitişik>=10):
  **149.111 güçlü doküman**. Baskın HumanEval 148.802 (kod kalıpları; bilinen
  yanlış-pozitif riski), MMLU 208, GSM8K 48, MBPP 22. exact/normalize-exact: 0.
- Tekil train indeksinde olan benchmark kaydı: **141.025 benzersiz doküman /
  166.014.015 token** (141.568 kayıt; 543'ü aynı dokümanı birden fazla
  benchmark'ta işaretliyor). Tamamı düşülseydi 13.452.522 token fazladan
  çıkardı.

## 4. Nihai V7 ana-corpus indeksi

`data/v7_index/final_index_v7_main.json`

| Kategori | Doküman | Token |
|---|---|---|
| Toplam | 62.785.792 | 16.624.835.643 |
| Holdout | 3.139.831 | 832.350.636 |
| Exact kopya | 13.757.047 | 1.690.887.051 |
| Benchmark (indekste) | 141.025 | 166.014.015 |
| Near-dup | 956.673 | 596.393.445 |
| Nihai train | 44.791.216 | **13.339.190.496** |

Bölümleme kanıtı: 832.350.636 + 1.690.887.051 + 166.014.015 + 596.393.445
+ 13.339.190.496 = 16.624.835.643 (doğrulandı). Dil kırılımı (train):
TR 7.231.698.361 / EN 6.107.492.135.

## 5. Near-dedup (uygulandı)

- V6: 62.785.616 sketch, 71.107.326 aday, **20.340.819 doğrulanmış çift**.
- V7: 62.785.615 sketch, 72.876.600 aday, **20.288.557 doğrulanmış çift**.
- Çiftler `--pairs-out` ile yazıldı; `near_dup_keep.py` bağlı bileşenleri kurdu:
  indeks içinde her iki ucu olan **5.372.239 çift**, **956.673 doküman /
  596.393.445 token** çıkarıldı, 44.932.241 bileşen kaldı.
- Koruma kuralı: bileşen başına corpus sırasında ilk doküman (exact-dedup
  ile aynı deterministik kural). Doküman düzeyinde kalite/lisans meta verisi
  yok; bu sınır açıkça belgelendi. Benchmark satırları donduruldu.
- `near_dup` paralelleştirildi (rayon + mmap doğrulama). 2M doküman ölçümü:
  **144,9 s -> 19,4 s (16 thread, 7,5x)**, tek thread 93,3 s (1,55x).
  Üç koşuda da sonuçlar birebir aynı (7.056.785 aday / 507.568 doğrulanan).

## 6. Staging keep-list ve benchmark entegrasyonu

- Staging V7 kontaminasyon taraması: 51.675.327 doküman / 23.132.558.888
  içerik token; **33.547 güçlü doküman** (HumanEval 32.540), pozisyon olarak
  kaydedildi.
- Keep-list güncellendi (yeniden tokenize etmeden, pozisyon çıkarmasıyla):
  39.715.152 -> **39.683.374 doküman**; 22.639.140.536 -> **22.497.790.741 token**.
  Çıkarılan: 31.778 doküman / 141.349.795 token (33.283 benzersiz pozisyondan
  yalnız keep-list'te olanlar).

## 7. Havuz manifestleri (`data/pools_v7`)

- Pretraining: **35.836.981.237 token**
- Midtraining: 22.565.429.044
- SFT (aday): 72.771.911
- RLVR (aday): 14.517.700.070
- MoE uzmanları (5, ayrık): math 14.517.700.070 | code 838.704.212 |
  language_history 15.691.342.629 | science_instruction 1.464.664 |
  general_web 4.787.769.662. Bölüşüm kanıtı: OK.

## 8. Eğitim motoru, fail-fast ve checkpoint

- `train.py --data-engine {python,native}`; NativeTokenBatcher `_rng` uyum
  katmanıyla resume/checkpoint kodu değişmeden çalışır.
- `--vocab` ve `--index-manifest`: fingerprint/corpus uyuşmazlığında fail-fast.
  Eski V6 corpus + V7 vocab reddedildi; V7 native smoke **geçti**.
- Safetensors checkpoint (`--checkpoint-format safetensors`) eğitim döngüsüne
  bağlandı; model, optimizer, torch/python/CUDA RNG, batcher durumu, step,
  token sayısı ve ayarlar eksiksiz saklanıyor.
- **Resume eşdeğerliği (CPU, deterministik):** 3+3 adım resume ile 6 adım
  kesintisiz eğitim: loss'lar birebir aynı, model ağırlıkları **bit düzeyinde
  aynı** (max fark 0.0).

## 9. RTX 3060 performans ölçümü

Aynı model (50m), veri, sıra, batch 8, seq 512, BF16:

| Metrik | Python | Native |
|---|---|---|
| Veri mikro ölçümü | 0,1 ms/batch (~50,9M tok/s) | 0,02 ms/batch (~188,6M tok/s) |
| Eğitim tok/s (steady) | 28.263 | 28.406 |
| GPU veri bekleme | %0,19 (maks %0,49) | **%0,06 (maks %0,10)** |
| VRAM tepe | 2,99 GiB | 2,99 GiB |
| GPU util ort. | ~%23-24 | ~%23 |

Yorum: veri hattı 3,7x hızlı ama uçtan uca eğitim +%0,5; bu boyutta darboğaz
GPU/CPU adım işi, veri değil. MFU: 6NT = 8,55 TFLOPS; RTX 3060 BF16 tensor
tepe varsayımı 51,8 TFLOPS (28 SM x 1,81 GHz x 1024 FLOP/SM/çevrim) ->
**MFU %16,5**. Mikrobenchmark hızlanması GPU hızlanması olarak raporlanmıyor.

## 10. Bilinen açık noktalar

- Benchmark kod yanlış-pozitifleri (HumanEval) temkinli dışlama ile ele alındı.
- Near-dup koruma kuralı kalite/lisans meta verisi olmadığından "ilk görülen";
  gerçek kalite skorlarıyla iyileştirilebilir.
- RTX 3060 ölçümü kısa koşudur (40 adım); MFU tepe varsayımına dayanır.
- Staging ile ana corpus arasındaki çapraz near-dup taranmadı (near_dup BTID
  corpus tarar; staging metin).
- V6 verileri, yeniden türetilebilirliği garanti etmek için silinmedi.
