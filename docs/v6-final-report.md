# Bozkurt V6 Veri Mühendisliği - Nihai Kapanış Raporu

Tarih: 2026-12-19/20. Nihai tokenizer: **gerçek BPE 16.384**, fingerprint
`7704091608306739673`. Tüm sayılar BTID dosyalarından/manifestlerden ölçülmüştür.

## 1. Nihai veri muhasebesi

Üç metrik ayrı tutulur: **total tokens** (BOS/EOS dahil), **content tokens**
(BOS/EOS hariç; 125.571.584 = 62.785.792 doküman × 2 farkı) ve **training
tokens** (dedup/holdout/benchmark sonrası).

| Kalem | Token |
|---|---:|
| Ham train (nihai tokenizer, ana + staging) | 40.157B |
| - Exact kopya (ana corpus) | 1.697.034.050 |
| - Holdout (ana corpus) | 835.894.456 |
| - Benchmark (tekil indekste etkin) | 13.234.004 |
| - Staging: ana/holdout/staging-içi kopya | 357.767.808 + 18.934.306 + 308.398.491 |
| **Nihai train** | **36.790.203.439** |

Dil: **en 20.546.868.124 / tr 16.243.335.315**.
Ana corpus nihai train 14.151.062.903; staging tutulan 22.639.140.536.
Kanıt: `data/v6_index/final_index_manifest.json` (`checks.main_partition`,
`staging_partition`, `global_dedup_crosscheck`), `data/SNAPSHOT_v6.json`.

Düzeltme: önceki 37.550B değeri holdout dahil main tekilini kullanıyordu;
doğrusu 36.803B (global) ve tüm dışlamalar sonrası 36.790B'dir. Benchmark
dışlamalarının tamamını düşmek 528.622 tokenı iki kez düşürürdü (5.173 kaydın
4.881'i tekil indekste; 280 holdout, 12 exact-kopya).

## 2. Holdout ve kontaminasyon

- Yeni holdout: 835.894.456 token (%5,006), nihai tokenizer,
  `data/subsets_v6/holdout`. Eski holdout kullanılmaz.
- Ana corpus kontaminasyon taraması (62,8M doküman, 136 s): katı eşikte
  HumanEval 5.141 doküman; MMLU 26; Belebele 4; IFEval 1; MBPP 1; diğerleri 0.
  0,8 kapsamada HumanEval 3.040 (-%40,9) -> 0,5 eşiğinde yanlış pozitif payı var.
- Staging taraması (54,09M doküman / 24,24B token): HumanEval 3.572
  (26,17M token), MMLU 18, GSM8K 14, MBPP 3, MMLU-TR 3, Belebele 2,
  ARC/BBH/IFEval/PIQA 1; exact/normalize-exact 0.
- Kısa benchmark soruları: sentetik testte exact/normalize ile yakalandı;
  containment (KMP) gömülü uzun doküman testinde doğrulandı.
- Near-dup (MinHash+LSH, BTID-native, harici sıralama): 2M doküman örneğinde
  **507.568 doğrulanmış çift** (imza Jaccard >= 0,8), 336 s.
- Sınır: near-dup 2M/62,8M örnektir; MinHash Jaccard tahmindir.

## 3. Eğitim havuzları (mantıksal manifestler, fiziksel kopya yok)

`data/pools/`: pretraining 36,79B; midtraining 23,29B; SFT aday 80,8M;
RLVR aday 14,66B; MoE 5 uzman (math 14,66B, code 1,05B, language_history
16,07B, science_instruction 1,46M, general_web 5,01B) - uzmanlar ayrık,
toplam havuzu veriyor. Kalite notları sezgiseldir.

## 4. Tokenizer

- 8K-64K gerçek BPE taraması; 50M (2 seed) ve 150M (3 seed, 3060 BF16 + T4 FP16).
- 150M'da 16/24/32K farkları seed sapması içinde; 16K ortalama en iyi (iki
  donanımda da). TR büyük vocab'tan kazanır, EN kaybeder.
- Nihai 16K: fertility TR 1,974 / EN 1,667; byte fallback 256/256; Unicode OK.
- Karar verildi ve dokümante edildi; eğitim koduna entegrasyon ve sıfırdan
  eğitim ana eğitim ajanının işidir.

## 5. Rust/native altyapı (ölçülen)

| İş | Kazanç |
|---|---:|
| Trie tokenizer | 2,77× |
| Cross-corpus hash taraması | 4,1× |
| Pack tokenization | 1,33× |
| BTID+zstd | 3,14× |
| Aritmetik doğrulama | 2,76× |
| mmap BTID erişimi | 20,82× (sıcak önbellek) |
| PyO3 NativeVocab | 23,84× |
| PyO3 NativeSubsetIndex | 5,0× |
| Native batcher (stream/document) | 3-5× / 12,75× |

Modüller: `hashing`, `text`, `arith`, `btid`, `dedup`, `batcher`, `packer`,
`python`. Testler: **Rust 55** (48 lib + 3 contamination + 4 near_dup),
**Python 17** (12 veri + 5 checkpoint).

## 6. Depolama

- Fiziksel subsetler mantıksal indekse çevrildi ve doğrulandı (50M/150M tekil
  doküman sayıları fiziksel kopyalarla birebir); 42,23 + 16,21 GB silindi.
- Checkpoint retention 8,86 GB; karantina 1,29 GB; eski tokenized/subsets
  76,5 GB; HF önbelleği yeniden indirilebilir olduğu için birkaç kez temizlendi.
- D: boş alan: **~102 GB** (20 GB rezerv korunuyor).

## 7. Açık kalanlar (çoğu ana eğitim ajanıyla koordinasyon gerektirir)

1. Nihai tokenizer'ın eğitim/SFT/eval/inference koduna entegrasyonu ve
   sıfırdan eğitim.
2. Native batcher'ın `train.py`'ye bağlanması; **GPU veri bekleme süresi ve
   uçtan uca eğitim throughput'unun 3060 üzerinde ölçülmesi**.
3. `checkpoint.py`'nin eğitim döngüsüne bağlanması (modül + testler hazır).
4. Near-dup'ın tüm 62,8M dokümanda çalıştırılması (örneklem yapıldı).
5. MoE expert-aware sampler/batch scheduler'ın eğitim ajanıyla geliştirilmesi.
6. Staging keep-list'in eğitim yükleyicisine bağlanması (`data/v6_index`).

## 8. Dürüst sınırlar

- 40B ham hedefi aşıldı ama tüm dışlamalardan sonra tekil train 36,79B'dir;
  talimat gereği yeni veri toplanmadı.
- TR/EN dengesi %44/%56 (TR daha az); kalite notları sezgisel.
- Kontaminasyon taraması kod benchmarklarında yanlış pozitif üretebilir;
  kesin ayrım çift bazlı inceleme ister.
- Ölçülmemiş kazanç raporlanmadı; ölçülmeyen metrikler (disk IOPS, GPU
  bekleme) açıkça listelendi.
