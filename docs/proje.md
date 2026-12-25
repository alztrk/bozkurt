# Bozkurt Projesi

**Alican Öztürk**
**Mehmet Arda Süzer**

Makale taslağı: [archive/docs/paper.md](../archive/docs/paper.md) — bu döküman
laboratuvar kaydıdır. Diğer dökümanlar ve araştırma notları `archive/` altına
taşındı; orası gitignore'da, yalnızca bu döküman izlenir.

Bozkurt, 50M–1B parametreli, Türkçe–İngilizce iki dilli küçük dil modeli
ailesidir: amacı, tek GPU ile sıfırdan eğitmek. Model ve eğitim Python/PyTorch;
tokenizer, filtre ve veri araçları Rust. İki taraf yalnızca BTID dosya biçimi
ve komut satırı üzerinden haberleşir.

## Güncel durum (2026-12-25)

- **300m_max serisi** (warm-start 150M→300M, A100): bench_vllm_v2 puanları —
  18k: 59,63 · 22k: 60,97 · 28k: 61,35 · **32k: 62,84 (seri zirvesi)** ·
  34k: 61,14 · 64k: 62,04. Gürültü tabanı 0,0; 64k, mantık (31,25) ve
  talimat-biçim (50,0) kategorilerinde serinin en iyi değerlerini aldı.
- **SFT hattı**: sft_v7 (~1,6B token, LR 3e-4) üzerinde çalışılıyor;
  hedef 63,02'yi geçmek.
- **Merge kolu iptal edildi**; aktif sıra: healing → SFT → bench_vllm_v2.
- **Corpus**: 20,25B token (TR 10,15B / EN 10,10B). v7 indeksi ve
  doğrulaması: `scripts/dataset_expansion/final_index_v7.py`, `verify_v7.py`.
- **Repo düzeni**: 125 ölü/versiyon-eski script silindi; giriş noktaları
  birleşti — `scripts/smoke.py` (ortam + forward + e2e),
  `scripts/btid_pack.py` (paketleme), `scripts/ckpt_ops.py`
  (arsiv/watch/pull-vm/backup-data), `scripts/colab_train/watch_train.sh`
  (VM eğitimi + benchmark izleme).

## Model ailesi

Sözlük (16.384), başlık boyutu (64) ve FFN oranı (2,75 × gizli genişlik) tüm
boyutlarda aynı; yapılandırmalar `src/bozkurt/config.py`'de, parametre
sayıları analitik hesaplanıp testlerle sabitlenmiştir.

| Boyut | Gizli genişlik | Katman | Başlık | FFN | Bağlam | Parametre |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 50M | 512 | 13 | 8 | 1408 | 2048 | 50.148.864 |
| 150M | 768 | 19 | 12 | 2112 | 2048 | 149.894.400 |
| 300M | 1024 | 22 | 16 | 2816 | 4096 | 299.414.528 |
| 500M | 1280 | 24 | 20 | 3520 | 4096 | 502.723.840 |
| 750M | 1536 | 25 | 24 | 4224 | 8192 | 747.778.560 |
| 1B | 2048 | 19 | 32 | 5632 | 8192 | 1.009.858.560 |

Küçük boyutlar yerelde (RTX 3060 12GB), büyük boyutlar Colab A100'de
koşulur; 1B'nin yerel eğitimi gerçekçi değildir.

## İlk koşu (silindi) ve kalıcı dersleri

İlk koşu: C ile filtre/tokenizer + 13 katmanlı PyTorch transformer, 157K
adım, ~1,29B token. Validation kaybı 3,27'ye indi ama üretim düzelmedi:
"Türkiye'nin başkenti" sorusuna Bolu/Tokat cevapları geliyordu. 100K
adımdan sonra kayıp platoya oturdu. Kod, veri ve checkpoint'ler silindi.

1. **Kayıp tek başına kalite değildir** — üretim probları ve görev-temelli
   ölçüm şarttır.
2. **Veri kalitesi, mimariden önemli çıktı** — yapısal filtre yetmedi.
3. **Doğrulama kümesi sessizce kirlenebiliyor** — shingle denetim şart.
4. **Benchmark ölçümü zordur** — boşta GPU + tekrar; yoğun eğitim tavanı
   ~51 TFLOP'tur (101 değil).
5. **Ortam, koddan kırılgandır** — her şey repo kökünde (.venv dahil).

## Kararlar

- **Dense, MoE değil (2026-12-13):** MoE'nin kazancı için 4,4–23B token
  gerekiyor; bizim bütçemiz yetmiyor. Bellek duvarı toplam parametreyle
  hesaplanır ("toplam 1B, aktif 290M" bellekte dense 1B ile aynı). Önce
  baz çizgi, sonra kıyas. MTP/DFlash çıkarım kolu olarak araştırılıyor.
- **İki dil tek modelde:** dil oranı veri hattında kararlaştırılır;
  metrikler dil başına raporlanır; tokenizer fertility ölçümüyle dengelenir.
- **Bellek hedefi ~%90 azaltma:** GQA tek başına 16×, FP8/INT4 KV
  nicemleme ile %93–96. Eğitim belleği: gradient checkpointing, parçalı
  cross-entropy, FlashAttention, kısa bağlamda ucuz öğrenip uzunu sonda
  öğretmek.
- **Ağır veri işi Rust'ta:** subset 490→363 sn, fertility 922→100,7 sn,
  classify_append 29,2→8,3 sn. Python paralel denemesi MemoryError ile
  ölmüştü; Python yalnızca orkestrasyonda kalır.

## Sayılar (seçme)

- **50M v1** (A100, seq2048): 1,09B token, val 4,426→2,640; genel ortalama
  341K tok/sn (validation+checkpoint dahil).
- **Hybrid FP + NorMuon:** eşit bütçeli pilotlarda Hybrid FP, base'i hem
  kalitede (3,432 vs 3,511) hem hızda (378K vs 351K tok/sn) geçti;
  NorMuon −0,389 nat (3,127 vs 3,516). v3/v4/v5 bu tarifi kullanıyor.
- **v4** (50M, 5B token): holdout kategori ortalaması 2,085; gramer 91/107;
  üretim akıcı ("Ankara" doğru) ama olgu ve soru tekrarı hataları sürüyor.
- **v5** (150M, 2,29B token): val 2,2966; gramer 99/107; insan
  değerlendirmesi 0/150 (katı), MC 17/60 (şans bandı). SFT format
  öğretti, bilgiyi öğretmedi (bilgi pretraining'den gelir).
- **Negatifler:** MTP (+0,077 nat, +%65 yavaş), ternary++ annealsız (5,7–5,8;
  anneal takvimi farkı +0,09'a indirir), loop (holdout 2,575→2,924),
  SGF-lite, FP8 (compile altında NaN), Q/K normu (−%9 hız).

## Yolculuk (özet)

![Yolculuk zaman çizelgesi](../archive/docs/figs/timeline.svg)

- **Veri duvarı:** TR havuzu 869M → 10,15B token. Fine-News'un ikinci
  örneklemesi %67 örtüşme verdi (dedup şart); OSCAR ve HPLT 3.0 ile
  2,55B→7,03B→10,15B. EN: OWT2 + HPLT ile 10,10B.
- **Hız duvarları:** `torch.compile` (+%64–90) ve Liger fused CE (+%21)
  benimsendi; chunked LM-head compile'ı baypas ettiği için geri alındı;
  adım-başı `.item()` senkronları kaldırıldı.
- **Bütçe gerçekliği:** Colab CU bakiyesi her kararı belirledi (150M'de
  bütçe-güvenli 2,29B token seçildi). Kaggle iptal; 72×H200 fiyatla
  söndü. İş bitince oturum kapatılır, yedekler alınır.
- **Denetim kazaları:** holdout'un yeniden bölünmesi, resume'da batcher
  RNG'sinin kaybolması, TR manifestte 555 `record=0` satırı, beam
  search'ün erken bitmesi, bir pilot kolunun yarı bütçeyle koşması —
  hepsi dış denetimde bulundu. "Ölçüm güvenilirliği koşulardan önce gelir."
- **300m aşaması:** checkpoint'ler Drive'a senkronlanıyor (supervisor +
  `ckpt_ops.py pull-vm`); benchmark'lar tek GPU kuralıyla
  (`pgrep -f "vllm serve .*bozkurt"`) yerelde koşuyor.

## Dizin düzeni

| Klasör | Ne var |
| --- | --- |
| `src/bozkurt/` | Python paketi: model, eğitim, değerlendirme |
| `native/` | Rust araçları: tokenizer, filter, subset, pack/unpack, ... |
| `scripts/` | Birleşik giriş noktaları + `colab_train/` VM araçları |
| `tests/` | Python birim testleri (CI: ubuntu-latest, CPU torch) |
| `data/` | Veri hattı aşamaları (gitignore'da; README izlenir) |
| `checkpoints/` | Eğitim çıktıları (gitignore'da) |
| `runs/` | Benchmark JSON'ları + SUMMARY (izlenir) |
| `docs/` | Yalnızca bu döküman |
| `archive/` | Eski `docs/` + `research/` içeriği (gitignore'da) |

## Sıradaki adımlar

1. 300m_max: healing → SFT (sft_v7) → bench_vllm_v2 döngüsü; hedef >63,02.
2. Faz 0 profiling — GPU bütçesi bekliyor (plan: `archive/docs/perf-plan.md`).
3. Uzun bağlam kolu: seq4096+, YaRN, statik ring-cache.
4. Türkçe matematik havuzunu büyütme (26,7M token'den) ve insan
   değerlendirme / alt-görev seti.

---

Bu döküman, 640 satırlık laboratuvar kaydının güncel duruma göre yeniden
yazılmış özetidir (2026-12-25); ayrıntılı tarihçe git geçmişinde bu dosyanın
önceki sürümlerindedir.
