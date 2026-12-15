# V6 Hazırlık Denetimi (2026-12-15)

GPU'suz denetim. Kapsam: Faz 0 betiği uyumu, SFT validation düzeltmesinin
tüm eğitim yollarına uygulanışı, checkpoint altyapısı güvenilirliği.

## 1. Faz 0 betiği uyumu (`scripts/colab_perf_phase0.py`)

- `run_benchmark` imzası betiğin tüm parametreleriyle uyumlu
  (optimizer_name, muon_ns, muon_batched_ns, adamw_foreach,
  fused_rms_norm, rope_cache, timing_segments, chunked_head,
  compile_mode, profile) — inspect ile doğrulandı.
- CPU smoke testi (50M, hybrid, tüm perf flag'leri, chunked yol):
  hata vermeden tamamlandı. Segment zamanlaması CPU'da devre dışı
  (CUDA'ya bağlı, VM'de aktif olur); `optimizer` anahtarı yalnız
  timing açıkken yazılır — script bunu okumuyor, sorun yok.
- Graph-break kontrolü subprocess'i seq512 kullanır: Hybrid FP
  pencere 512 = max_seq_len 512 sınırda geçerli (config doğrulaması geçti).
- Güvenlik kapısı: başka `bozkurt.train` süreci algılanırsa betik başlama —
  ternary'nin yeni oturumda kazara üstüne yazma riski yok.
- Bilinen sınırlılıklar:
  - P0 koşuları aynı süreçte ardışık; torch.compile önbelleği süreç
    içinde paylaşılır, ölçüm sırası bu yüzden compile-maliyetini
    yalnız ilk koşuya yazar (raporda "derleme+warmup" ayrıca tahmin edilir).
  - Baseline veri yolu `/content/data50m4` (v5 altkümesi); hız ölçümü
    için yeterli, corpus kimliğine duyarlı değildir.
  - `summarize` adım gecikmesi b32×2048 varsayar; tüm koşular bu biçimde.

## 2. SFT validation düzeltmesi — yol bazında denetim

| Yol | Eğitim kaybı | Validation | Durum |
| --- | --- | --- | --- |
| completion + fused CE (Liger, ignore_index) | maskeli ortalama | maskeli chunked | Eşdeğer formül; GPU paritesi Faz 1'de |
| completion + chunked (fused yok) | maskeli chunked | maskeli chunked | Birebir aynı fonksiyon |
| completion + compile trunk | derli gövde + maskeli | derli gövde + maskeli | Aynı gövde yolu |
| completion + prefetch | maskeli (3'lü tuple pin'li) | doğrudan (prefetch'siz) | Sıra determinizmi testli |
| completion + grad accum >1 | mikrobatch başına maskeli | maskeli | Uygulanır |
| completion + MTP | yasak (raise) | — | Korunuyor |
| completion + document modu | yasak (raise) | — | Korunuyor |
| completion dışı yollar | değişmedi | değişmedi | Geriye uyumlu |

Eşdeğerlik kanıtı: `ignore_index`'li CE ile maskeli ortalama CPU'da
birebir testli (`CompletionMaskTargetTests`); entegrasyon testinde
maskeli validation kaybının eğitimle düştüğü doğrulandı.

## 3. Kalıcı checkpoint altyapısı denetimi

- **Checksum:** Yazım anında hesaplanır (`.sha256` yan dosyası, atomik);
  okuma anında `_restore_latest_valid_mirror` doğrulamadan geçirir;
  uyuşmazlıkta kayıt atlanır ve uyarı basılır.
- **Retention:** Adım-adı sözlük sırası (6 haneli sıfır dolgusu) sayısal
  sırayla aynıdır; sidecar'lar ana dosyayla birlikte silinir.
- **Resume güvenilirliği:** (i) birincil dosya varsa auto-resume onu
  kullanır (atomik yazım → ya eski ya yeni tam kopya); (ii) birincil
  yoksa en yeni checksum-doğrulamalı ayna geri yüklenir (testli);
  (iii) mevcut resume doğrulamaları (fingerprint, ayar uyumu) her iki
  yolda da çalışır.
- **Yarış durumu:** enqueue anında hardlink snapshot; çapraz-aygıt
  yedeği senkron kopya (bloklar ama doğru). Kopya işi tek thread,
  adım sırası korunur; eğitim sonu `shutdown(wait=True)` bekler.
- **Başarısızlık:** stderr + metrics olayı + koşu sonu `RuntimeError`.
  Bilinen sınır: eğitim ortasında sert çökme (negatif sonsuz) olursa
  bekleyen mirror işleri süreç çıkışında executor kancasına kalır;
  en kötü hâlde son checkpoint'in aynası eksik olabilir — birincil
  dosya ve bir önceki ayna sağlam kalır.
- **Kalıcılık uyarısı:** mirror `/content` (drive dışı) ise açılışta
  uyarı basılır. Kalıcı kullanım için hedef `/content/drive/...` veya
  VM dışı yoldur; Faz 0/ana koşuda bu kontrol listeye girer.

## 4. Kalan riskler

- Liger sürüm imzası VM'de doğrulanmadı (ignore_index yalnız maskeli
  yolda geçiliyor; eski sürümde o kol TypeError verir — Faz 0'da
  imza kontrolü ilk işler arasında).
- Mirror geri yükleme yalnız birincil yokken devreye girer; birincil
  bozuk (atomik yazım bunu engeller ama disk bozulması hariç) ise
  resume yükleme hatası verir — checksum'lı mirror'a manuel düşüş
  dokümante prosedür olarak kalır.
