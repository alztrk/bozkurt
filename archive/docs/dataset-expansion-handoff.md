# Bozkurt Dataset Engineering — Ajan Devir Dokümanı

Bu doküman, Bozkurt projesinin veri mühendisliği işini devralacak ajana mevcut
durumu, kuralları ve kaldığı yerden nasıl devam edileceğini anlatır. Ayrıntılı
çalışma kaydı `docs/dataset-expansion.md` dosyasındadır; bu belge özet + yönergedir.

Son güncelleme: 2026-12-19 · Dal: `dataset-expansion` @ `9aaafce`

## 1. Proje nedir

Bozkurt, yaklaşık 150M parametreli bir dil modeli projesidir ve amacı seçilmiş
görevlerde 1B–3B parametreli modellerle rekabet edebilmektir. Bu iş kolu yalnızca
**veri** ile ilgilenir: corpus büyüklüğü, kalite, bilgi yoğunluğu, çeşitlilik ve
muhakeme kapasitesi. Model mimarisi, eğitim motoru ve optimizer **başka ajanın**
sorumluluğundadır.

Kalıcı hedefler:

- İlk hedef: 30B kaliteli token; ikinci hedef: 40B.
- TR/EN yaklaşık %50/%50 denge; maksimum bilgi yoğunluğu ve muhakeme.
- Kalite düşürülerek sayı tamamlanmaz.

## 2. Çalışma alanları

| Yer | Rol |
|---|---|
| `D:\projects\bozkurt` | Ana repo, `main` dalı (ana ajan burada çalışır; son `5cd3288`) |
| `D:\projects\bozkurt-dataset` | Bu iş için ayrı worktree, `dataset-expansion` dalı |
| `D:\projects\bozkurt\data\dataset_expansion\` | Staging koleksiyonları (silinmemeli) |
| `origin` = https://github.com/alztrk/bozkurt | Push hedefi (`dataset-expansion` zaten uzakta) |

**Kurallar:** ana ajanın dosyalarını/kirli çalışma ağacını değiştirme; main'e
kontrolsüz merge yok; force push yok; GPU eğitimi başlatma; ücretli API/GPU
kullanma. Değişiklikleri küçük commit'lerle kendi dalına commit + push et.

## 3. Corpus durumu

### Mevcut corpus (data/tokenized) — 20.247B token

| Dil | Kategori | Token |
|---|---|---:|
| tr | math | 2.898M |
| tr | culture | 1.352B |
| tr | general | 4.175B |
| tr | history | 4.615B |
| tr | **toplam** | **10.146B** |
| en | math | 692M |
| en | code | 615M |
| en | culture | 2.415B |
| en | general | 3.639B |
| en | history | 2.741B |
| en | **toplam** | **10.101B** |

En büyük yetenek açığı: **TR matematik (2,9M)**; ardından mantık/bilim/SFT
kategorilerinin ayrı katman olarak bulunmaması.

### Staging koleksiyonları (ana corpus'a HENÜZ merge edilmedi)

`D:\projects\bozkurt\data\dataset_expansion\` altında:

| Koleksiyon | Train token | Eval token | İçerik / kaynak |
|---|---:|---:|---|
| `synth_v1` | 101.058M | 0.113M | Programatik sentetik, 800K doküman (TR 53.288M / EN 47.770M) |
| `synth_supp` | 4.101M | 3.745M | Bilim/kod/kavram/diyalog takviyesi, 80K doküman |
| `synth_v2` | 48.792M | 3.089M | Kotalı, 456.382 doküman (TR 26.015M / EN 22.777M), 60 aile |
| `finemath_v1` | 258.005M | 13.476M | FineMath-4+ (ODC-By), EN matematik |
| `openwebmath_v1` | 258.332M | 13.899M | OpenWebMath (ODC-By), EN matematik |
| `tr_numina_v1` | 75.431M | 4.003M | TR NuminaMath çevirisi (üst kaynak Apache-2.0) |
| **Toplam** | **746M** | ~38M | |

Merge edilirse toplam corpus: **20.993B** (TR 10.302B / EN 10.690B);
TR matematik ≈ 93,8M, EN matematik ≈ 1,22B. 30B hedefine kalan ≈ 9,0B.

Ayrıca `hf_cache/` (HF indirme önbelleği), `*.log` dosyaları ve
`sample_audit*.txt` örnek denetimleri burada bulunur.

## 4. Pipeline ve formatlar

**Akış (mevcut, yeniden kullanılıyor):** ham metin shard'ları
(`data/raw/<dil>/<kat>/`) → Rust `filter` binary (kalite: ≥200 bayt, ≥30 kelime,
≥%55 harf; normalize exact-dedup; `whatlang` dil etiketi) → `data/filtered/<dil>/<kat>`
+ `language_manifest.csv` → Rust `tokenizer encode-doc-dir` → BTID v2
(`data/tokenized/<dil>/<kat>`) → `subset.py` ile ölçülü alt kümeler.

**Tokenizer:** `data/tokenizer_16k_v2.vocab` (16K, TR+EN dengeli, BVOC formatı).
Token ID'leri: 0–255 bayt, 256 BOS, 257 EOS, 258 PAD, 259 UNK, 260+ öğrenilmiş.
**Tokenizer vocabulary/ID'lerini değiştirme.**

**BTID v2:** 20 baytlık başlık (`<4sHHIQ`: magic "BTID", version 2, reserved,
vocab_size, fingerprint) + little-endian uint16 token gövdesi. Token sayısı
`(dosya boyutu - 20) / 2`. Okuyucu: `src/bozkurt/dataset/btid.py`.

**Sentetik koleksiyon düzeni:**
```
<koleksiyon>/manifest.csv        # her doküman: doc_hash, split, lang, category,
                                # staging_category, subcategory, family, variant,
                                # difficulty, fmt, source, chars, tokens, shard, record
<koleksiyon>/summary.json        # kotalar, red istatistikleri, kabul dağılımı
<koleksiyon>/tokenized/<dil>/<math|code|general>/shard_NNNNN.btok   # train
<koleksiyon>/eval/<dil>/<math|code|general>/shard_NNNNN.btok        # holdout
```
`staging_category` mevcut (dil,kategori) katmanlarıyla uyumludur
(`subset.py` `CATEGORY_SHARES` bozulmaz); ince kategori yalnızca manifest'tedir,
tokenlar birden fazla kategoriye sayılmaz.

**Doğal ingest düzeni:** `<koleksiyon>/text/...` + `eval_text/...` (ara metin),
`tokenized/...` + `eval/...` (BTID), `ingest_meta.json` (istatistik, urller, lisans notu).

## 5. Kod: `scripts/dataset_expansion/`

| Dosya | Görev |
|---|---|
| `generators.py` | 22 çekirdek üreteç; `Example` dataclass; `is_holdout`/`holdout_key`; `skeleton`; `GENERATORS` (extra ailelerle genişletilir) |
| `generators_extra.py` | 10 ek aile (çok adımlı, istatistik, Bayes, tepe/limit/teğet, vektör/benzerlik/çokgen/çember, ivme/iş/güç/basınç, kimya, planlama, nedensel, takvim, veri yapıları) |
| `pack.py` | Üretim → doğrulama/dedup/holdout → BTID + manifest. Kategori eşikleri, iskelet haritası, kotalar, resume, crash-safe periyodik manifest flush |
| `ingest_finemath.py` | FineMath streaming ingest (kalite, benchmark-işaretçi eleme, dedup, tokenize) |
| `ingest_openwebmath.py` | Aynı akış OpenWebMath için |
| `ingest_tr_numina.py` | TR NuminaMath çevirisi (geçerlilik bayrakları + filtreler + dedup) |
| `audit.py` | BTID corpus denetimi: (dil,kategori) token sayıları |
| `quality_report.py` | Koleksiyon başına kalite/kaynak raporu (manifest + BTID) |
| `tests/test_dataset_expansion.py` | 5 test: tüm üreteçler, holdout, skeleton, pack roundtrip, uzamsal koordinat regresyonu |

Toplam **32 üreteç fonksiyonu / 60 alt kategori ailesi**. Aile hedefleri:
önce 100, sonra 250+ (yalnızca sayı değiştirenler aile sayılmaz).

### Üretim tasarım ilkeleri (korunmalı)

- **Plant → soru → bağımsız doğrulama:** çözüm önce kurulur; cevap ikame,
  brute-force, kesir aritmetiği, kısıtlı kod yürütmesiyle ayrı yoldan doğrulanır.
  Doğrulanamayan örnek yazılmaz.
- **Çeşitlilik:** aile × yapısal varyant × bağlam (24 TR + 24 EN isim vb.) ×
  zorluk (1–4) × format (`qa`, `doc`, `sft`). `sft` mevcut chat biçimini kullanır:
  `### Instruction:\n...\n\n### Response:\n...`.
- **Holdout şablon bazlı:** `md5(kategori|altkategori|varyant) % 10 == 0` → yalnız eval.
  Aynı şablon train ve eval'de olamaz.
- **Dedup:** normalize-hash exact; sayı-normalize iskelet başına kategori sınırı;
  mevcut math havuzlarına karşı exact dedup.
- Öğretmen model verisi (LLM üretimi) ile programatik öğretmensiz veri ayrı
  etiketlenir (`source` alanı). Şu ana kadar tüm sentetik veri programatiktir.

## 6. Komutlar

Ortam: venv `D:\projects\bozkurt\.venv`; `datasets`, `huggingface_hub`, `sympy`
kurulu. `pytest` global kurulumda (`pytest` komutu), venv'de modül olarak yok.
Aşağıdaki `python` = `D:\projects\bozkurt\.venv\Scripts\python.exe`.

```powershell
cd D:\projects\bozkurt-dataset
$env:PYTHONIOENCODING='utf-8'

# Sentetik üretim (kotalı)
python scripts\dataset_expansion\pack.py --out <dir> --vocab D:\projects\bozkurt\data\tokenizer_16k_v2.vocab `
  --count-per-lang 243000 --seed 20261216 --quota math=90000 --quota logic=60000 ...

# Doğal ingest (streaming, disk guard'lı)
$env:HF_HOME='D:\projects\bozkurt\data\dataset_expansion\hf_cache'
python scripts\dataset_expansion\ingest_finemath.py --out <dir> --max-docs 150000 `
  --tokenizer-bin D:\projects\bozkurt\native\target\release\tokenizer.exe `
  --vocab D:\projects\bozkurt\data\tokenizer_16k_v2.vocab --dedup-math-dir D:\projects\bozkurt\data\filtered\en\math

# Denetim / rapor
python scripts\dataset_expansion\audit.py --tokenized <dir>\tokenized
python scripts\dataset_expansion\quality_report.py <koleksiyon-dizini>

# Testler
pytest tests\test_dataset_expansion.py -q
```
(Worktree'de `data/tokenizer_16k_v2.vocab` izlenmediği için yoksa ana dizinden
kopyala: `Copy-Item D:\projects\bozkurt\data\tokenizer_16k_v2.vocab D:\projects\bozkurt-dataset\data\`.)

## 7. Kalite kuralları

Her yeni kaynak için: exact + near-duplicate + cross-source dedup, dil/encoding
doğrulama, spam/bozuk metin ve düşük bilgi yoğunluğu filtreleri, şablon tekrar
kontrolü, benchmark kontaminasyonu, kişisel veri filtresi, lisans doğrulama,
matematiksel/kod/olgusal doğruluk. Evaluation ve benchmark verisi eğitime
girmez; eval token'ları toplam eğitim token'ı sayılmaz. Lisansı belirsiz kaynak
corpus'a eklenmez; attribution manifestlerde korunur.

## 8. Açık sorunlar ve sıradaki en değerli işler

1. **Kategori-hedefli üretim seçimi:** synth_v2'de 9,73M/dil denemenin baskını
   `quota_full` (13,4M) oluşturdu. Dolan kategoriler için üretim yapmak israf;
   üreteç seçimi açık kotalara göre yapılmalı.
2. **Concept/dialogue şablon çeşitliliği:** kotalar iskelet sınırına takıldı
   (concept 2.580/15.000, dialogue 611/3.000). Yeni kavram/diyalog şablonları gerek.
3. **TR bilim/teknik doğal kaynak:** en büyük eksik. Açık ders notları,
   üniversite materyalleri, açık ders kitapları araştırılmalı; lisans tek tek
   doğrulanmalı. TR matematik için `ituperceptron/turkish-math-186k` kullanıldı;
   `kilicai/turkish-gsm8k-*` ailesi bağımsız aritmetik denetimi olmadan alınmaz.
4. **EN matematik devamı:** FineMath (`finemath-3plus` / `infiwebmath`) ve
   OpenWebMath'ın devam dilimleri; StreamingDownload + dedup aynı akışla.
5. **Aile genişletmesi:** 60 → 100 → 250+. Eksik alanlar: çok adımlı matematik,
   lineer cebir, kalkülüs, istatistik, olasılık, geometri, fizik, kimya,
   bilimsel veri yorumlama, algoritmik muhakeme, kod düzeltme, planlama,
   nedensel/uzamsal/zamansal muhakeme, kısıt çözümü.
6. **TR Numina metninde göreli görüntü linkleri** (mathpix CDN) gürültü olarak
   kalmış (55 shard'dan 37'sinde). Merge öncesi link temizliği önerilir.
7. **Merge prosedürü:** `docs/dataset-expansion.md` §6. Ana corpus'a ekleme ana
   ajanla koordineli yapılır (atomik indeks, rollback, checksum, train/eval izolasyonu).
8. **Snapshot sabitleme:** ana ajan bir corpus snapshot'ı seçince o sürüm değişmemeli.

## 9. Kaynak kullanımı ve sınırlar

- **Disk:** D: boş alan son ölçümde ~39,8GB (ana ajan da kullanıyor). Ingest
  script'leri 15GB altında başlamaz (`MIN_FREE_BYTES`). Büyük ham indirmelerden
  kaçın, streaming kullan, geçici dosyaları güvenle temizle, doğrulanmış BTID ve
  manifestleri koru.
- **RAM:** milyarlarca tokenı aynı anda yükleme; memmap/streaming kullan.
- **Ağ:** HF Hub anonim erişim (HF_TOKEN yok); rate limit olabilir.
- **HF_HOME** staging altındaki `hf_cache`'e yönlendirilir.
- Sebep ne olursa olsun mevcut corpus'u veya ana ajanın dosyalarını silme.

## 10. Devralırken ilk adımlar

1. `docs/dataset-expansion.md` dosyasını baştan sona oku (denetim, kaynak tabloları,
   düzeltmeler, sınırlılıklar).
2. `git log --oneline` ve `git status` ile dalın durumunu doğrula.
3. `pytest tests\test_dataset_expansion.py -q` çalıştır.
4. En büyük açığı belirle (§8) ve o açığı kapatan kaynağa/üretime geç.
5. Her adımda: doğrula → ölç → dokümante et → commit + push → sonraki açık.

Bir ara hedef tamamlanınca durma; 30B tamamlanana kadar döngü sürer.
