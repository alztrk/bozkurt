# V6 Corpus Entegrasyon Prosedürü (ana eğitim ajanıyla koordineli)

Amaç: staging koleksiyonlarını, ana corpus'u bozmadan, doğrulanabilir, atomik ve
geri alınabilir biçimde `data/tokenized` havuzuna eklemek. Bu prosedür
onay beklemez ama **ana ajanın çalışmadığı bir anda** (aktif eğitim/tokenization
yokken) uygulanır.

## 0. Ön koşullar

- [ ] Tokenizer kararı verildi ve donduruldu (`docs/v6-tokenizer-comparison.md`).
      Karar BPE-X ise tüm staging yeniden tokenize edilmeden merge yapılmaz.
- [ ] `Get-PSDrive D` boş alan ≥ 30GB (script'ler 15GB altında durur).
- [ ] Aktif eğitim/tokenization süreci yok:
      `Get-CimInstance Win32_Process -Filter "Name='python.exe'"`.
- [ ] Ana ajanın kirli çalışma ağacına yazılmıyor; işlemler ayrı worktree'de.

## 1. Snapshot (değişmez sürüm)

Her koleksiyon sürümlenir ve dondurulur:

```
data/dataset_expansion/<koleksiyon>/
  manifest.csv             # doküman bazlı meta
  summary.json             # kaynak, lisans, filtre, red istatistikleri
  SHA256SUMS               # tüm .btok + manifestler
  FROZEN                   # {"frozen_at": ..., "source_commit": ...}
```

`SHA256SUMS` üretimi ve doğrulaması:

```powershell
Get-ChildItem <dir> -Recurse -File -Filter *.btok | Get-FileHash -Algorithm SHA256 |
  ForEach-Object { "$($_.Hash.ToLower())  $($_.Path.Substring(<dir>.Length+1))" } |
  Set-Content <dir>\SHA256SUMS
# dogrulama
Get-Content <dir>\SHA256SUMS | ForEach-Object {
  $h,$p = $_ -split '  ',2
  if ((Get-FileHash "<dir>\$p" -Algorithm SHA256).Hash.ToLower() -ne $h) { "FAIL $p" } }
```

Bir snapshot bir kez eğitim için seçildikten sonra **değişmez**: yeni veri aynı
dizine eklenmez, yeni sürüm dizini açılır (`..._v2`).

## 2. Exact (cross-corpus) dedup

- Staging koleksiyonların doküman hash'leri manifest/`ingest_meta.json`'da
  bulunur; doğal ingest'ler `data/filtered/<dil>/<kat>` metnine karşı zaten
  dedup edildi (`scan_existing_hashes`).
- Yeni bir koleksiyon için merge öncesi son kontrol:

```powershell
python scripts/dataset_expansion/quality_report.py <koleksiyon>
# hash kesisimi: staging manifest hash'leri ile ana havuz manifestleri
```

- Ana havuz metnine karşı ek exact dedup gerekirse ingest betiği
  `--dedup-dirs <ana filtreli dizin>` ile yeniden çalıştırılır (kopya üretmez;
  yalnız kabul edilmeyenleri eler).
- Rust `filter` dış hash kümesi alamaz; bu yüzden cross-corpus dedup Python
  hash kümesiyle yapılır (bkz. `pack.scan_existing_hashes`).

## 3. Near-duplicate denetimi

Merge adayı shard'larda MinHash taraması (ölçülen: 300K kayıt 1,04 s, 86MB):

```powershell
dedup_audit.exe <aday_dizin> minhash 300000
```

Doğrulanmış çiftler (≥0,8) raporlanır; yüksek oran varsa aday dilim seçilir.

## 4. Tokenizer parmak izi doğrulaması

Her shard'ın BTID başlığındaki `fingerprint` = `fnv1a64(vocab dosyası)` olmalı:

```python
from bozkurt.dataset.btid import load_shard, fingerprint_of_vocab
fp = fingerprint_of_vocab("data/tokenizer_16k_v2.vocab")
s = load_shard("<shard>.btok", expected_fingerprint=fp)  # uyusmazsa ValueError
```

## 5. BTID format doğrulaması

`load_shard` magic/version/token-aralığı kontrolü yapar; her shard için
`document_spans()` BOS/EOS dengesini doğrular (eşit değilse hata verir).
Ek olarak `(boyut-20) % 2 == 0` ve `max(token) < vocab_size`.

## 6. Train/eval izolasyonu

- `eval/` ağacı **asla** `data/tokenized` altına kopyalanmaz.
- Holdout kuralı doküman hash'ine bağlıdır (`subset.py`: %5 global holdout;
  sentetikte şablon bazlı). Eval dokümanları train ile aynı hash kümesinde
  olamaz; merge öncesi iki yönlü kesişim 0 olmalı.
- Benchmark setleri (MMLU-TR, HumanEval, MBPP, GSM8K test vb.) corpus'a
  girmez; kontaminasyon taraması ingest filtrelerinde (`BANNED`) mevcuttur.

## 7. Atomik indeks güncellemesi

1. Hedef kategori dizinindeki en büyük shard indeksini bul: `N`.
2. Staging shard'ları `start_index = N+1` ile yeni adlara kopyala/tokenize et
   (`tokenize_new_shards.py` mantığı; **hiçbir mevcut dosya ezilmez**).
3. Manifest satırlarını önce yedekle, sonra appenda yaz (shard'lar önce,
   manifest sonra).
4. Yazım tmp + rename ile atomik olur (`pack.py`, `ingest_*` bunu yapar).
5. Yeni shard'lar için `SHA256SUMS` güncelle.

## 8. Rollback

Merge öncesi:

```powershell
Copy-Item data/filtered/<dil>/language_manifest.csv <yedek>
Get-ChildItem data/tokenized/<dil>/<kat> -Filter *.btok | Measure-Object   # N kaydi
```

Geri alma: `N`'den büyük indeksli shard'ları sil, manifest'i yedekten geri yükle.
Eğitim checkpoint'i eski tokenizer/corpusla uyumludur; yeni snapshot ile eğitime
başlanmışsa checkpoint de o snapshot'la eşleşir (doküman hash tabanlı holdout
sayesinde veri sızıntısı olmaz).

## 9. Dağılım denetimi (merge öncesi/sonrası)

```powershell
python scripts/dataset_expansion/audit.py --tokenized data/tokenized
python scripts/dataset_expansion/quality_report.py <koleksiyon>
```

Raporlananlar: benzersiz token, doküman sayısı, dil/kategori/alt kategori
dağılımı, aile sayısı, zorluk dağılımı, doğrulama başarı oranı, exact/near-dup
oranı, şablon çeşitliliği, benchmark kontaminasyonu, disk tüketimi, doğal/
programatik/öğretmen ayrımı. **Eval token'ları toplam eğitim token'ına sayılmaz.**

## 10. Snapshot sabitleme

Seçilen snapshot:

```powershell
attrib +R data/tokenized  # veya snapshot dizini
Get-ChildItem data/subsets/<boyut>/manifest.json   # subset manifesti surumlenir
```

`docs/dataset-expansion.md`'ye snapshot tarihi, token sayısı, vocab fingerprint
ve SHA256SUMS özeti yazılır. Bundan sonra yeni veri yeni sürüme gider.

## 11. Tokenizer değişiminde ek adımlar

Yeni tokenizer seçilirse (checkpoint uyumluluğu gerekmez):
1. Tüm canonical metin (raw/filtered) yeni sözlükle yeniden encode edilir
   (ölçülen: tam corpus 78GB metin → 15,671B token, ~8 worker).
2. Yeni BTID'ler yeni kök altında (`data/tokenized_v2`) tutulur; eski kök
   silinmeden doğrulama yapılır.
3. Eval holdout aynı doküman-hash kuralıyla yeniden üretilir.
4. Eski checkpoint'ler kullanılmaz; eğitim sıfırdan başlar (bilinçli kabul).
5. Doğrulama sonrası eski tokenized kök, disk kazanımı için arşivden çıkarılır
   (yalnız canonical metin kaldığından yeniden üretilebilir).
