# Dataset Ajanı Devir Dokümanı

Bu doküman veri üretim altyapısının dataset mühendisliği ajanına
devrini kapsar. Veri üretimi bu dokümandan sonra dataset ajanının
sorumluluğundadır; ana hat başka veri üretim görevi başlatmaz.

## Üretilmiş veri (mevcut durum)

| Kategori | TR token | EN token | Kayıt (manifest) |
| --- | --- | --- | --- |
| Programatik matematik v1 (150K/dil) + TR ek 350K | 26,70M (toplam tr/math) | 698,34M (toplam en/math) | tr/math: 8.712(GSM)+500.000(synth); en/math: 16.680(orig)+150.000(synth) |

- TR math toplamı 26,70M: GSM8K-TR-Gold 2,9M + sentetik 23,8M.
- EN math toplamı 698,34M: özgün 691,6M + sentetik ~6,7M.
- Sentetik kayıtlar `data/filtered/{tr,en}/math/` altında numaralı
  shard'larda, manifest satırları `category=math, confidence=0.99`.
- Tokenize edilmiş karşılıklar `data/tokenized/{tr,en}/math/*.btok`.
- Corpus toplamı (sentetik dahil): **~20,28B** (TR ~10,17B / EN ~10,11B).

## Üretim betiği: scripts/gen_synthetic_math.py

- **Öğretmensizdir:** cevaplar yapısal parametrelerden hesaplanır;
  hiçbir model çıktısı kullanılmaz.
- Türler: aritmetik, word problemler (alışveriş, değişim, gruplama,
  yüzde, mesafe, çevre, kâr, kalan), diziler, mantık (sıralama,
  hafta günü, teklik, kıyas geçerliliği), algoritmik (sıralama,
  maksimum, rakam toplamı, EBOB, faktoriyel, asal).
- Her kayıt `Soru:/Question: ... Cevap:/Answer: ... Çözüm:/Solution: ...`
  biçimindedir; çözüm adımı aritmetik ifadedir (`24*3` gibi).
- **Doğrulama:** her kayıt üretimde `verify_item`'dan geçer; aritmetik
  kaydedilmiş ifadeden `Fraction` ile yeniden hesaplanıp cevaba
  eşitliği zorunludur. Sıralama/maks/choice türleri özellik denetiminden geçer.
- **Dedup:** normalize metin SHA-256; üretim içi tekillik + havuzdaki
  mevcut *math* kayıtlarıyla karşılaştırma (`--append-pool`).
- **Kontaminasyon koruması:** eval sorularının ≥25 karakterlik
  desenleri (MC + insan eval kümeleri) üretilen metinde aranır; eşleşen atlanır.
- Kullanım:
  ```
  python scripts/gen_synthetic_math.py --append-pool --count-per-lang 150000
  python scripts/gen_synthetic_math.py --langs tr --count-per-lang 350000 --seed 777 --append-pool
  python scripts/gen_synthetic_math.py --out <dir>   # havuza eklemeden ham çıktı
  .venv tokenize: python scripts/tokenize_new_shards.py --lang tr --categories math
  ```
- Testler: `tests/test_sft_fix.py::SyntheticMathTests` (doğrulama,
  dedup tekilliği, kontaminasyon yokluğu).

## Bilinen sınırlılıklar (dataset ajanının iyileştirme alanı)

- Şablon çeşitliliği sınırlı (~30 şablon × parametre uzayı); tekrar
  oranı yüksek — near-dup taraması (MinHash) sentetiklerde koşulmadı.
- TR matematik hâlâ EN'nin çok altında (26,7M vs 698M); EN math
  havuzu az sayıda çok uzun web dokümanından oluşuyor (16.680 kayıt).
- Sınıflandırıcı (Rust `classify_record`) yalnız general/culture/history
  üretir; math/code dalları kaynak-betimlerin doğrudan yazımıyla oluşur.
  Yeni kategori yazımı için bu desen izlenmeli (numaralı shard + manifest).

## İlgili diğer dosyalar

- `scripts/download_corpus.py` — web kaynak indirme (HPLT/OSCAR/GSM hatları)
- `scripts/ingest_hplt_tr.py` — HPLT akışlı ingest (prefix parametreli: tur_Latn/eng_Latn)
- `native/src/lib.rs` — filter/classify_append/subset/pack araçları
- `docs/proje.md` — veri genişletme günlük girdileri
