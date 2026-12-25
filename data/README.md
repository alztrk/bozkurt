# Veri düzeni

| Alt dizin | İçerik |
| --- | --- |
| `raw/<dil>/<kategori>/` | Ham metin shard'ları (dil: `tr`/`en`; kategori: `code`, `math`, `history`, `culture`, `general`) |
| `filtered/` | Rust filtresinden geçmiş metin shard'ları + `language_manifest.csv` |
| `tokenized/` | BTID biçiminde belirteç shard'ları (eğitimin okuduğu girdi) |
| `tokenizer_16k_v2.vocab` | Öğrenilmiş sözlük (TR+EN dengeli, 16K) |

Bu dizindeki dosyalar `.gitignore` ile dışarıda tutulur; yalnızca bu README izlenir.

## Provenance

- Lisans kuralı: yalnızca **MIT** (HF kartı `license: mit`).
- Diller: Türkçe ve İngilizce, token sayısı eşit hedefleniyor.
- Kategoriler: kod, matematik, tarih, kültür.
- Ayrıntılı plan ve doğrulanmış aday listesi: `archive/research/corpus-plan.md`
  (2026-12-13 HF API doğrulaması).
- Etkin kaynaklar: `openai/gsm8k`, `EleutherAI/hendrycks_math`,
  `berhaan/Turkish-gsm8k`, `NumanKaanKaratas/turkish-sentences` (MIT);
  istisna onaylı: Wikipedia TR/EN (CC BY-SA), The Stack (izin-veren içerik,
  kapılı), Fine-News TR (lisans etiketsiz). Ayrıntılar: `archive/research/corpus-plan.md`.
- İndirme: `scripts/dataset_expansion/ingest.py` (HF dataset akışı) ve
  `scripts/dataset_expansion/scrape.py` (web); `requirements-corpus.txt`
  kurulumu gerekir.

Dil etiketi: filtre adımı her kabul edilen kayda `tr`/`en` etiketi üretir
(`language_manifest.csv`); ham dosyalar tek başına dil bilgisi taşımaz.
