# Veri Kaynakları ve Lisans Envanteri (V7)

Tarih: 21.12.2026. Kaynaklar dokümanlardan (`research/corpus-plan.md`,
`docs/dataset-expansion-handoff.md`, `docs/v6-dataset-sources-*.md`,
`docs/proje.md`) ve commit geçmişinden çıkarıldı; lisans etiketleri
Hugging Face API kartlarından doğrulandı. Bu dosya yeniden dağıtım
kararı için temel envanterdir.

## Ana corpus (data/tokenized_v7 içinde)

| Kaynak | Lisans (HF kartı) | Kullanım | Not |
|---|---|---|---|
| HPLT 3.0 (data.hplt-project.org) | CC0 | TR + EN web metni, corpus'un büyük kısmı | Kalite-sıralı WDS shard'ları; `scripts/ingest_hplt_tr.py` |
| temiz-OSCAR 2301 (`turkish-nlp-suite/temiz-OSCAR`) | CC-BY-SA-4.0 | TR web metni | `scripts/ingest_oscar_tr.py` |
| Wikipedia-TR | CC BY-SA | TR genel/tarih/kültür | Kullanıcı kararıyla onaylandı (corpus-plan.md §3) |
| Fine-News TR (300K haber) | Lisans etiketi yok | TR tarih/kültür ikincil kaynak | corpus-plan.md §3.3'te risk not edildi |
| `hasankursun/turkish-corpus-100b` | Apache-2.0 | TR web (staging `tr_web_v5-v7`) | `ingest_parallel.py`, ~159 GB kartta |
| The Stack (`bigcode/the-stack`) | other (kapılı; içerik izin veren lisanslarla filtreli) | EN kod | Streaming örnekleme; HF etiketi `other` |
| OpenWebText2 (`segyges/OpenWebText2`) | MIT | EN genel | İlk N kayıt akışla |
| Wikipedia-EN | CC BY-SA | EN genel | `4f4679f` wiki-en havuzu |

## Staging / takviye (data/dataset_expansion altında, ana corpus'a seçilerek girdi)

| Koleksiyon | Kaynak | Lisans | İçerik |
|---|---|---|---|
| `finemath_*`, `finemath3_*`, `en_finemath_v*` | `HuggingFaceTB/finemath` (3+/4+) | ODC-By | EN matematik |
| `openwebmath_v*` | OpenWebMath | ODC-By | EN matematik |
| `openstax_*` | OpenStax ders kitapları (crawl) | CC-BY | EN bilim |
| `en_code_csn_v1` | CodeSearchNet | other (dosya başına izin veren lisanslar) | EN kod (Python) |
| `tr_numina_v1` | NuminaMath-CoT çevirisi (`AI-MO/NuminaMath-CoT`) | Apache-2.0 (üst kaynak) | TR matematik |
| `synth_v1`, `synth_v2`, `synth_supp` | Bozkurt programatik üreticileri | MIT (bizim) | Sentetik TR+EN (60 aile) |
| `tr_zlm_smoke` | `137N/zlm-turkish-pretrain` | CC-BY-SA-4.0 | Yalnız smoke test (300 doküman); corpus'a girmedi |

## Küçük derlemler (`scripts/download_corpus.py`)

| Kaynak | Lisans | Kullanım |
|---|---|---|
| `openai/gsm8k` | MIT | EN matematik |
| `EleutherAI/hendrycks_math` | MIT | EN matematik |
| `berhaan/Turkish-gsm8k` | MIT | TR matematik |
| `Yigit-Karaman/GSM8K-TR-Gold` | Kart doğrulanmadı | TR matematik |
| `NumanKaanKaratas/turkish-sentences` | MIT | TR cümle derlemi (kalite uyarısı corpus-plan.md'de) |

## Yeniden dağıtım değerlendirmesi

- **Metin corpus'unu public yayınlamak şu an tek lisans altında mümkün değil:**
  karışık lisanslar var. CC0/MIT/Apache-2.0/ODC-By kısımlar atıfla
  yayınlanabilir; CC-BY-SA kısımlar (temiz-OSCAR, Wikipedia) share-alike
  yükümlülüğü getirir; The Stack `other`/kapılı koşullara tabidir ve
  Fine-News TR lisanssızdır.
- **Güvenli öneri:** Public paylaşım için ya (a) kaynak bazında ayrıştırılmış
  alt kümeler (ör. yalnız CC0 HPLT + ODC-By matematik) ya da (b) yalnız
  aggregate metadata + tokenizer yayını. Şu an (b) yapıldı:
  `alztrk/bozkurt-v7-tokenizer-index`.
- Tam corpus `alztrk/bozkurt-v7-tokenized` reposunda **private** yedektir;
  public'e açmadan önce kaynak başına lisans uyumluluğu netleşmeli.

## Yedekleme durumu (kararlar, 21.12.2026)

| Veri | Karar | HF |
|---|---|---|
| tokenizer, ana indeks, havuz manifestleri | public | ✅ `alztrk/bozkurt-v7-tokenizer-index` |
| `tokenized_v7`, `v7_index` | private yedek | ✅ `alztrk/bozkurt-v7-tokenized` (35 GB doğrulandı) |
| `data/filtered` (78 GB ham metin) | arsiv iptal, yerelde silindi | HF private kotasi yetmedi; `tokenized_v7` metni birebir geri verebildigi icin kayip yok |
| Holdout (`subsets_v7/holdout`, `notes/holdout.packed`) | private yedek; **asla public** | yükleniyor |
| `data/dataset_expansion` (staging) | yerelde kalır (havuzlar işaret ediyor) | - |
| `data/benchmarks` | hiç yüklenmez (kontaminasyon) | - |

