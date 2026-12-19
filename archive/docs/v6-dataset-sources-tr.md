# V6 Türkçe Veri Kaynağı Araştırması (doğrulanmış adaylar)

Kaynak: paralel araştırma ajanı, HF API (`/api/datasets/<id>`) kart doğrulaması,
2026-12-19. Hiçbir dosya indirilmedi. Kararlar: KULLAN / BEKLE / RED.
Not: Bu liste lisans etiketi doğrulamasına dayanır; içerik kalitesi örneklem
denetimi olmadan corpus'a alınmaz.

## Yüksek öncelikli adaylar

| id | Lisans | Dil | Kategori | Boyut (kart) | Karar |
|---|---|---|---|---|---|
| `hasankursun/turkish-corpus-100b` | Apache-2.0 | tr(+en) | Pretrain + SFT | ~159GB / ~105B tok | KULLAN |
| `137N/zlm-turkish-pretrain` | CC-BY-SA-4.0 | tr | Web+akademik+tez+wiki+STEM, dekontamine | ~484GB / ~89B tok | KULLAN (SA) |
| `Uunan/turkish-knowledge-sft` | Apache-2.0 | tr | Bilgi SFT | ~3,4GB | KULLAN |
| `zonay/turkish-instruct-50k` | Apache-2.0 | tr/en | Talimat, çok-tur, tool | 214MB / 70K | KULLAN |
| `zonay/turkish-code-tasks` | Apache-2.0 | tr | Kod (sandbox doğrulamalı) | 1K–10K | KULLAN |
| `zonay/turkish-verified-math` | Apache-2.0 | tr | Matematik (üçlü doğrulanmış) | 6.089 | KULLAN |
| `merve/turkish_instructions` | Apache-2.0 | tr | Talimat | 334MB | KULLAN |
| `tascib/turkish-instruction` | CC-BY-SA-4.0 | tr | Talimat | 985MB | KULLAN (SA) |
| `barandinho/turkish-reasoning-distilled-sft` | Apache-2.0 | tr | Muhakeme SFT | 1M–10M | KULLAN |
| `cisimcik/turkish-chat-max-25k` | Apache-2.0 | tr/en | Diyalog | 24,5K | KULLAN |
| `oztrkoguz/Open_Math_Instruct_Turkish` | MIT | tr | Matematik | 1K–10K | KULLAN |
| `veripazari/Turkish-STEM-DPO-Dataset` | Apache-2.0 | tr | STEM DPO | 117MB | KULLAN |
| `DevHunterAI/turkish-science-data` | CC-BY-4.0 | tr | Fizik/kimya/biyo | ~214MB | KULLAN |
| `DevHunterAI/turkish-math-data` | CC-BY-4.0 | tr | Matematik | 1M–10M | KULLAN |
| `mramazan/nvidia-nemotron-model-reasoning-dataset-turkish` | CC-BY-4.0 | tr/en | Mantık/muhakeme | 1K–10K | KULLAN |
| `umutertugrul/turkish-academic-theses-dataset` | CC-BY-4.0 | tr/en | Akademik özet (YÖK tez) | ~3,1GB / ~650K | KULLAN (gated: auto) |
| `avometre/turkish-wikipedia-qa` | CC-BY-SA-3.0 | tr | Wiki QA | 100K–1M | KULLAN (SA) |
| `kaan39/turkish-wikipedia-dataset-clean` | CC-BY-SA-4.0 | tr | Wikipedia | 100K–1M | KULLAN (SA) |
| `momererkoc/turkish-socratic-tutoring-dialogues` | CC-BY-4.0 | tr | Eğitim diyalog | 488 | KULLAN |
| `3nesdeniz/turkish-daily-dialogues-5k` | CC-BY-4.0 | tr | Günlük diyalog | 5K | KULLAN |
| `korkmazemin1/turkish-education-dataset` | Apache-2.0 | tr | Eğitim QA | ~17,6K | KULLAN |
| `berhaan/Turkish-CodeAlpaca-20k` | CC-BY-4.0 | tr | Programlama | 20K | KULLAN |
| `alztrk/turkish-code-instructions` | MIT | tr | Programlama | 1K–10K | KULLAN |

## Beklemede (lisans/koşul doğrulanamadı)

`the-turkish-commons/the-turkish-commons` (belge bazlı karışık lisans),
`erenfazlioglu/turkish-instruct-reasoning-dpo-3.4m` (other),
`bugrabilge/Bilge-Turkish-CoT-50K` (gemma şartları),
`ituperceptron/turkish-math-186k` (lisans yok; üst kaynak Apache-2.0 — zaten
tr_numina_v1 olarak işlendi), `ituperceptron/turkish-general-reasoning-28k`,
`erayalp/easy|medium_turkish_math_reasoning`, `enesbasduvar/TurkishAcademic-Dataset`
(GPL), `bezir/turkish_exam_instructions`, `denyser/Turkish_Books`,
`Q-bert/mmlu-turkish` (yalnız eval).

## Red

`bysismo/Turkish-Python-instruction`, `bysismo/Turkish-instruction-3m_Soru_Cevap`,
`hcsolakoglu/turkish-wikipedia-qa-4-million`, `Uunan/turkish-cuisine-qa`
(hepsi NC); `alibayram/turkish_mmlu` (NC+ND + benchmark), `AYueksel/TurkishMMLU`,
`Holmeister/TurkishMMLU` (benchmark).

## Kontaminasyon riski (eğitime sokma)

`alibayram/turkish_mmlu`, `alibayram/turkish-mmlu-pro-preview`,
`AYueksel/TurkishMMLU`, `Holmeister/TurkishMMLU`, `Q-bert/mmlu-turkish`,
`turkish-db/turkish-grammar-mmlu`, `erayalp/turkish_mmlu_with_reasoning`,
`gsaltintas/translated-turkishmmlu_*`. `ecloudtech/TurkishMMLU-Kirlilik`
dekontaminasyon referansı olarak değerlidir.

## Kurum / açık ders materyali

OpenStax TR sürümü doğrulanamadı (yalnız EN, CC-BY). TÜBA UADMK, YÖK Dersleri,
Anadolu Üniversitesi Açıköğretim (1.046 kitap, 12.289 sunum), ODTÜ/Ankara/
Hacettepe/Atatürk/İstinye ADM: kapsam geniş ancak lisanslar tek tek
doğrulanmadı → BEKLE. `mevzuat.gov.tr` resmi metinleri `the-turkish-commons`
içindeki `pd_official` alt kümesiyle gelir. `data.gov.tr` lisansı doğrulanmadı.

## Önerilen sıra

1. `hasankursun/turkish-corpus-100b` (doğal TR, Apache-2.0) → streaming dilim
   ingest, mevcut kalite/dedup pipeline'ıyla. Disk sınırı nedeniyle dilimli.
2. `merve/turkish_instructions` + `zonay/*` (küçük, yüksek kalite, Apache-2.0).
3. `DevHunterAI/turkish-science-data` + `veripazari/Turkish-STEM-DPO-Dataset`.
4. `137N/zlm-turkish-pretrain` (SA yükümlülüğü ve boyut nedeniyle dilimli).
