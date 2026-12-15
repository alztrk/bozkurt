# Bozkurt Dataset Expansion — Denetim ve Çalışma Kaydı

Bu belge, `dataset-expansion` dalında yürütülen veri genişletme çalışmalarının
(denetim, kaynak araştırması, programatik üretim, doğal kaynak ingest'i) yaşayan
kaydıdır. Sayılar BTID dosya boyutlarından (`(boyut-20)/2` token) ve üretilen
manifestlerden doğrulanmıştır; tahminler ayrıca işaretlenir.

## 1. Mevcut corpus denetimi (2026-12-15)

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
| | **GENEL TOPLAM** | **20.247B** |

Filtrelenmiş kayıt sayıları (`language_manifest.csv`): TR math 158,712;
EN math 166,680; EN code 2,442,134.

**Kritik açıklar:** TR matematik fiilen yok (2,9M token). Mantık/muhakeme, bilim,
soru-cevap ve diyalog ayrı kategoriler olarak mevcut değil; `general` havuzu
içinde anahtar-kelime ile kabaca etiketleniyor (history > culture > general).
30B hedefi için gereken ~9,85B token'ın genel web/tarih/kültürden değil,
muhakeme-ağırlıklı kaynaklardan gelmesi gerekir.

**Pipeline (mevcut, korundu):** ham metin shard'ları (`data/raw/<dil>/<kat>/`)
→ Rust `filter` binary (kalite: ≥200 bayt, ≥30 kelime, ≥%55 harf; normalize
exact-dedup; `whatlang` dil etiketi) → `data/filtered/<dil>/<kat>` +
`language_manifest.csv` → Rust `tokenizer encode-doc-dir` → BTID v2
(`data/tokenized/<dil>/<kat>`, 16K vocab, fingerprint korumalı) →
`subset.py` ölçülü alt küme. Bu çalışmada hiçbir mevcut dosya değiştirilmedi;
yeni veriler ayrı staging dizinlerine yazıldı.

**Disk kısıtı:** D: üzerinde ~57GB boş alan. 10B token ≈ 20GB BTID + ham metin
ayni anda tutulursa ~40GB+ yer; bu yüzden üretim streaming/sınırlı-bütçeli
çalışır, ham veri tokenize edildikten sonra ayrıca saklanmaya devam edebilir
ama corpus'a ekleme ana ajanın koordinasyonuyla yapılır.

## 2. Kaynak araştırması (lisans doğrulaması HF API üzerinden, 2026-12-15)

| Kaynak | Lisans | Dil | Kategori | Boyut (kart) | Karar |
|---|---|---|---|---|---|
| `HuggingFaceTB/finemath` (finemath-4plus) | **ODC-By** | en | matematik (eğitimsel web) | 18GB parquet / ~17B token (kendi tokenizer'ı) | **KULLANILDI** (bkz. §4). Atıf gerekli. |
| `open-web-math/open-web-math` | ODC-By | en | matematik | 16GB / 14,7B token | Yedek kaynak (FineMath sonrası, gerekirse). |
| `HuggingFaceTB/smoltalk` | kartta lisans etiketi yok; alt kaynaklar karışık (Magpie vb.) | en | SFT/diyalog | ~1M örnek | **RED** — lisans belirsizliği giderilene kadar corpus'a alınmadı. |
| `openai/gsm8k`, `EleutherAI/hendrycks_math` | MIT (mevcut kullanım) | en | matematik | küçük | Zaten corpus'ta; `hendrycks_math` test bölümü benchmark kontaminasyonu riski taşır — yeni eklemede yalnız train, o da dedup sonrası. |
| `berhaan/Turkish-gsm8k` | MIT | tr | matematik | ~8,5K örnek | Zaten corpus planında var; ek küçük kazanç. |
| `kilicai/turkish-gsm8k-perfect-tr-15k` vb. | Apache-2.0 etiketi var ancak kart "ML Intern ile üretildi" diyor; kardeş repolar %28 hatalı / ASCII bozulması nedeniyle deprecated işaretli | tr | matematik SFT | 15K | **BEKLEMEDE** — aynı üreticinin önceki sürümleri hatalı bulunduğundan bağımsız doğrulama (aritmetik çözüm denetimi) olmadan alınmaz. |
| CK-12, Khan Academy vb. | CC BY-NC / belirsiz | — | — | — | **RED** (ticari uyumsuzluk riski / açık lisans yok). |
| Wikipedia TR/EN, HPLT, OSCAR | CC BY-SA / mevcut | tr+en | genel | büyük | Zaten ana havuzda; "genel web artırma" kısıtı nedeniyle bu çalışmada yeni çekilmedi. |
| OpenStax ders kitapları | CC BY 4.0 | en | üniversite dersleri | kitap başına | Sonraki aşama adayı (PDF metin çıkarımı + bölüm bazlı lisans notu gerekir); bu oturumda başlanmadı. |
| arXiv toplu metni | makale bazlı, karışık | en | bilim | büyük | **RED** (toplu lisans belirsiz). |

Benchmark kontaminasyonu koruması: FineMath ingest'inde `gsm8k`, `hendrycks`,
`MATH-500`, `minerva_math`, `svamp`, `mathqa` vb. işaretçileri içeren dokümanlar
elenir; mevcut EN math havuzuna karşı exact-dedup uygulanır.

## 3. Programatik sentetik üretim motoru

`scripts/dataset_expansion/generators.py` + `pack.py`. Model öğretmenine
dayanmayan, **deterministik ve doğrulanmış** üretim:

- **Plant→soru→bağımsız doğrulama:** çözüm önce kurulur (örn. kökler), soru
  bundan türetilir, cevap ikame / brute-force (tüm yollar, tüm permütasyonlar,
  doğruluk tablosu, zar sonuçları) / kesir aritmetiği / kısıtlı kod yürütmesi
  ile bağımsız yoldan doğrulanır. Tutmayan örnek yazılmaz.
- **Aileler:** doğrusal denklem/sistem, kuadratik (kök/Vieta/diskriminant),
  yüzde/bileşik faiz, diziler, olasılık/kombinatorik, geometri, türev/integral,
  matris/determinant/fonksiyon bileşimi, sayı teorisi (OBEB/OKOK/mod/tabans);
  önerme mantığı (modus ponens/tollens, sonuç-onaylama yanılgısı), doğruluk
  tablosu, sıralama, kısıt ataması, kümeler, uzamsal/zamansal muhakeme, en kısa
  yol; kod çıktısı tahmini, özyineleme, ikili arama, hata düzeltme, karmaşıklık;
  bilim formülleri (kinematik, Newton, Ohm, yoğunluk, enerji, birim, derişim);
  kavram kartları (20 kavram × tanım/yanılgı/karşılaştırma/örnek); talimat
  (sayma, sınıflandırma, netleştirme, yanlış öncül düzeltme, özet) ve diyalog;
  hatalı çözümü bulma/düzeltme.
- **Çeşitlilik:** aile × yapısal varyant × bağlam (24 TR + 24 EN isim, nesne,
  senaryo) × zorluk (1–4) × format (`qa` Soru/Çözüm/Cevap, `doc` düz anlatım,
  `sft` `### Instruction/### Response` — mevcut chat biçimiyle uyumlu, EOS
  sınırı BTID dokümanında).
- **Holdout:** şablon bazlı — `(kategori|alt kategori|varyant)` anahtarının
  md5'i ile ~%10 şablon yalnız `eval/` ağacına gider; aynı şablon train'de
  görünmez. Doğal veride doküman-hash bazlı %5 eval.
- **Dedup:** üretim içinde normalize-hash exact dedup + sayı-normalize
  iskelet başına en fazla 6 örnek (near-dup şablon kontrolü) + istenirse
  mevcut `filtered/<dil>/math` havuzuna karşı exact dedup.
- **Kalite kapısı:** ≥180 bayt ve ≥25 kelime (Rust filtresinin 200B/30k
  barajına yakın; kısa SFT örnekleri bilinçli olarak daha az üretilir).
- **İzlenebilirlik:** her doküman manifest satırında
  `{split, lang, category, staging_category, subcategory, family, variant,
  difficulty, fmt, source, chars, tokens, shard, record}` taşır.
  `staging_category ∈ {math, code, general}` mevcut (dil,kategori)
  katmanlarıyla uyumludur; ince kategori yalnız manifest'tedir ve tokenlar
  çift sayılmaz.
- **Resume:** aynı seed ile deterministik üretim; `--resume` mevcut
  manifest'i okuyup kaldığı yerden (aynı BTID indeksinden devam ederek,
  dosya ezmeden) sürdürür. Shard yazımı tmp+rename ile atomiktir.

### Üretim koşuları (bu oturum)

| Koşu | Doküman | Token (bizim tokenizer) | Not |
|---|---:|---:|---|
| synth_v1 smoke | 600 | 61,768 | pipeline doğrulaması |
| synth_timing | 5,000 (tr) | — | hız ölçümü: ~6 sn (başlangıç dahil) |
| **synth_v1 (asıl)** | 800.000 (400K/dil) | **train 101.058M** (TR 53.288M + EN 47.770M), eval 0.113M | seed 20261215; mevcut math havuzlarıyla exact-dedup (EN math 2.853M hash); 800.000 benzersiz hash, şablon holdout çakışması 0 |
| **synth_supp (takviye)** | 80.000 (40K/dil) | **train 4.101M**, eval 3.745M | yalnız science/code/concept/dialogue; `--min-bytes 120 --skeleton-cap 5000` (formül alıştırmalarında parametre varyasyonu bilinçli serbest) |

**Dağılım uyarısı (synth_v1):** uzunluk barajı (≥180 bayt/≥25 kelime) ve iskelet
başına 6 sınırı, kısa formül/kod sorularını sert biçimde eliyor: train
dokümanlarının ~%67'si mantık (548K), bilim yalnızca 36 doküman kaldı.
Takviye koşusu bunu kısmen düzeltti (science train 13.137, code 24.321,
concept 4.680, dialogue 1.222 doküman) ancak ana koşudaki eğrilik
manifest'ten seçerek ekleme (merge-time subsample) yapılmasını gerektirir;
ileride üretimde kategori bazlı kabul kotaları kullanılmalıdır.

## 4. Doğal kaynak ingest'i: FineMath (ODC-By)

`scripts/dataset_expansion/ingest_finemath.py`: streaming (`finemath-4plus`,
zaten score≥4 filtreli) → kalite heuristic'leri (uzunluk, harf oranı, tekrarlı
satır, encoding) → benchmark-işaretçi eleme → exact dedup (kendi içinde +
mevcut EN math havuzu) → metin shard → Rust tokenizer → BTID.
Test koşusu: 352 ham satırdan 300 doküman kabul, **538,457 token**
(train 509,605 + eval 28,852).

Asıl koşu (150.000 doküman hedefi): 174.672 satır tarandı; 142.567 train +
7.433 eval doküman kabul edildi, 24.672 reddedildi (too_short 6.574,
repeated_lines 11.763, low_alpha 5.032, too_large 574, too_few_words 359,
encoding 308, duplicate 32, digit_heavy 27, benchmark_marker 3).
Token sayısı (bizim 16K tokenizer):
**train 258.004.844 + eval 13.475.971 = 271.480.815 token**, 76 BTID shard.
Not: Rust `encode-doc-dir` dokümanları paragraf düzeyinde böler (mevcut
corpus'taki davranışla aynı); train/eval ayrımı kaynak doküman düzeyinde
yapıldığı için bölünme sızıntı yaratmaz.
Atıf: FineMath, HuggingFaceTB (ODC-By 1.0).

## 5. Sonuç sayıları (manifestlerden)

_(koşular tamamlandıkça doldurulur)_

| Koleksiyon | TR token | EN token | Toplam |
|---|---:|---:|---:|
| Mevcut corpus | 10.146B | 10.101B | 20.247B |
| + sentetik programatik v1 train | 53.288M | 47.770M | 101.058M |
| + sentetik takviye train | 2.128M | 1.973M | 4.101M |
| + FineMath train (ODC-By) | — | 258.005M | 258.005M |
| **Yeni toplam (staging corpus'a eklenirse)** | **10.201B** | **10.409B** | **20.610B** |

Train dışı üretilenler: sentetik eval 3.858M token + FineMath eval 13.476M
token (eğitime girmez). EN matematik yeni toplamı: 692M + 258M (FineMath)
+ 11.9M (sentetik math) ≈ **962M**. TR matematik: 2.9M + 15.5M (sentetik
math train) ≈ **18.4M** — hâlâ açığın en büyüğü (§7).

**30B hedefine kalan:** ~9,4B token. Bu oturumun staging üretimi 363M
train token'dır; hedefin tamamı değildir (bkz. §7'deki gerçekçi bileşim
planı). Kalite barajı düşürülerek sayı tamamlanmadı.

## 6. Corpus'a ekleme prosedürü (ana ajan koordinasyonuyla)

1. Staging BTID'ler `data/tokenized/<dil>/<staging_category>/` altına yeni
   indekslerle taşınır (mevcut shard ezilmez; `tokenize_new_shards.py`
   mantığıyla aynı kural).
2. `filtered/<dil>/language_manifest.csv`'ye manifest satırları eklenir
   (şablon: `append_filtered_categories.py`).
3. `audit.py` ile (dil,kategori) token sayıları yeniden doğrulanır;
   `subset.py` payları (`CATEGORY_SHARES`) math/code mevcut katmanlarında
   kaldığı için bozulmaz.
4. SFT formatlı sentetik dokümanlar pretraining havuzuna karışmadan önce
   ana ajanın SFT dosya düzenine (`colab_sft_run.py` biçimi) taşınır;
   `eval/` ağacı eğitime asla girmez.

## 7. Kalan iş ve 30B→40B planı

- **TR matematik (en büyük açık):** FineMath'in TR karşılığı yok. Seçenekler:
  (a) programatik üretimi büyütmek (TR payı eşit tutuluyor), (b) OpenStax TR
  çevirileri / üniversite açık ders notları (lisans tek tek doğrulanacak),
  (c) `kilicai/turkish-gsm8k-perfect-tr-15k` için bağımsız aritmetik denetim
  scripti yazıp hatasız alt kümeyi almak.
- **EN matematik/bilim:** OpenWebMath (ODC-By) streaming ile ~500M–1B token
  daha; OpenStax fizik/kimya/biyoloji kitapları CC BY.
- **Mantık/muhakeme doğal veri:** programatik üretim şu an ana kaynak;
  ek olarak LLM-jüri filtresiz sentetik CoT **kullanılmaz** (doğrulanamayan
  adım riski).
- **SFT:** SmolTalk lisansı netleşirse EN; TR için `turkish-sft-clean`
  aileleri aynı bağımsız denetimden geçerek.
- **Ölçek hesabı (dürüst):** programatik üretim ~100 token/doküman ve
  ~800 dok/sa (tek çekirdek Python encode ile) hızında; 1B sentetik token
  ≈ 10M doküman ≈ uzun bir arka-plan koşusu gerektirir. Rust tokenizer'a
  geçiş (metin shard → `encode-doc-dir`) bu hızı 10x artırabilir; sonraki
  adım olarak planlanmıştır. 30B hedefine doğal kaynaklar (FineMath +
  OpenWebMath + mevcut havuzların tam tokenizasyonu) ile programatik
  verinin bileşimiyle ulaşılması gerçekçi yoldur; kalite barajı
  düşürülerek sayı tamamlanmayacaktır.

## 8. Sınırlılıklar

- Sentetik kavram kartlarındaki olgusal iskelet yazar tarafından yazıldı;
  programatik ailelerdeki cevaplar makineyle doğrulandı, kavram metinleri
  standart tanımlar olup alan denetiminden geçmedi.
- FineMath dokümanları üçüncü taraf web içeriğidir; ODC-By atıf yükümlülüğü
  ana repo lisans notuna işlenmelidir. Benchmark-işaretçi filtresi sezgiseldir;
  13-gram kontaminasyon taraması yapılmadı.
- TR doğal matematik kaynağı bu oturumda corpus'a eklenemedi (§7c).
- Bu belge ve kod `dataset-expansion` dalındadır; ana dal/dizin ile çakışmayı
  önlemek için staging çıktısı `data/dataset_expansion/` altında tutulur.
