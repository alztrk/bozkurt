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
| Mevcut corpus | 10.169B | 10.108B | 20.277B |
| + sentetik programatik v1 train | 53.288M | 47.770M | 101.058M |
| + sentetik takviye train | 2.128M | 1.973M | 4.101M |
| + FineMath train (ODC-By) | — | 258.005M | 258.005M |
| + TR NuminaMath çevirisi train (Apache-2.0 üst kaynak) | 75.431M | — | 75.431M |
| + OpenWebMath train (ODC-By) | — | 258.332M | 258.332M |
| + sentetik programatik v2 train (kotalı) | 26.015M | 22.777M | 48.792M |
| + TR web: turkish-corpus-100b (Apache-2.0) | 947.451M | — | 947.451M |
| + FineMath-3+ train (ODC-By; önceki math'lere karşı dedup) | — | 210.473M | 210.473M |
| + TR talimat SFT (merve/turkish_instructions, Apache-2.0) | 6.359M | — | 6.359M |
| + EN kod SFT (self-oss ODC-By + Magicoder MIT) | — | 69.888M | 69.888M |
| + TR web v2: turkish-corpus-100b (2M doküman) | 1.906B | — | 1.906B |
| + TR web v3: turkish-corpus-100b (2M doküman) | 1.906B | — | 1.906B |
| + FineMath-3+ devam dilimi (ODC-By) | — | 525.210M | 525.210M |
| + EN kod talimat (OpenCodeInstruct CC-BY-4.0, skor≥0,8) | — | 72.647M | 72.647M |
| + TR bilim (doğrulanmış)/STEM/talimat (CC-BY-4.0, Apache-2.0) | 49.187M | — | 49.187M |
| + EN kod: CodeSearchNet-Python (Apache-2.0) | — | 46.597M | 46.597M |
| + OpenStax scraping (CC BY 4.0; obscura JS render; ~315 sayfa) | — | 3.069M | 3.069M |
| + OpenWebMath devam dilimi (ODC-By) | — | 326.022M | 326.022M |
| + FineMath-3+ üçüncü dilim (ODC-By) | — | 524.996M | 524.996M |
| + OpenWebMath üçüncü dilim (ODC-By) | — | 356.148M | 356.148M |
| + TR web v4: turkish-corpus-100b (2M doküman) | 1.810B | — | 1.810B |
| + FineMath paralel dilim (4 worker × 500K satır) | — | 2.351B | 2.351B |
| + FineMath paralel ikinci dilim (2M satır) | — | 3.254B | 3.254B |

Nihai tokenizer ile **kesin** toplam (`SNAPSHOT_v6.json`): **train 40.021B · eval 1.023B**.
Ana corpus: TR 8,266B / EN 8,431B. Staging (train+eval): TR 8,313B / EN 15,617B.
Daha önceki 40,157B rakamı staging eval'ini de içeren karışık bir sayımdı; train-only kesin ölçüm 40,021B'dir (40B hedefi karşılandı).

Not: öğretmen LLM kaynakları (221,97M kesin + 55,55M şüpheli = 277,52M token) hiçbir eğitim aşamasına girmemek üzere `data/dataset_expansion/quarantine/` altına taşındı (`QUARANTINE.json`, geri alma: dizini geri taşı). Yukarıdaki toplam bunları içermez.

Not: `tr_science_v1` karantinadan çıkarıldı ama doğrudan değil: bağımsız
aritmetik denetleyici (`verify_arith.py`) 100.000 kaydı taradı; **7.670 kayıt
hatalı birim dönüşümü (J→kWh)**, 1.960 kayıt doğrulanamaz olduğu için elendi.
Kalan **90.370 kayıt = 12,31M token** `tr_science_verified_v1` olarak tokenize
edildi (karantinadaki 13,65M yerine). Ayrıntı: `docs/v6-progress.md`.

Train dışı üretilenler: staging eval 49.289M + ana corpus holdout 454.977M
(eğitime girmez). EN matematik ≈ **1,447B**; TR matematik ≈ **129.6M**.

**30B hedefine kalan:** ~7,8B token. Staging train üretimi toplamı 1,904B
token'dır; hedefin tamamı değildir (bkz. §7'deki gerçekçi bileşim planı).
Kalite barajı düşürülerek sayı tamamlanmadı.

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

## 8. Tur 2 (sürekli genişletme döngüsü)

### 8.1 Pack düzeltmeleri (kategori dengesizliği kök nedeni)

- **Kategori bazlı eşikler:** science/code/dialogue (110B/15k), instruction
  (110/18), concept (180/22), math/logic (180/25). Tek tip baraj kaldırıldı
  (`--uniform-limits` ile eski davranışa dönülebilir).
- **Kategori bazlı iskelet sınırları:** science/code 5000, dialogue/instruction
  1000, concept 300, math/logic 6. Kök neden: kısa formül sorularında tüm
  parametre varyasyonları aynı iskelete düşüp eleniyordu (bilim=36 doküman).
- **Kategori kotaları:** `--quota math=90000 ...` (dil başına). Kota dolunca
  kategori `quota_full` olarak elenir, diğerleri dolar.
- **Red istatistikleri:** `too_short:<kat>`, `duplicate`, `skeleton_cap:<kat>`,
  `quota_full`, `category_filtered` — summary.json'da raporlanır.

### 8.2 Yeni aileler (generators_extra.py, toplam 55 alt kategori)

Çok adımlı sözel problemler (indirim+KDV, iki etaplı hız, birlikte iş),
istatistik (ortalama/medyan/varyans/ağırlıklı ortalama/grafik yüzde değişim),
Bayes koşullu olasılık (sayı tablosundan), kuadratik tepe, limit, teğet,
vektör iç çarpımı, benzer üçgenler, çokgen açıları, çember çevresi, ivme/iş/
güç/basınç, kimya (mol, seyreltme M₁V₁=M₂V₂, pH, kütlece yüzde), sıralı görev
planlama, nedensel muhakeme (üçüncü değişken, kontrollü deney, ters
nedensellik), takvim tarih ekleme, yığın/sözlük/kabarcık sıralama izleri.

### 8.3 Türkçe doğal kaynak: tr_numina_v1 (tamamlandı)

`ituperceptron/turkish-math-186k` = project-numina/NuminaMath-1.5'in Türkçe
çevirisi. Üst kaynak lisansı **Apache-2.0**; çeviri reposunda ayrı lisans
etiketi yok → atıf ve köken `ingest_meta.json`'da korundu. Filtreler:
`problem_is_valid=Evet` + `solution_is_valid=Evet`, kalite, benchmark
işaretçisi, mevcut TR math'e karşı dedup.
Sonuç: 185.937 satır tarandı, **train 109.809 doküman = 75.430.523 token**,
eval 5.806 doküman = 4.003.489 token. Red: problem_invalid 18.318,
solution_invalid 13.249, repeated_lines 17.580, too_short 15.093, vb.
Örneklem denetimi (40 doküman, `audit_sample.txt`): çeviri matematik olarak
tutarlı; bulgular — göreli görüntü-linkleri (mathpix CDN) metin gürültüsü
olarak kaldı (55 shard dosyasından 37'sinde en az bir link), birkaç çeviri
seçimi zayıf ("ortasentri"). Merge öncesi link temizliği önerilir.
TR matematik (staging eklenirse): 18.4M + 75.4M ≈ **93.8M token**.

### 8.4 OpenWebMath (tamamlandı)

`open-web-math/open-web-math` (ODC-By, Paster et al.) streaming ingest:
146.109 satır tarandı, **train 114.130 doküman = 258.331.587 token**, eval
5.870 doküman = 13.899.424 token. Red: too_short 11.315, repeated_lines
7.700, duplicate (mevcut EN math'e karşı) 3.124, too_large 2.104,
low_alpha 1.351, encoding 313, too_few_words 182, digit_heavy 18,
benchmark_marker 2. Koleksiyon boyutu 1,32GB. EN matematik yeni toplamı
(staging eklenirse): 692M + 258M FineMath + 258M OpenWebMath + 12M sentetik
≈ **1,22B token**.

### 8.5 synth_v2 (tamamlandı)

Kotalı koşu (dil başına): math 90K, logic 60K, science 30K, code 30K,
concept 15K, instruction 15K, dialogue 3K hedef; yeni 10 aile dahil.
Sonuç: **456.382 doküman, train 48.792.070 token** (BTID ile birebir
doğrulandı; TR 26.015M + EN 22.777M), eval 3.089M token, 60 aile.
Kota gerçekleşmesi: math/logic/science/code/instruction doldu;
concept 2.580/15.000 ve dialogue 611/3.000 iskelet sınırına takıldı
(az sayıda şablon × kavram/diyalog iskeleti). Deneme: 9,73M/dil;
redlerin baskını quota_full (13,4M) — sonraki koşularda kategori
hedefli üretim seçimi kullanılmalı. İlk deneme manifest uçuşu
olmadan çöktü; periyodik crash-safe flush eklendi (e5c1bf6).

**Tur 2 staging toplamı: 746M train token.** Corpus'a eklenirse
toplam 20.993B (TR 10.302B / EN 10.690B). Disk: D: boş alan
39,8GB'a düştü (ana ajan kullanımı); 15GB guard korunuyor.

## 9. Sınırlılıklar

- Sentetik kavram kartlarındaki olgusal iskelet yazar tarafından yazıldı;
  programatik ailelerdeki cevaplar makineyle doğrulandı, kavram metinleri
  standart tanımlar olup alan denetiminden geçmedi.
- FineMath dokümanları üçüncü taraf web içeriğidir; ODC-By atıf yükümlülüğü
  ana repo lisans notuna işlenmelidir. Benchmark-işaretçi filtresi sezgiseldir;
  13-gram kontaminasyon taraması yapılmadı.
- TR doğal matematik kaynağı bu oturumda corpus'a eklenemedi (§7c).
- Bu belge ve kod `dataset-expansion` dalındadır; ana dal/dizin ile çakışmayı
  önlemek için staging çıktısı `data/dataset_expansion/` altında tutulur.
