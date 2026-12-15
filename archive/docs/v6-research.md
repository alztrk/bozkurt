# Bozkurt V6 Araştırma Raporu ve Deney Planı

Durum: araştırma aşaması (2026-12-15). Yeni mimari implementasyonu ve
V6 eğitimi bu raporun onayını bekler. GPU bütçesi harcanmadı.
Kontrol grubu: V5 Hybrid FP 150M (d768, L19, 142,2M) aynen korunur.

Güncelleme (hazırlık aşaması): SFT validation masking düzeltildi
(validation da completion maskesiyle), marker ayraç çözümü sağlamlaştırıldı,
programatik matematik üretimi eklendi (TR matematik 26,7M token).
Deney protokolü: `docs/v6-experiment-protocol.md`.

Hedef: ~150M parametre, distillation/öğretmen model olmadan,
seçilmiş görevlerde 1B–3B modellerle rekabet edebilecek kalite.

---

## 1. V5 kök neden analizi

| Hipotez | Yöntem | Sonuç |
| --- | --- | --- |
| Tokenizer bozuk/UNK | Eval sorularında roundtrip + UNK denetimi | Sağlam: roundtrip birebir, UNK yok (bayt fallback) |
| Marker/masking bozuk (SFT) | `encode("\n\n### Response:\n")` alt-dizi denetimi, 13 cevap başlangıcı | Bulundu (12/13; yalnız baştan boşluklu cevapta bulunamıyor — Dolly cevapları strip'li olduğundan pratikte tetiklenmez) |
| Completion-only SFT validation yanıltıcı | Tiny CPU koşusu: train loss 0,05 / validation 7,38 | **Gerçek kusur:** validation batcher maskesiz; validation kaybı prompt tokenlarını da içerir, completion-only eğitimde metriği anlamsız bırakır. v5 SFT'de "validation ~3,15 düz" bulgusunun ana açıklaması budur; checkpoint seçimi bu metrikle yapılamaz |
| Eğitim hattı öğrenemiyor | Tiny CPU: 8 SDÜ dokümanı ezber testi (300 adım) | Öğreniyor: train loss 2,89 eşdeğeri ölçekte ~0,05'e indi, greedy 8/8 doğru üretti → plumbing sağlam |
| SFT başarısızlığı (150M problar 0/10) | Bütçe/LR analizi + yukarıdaki testler | Kod hatası değil: 349/698 adımda lr 1e-4 cosine, veri 5,75M token; tiny testte öğrenme için lr 3e-3 ve tekrarlı veri gerekti. v4'te 6 epoch formatı öğretmişti. Yani SFT bütçesi/LR'ı yetersiz + seçim metriği bozuk |
| 0/150 insan eval | Üretim yolu denetimi + davranış örüntüsü | Plumbing doğru (BOS+prompt, EOS kesimi). Davranış: soru tekrarı/EOS/konu-dışı. Anahtar neden veri tasarımı: stream pencere eğitimi doküman içinden pencereler görür; BOS ile başlayan kısa soru + cevap biçimi pretraining dağılımında yok. Ayrıca olgu bilgisi 2,29B tokenda zayıf (aşağıda MC) |
| MC şans seviyesi | Konum yanlılığı, joint puanlama (v2), marj analizi (bkz. paper §5.7) | Bilgi sinyali yok denecek kadar zayıf; %40-50 bilim/dil bilgisi kalıpsal ilişkiler. n=60 istatistiksel güçsüz |
| Sonuç: "model küçük/token az" tek başına açıklama mı? | — | Hayır: (i) format hiç öğretilmedi (base modelde SFT yok), (ii) SFT bütçesi/LR/metric üçlü kusuru, (iii) TR verisinde soru-cevap/diyalog katmanı yok (bkz. §4). Token bütçesi de gerekli koşul ama yeterli değil |

**Öğrenilebilirlik/overfit protokolü (V6 öncesi zorunlu):**
E1. Tiny ezber testi (yapıldı, geçti) her altyapı değişikliğinde tekrar koşulur.
E2. SFT pilot matrisi (500-1000 adım, 50M): lr ∈ {1e-4, 3e-4, 1e-3} × epoch-bütçe ∈ {1x, 2x, 4x}; seçim metriği = **maskeli** held-out completion loss + 10 probluk insan puanı.
E3. Maskeli validation düzeltmesi (`validation_batcher`'e response_marker) — implementasyon adayı, Faz 1.
E4. Kısa cevap EOS davranışı: SFT problarında EOS oranı metriği eklenir.
E5. MC v2 (konum dengeli, ≥200 madde) yeni görev kümesi.

## 2. Mimari adayları

Eşitlik eksenleri ayrı ayrı koşulur: (a) eşit parametre, (b) eşit
eğitim tokenı, (c) eşit eğitim FLOP'u. Adaylar 2000-adım pilotlarla
elenir; pilotlar eşit token **ve** eşit FLOPs olmak üzere iki
biçimde raporlanır (loop adaylarında ikisi ayrışır).

Parametre/FLOP sayıları `config.py` analitik sayacıyla hesaplandı;
FLOP/token kontrol için ölçülmüş 1,04 GFLOP'a kalibreli yaklaşıktır.

| Aday | Parametre | Train FLOP/tok | Inference FLOP/tok | Beklenti kaynağı |
| --- | --- | --- | --- | --- |
| Kontrol V5 Hybrid FP 150M (d768 L19) | 142,2M | ~1,04G | ~0,35G | — |
| A. Looped-2 (aynı gövde ×2, partial sharing'in uç hâli) | 142,2M | ~2,0G | ~0,70G | Yang et al. 2023/2025; Geiping et al. 2025 |
| B. Recurrent-depth (d1024, 10 unique katman ×3 loop, Huginn esinli; prelude/coda ayrımı Faz-2 değişikliği) | 137,9M | ~2,9G | loop'a göre 0,35–1,05G | Geiping et al. 2025 (arXiv:2502.05171) |
| C. Deep-narrow (d512 L44 Hybrid FP) | 141,9M | ~1,0G | ~0,35G | MobileLLM (deep-thin); Gemstones (FLOP başına derin) — karşı kanıt: Depth Delusion (arXiv:2601.20994) kritik derinlik uyarısı |
| D. Wide-shallow (d1280 L6 Hybrid FP) | 134,9M | ~0,85G | ~0,30G | Depth Delusion; 60M karşılaştırması (wide 12-16 katman lehine) |
| E. MTP (kontrol + 2 başlık, paralel) | 143,4M | ~1,10G (+%6) | 0,35G (başlıklar atılır) | Gloeckle et al. 2024; DeepSeek-V3 |

### A. Looped-2 / partial sharing
- Kaynaklar: Universal Transformer (Dehghani et al. 2018); "Reasoning with Latent Thoughts" (Yang et al., ICLR 2025): iso-FLOP loop modelleri muhakeme görevlerinde iso-param baz çizgisini aşıp tam-derinliğe yaklaşır; Geiping et al. 2025 recurrent-depth.
- Bizim geçmişimiz: loop ancak **zero-shot sonradan** denendi ve başarısız oldu (holdout 2,575→2,924). Bu, baştan eğitilen loop'u çürütmez — literatürdeki tüm pozitif sonuçlar baştan eğitimdir ve bizim kod `loop_count`'u eğitilebilir olarak zaten destekler.
- Beklenen kazanç: muhakeme/çok-adımlı görevlerde; perplexity'de değil (loop modelleri ppl'de parametre-eşdeğeri gerisinde kalır — memorization zayıflığı literatürde de kayıtlı).
- Maliyet: parametre aynı; train/inference FLOP ×2. VRAM: aktivasyon ×2'yi backprop saklarsa artar (gradient checkpointing gerekebilir).
- Risk: optimizasyon kararsızlığı (aynı ağırlıkların iki geçişi), gradyan patlaması; RK damped varyantımız sıfır-kazanç vermişti ama o da zero-shot bağlamındaydı.
- Doğrulama: eşit-token pilotu (loop2 vs kontrol, aynı token) + eşit-FLOP pilotu (loop2 yarı token vs kontrol tam token); metrikler: holdout + MC v2 + çok-adımlı insan kategorisi.

### B. Recurrent-depth (Huginn tarzı)
- Kaynak: Geiping et al. 2025 — prelude/recurrent-core/coda, eğitimde rastgele iterasyon sayısı, truncated backprop; 3,5B modelde test-zamanı loop artışı muhakeme görevlerini dramatik iyileştirir, GSM8K'da 5B-parseçine kadar.
- Bizde: `loop_count` gövdenin tamamını döndürür; Huginn ayrımı (prelude/coda yalnızca bir kez) yeni implementasyon ister (onay sonrası). Ara adım: gövde loop'u (Aday A) ile aynı kod yolu.
- Beklenti: aynı parametreyle test-zamanı compute ölçeklenebilirliği — ürün açısından en çekici eksen (kullanıcı loop'u seçebilir).
- Risk: ör. latent CoT prob çalışmaları (arXiv:2507.02199) yorumlanabilirliğin sınırlı ve kazançların görev-bağımlı olduğunu gösteriyor; eğitim kararsızlığı (üstel iterasyonda gradyan) ayrıca ele alınmalı.
- Doğrulama: A ile aynı protokole ek olarak loop-sayısı taraması (r=1..8 çıkarımda) — kazanç eğrisi sigmoidal olmalı.

### C. Deep-narrow (d512 L44)
- Kaynaklar: MobileLLM deep-thin bulgusu (derin-ince alt-1B'de iyi); Gemstones: FLOP başına derin modeller daha düşük loss'a hızlı iner **ama duvar-saati başına geniş daha iyi** (bu, bizim bütçemizde kritik ayrım).
- Karşı kanıt: "Depth Delusion" (arXiv:2601.20994): genişlik 512'de kritik derinlik ~16; ötesi kaybı artırır. Eğer doğruysa L44 batıl olur — pilot bunu doğrudan test eder, bu yüzden aday değerli.
- Maliyet: parametre/FLOP kontrolle aynı; sıralı derinlik nedeniyle kernel başlatma sayısı ve dikey bağımlılık artar, duvar-saati hızı düşebilir (Faz 0'da ölçülür).
- Doğrulama: eşit-param + eşit-token pilotu; duvar-saati ayrı raporlanır.

### D. Wide-shallow (d1280 L6)
- Kaynaklar: Depth Delusion'un genişlik lehine sonucu; 60M ölçek çalışmasında wide (12-16 katman) deep-thin'i geçti, 6 katman yetersiz bulundu → L6 riskli, pilot bunu da ölçer; alternatif d1024 L11 (149,7M).
- Maliyet: en düşük FLOP/token ve en iyi paralellik; embedding payı büyür (16k vocab ×1280 = 21M — tied, toplamın %16'sı).
- Doğrulama: C ile aynı protokol; özellikle duvar-saati hız avantajı ölçülür.

### E. MTP (2 paralel başlık)
- Kaynaklar: Gloeckle et al. 2024 (Meta): kodda güçlü kazanç, doğal dilde 2-token parite, 4-token hafif düşüş; DeepSeek-V3 (ardışık MTP, 1 derinlik) ablasyonlarda tutarlı artış.
- Bizim geçmişimiz: 2000-adım pilotumuzda MTP **−0,077 nat ve +%65 süre** ile elendi. Ancak pilot eşit-token koşulundaydı ve başlıklarımız gövde giriş filtresi olmadan basitti; literatür ölçek büyüdükçe kazancın arttığını söylüyor — 150M'de hâlâ şüpheli, bu yüzden aday E sıralamada son.
- Maliyet: +1,2M parametre; train FLOP +%5-8; inference atılırsa sıfır etki, speculative için saklanırsa hız kazancı.
- Doğrulama: eşit-param (gövde inceltilerek) ve eşit-token pilotları; kazanç yoksa kalıcı elenir (ikinci kez).

Elenecekler: MoE (kullanıcı kararı), SGF (ölçüldü, faydasız), ternary++ (pilot çöküşü), zero-shot loop geçişleri.

## 3. Eğitim stratejisi

### Token bütçeleri (20,25B unique corpus üzerinde)

| Bütçe | Epoch | Süre @117,6K tok/s | @150K (Faz 0 hedefi) | Maliyet @9,59 CU/sa |
| --- | --- | --- | --- | --- |
| 20B | ~1,0 | 47 sa | 37 sa | ~453 CU / ~355 CU |
| 40B | ~2,0 | 94 sa | 74 sa | ~906 / ~710 CU |
| 60B | ~3,0 | 142 sa | 111 sa | ~1.359 / ~1.065 CU |
| 100B | ~4,9 | 236 sa | 185 sa | ~2.265 / ~1.775 CU |

Notlar: 2 epoch'a kadar literatürde kayıp hâlâ düşer (Muennighoff et al. 2023, dersel ölçek); 4+ epoch'ta getiri hızla azalır ve ezber riski büyür. Öneri: **40B ana hedef, 20B hızlandırılmış pilot, 60B ancak 40B eğrisi doygun değilse**. 100B bu bütçeyle savunulmaz.

### Karışım ve müfredat
- Corpus fazlası yok: 20,25B unique'in tamamı 1 epoch'ta kullanılır; çok-epoch'ta düzen aynı, sıra değişir (epoch'lar arası seed'li karıştırma zaten stream örneklemede).
- Quality-aware: HPLT WDS binleri (10 ve 9) zaten kalite sıralı; OSCAR/OWT2 karışımı mevcut. İkinci epoch'ta bin-5/6/7 dokümanlarının seyreltilmesi (quality-weighted sampling) Faz-1 adayı.
- Curriculum: deneysel kanıt zayıf; uygulanırsa yalnız "son %10'da QA/matematik yoğun anneal" (midtraining) biçiminde, önden sona genel müfredat değil.
- Hedefli veri (öğretmensiz): (i) programatik matematik üretimi — şablon+rastgele parametreyle üretilen aritmetik/word problemler ve çözümleri (kendi kodumuz, model çıktısı değil); (ii) TR formatları için MEB/öğretmen-kaynaklı açık materyal lisans denetiminden sonra; (iii) GSM8K-TR-Gold genişletmesi (insan çevirisi mevcut, +yeni çeviri işi ayrı proje). **Model çıktısıyla üretilen veri (teacher-generated) distillation sayılabileceğinden kullanılmayacak.**
- TR matematik açığı: 2,9M token (toplamın %0,03'ü). Yukarıdaki (i) programatik üretim bu açığı kapatmanın öğretmen-free yoludur; kalite denetimi örneklemle yapılır.

### Öğrenme hızı / scheduler / optimizer
- WSD (warmup-stable-decay) trapezoidal scheduler önerilir: sabit LR platosu checkpoint/resume ve erken durdurmada esneklik verir; cosine yalnız final anneal'de. v5'te cosine kullanıldı ve koşu bitmeden ara checkpoint'ler yüksek LR'daydı — ara değerlendirmelerin zayıflığının bir nedeni de bu.
- NorMuon ana hat olarak kalır (pilotlarda −0,39 nat). Alternatifler pilotlara: AdamW (kontrol), SOAP/Shampoo sınıfı (implementasyon maliyeti yüksek, sonra). LR pilotları 50M'de 2000-adım eşit bütçeyle.

### Pretraining → SFT geçişi
- Midtraining: son %5-10 token bütçesinde QA/biçimli verinin payını programatik üretim + Dolly-benzeri insan verisiyle artırma.
- SFT: E2 matrisiyle lr/epoch seçimi; maskeli validation metriği; 1ep/2ep/4ep ayrı checkpoint + problu seçim (v4/v5 dersleri).
- Olgu tavanının pretraining'den geldiği iki koşuda da doğrulandı; SFT yalnız davranışı biçimlendirir.

## 4. Corpus kalite denetimi (ölçülmüş)

- **Dağılım:** TR 10,146B (genel 4,175B, kültür 1,352B, tarih 4,615B, matematik 0,003B; kod yok) / EN 10,101B (genel 3,639B, kültür 2,415B, tarih 2,741B, kod 0,615B, matematik 0,692B). Kategori hedefleri (genel %40, kültür %20, tarih %15, kod %15, matematik %10) TR'de tutmuyor: tarih %45, matematik ~0. Hedef oranlar her iki dilde de yeniden tanımlanmalı (aşağıda).
- **Exact dedup:** Ekleme anında hedef-havuz exact dedup (HPLT dilimlerinde çakışma ~0; kaynak-içi kopyalar filtrede elendi, EN bin-10b'de %4,3). Manifest anahtar tekilliği: 59,4M kayıtta yinelenen anahtar 0.
- **Near-dup (önceki ölçüm):** TR kültür 200K kayıtta MinHash adaylarının %98,8'i yanlış pozitif; doğrulanmış J≥0,8 çift 4.397 (%2,2). Temizlik yalnız doğrulanmış çiftlerle yapılacak; tam tarama disk-tabanlı araçla örneklem üzerinden sürüyor.
- **Kontaminasyon:** 160 uzun eval ifadesi (≥40 karakter) filtered metinlerde **0 birebir eşleşme**. Kısa/genel sorular (<40 karakter) taranmadı — sınırlılık olarak kayıtlı.
- **Sınıflandırıcı:** Örneklemde genel/tarih/kültür sınırları bulanık (aynı konunun üç kategoriye dağıldığı görüldü); kod/matematik örneklemi isabetli. Sınıflar arası geçişin token payına etkisi sınırlı ama kategori-bazlı holdout yorumlarında bu gürültü payı hesaba katılmalı.
- **Tüketilen vs mevcut:** Corpus 20,25B unique; eğitim tüketimi bütçe tablosundaki gibi planlanır. Dil dengesi tüketimde de %50/50 korunur (batcher ağırlıkları pencere sayısıyla orantılı; subset yeniden kurulurken TR/EN dengesi doğrulanacak).

## 5. Donanım karşılaştırması (teorik; ölçülmemiş değerler etiketli)

| | A100-40GB | A100-80GB | RTX PRO 6000 Blackwell |
| --- | --- | --- | --- |
| BF16 yoğun TFLOPS | 312 | 312 | 503,8 |
| Bellek | 40GB, ~1,55 TB/s | 80GB, ~1,94 TB/s | 96GB GDDR7, 1,79 TB/s |
| Mimari | Ampere sm_80 | Ampere sm_80 | Blackwell sm_120 |
| Bu modelde sınır | VRAM (32,9GB/40GB tepe) | yok denecek | yok denecek |
| Teorik tavan @%50 MFU | ~150K tok/s | ~150K tok/s | ~242K tok/s |
| Kernel uyumu | mevcut (ölçüldü) | mevcut | PyTorch ≥2.7/cu128 + güncel Triton gerekli; Liger/Flex sm_120 desteği doğrulanmalı |

- A100-80GB, A100-40GB'ye göre aynı TFLOPS'ta: kazanç yalnız VRAM payı (büyük batch, checkpointing'siz) — hız kazancı beklenmez.
- RTX PRO 6000: BF16 tepe ~1,6 katı; küçük modelde bant genişliği (1,79 vs 1,55 TB/s) ve launch overhead belirleyici olabilir. FP8 desteği var ama FP8 eğitimi sayısal risk sınıfına girer, bu aşamada önerilmez.
- Maliyet/token: ölçülen A100 değeri 9,59 CU/sa ÷ 117,6K tok/s ≈ **22,7 CU/1B token**; 150K tok/s'de ~17,8 CU/1B. RTX PRO için saatlik kiralama fiyatı doğrulanmadı (piyasada ~$8-10K satın alma aralığı bildiriliyor, doğrulanmamış); satın alma senaryosu ancak sürekli kullanımda anlamlıdır — Faz 0 sonrası yeniden değerlendirilir.
- Öncelik: Faz 0 (A100) — donanım değişimi perf ölçümünden önce yapılmaz.

## 6. Kalıcı checkpoint altyapısı (uygulandı)

Ternary koşusunun VM kaybıyla checkpoint'inin de gitmesi sonrası eklendi (`train.py`, varsayılan kapalı, testli):
- `--checkpoint-mirror-dir`: atomik birincil kaydın ardından **asenkron** aynalama (tek işçi thread; enqueue anında hardlink snapshot ile yarış penceresi kapatıldı; çapraz-aygıt yedeği senkron kopyadır). Her kopyaya `.sha256` yan dosyası (atomik) yazılır.
- `--checkpoint-mirror-keep N`: aynada en yeni N kopya tutulur, eskileri silinir.
- `--auto-resume`: çıktı dosyası varsa mevcut resume doğrulamalarıyla (fingerprint, ayar uyumu) otomatik devam eder.
- Başarısızlık: stderr'e açık hata + metrics olayı; eğitim sürer, koşu sonunda toplu `RuntimeError` yükseltilir (sessiz kayıp yok).
- Testler (CPU): kopya+checksum doğrulaması, retention, auto-resume sürekliliği, başarısızlığın sesli yükselmesi — yeşil. Eski checkpoint'ler bu yollardan geriye uyumludur (yeni alanlar varsayılanlı).

## 7. Deney planı ve onay kapıları

1. **Faz 0 GPU profiling** (30 dk, onaylı bütçe bekliyor): script hazır (`scripts/colab_perf_phase0.py`). Öncelik: baseline üretimi → Flex doğrulaması → CE ablasyonu → optimizer ablasyonları → birleşik → (zaman kalırsa) 50M.
2. **Pilotlar** (her biri 2000 adım eşit-token + eşit-FLOP çifti): Kontrol, Loop2, Recurrent, Deep-narrow, Wide-shallow, MTP. Metrikler: holdout kaybı (kategori bazlı), MC v2, gramer, duvar-saati hızı, tepe VRAM.
3. **SFT pilot matrisi** (E2) 50M üzerinde, maskeli metrikle.
4. **Kazanan mimari + 40B token ana koşusu** yalnız Faz-0/pilot sonuçları ve ayrı onayla.

Hiçbir aşama GPU bütçesi onayı olmadan koşulmayacak; ölçülmemiş kazançlar bu raporda da "beklenti" olarak etiketlidir.

## Kaynaklar

- Geiping et al. 2025, Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach (arXiv:2502.05171; Huginn)
- Yang et al. 2025, Reasoning with Latent Thoughts: On the Power of Looped Transformers (ICLR 2025)
- Dehghani et al. 2018, Universal Transformers
- Gloeckle et al. 2024, Better & Faster Large Language Models via Multi-token Prediction (arXiv:2404.19737)
- DeepSeek-AI 2024/2025, DeepSeek-V3 (arXiv:2412.19437) — MTP ablasyonları
- Fahim & Karim 2026, The Depth Delusion (arXiv:2601.20994) — genişlik lehine karşıt kanıt
- Gemstones (NeurIPS 2025, arXiv:2502.06857) — FLOP vs duvar-saati ayrımı
- Cai/Zhou/Zu 2026, MobileLLM deep-thin vs wide-shallow (60M karşılaştırması)
- Muennighoff et al. 2023, Scaling Data-Constrained Language Models (çok-epoch getirisi)
- Hoffmann et al. 2022, Chinchilla scaling (arXiv:2203.15556)
- NVIDIA RTX Blackwell Architecture whitepaper (PRO 6000 BF16 503,8 TFLOPS, 96GB/1,79TB/s)
- Proje içi: docs/paper.md §5 (v5 sonuçları), docs/perf-plan.md, ternary pilot ve loop geçmişi docs/proje.md
