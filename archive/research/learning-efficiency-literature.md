# Öğrenme Verimliliği Literatürü (5M–150M, tek RTX 3060)

**Tarih:** 2026-12-20 · **Durum:** literatür notu (eğitim yok, GPU yok)
**Kapsam:** decoder-only LLM ön-eğitimi, 5M–150M parametre, tek RTX 3060
(12 GB, Ampere, FP8 yok, bf16/fp16 var).
**Kısıtlar:** yeni veri toplama yok, öğretmen LLM/distilasyon yok, ücretli API yok;
Rust/CUDA yalnızca ölçülen hız kazancı varsa.

**Kanıt etiketleri:** `[Ö]` repo ölçümü · `[M]` makale/hakemli ·
`[B]` blog/teknik rapor · `[F]` folklor (yaygın pratik, sistematik kanıt yok).
Emin olunmayan arXiv kimliği uydurulmaz; gerekirse "kimlik doğrulanmadı" denir.

Bu not `docs/research/training/learning-efficiency.md` protokolünü tamamlar:
orada ölçülen eksenler burada literatürdeki karşılıkları ve kanıt gücüyle
eşleştirilir.

---

## 0. Kısa cevap

1. **En yüksek getirili eksen optimizer değil, LR programı.** İyi ayarlanmış
   AdamW'ye karşı yeni optimizer'ların iddia edilen 2× kazancı 1,2B'de ~1,1×'e
   düşüyor `[M]` (*Fantastic Pretraining Optimizers and Where to Find Them*,
   ICLR 2026; arXiv kimliği doğrulanmadı). 50M'de beklenen fark birkaç yüzde;
   seed gürültüsünü yenmek için en az 3 seed gerekir.
2. **NorMuon zaten bizde ve ucuz.** 1,1B'de AdamW'ye göre %21,7 daha az adım
   raporlandı `[M]` (arXiv:2510.05491); küçük ölçekte topluluk ölçümü ~%2 `[B]`.
   Bu iki sayı çelişmiyor: kazanç model boyutuyla büyüyor.
3. **AdEMAMix ve MARS, 720M'ye kadar bağımsız benchmark'ta en tutarlı iki
   yöntem** `[M]` (arXiv:2509.01440); ikisi de AdamW'dan ~%50 fazla optimizer
   state'i ister.
4. **Scheduler'da WSD + 1-sqrt cooldown ve son LR'yi %1'e indirmek**, cosine'ın
   %10 min-LR varsayılanından daha iyi `[M]` (arXiv:2405.18392, arXiv:2509.01440).
5. **Veri tarafında öğretmensiz yapılabilenler:** alan karışımı, tekrar kontrolü,
   ilerlemeli dizi uzunluğu, kayıp tabanlı örnekleme. DoReMi/RHO-LOSS proxy
   eğitimi ister; 50M'de proxy maliyeti faydayı yiyebilir.

---

## 1. Optimizer'lar

**Bellek muhasebesi:** aşağıdaki "state" yalnızca optimizer tamponlarını sayar
(fp32, 4 B/değer). Toplam eğitim belleği ≈ bf16 param (2 B) + fp32 master (4 B)
+ grad (2 B) + state + aktivasyonlar. 150M'de AdamW state'i 1,2 GB'tır;
12 GB'ta asıl darboğaz genelde aktivasyonlardır, state değil.

### 1.1 Diagonal / durum tabanlı optimizer'lar

| Optimizer | Güncelleme (1–2 satır) | State/param | Güçlü / zayıf yanı | Kanıt | 3060 |
| --- | --- | ---: | --- | --- | --- |
| **AdamW** | `m←β1m+(1−β1)g`; `v←β2v+(1−β2)g²`; `w←w−η(m̂/(√v̂+ε)+λw)` | 8 B (m,v) | Varsayılan; sağlam. Uzun koşuda β2'yi 0,95→0,999'a çıkarmak belirgin kazanç | `[M]` arXiv:1711.05101, arXiv:2509.01440 | Evet, referans |
| **Lion** | `u=sign(β1m+(1−β1)g)`; `m←β2m+(1−β2)g`; `w←w−η(u+λw)` | 4 B (m) | Tek state, işaret güncellemesi. Küçük batch'te gürültülü; uzun warmup (≈%25) ve büyük λ ister; 720M'de AdamW'ye göre geride | `[M]` arXiv:2302.06675, arXiv:2509.01440 | Evet, ucuz deney |
| **Adafactor** | `v_fact=R·C/1ᵀR` (satır/sütun); `u=m/√v̂`; göreli adım `η·max(ε2,RMS(w))` | ~4 B + O(n+m) | Bellek dostu. Bias düzeltmesi ve göreli adım yüzünden kalite AdamW'nin biraz altında olabilir | `[M]` arXiv:1804.04235 | Evet, bellek darsa |
| **Schedule-Free AdamW** | `z←z−η∇f(y)` (içinde Adam); `x←(1−c)x+cz`; `y←(1−β)x+βz` | ≈8 B (z,v; ortalama parametrede) | LR programı yok; bilinmeyen bütçede iyi. LR semantiği farklı, `train/eval` mod geçişi gerekir; sabit bütçede cosine hâlâ güçlü | `[M]` arXiv:2405.15682 | Evet |
| **Cautious AdamW** | Adam adımı `u`; `u←u⊙1[sign(u)=sign(g)]/mean(mask)` | 8 B (maske geçici) | Tek satır değişiklik; işaret uyumu olmayan koordinatları bastırır. Kazanç küçük ve göreve bağlı | `[M]` arXiv:2411.16085 | Evet |
| **AdEMAMix** | `m1←β1m1+(1−β1)g`; `m2←β3m2+(1−β3)g`; `v←β2v+(1−β2)g²`; `u=(m1+αm2)/√v` | 12 B (m1,m2,v) | Uzun ufukta en tutarlı sonuçlardan; 720M benchmark'ında birinci. +%50 state, α/β3 warmup'ı ve ek tuning ister | `[M]` arXiv:2409.03137, arXiv:2509.01440 | Evet (150M'de +0,6 GB) |
| **Adam-mini** | `m` tam; `v` Hessian blokları başına tek skaler; `u=m/√v_blok` | ~4 B + blok skalerleri | AdamW'ye denk kalitede ~%50 optimizer belleği. Blok bölümlemesi transformer'a özgü; yeni mimaride heuristic | `[M]` arXiv:2406.16793 | Evet, bellek darsa |
| **MARS** | `c_t=g_t+γ·β1/(1−β1)(g_t−g_{t−1})` (aynı örnek); `c←clip(c,1)`; sonra Adam | 12 B (m,v,son g) | Varyans azaltma; büyük batch'te güçlü. Ek state, γ tuning, iki gradyan gerektiren tam formu pahalı | `[M]` arXiv:2411.10438, arXiv:2509.01440 | Evet ama büyük batch gerekir |
| **Prodigy / ADOPT** | Prodigy: Adam + otomatik LR tahmini. ADOPT: β2'yi güncelleme sırasından çıkarır | 8 B | Prodigy iyi LR bulur (tuning proxy'si); ADOPT AdamW'ye yakın. İkisi de yeni bir üstünlük iddia etmiyor | `[M]` arXiv:2306.06101, arXiv:2411.02853 | Evet, LR araması için |

### 1.2 İkinci mertebe / matris ön-koşullayıcılar

| Optimizer | Güncelleme (1–2 satır) | State/param | Güçlü / zayıf yanı | Kanıt | 3060 |
| --- | --- | --- | --- | --- | --- |
| **Sophia** | `h←β2h+(1−β2)diag(H)` (Hutchinson, her k adım); `u=clip(m/max(γh,ε),ρ)` | 8 B (m,h) + Hessian hesabı | Diyagonal Hessian; kısa koşuda hızlı iniş, uzun koşuda ıraksama raporları var | `[M]` arXiv:2305.14342, arXiv:2509.01440 | Evet ama riskli |
| **Shampoo** | `L←βL+(1−β)GGᵀ`; `R←βR+(1−β)GᵀG`; `U=L^{−1/4}GR^{−1/4}`; grafting ile Adam adımı | L,R + kökler: kare matriste 2–4× parametre | Tam matris ön-koşullama; güçlü ama pahalı. Her adımda kök/eigendecomposition maliyeti | `[M]` arXiv:1802.09568 | Teknik olarak evet, pratik değil |
| **SOAP** | `G'←Q_LᵀGQ_R`; `G'` üzerinde Adam; `U←Q_LU'Q_Rᵀ`; `Q_L,Q_R` her f adımda yenilenir | ≈6× parametre (kare matriste M,V,L,R,Q_L,Q_R) | Shampoo'dan sağlam ve daha az hiperparametre; 360M/660M'de büyük batch'te >%40 adım azaltma. Tek GPU'da adım süresi modelle doğrusal değil | `[M]` arXiv:2409.11321, arXiv:2509.01440 | 50M'de evet, 150M'de şüpheli |
| **Muon** | `m←βm+(1−β)g`; `O←NS(m)≈UVᵀ` (5 iterasyon); `w←w−η(O+λw)` | 4 B (momentum) + NS çalışma alanı | 2D matrislerde güçlü; gömme/head AdamW'da. Orijinal kanıt hız koşusu blogu; bağımsız denetimde taban Muon küçük batch'te zayıf, weight decay'li D-Muon sağlam | `[B]` Jordan 2024, `[M]` arXiv:2502.16982, arXiv:2509.01440 | Evet |
| **NorMuon** | `O←NS(m)`; `v_satır←β2v_satır+(1−β2)mean(O², eksen=1)`; `O←O/√v_satır` ve Muon RMS'ine yeniden ölçekle | ~4 B + O(max(m,n)) | Muon + nöron bazlı ikinci moment; 1,1B'de AdamW'ye göre %21,7, Muon'a göre %11,3 adım azaltma. Küçük ölçekte kazanç küçük | `[M]` arXiv:2510.05491 | Evet, zaten var |
| **Dion** | Muon'un rank-r düşük dereceli hali; `O≈U_r V_rᵀ`, dağıtık | rank-r faktörler | Dağıtık eğitim için iletişim dostu; tek GPU'da ek kazanç yok | `[M]` arXiv:2504.05295 | Evet ama gereksiz |

### 1.3 Kanıt ne kadar güçlü?

- **Muon ailesi:** İlk kanıt blog ve hız koşusudur `[B]`; 2502.16982 ölçek
  kanıtı `[M]`; bağımsız benchmark ise kazancın 1,2B'de ~1,1×'e indiğini
  gösteriyor `[M]`. NorMuon'un 1,1B sonucu `[M]`, küçük ölçek topluluk
  ölçümü ~%2 `[B]`. **5M–150M için beklenti: 0–3%, gürültüyle karışabilir.**
- **SOAP/Shampoo:** Kağıt sonuçları 360M/660M ve büyük batch `[M]`. Bağımsız
  benchmark uzun koşuda AdamW'nin yetiştiğini, SOUL/SOAP'ın duvar saatinde
  model boyutuyla doğrusal olmayan şekilde pahalılaştığını raporluyor `[M]`.
  **50M'de eigendecomposition sabit maliyeti kazancı yiyebilir.**
- **AdEMAMix/MARS:** 720M'ye kadar, 1M token batch, 2.900 koşu `[M]`. En
  güvenilir dış kanıt bunlar; yine de 50M'de etki küçülecek.
- **Lion/Sophia/Signum:** İşaret tabanlılar büyük batch ve uzun warmup ister;
  Sophia uzun koşuda ıraksayabiliyor `[M]`. **Küçük batch'te (3060'da tipik)
  riskleri yüksek.**
- **Adafactor/Adam-mini/SF-AdamW:** Bellek odaklı; kalite ya eşit ya biraz
  alt. 12 GB'ta bellek darsa mantıklı, yoksa gereksiz.

### 1.4 50M için kısa liste

1. AdamW (referans, fused).
2. NorMuon (zaten var; eşleşmiş LR ile).
3. AdEMAMix (bellek yeterliyse, uzun ufukta).
4. Lion veya Adafactor (ucuz ablasyon; bellek/hesap kazancı).
5. Adam-mini (yalnızca bellek darboğazsa).
6. SOAP/Shampoo/Sophia: **şimdilik değil**; adım maliyeti ve risk getiriden büyük.

---

## 2. LR ve scheduler

| Yöntem | Ne yapar | Kanıt | Bizim için not |
| --- | --- | --- | --- |
| **LR range test** | LR'yi üstel artır, kayıp patlamadan önceki noktayı seç | `[M]` arXiv:1506.01186 | Kaba başlangıç; tek başına kanıt değil, ızgaranın üst sınırını bulur |
| **Warmup** | İlk adımlarda LR'yi doğrusal artır | `[M]` arXiv:1908.03265 | Adam'ın erken `v` gürültüsünü bastırır. 50M'de 100–500 adım tipik; işaret tabanlılarda %25'e kadar uzun warmup iyi |
| **Cosine** | `η_min+(η_max−η_min)·(1+cos(πp))/2` | `[M]` yaygın varsayılan | Horizon bilindiğinde güçlü; min LR önemli |
| **WSD** | Warmup → sabit ana dal → kısa cooldown (1-sqrt) | `[M]` arXiv:2405.18392, arXiv:2404.06395 | %20 cooldown cosine'a denk; ana daldan dallanıp yeniden kullanılabilir. Ölçek taraması için en verimli |
| **OneCycle** | Warmup + tek büyük döngü + hızlı iniş | `[M]` arXiv:1708.07120 | Sabit bütçede iyi; bütçe değişince yeniden koşmak gerekir |
| **Inverse-sqrt** | `η∝1/√t` | `[M]` arXiv:1706.03762 | Sonsuz ufuk için; sabit bütçede cosine/WSD genelde daha iyi |
| **Constant** | Sabit LR | `[M]` | Decay'siz sabit LR, aynı bütçede daha kötü; Schedule-Free bunu telafi etmeye çalışır |
| **Min LR** | Son LR oranı | `[M]` arXiv:2509.01440 | %10 yerine %1 (veya daha altı) daha iyi; bu, en ucuz kazançlardan biri |
| **Batch/LR scaling** | Batch büyünce LR büyüt | `[M]` SGD için arXiv:1711.00489; kritik batch arXiv:1812.06162; Adam için √ ölçek `[F]` | Lineer ölçek SGD+warmup için kanıtlı; Adam için √ ölçek folklor. Kritik batch boyutundan sonra fayda azalır |
| **μP transfer** | Genişlikle LR/init ölçekle | `[M]` arXiv:2011.13377, arXiv:2203.03466 | 5M→150M ailesinde hiperparametre transferi için değerli; aynı modelde bedava kalite garantisi değil |
| **SWA/EMA** | Son ağırlıkları ortala | `[M]` arXiv:2405.18392 | Cooldown boyunca küçük, neredeyse bedava kazanç |

**Yerleşik olan `[M]`:** warmup gerekli; cosine iyi bir varsayılan; WSD eşdeğer
ve yeniden kullanılabilir; 1-sqrt cooldown iyi; son LR belirgin; EMA faydalı.
**Folklor `[F]`:** "LR = 6e-4 sabittir", "batch iki katına LR iki katına"
(Adam için evrensel değil), "warmup %1 olmalı", "min LR %10 olmalı".
**Bizim protokolde:** `train.py` warmup + cosine + `min_lr` kullanıyor;
WSD/OneCycle/inv-sqrt yalnızca `scripts/learn_eff_pilot.py` içinde.

---

## 3. Veri örnekleme

| Yöntem | Girdi ihtiyacı | Yeni veri / öğretmen? | Kanıt | Bizde uygulanabilir? |
| --- | --- | --- | --- | --- |
| **Curriculum** | Zorluk sırası (uzunluk, kayıp) | Hayır | `[M]` Bengio 2009; LLM'de karışık | Evet; etki küçük ve LR ile karışır |
| **Anti-curriculum** | Aynı sıra, ters | Hayır | `[F]`/karışık | Evet; bazen zor örnek önce daha iyi |
| **DoReMi** | Proxy model + grup DRO | Hayır (proxy eğitim) | `[M]` arXiv:2305.10429 | Evet ama 1–3 proxy koşusu gerekir; 50M'de proxy ucuz |
| **RHO-LOSS** | Holdout + "irreducible loss" modeli | Referans model (öğretmen LLM değil) | `[M]` arXiv:2206.07137 | Evet; her batch'te ek forward, karmaşıklık yüksek |
| **Selective backprop** | Token başına kayıp | Hayır | `[M]` arXiv:1803.00942 | Evet; geri yayılımın %30–50'sini atabilir, yanlılık riski |
| **Dinamik veri karışımı** | Çok sayıda küçük proxy koşu + regresyon | Hayır | `[M]` arXiv:2409.02908, arXiv:2407.01492 | Evet ama proxy bütçesi gerekir; 50M'de ölçeklenebilir |
| **Zorluk duyarlı örnekleme** | Kendi kaybı | Hayır | `[F]`/zayıf | Evet; geri besleme döngüsü riski (kolay örnekleri aç bırakır) |
| **Kalite ağırlıklı** | Mevcut kalite skorları | Hayır | `[M]` arXiv:2406.11794 | Evet; yeni veri toplamadan yalnızca yeniden ağırlıklandırma |
| **Alan duyarlı** | TR/EN/kod/matematik etiketleri | Hayır | `[M]` doğrudan | **Evet; en yüksek getirili ve en güvenli** |
| **Tekrar kontrolü** | Doküman bazında epoch sayacı | Hayır | `[M]` arXiv:2305.16264 | Evet; ~4 epoch'a kadar benzersiz veriye yakın, sonrası azalan getiri |
| **Uyarlanabilir dizi uzunluğu** | Uzunluk kovaları | Hayır | `[M]` arXiv:2108.06084, *Dataset Decomposition* (NeurIPS 2024) | Evet; dikkat maliyeti gerçekten düşer |

**Bu kısıtlarda gerçekten yapılabilir olanlar:** alan karışımı ve TR/EN oranı,
tekrar tavanı, ilerlemeli dizi uzunluğu, selective backprop, anti-curriculum.
**Proxy bütçesi isteyenler:** DoReMi, RHO-LOSS, RegMix/veri karışım yasaları.
**Yapılmaması gerekenler:** yeni veri toplama, öğretmen modelden skorlama,
dışarıdan kalite modeli indirme.

---

## 4. Öğrenme hedefleri

| Amaç | Ne değişir | Adil kıyas | Kanıt | Not |
| --- | --- | --- | --- | --- |
| **MTP (multi-token)** | `k` ek head, `t+1..t+k` tahmini | Aynı token + aynı duvar saati; ek head FLOPs'u hesaba kat | `[M]` arXiv:2404.19737, arXiv:2412.19437 | 13B'de kod/matematikte iyi; 50M'de nötr olabilir. Bizde `MTPHead` ve `mtp_depth` var |
| **z-loss** | `α·log²Z` (logit normalizasyonu) | Aynı model/token; son metrik düz CE | `[M]` arXiv:2204.02311 | Ucuz, bf16'da taşmayı engeller; **güçlü aday** |
| **Focal loss** | `(1−p)^γ·CE` | Son metrik düz CE/BPB; aynı bütçe | `[M]` arXiv:1708.02002 | Kolay token'ları bastırır; kalibrasyonu bozabilir |
| **Unlikelihood** | Negatif adaylara karşı kayıp | Doğal değil | `[M]` arXiv:1908.04319 | Ön-eğitimde negatif küme tanımlamak zor; **şimdilik değil** |
| **R-Drop** | İki dropout geçişi + KL tutarlılığı | Eşit FLOP (2× forward) | `[M]` arXiv:2106.14448 | Küçük modelde yardımcı olabilir ama 2× maliyet |
| **Deep supervision** | Ara katmanlara ek head | Aynı token; ek head maliyeti | `[M]` çoğunlukla vision | LM'de kanıt zayıf; mimariyi karmaşıklaştırır |
| **Token ağırlıklama** | Kayıp/grad büyüklüğüne göre ağırlık | Ağırlıklar toplamı token sayısına normalize | `[M]` arXiv:2402.09668 | Uzun kuyruk alanları dengeleyebilir; gürültüyü de büyütür |
| **Self-paced** | Kayıp eşiğine göre örnek seçimi | Aynı bütçe | `[F]` zayıf | Kararsız; geri besleme döngüsü |
| **Auxiliary entropy** | Çeşitlilik terimi | Düz CE ile karşılaştır | `[M]` karışık | CE'yi iyileştirmeyebilir; kalibrasyonu bozar |

**Adil kıyas protokolü:** hedef değişse bile nihai metrik her zaman aynı
doğrulama setinde düz next-token CE ve BPB olmalı. Aynı token, aynı model,
aynı duvar saati bütçesi; her hedef için LR yeniden taranmalı. MTP gibi ek
head'li yöntemlerde ek FLOPs'u ya bütçeye kat ya da ayrı raporla.

---

## 5. Kararlılık ve başlatma

| Teknik | Ne yapar | Kanıt | 50M'de not |
| --- | --- | --- | --- |
| **Xavier / Kaiming** | Fan-in/out'a göre ölçek | `[M]` Glorot 2010, arXiv:1502.01852 | Standart; transformer'da 0,02 init de yaygın |
| **Ölçekli residual init** | Residual çıkışını `1/√(2N)` ölçekler | `[B]` GPT-2; `[M]` arXiv:2203.00555 | Derinlikle önemli; 12–24 katmanda bile faydalı |
| **Ortogonal init** | Ağırlıkları ortogonal başlat | `[M]` arXiv:1312.6120 | Sığ modelde küçük etki; derin lineer ağlarda daha önemli |
| **μP init** | `1/fan_in` + çıkış ölçekleri | `[M]` arXiv:2203.03466 | LR transferi için; tek modelde bedava kazanç değil |
| **DeepNorm** | Residual'ı `α` ile ölçekle + özel init | `[M]` arXiv:2203.00555 | 1000 katman için; 12–24 katmanda gereksiz |
| **ReZero** | `x←x+α·F(x)`, `α=0` başlar | `[M]` arXiv:2003.04887 | Basit; kazanç küçük |
| **QK-Norm** | Q,K'yi head başına normalize et | `[M]` arXiv:2010.04245; ViT-22B arXiv:2302.05442; Chameleon arXiv:2405.09818 | Dikkat logitlerinin büyümesini engeller; **ucuz ve güçlü aday**. Bizde `qk_norm` bayrağı var |
| **RMSNorm** | Ölçek-only normalizasyon | `[M]` arXiv:1910.07467 | Pre-norm standart; LayerNorm'dan ucuz |
| **Sandwich norm** | Alt katman öncesi + sonrası norm | `[M]` arXiv:1906.01787 | Derinlikte kararlılık; küçük ek maliyet |
| **SubLN** | Alt katman içinde ek normlar | `[M]` arXiv:2210.06423 | Mütevazı; karmaşıklık artar |
| **Residual scaling** | `1/√N` veya `1/√(2N)` | `[M]` yukarıdaki DeepNet/GPT-2 | Ölçekli init ile aynı aile |
| **bf16 / fp16** | Karışık hassasiyet | `[M]` arXiv:1710.03740 | 3060 ikisini de destekler, FP8 yok. bf16 geniş aralık; fp16 + GradScaler daha hızlı olabilir. Taşma ve logit büyümesi izlenmeli |
| **Spike algılama/kurtarma** | Grad norm/kayıp eşiği; adım atla, checkpoint'e dön, LR düşür | `[M]` arXiv:2312.16903; `[B]` OLMo 2 arXiv:2501.00656 | Küçük modelde nadir ama protokol hazır olmalı: eşik, geri alma, yeniden başlatma |

**3060'a özgü not:** Ampere'de bf16 desteklenir ama fp16 tensor çekirdekleri
de hızlıdır; hangisinin daha hızlı olduğu ölçülmeli `[Ö]`. FP8 yoktur; FP8
tarifleri bu GPU'da geçersizdir. TF32 matmul açılabilir. Loss spike'ları
çoğunlukla dikkat logitleri ve gömme büyümesinden gelir; QK-Norm + z-loss +
gömme ölçeği en ucuz savunmadır.

---

## 6. Verimlilik teknikleri

| Teknik | Kazanç türü | Gerçek mi? | Kanıt | Not |
| --- | --- | --- | --- | --- |
| **Gradient accumulation** | Büyük batch | Evet, ama hesap/bellek kazancı yok | `[M]` standart | Ortalama kayıpta doğru normalizasyon şart; dropout/BN ile eşdeğerlik bozulur |
| **İlerlemeli dizi uzunluğu** | Hesap + kararlılık | **Evet** | `[M]` arXiv:2108.06084, arXiv:2310.00576 | Dikkat O(T²); kısa başla, uzat. 3060'ta en gerçek kazançlardan |
| **Packing** | Dolgu israfını kaldırır | **Evet** | `[M]` arXiv:2107.02027 | Doküman sınırı maskesi yoksa çapraz kontaminasyon; küçük modelde EOS ayırıcı genelde yeterli |
| **Selective gradient / checkpointing** | Bellek ↔ hesap | Evet (checkpointing) | `[M]` arXiv:1604.06174 | Checkpointing ~%30 hesap karşılığı bellek kazancı; selective backprop hesap kazancı ama yanlı |
| **Katman dondurma** | Erken hesap | Kısmen | `[M]` karışık | 50M'de bellek kazancı küçük; uzun süre dondurma kaliteyi düşürür |
| **İlerlemeli büyüme** | Küçükten büyüğe | Kısmen | `[M]` bert2BERT (Gong et al., ICML 2020; arXiv kimliği doğrulanmadı), Net2Net arXiv:1511.05641 | Hesap tasarrufu ama mühendislik ve kalite riski |
| **Token dropping** | Hesap | Encoder'da evet, causal LM'de zor | `[M]` arXiv:2203.13240 | 50M causal LM'de gürültülü; dikkat maskesiyle uğraşmaya değmez |
| **LayerDrop** | Düzenlileştirme / çıkarım | Eğitimde hesap kazancı yok | `[M]` arXiv:1909.11556 | Hız için değil, regularizasyon için |
| **Mixture of Depths** | Token'ları katmanlara yönlendirir | Büyük ölçekte evet | `[M]` arXiv:2404.02258 | 5M–50M'de yönlendirme maliyeti kazancı yiyebilir |
| **GaLore / APOLLO / LISA / ReLoRA** | Düşük dereceli optimizer state | Bellek evet, hesap hayır | `[M]` arXiv:2403.03507, arXiv:2412.05270, arXiv:2404.05662, arXiv:2307.05695 | 150M'de bellek darboğaz değilse gereksiz; GaLore kaliteyi düşürebilir; LISA/ReLoRA ince ayar/continual için |

**Gerçek kazanç `[M]`:** ilerlemeli dizi uzunluğu, packing, activation
checkpointing, büyük ölçüde MoD. **Ölçeğimizde snake oil:** LayerDrop'u hız
sanmak, causal LM'de token dropping, bellek darsa değilse GaLore, 5M'de MoD,
sıfırdan ön-eğitimde ReLoRA.

---

## 7. Sırada ne test edilmeli? (beklenen etki sırası)

Aşağıdaki etki büyüklükleri **tahmindir**, ölçüm değildir; 50M / 600–1500 adım
için val loss cinsinden kaba aralıklar. Her satır 2–3 seed ister.

| Sıra | Deney | Beklenen etki | Risk | Neden bu sırada |
| ---: | --- | --- | --- | --- |
| 1 | **Son LR oranı** (0,1 → 0,01) + 1-sqrt cooldown | 0,02–0,08 val loss | Düşük | En ucuz, en tekrarlanabilir kazanç `[M]` |
| 2 | **Warmup süresi + β2** (0,95 → 0,999) + grad clip | 0,01–0,05 | Düşük | Uzun koşuda β2 belirgin `[M]`; kısa pilotta yanıltıcı olabilir |
| 3 | **Stabilite paketi:** QK-Norm + z-loss + gömme ölçeği | 0,01–0,05 veya ıraksamanın önlenmesi | Düşük | Yüksek LR'ye izin verir; bf16'da taşmayı keser |
| 4 | **Alan karışımı + tekrar tavanı** (TR/EN/kod/matematik) | 0,01–0,06 | Orta | Yeni veri gerektirmez; doğrulama setine aşırı uyum riski |
| 5 | **NorMuon vs AdamW** (eşleşmiş LR, 3 seed) | 0–0,03 | Orta | Zaten kodda; ölçekte küçük kazanç beklenir |
| 6 | **AdEMAMix** (α, β3 warmup ile) | 0,01–0,04 | Orta | 720M'de en iyi `[M]`; +%50 state ve tuning |
| 7 | **Packing + ilerlemeli dizi** (64→128→256) | Kayıp nötr; throughput +%10–30 | Düşük | Gerçek hesap kazancı `[M]` |
| 8 | **Selective backprop / token ağırlıklama** | 0–0,02 | Orta | Hesap kazancı ölçülebilir, kalite etkisi belirsiz |
| 9 | **MTP-1** (eşit duvar saati) | 0–0,02 (50M), daha fazla 150M | Orta | Zaten var; ek head maliyeti hesaba katılmalı |
| 10 | **SOAP / Shampoo / Sophia** | ≤0 veya negatif duvar saati | Yüksek | Küçük ölçekte adım maliyeti baskın; **öncelik değil** |

**Önerilen ilk üç:** (1) LR programı, (2) stabilite paketi, (3) alan karışımı.
Optimizer yarışı ancak bu üç eksen sabitlendikten sonra anlamlı olur.

---

## 8. Bozkurt'a uygulanabilirlik

### 8.1 Zaten var (kodda doğrulandı)

- **AdamW:** üretim referansı; `src/bozkurt/train.py` fused AdamW kullanıyor.
- **NorMuon (HybridMuonAdamW):** `src/bozkurt/optimizer.py`; NS5 ve relaxed
  cubic NS, satır bazlı ikinci moment (`row_norm`), 2D matrisler Muon,
  gömme/head/norm AdamW grubunda. `docs/research/training/learning-efficiency.md`
  bunu üretim adayı olarak listeliyor.
- **MTP:** `src/bozkurt/model/mtp.py` (`MTPHead`) ve `config.mtp_depth`.
- **Hybrid FP:** `config.get_hybrid_fp_config`; seçili katmanlarda düşük hassasiyet.
- **Ternary ağırlıklar:** `config.ternary_weights`, `quant_scheme` ("ternary",
  "dual5", "asym", "sym13", "sym15", "adapt") ve `model/ternary.py`.
- **Ek optimizer'lar:** aynı dosyada Lion, CautiousAdamW, Adafactor, AdEMAMix,
  ScheduleFreeAdamW da implement edilmiş (üretim referansı değil, deney kolu).
- **QK-Norm:** `config.qk_norm` ve `model/attention.py` bayrağı olarak var.
- **Scheduler:** üretim eğitimcisi warmup + cosine + `min_lr`; WSD, inv-sqrt,
  OneCycle yalnızca pilot script'te.

### 8.2 Pilot iskeletinde var, üretimde yok

`scripts/learn_eff_pilot.py` şu kolları içeriyor: WSD/inv-sqrt/OneCycle,
QK-Norm, sandwich norm, SubLN, z-loss, focal loss, selective backprop,
self-paced, orthogonal/Xavier/Kaiming init, gradient centralization/AGC.
Bunlar literatür notundaki fikirlerin çoğunu zaten test edilebilir kılıyor;
eksik olan **sonuçlar ve çok seed'li doğrulama**.

### 8.3 Yeni olanlar

- **Optimizer:** SOAP, Shampoo, Sophia, MARS, Adam-mini, Prodigy, ADOPT,
  Dion/MuonEq. Bunlardan yalnızca AdEMAMix/MARS'ın 720M'ye kadar bağımsız
  kanıtı var; SOAP/Shampoo tek GPU'da adım maliyeti yüzünden öncelik değil.
- **Scheduler:** WSD + 1-sqrt'in üretim eğitimcisine alınması; son LR oranının
  %1'e çekilmesi.
- **Veri:** DoReMi/RHO-LOSS proxy'leri, RegMix tarzı karışım araması,
  Dataset Decomposition (değişken dizi uzunluğu), tekrar tavanı.
- **Hedef:** z-loss ve MTP ağırlığının eşit duvar saati altında taranması;
  focal/R-Drop ikincil.
- **Mimari:** Mixture of Depths, ilerlemeli büyüme, düşük dereceli
  optimizer'lar (yalnızca bellek darsa).

### 8.4 Kısıtlara göre net öneri

Yeni veri ve öğretmen olmadan en savunulabilir program: **LR/scheduler
eksenini bitir**, **stabilite paketini sabitle**, **alan karışımını ve tekrar
tavanını ayarla**, sonra optimizer'ları eşleşmiş koşullarda karşılaştır.
NorMuon zaten elimizde olduğu için ilk optimizer adayı; AdEMAMix ikinci.
SOAP/Shampoo/Sophia bu ölçekte beklenen getirisi negatif olduğu için sonraya.

---

## 9. Kaynaklar

**Optimizer'lar**

1. Loshchilov & Hutter, *Decoupled Weight Decay Regularization*, ICLR 2019, arXiv:1711.05101.
2. Jordan et al., *Muon: An optimizer for hidden layers in neural networks*, blog, 2024.
3. Liu et al., *Muon is Scalable for LLM Training*, 2025, arXiv:2502.16982.
4. Li et al., *NorMuon: Making Muon more efficient and scalable*, ICML 2026, arXiv:2510.05491.
5. Vyas et al., *SOAP: Improving and Stabilizing Shampoo using Adam*, ICLR 2025, arXiv:2409.11321.
6. Gupta et al., *Shampoo: Preconditioned Stochastic Tensor Optimization*, ICML 2018, arXiv:1802.09568.
7. Chen et al., *Symbolic Discovery of Optimization Algorithms* (Lion), NeurIPS 2023, arXiv:2302.06675.
8. Shazeer & Stern, *Adafactor: Adaptive Learning Rates with Sublinear Memory Cost*, ICML 2018, arXiv:1804.04235.
9. Defazio et al., *The Road Less Scheduled* (Schedule-Free), 2024, arXiv:2405.15682.
10. Liang et al., *Cautious Optimizers: Improving Training with One Line of Code*, 2024, arXiv:2411.16085.
11. Pagliardini, Ablin & Grangier, *The AdEMAMix Optimizer: Better, Faster, Older*, ICLR 2025, arXiv:2409.03137.
12. Liu et al., *Sophia: A Scalable Stochastic Second-order Optimizer for Language Model Pre-training*, 2023, arXiv:2305.14342.
13. Yuan et al., *MARS: Unleashing the Power of Variance Reduction for Training Large Models*, ICML 2025, arXiv:2411.10438.
14. Zhang et al., *Adam-mini: Use Fewer Learning Rates To Gain More*, ICLR 2025, arXiv:2406.16793.
15. Mishchenko & Defazio, *Prodigy: An Expeditiously Adaptive Parameter-Free Learner*, 2023, arXiv:2306.06101.
16. Taniguchi et al., *ADOPT: Modified Adam Can Converge with Any β2 with the Optimal Rate*, NeurIPS 2024, arXiv:2411.02853.
17. Ahn et al., *Dion: Distributed Orthonormalized Updates*, 2025, arXiv:2504.05295.
18. *Benchmarking Optimizers for Large Language Model Pretraining*, 2025, arXiv:2509.01440.
19. *Fantastic Pretraining Optimizers and Where to Find Them*, ICLR 2026 (arXiv kimliği doğrulanmadı).

**LR / scheduler**

20. Smith, *Cyclical Learning Rates for Training Neural Networks*, WACV 2017, arXiv:1506.01186.
21. Smith & Topin, *Super-Convergence*, 2017, arXiv:1708.07120.
22. Vaswani et al., *Attention Is All You Need*, NeurIPS 2017, arXiv:1706.03762.
23. Liu et al., *On the Variance of the Adaptive Learning Rate and Beyond* (RAdam), ICLR 2020, arXiv:1908.03265.
24. Hägele et al., *Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations*, NeurIPS 2024, arXiv:2405.18392.
25. Hu et al., *MiniCPM: Unveiling the Potential of Small Language Models*, 2024, arXiv:2404.06395.
26. Wen et al., *Understanding Warmup-Stable-Decay Learning Rates: A River Valley Loss Landscape Perspective*, ICLR 2025, arXiv:2410.05192.
27. Defazio et al., *Optimal Linear Decay Learning Rate Schedules*, 2023, arXiv:2310.07831.
28. McCandlish et al., *An Empirical Model of Large-Batch Training*, 2018, arXiv:1812.06162.
29. Smith et al., *Don't Decay the Learning Rate, Increase the Batch Size*, ICLR 2018, arXiv:1711.00489.
30. Yang & Hu, *Feature Learning in Infinite-Width Neural Networks*, ICML 2021, arXiv:2011.13377.
31. Yang et al., *Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer* (μP), 2022, arXiv:2203.03466.

**Veri**

32. Bengio et al., *Curriculum Learning*, ICML 2009.
33. Xie et al., *DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining*, NeurIPS 2023, arXiv:2305.10429.
34. Mindermann et al., *Prioritized Training on Points that are Learnable, Worth Learning, and Not Yet Learnt* (RHO-LOSS), ICML 2022, arXiv:2206.07137.
35. Katharopoulos & Fleuret, *Not All Samples Are Created Equal: Deep Learning with Importance Sampling*, ICML 2018, arXiv:1803.00942.
36. Ye et al., *Data Mixing Laws: Optimizing Data Mixtures by Predicting Language Modeling Performance*, 2024, arXiv:2409.02908.
37. Liu et al., *RegMix: Data Mixture as Regression for Language Model Pre-training*, 2024, arXiv:2407.01492.
38. Li et al., *DataComp-LM: In Search of the Next Generation of Training Sets for Language Models*, 2024, arXiv:2406.11794.
39. Muennighoff et al., *Scaling Data-Constrained Language Models*, NeurIPS 2023, arXiv:2305.16264.
40. Press et al., *Shortformer / sequence length warmup*, NeurIPS 2022, arXiv:2108.06084.
41. Shi et al., *GrowLength: Accelerating LLMs Pretraining by Progressively Growing Training Length*, 2023, arXiv:2310.00576.
42. Krell et al., *Efficient Sequence Packing without Cross-contamination*, 2021, arXiv:2107.02027.
43. *Dataset Decomposition: Faster LLM Training with Variable Sequence Length Curriculum*, NeurIPS 2024 (arXiv kimliği doğrulanmadı).

**Hedefler / kararlılık / verimlilik**

44. Gloeckle et al., *Better & Faster Large Language Models via Multi-token Prediction*, 2024, arXiv:2404.19737.
45. DeepSeek-AI, *DeepSeek-V3 Technical Report*, 2024, arXiv:2412.19437.
46. Chowdhery et al., *PaLM: Scaling Language Modeling with Pathways*, 2022, arXiv:2204.02311.
47. Lin et al., *Focal Loss for Dense Object Detection*, ICCV 2017, arXiv:1708.02002.
48. Welleck et al., *Neural Text Generation with Unlikelihood Training*, ICLR 2020, arXiv:1908.04319.
49. Wu et al., *R-Drop: Regularized Dropout for Neural Networks*, NeurIPS 2021, arXiv:2106.14448.
50. Sachdeva et al., *How to Train Data-Efficient LLMs*, 2024, arXiv:2402.09668.
51. Wang et al., *DeepNet: Scaling Transformers to 1,000 Layers*, 2022, arXiv:2203.00555.
52. Bachlechner et al., *ReZero is All You Need: Fast Convergence at Large Depth*, UAI 2021, arXiv:2003.04887.
53. Henry et al., *Query-Key Normalization for Transformers*, 2020, arXiv:2010.04245.
54. Zhang & Sennrich, *Root Mean Square Layer Normalization*, NeurIPS 2019, arXiv:1910.07467.
55. Wang et al., *Learning Deep Transformer Models for Machine Translation* (sandwich norm), ACL 2019, arXiv:1906.01787.
56. Wang et al., *Foundation Transformers* (Sub-LN), 2022, arXiv:2210.06423.
57. Micikevicius et al., *Mixed Precision Training*, ICLR 2018, arXiv:1710.03740.
58. Takase et al., *Spike No More: Stabilizing the Pre-training of Large Language Models*, COLM 2025, arXiv:2312.16903.
59. OLMo Team, *OLMo 2: The Best Fully Open Language Model to Date*, 2025, arXiv:2501.00656.
60. Zhao et al., *GaLore: Memory-Efficient LLM Training by Gradient Low-Rank Projection*, 2024, arXiv:2403.03507.
61. Zhu et al., *APOLLO: SGD-like Memory, AdamW-level Performance*, 2024, arXiv:2412.05270.
62. Pan et al., *LISA: Layerwise Importance Sampling for Memory-Efficient Large Language Model Fine-Tuning*, 2024, arXiv:2404.05662.
63. Lialin et al., *ReLoRA: High-Rank Training Through Low-Rank Updates*, 2023, arXiv:2307.05695.
64. Raposo et al., *Mixture of Depths: Dynamically Allocating Compute in Transformer-Based Language Models*, 2024, arXiv:2404.02258.
65. Fan et al., *Reducing Transformer Depth on Demand with Structured Dropout* (LayerDrop), ICLR 2020, arXiv:1909.11556.
66. Hou et al., *Token Dropping for Efficient BERT Pretraining*, ACL 2022, arXiv:2203.13240.
67. Gong et al., *Efficient Training of BERT by Progressively Stacking*, ICML 2020 (arXiv kimliği doğrulanmadı).
68. Chen et al., *Training Deep Nets with Sublinear Memory Cost* (checkpointing), 2016, arXiv:1604.06174.
