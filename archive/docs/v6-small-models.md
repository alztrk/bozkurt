# 135M Sınıfı Modellerin Stratejileri (literatür özeti)

Doğrulanmamış vendor iddiaları "vendor bildirimi" olarak etiketlidir.
Ortak desen: hepsi deep-thin + GQA + tied embeddings + SwiGLU +
2048 bağlam kullanır; fark veri ve token bütçesindedir.

## SmolLM-135M (HF, 2024)
- 600B token SmolLM-Corpus: FineWeb-Edu-dedup 220B (Llama3-70B
  anotasyonlarıyla eğitilmiş eğitici kalite sınıflandırıcısıyla filtreli),
  Cosmopedia v2 28B (**Mixtral ile üretilmiş sentetik ders kitapları**),
  Python-Edu 4B (Llama3 anotasyonlu sınıflandırıcı).
- Mimari MobileLLM-benzeri deep-thin GQA, tied embedding, ctx 2048,
  vocab 49.152 (korpusta eğitilmiş BPE).
- Scheduler: trapezoidal (WSD), %20 cooldown. AdamW.
- SFT: WebInstructSub + StarCoder2-Self-OSS-Instruct (1 epoch), DPO.
- Not: kalite sınıflandırıcısı ve sentetik metinler öğretmen çıktısıdır;
  bizim kısıtımız altında bu iki kaldıraç kapalıdır. Bizdeki karşılığı:
  HPLT WDS kalite sıraları (sezgisel) + programatik üretim.

## SmolLM2-135M (HF, 2025)
- 2T token, tek aşamalı yüksek-kalite karışım: DCLM-Edu (FineWeb-Edu
  sınıflandırıcısıyla filtreli) + FineWeb-Edu + Cosmopedia + Stack-Edu +
  FineMath/InfiMM-WebMath. 135M/360M'da çok aşamalı yerine tek aşama.
- WSD scheduler, %20 decay, lr 3e-3 (135M); AdamW (0.9, 0.95).
- Tokenizer 49.152. GSM8K (instruct) bile %1,4 — bu ölçekte matematik
  zaten zayıftır; beklentiler buna göre ayarlanmalı.

## MobileLLM-125M (Meta, ICML 2024)
- 30 katman × d576, 9Q/3KV GQA, SwiGLU, tied embedding, vocab 32K,
  ctx 2048; 1T token; Adam lr 2e-3, wd 0.1, cosine; 32×A100, ~3 gün.
- Ablasyonlar: deep-thin > wide (12→30 katman +puan), embedding sharing
  tasarrufunu katmana yatırmak, GQA. **LS varyantı: ardışık blok paylaşımı**
  (her blok iki kez) aynı parametrede +%0,7 — bizim Loop2 adayının
  komşusu ama paylaşım granülaritesi blok-bazlıdır.
- Önemli negatif sonuç: **label+KD (distillation) kazandırmadı**
  (43,8 vs 43,9) — öğretmen-free duruşumuzla tutarlı bir kanıt.

## GPT-X2.5-135M (Axiomic Labs, 2026) — vendor bildirimi
- 135M, 75B token, 30L×576, XGQA 9/3, FFN 1728 (3× genişlik), vocab 32.770,
  ctx 2K→8K (60B sonrası), XSA projeksiyonu (QK-Norm yerine), WSD.
- Veri: 11 kaynaklı müfredat (FineWeb-Edu, DCLM, FineMath, Cosmopedia,
  SmolTalk...). Yani "75B token verimi" iddiası **öğretmen-üretili
  Cosmopedia/SmolTalk bileşimini de içerir**; tamamen öğretmensiz bir
  sonuç değildir. Intelligence Index 25,17 (SmolLM2-135M 27,13) vendor
  metodolojisiyle raporlanmıştır; bağımsız doğrulama yoktur.
- Tek RTX 3080 Ti'da ~800 saat iddiası vendor bildirimidir.

## Bizim konumumuz ve çıkarılan dersler

| Kaldıraç | Onlar | Biz (kısıtlı) |
| --- | --- | --- |
| Token bütçesi | 600B–2T (135M) | 40B aday (300× az) |
| Mimari | deep-thin GQA tied SwiGLU | aynı aile + Hybrid FP (pencere/global) |
| Tokenizer | 32K–49K BPE | 16K bayt-BPE (TR fertility bedeli) |
| Scheduler | WSD/trapezoidal %20 decay | WSD adayı (planda) |
| Kalite filtresi | öğretmen-anotasyonlu sınıflandırıcı | HPLT WDS sezgisel sıraları |
| Sentetik veri | öğretmen-üretili ders kitapları | programatik üretim (öğretmensiz) |
| Optimizer | AdamW (0.9, 0.95) | NorMuon (kendi pilotlarımızda üstün) |

Sonuç: benchmark mutlak değerlerinde bu modellerle 40B tokenda
yarışmak gerçekçi değildir (50× token farkı). Bizim rekabet eksenimiz:
TR+EN dengeli kalitede eşit-bütçe karşılaştırmaları ve seçilmiş
görevlerde (dil bilgisi, Türkçe üretim) verim. GPT-X2.5'ün 75B-token
sonucu, müfredat/kalite karışımının token sayısından bağımsız
önemini gösterir — öğretmen-free kolumuz programatik üretim +
WDS sıralı seçimdir.
