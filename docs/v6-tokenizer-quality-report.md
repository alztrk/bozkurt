# Tokenizer Kalite Raporu (50M ölçeği, yerel RTX 3060)

Protokol: `tokenizer_quality_experiment.py`, eşit-FLOP (bütçe 4,2e14), 50M
model (d=512 sınıfı, `get_model_config("50m")`), batch 16, seq 256, lr 2e-4,
warmup+cosine, fp32, **2 seed**. Metrik: held-out BPB (bit/bayt), TR ve EN ayrı.
Ham veri: `docs/v6-tokenizer-quality-50m.json`; sıçrama günlüğü: `spike_50m.csv`.

## Sonuçlar (2 seed ortalaması)

| Vocab | Parametre | Adım | BPB TR | BPB EN | BPB ort. | MFU | Peak VRAM | tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8K | 45,86M | 372 | 2,8344 | 3,0642 | 2,9493 | 0,297 | 3,6 GB | 13.738 |
| 12K | 47,90M | 356 | 2,7567 | 3,0524 | 2,9045 | 0,263 | 3,9 GB | 11.667 |
| **16K** | 49,95M | 342 | 2,7100 | 3,0816 | **2,8958** | 0,285 | 4,2 GB | 12.136 |
| 24K | 54,05M | 316 | 2,6430 | 3,3803 | 3,0116 | 0,332 | 4,8 GB | 13.028 |
| 32K | 58,14M | 293 | 2,6143 | 3,4261 | 3,0202 | 0,328 | 5,4 GB | 11.966 |

Seed dağılımı (BPB ort.): 8K [2,9238; 2,9747] · 12K [2,8559; 2,9532] ·
16K [2,8663; 2,9253] · 24K [3,0163; 3,0069] · 32K [3,0354; 3,0050].

## Yorum

- **Türkçe:** vocab büyüdükçe BPB tekdüze iyileşiyor (2,834 → 2,614; −7,8%).
  Eklemeli morfoloji daha uzun sözlükten kazanıyor.
- **İngilizce:** aksine kötüleşiyor (3,064 → 3,426; +11,8%). Eşit FLOP'ta büyük
  vocab daha az token işler (adım 372 → 293) ve gömme/logit kapasitesi artar;
  İngilizce zaten düşük token/kelime oranında olduğundan bu takas ona zarar
  veriyor.
- **Ortalama:** en iyi 16K (2,8958), 12K neredeyse eşit (2,9045). 12K–16K
  farkı seed gürültüsü (~0,05) içinde; 24K/32K'nın EN kaybı ise gürültünün
  belirgin üstünde.
- **MFU** %26–33 (fp32, RTX 3060), VRAM 3,6–5,4GB, throughput ~12K tok/s.

## Kayıp sıçramaları

Koşu bazında 3-sigma analizi (10 koşu, 3.358 adım): **hiçbir koşuda 3σ üstü
sıçrama yok**; ortalama grad norm 2,3–3,2 aralığında ve patlama göstermiyor.
Daha önceki pilotlarda görülen yüksek kayıp değerleri, adım bazlı batch
varyansıdır (loss sd ~1,6 nat); gerçek bir kararsızlık kanıtı yok. Warmup+cosine
sonrası grad norm da kontrollü.

## Sınırlılıklar

- Yalnız 2 seed, fp32, 50M model, tek veri karışımı; BPB farkları için daha çok
  seed gerekir.
- 150M ölçeği T4 üzerinde FP16 ile ayrıca koşuluyor; sonuç gelince bu rapora
  eklenecek.
- Bu rapor karar vermez; ölçümü kaydeder.
