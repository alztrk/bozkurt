# Üretim Yapılandırmaları - 50M ve 150M (RTX 3060 / T4 / A100)

Tarih: 2026-12-21. Bu dokuman gercek egitime hazirlik icin secilen yapilandirmalari
tanimlar. Seçimler olculmus sonuçlara dayanir; olculmemis hucreler acikca
isaretlidir.

## Secilen tarif (arastirma sonucu)

- Mimari: Dense Transformer, MHA (GQA olculdu: kalite esit, egitim %14 yavas,
  yalniz KV cache yarisi -> varsayilan MHA), SwiGLU, RMSNorm (hizli PyTorch yolu),
  RoPE + cache, tied gomme, birlesik QKV ve gate/up projeksiyonlari.
- Optimizer: Schedule-Free AdamW + native CUDA kernel (`--native-sf`),
  lr 1e-3, beta1 0.9, beta2 0.998, ~1000 adim warmup, sabit program,
  gomme olcegi sqrt(d), FP32 optimizer state.
- Guvenli alternatif: fused AdamW + WSD (`--optimizer adamw --lr-schedule wsd`).
- Veri: V7 native Rust motoru, denge TR/EN, deterministik sampler.

## Donanim yapilandirmalari

| Donanim | Model | batch x seq | grad-accum | token/adim | precision | durum |
| --- | --- | --- | --- | --- | --- | --- |
| RTX 3060 12GB | 50M | 8 x 512 | 1 | 4096 | bf16 | olculdu |
| RTX 3060 12GB | 150M | 4 x 512 | 1 | 2048 | bf16 | olculdu |
| T4 16GB (Colab) | 50M | 8 x 512 | 1 | 4096 | bf16 | olculdu (50M A-F, T4) |
| T4 16GB (Colab) | 150M | 8 x 512 | 1 | 4096 | bf16 | tahmini (olculmedi) |
| A100 40GB | 50M | 32 x 1024 | 1 | 32768 | bf16 | tahmini (erisim yok, olculmedi) |
| A100 40GB | 150M | 32 x 1024 | 1 | 32768 | bf16 | tahmini (erisim yok, olculmedi) |

Not: A100 satirlari yalnizca uyumlu bir baslangic noktasidir; bu makinede A100
ile hicbir olcum yapilmadi ve yapilmis gibi raporlanmaz. T4 150M satiri da
tahmindir (50M T4 olcumlerinden olceklendi).

## Egitim asamalari ve token butcesi

| Asama | Veri | 50M butce | 150M butce | Not |
| --- | --- | ---: | ---: | --- |
| Pretraining | V7 pretraining havuzu (35,75B kullanilabilir) | 1.0B token | 3.0B token | ~20 token/parametre (Chinchilla olcegi) |
| Midtraining | V7 midtraining havuzu | 100M | 300M | yuksek kalite karisim |
| Teacher-free SFT | V7 SFT havuzu (72,7M) | 15M | 20M | --completion-only |
| RLVR (gerekirse) | V7 RLVR havuzu (dogrulanabilir gorevler) | istege bagli | istege bagli | once dogrulayici gerekir |

Pilot sinir uyarisi: onceki 50-60M token pilot butcesi kucuk pilot havuzundan
(16,7M token) kaynaklanan bir sinirdi; tam V7 havuzuyla egitimde gecerli degildir.

## Tahmini sure (olculen tok/s ile)

| Model | Donanim | Pretraining | Midtraining | SFT | Toplam (yaklasik) |
| --- | --- | ---: | ---: | ---: | ---: |
| 50M | RTX 3060 (~30k tok/s) | ~9,3 saat | ~1 saat | ~10 dk | ~10,5 saat |
| 50M | T4 (~5k tok/s) | ~55 saat | ~6 saat | ~1 saat | ~62 saat |
| 150M | RTX 3060 (~10k tok/s) | ~83 saat | ~8 saat | ~30 dk | ~92 saat |
| 150M | T4 (~3k tok/s tahmini) | ~275 saat | - | - | pratik degil |

## Checkpoint ve degerlendirme

- Checkpoint: her 30-60 dk duvar suresi (yaklasik 5-10M token); atomik yazim
  (.tmp -> replace) + bozuk checkpoint tespiti; resume optimizer, RNG, sampler,
  veri imleci ve adimi korur.
- Degerlendirme: her ~5M token; TR ve EN validasyon loss/BPB ayri raporlanir.
- Disk rezervi: en az 20 GB bos tutulur (checkpoint basina ~0,6-1,8 GB).

## Calistirma komutlari

RTX 3060 uzerinde 50M pretraining (ornek):

```
.venv\Scripts\python.exe -m bozkurt.train --data data/tokenized_v7 `
  --vocab data/v6_tokenizer/final_bpe_16k.vocab --data-engine native `
  --model-size 50m --steps 244141 --batch-size 8 --sequence-length 512 `
  --precision bf16 --optimizer schedule_free --native-sf --embedding-scale sqrt_d `
  --learning-rate 1e-3 --sf-beta1 0.9 --sf-beta2 0.998 --warmup-steps 1000 `
  --rope-cache --eval-interval 1220 --checkpoint-interval 1220 `
  --output checkpoints/50m_pretrain.pt
```

(244.141 adim x 4096 token = 1.0B token. Adim sayisi token butcesine gore
yeniden hesaplanmalidir.)

150M pretraining:

```
.venv\Scripts\python.exe -m bozkurt.train --data data/tokenized_v7 `
  --vocab data/v6_tokenizer/final_bpe_16k.vocab --data-engine native `
  --model-size 150m --steps 1464843 --batch-size 4 --sequence-length 512 `
  --precision bf16 --optimizer schedule_free --native-sf --embedding-scale sqrt_d `
  --learning-rate 1e-3 --sf-beta1 0.9 --sf-beta2 0.998 --warmup-steps 1000 `
  --rope-cache --eval-interval 2441 --checkpoint-interval 2441 `
  --output checkpoints/150m_pretrain.pt
```

(1.464.843 adim x 2048 token = 3.0B token.)

## Dogrulanmis olculer (bu oturum)

- SF native optimizer adimi: 50M 6,03 ms (PyTorch SF 18,35; fused AdamW 5,34);
  150M 13,80 ms (PyTorch SF 49,05; fused AdamW 13,67) - onceki oturum.
- SF+sqrt_d vs AdamW WSD+linear: 50M 3,911 +- 0,064 vs 4,170 +- 0,063 (3 seed);
  150M 4,135 vs 4,554 (tek seed) - onceki oturum.
- GQA: 50M'de secildi mi? Hayir - %14 yavas (olculdu).
- Fused SwiGLU uctan uca: +%3,4, VRAM -0,14 GiB (ABBA, 200 adim, olculdu).
- GQA SDPA hizli yol duzeltmesi: op duzeyinde 5,78 -> 0,15 ms (olculdu).

## Uretim A/B dogrulamasi (RTX 3060, 220 adim, warmup 20, ABBA, 2026-12-21)

| Model | Baseline (AdamW+WSD+linear gomme, lr 3e-3) | SF+native+sqrt_d (lr 1e-3) | Oran | Loss (base -> SF) |
| --- | ---: | ---: | ---: | --- |
| 50M | 27.138 tok/s | 26.778 tok/s | 0,987 | 6,091/6,129 -> 5,824/5,846 |
| 150M | 11.439 tok/s | 11.511 tok/s | 1,006 | 6,502/6,525 -> 6,340/6,368 |

Okuma: throughput esit (gurultu icinde) ve VRAM esit; ayni token butcesinde SF loss'u belirgin dusuk.
Native SF adimi dogrulandi: sf_step_backend=native, 80/80 kabul (sessiz fallback yok).

## Colab otomasyonu (scripts/colab_train)

`auto_train.sh` (WSL) GPU acilinca egitimi otomatik baslatir ve oturum duserse devam ettirir:

- Oturum yoksa A100 -> G4 dener (`PREMIUM_WAIT_MIN`, varsayilan 45 dk), sonra T4'e duser.
- `build_train_bundle.py` paketi uretir; `vm_setup.py` veriyi HF private repodan indirir,
  egitimi arka planda baslatir; `vm_ckpt_sync.py` checkpointleri 10 dk'da bir HF'ye yazar.
- `vm_status.py` 5 dk'da bir denetlenir; oturum duserse ayni akis en son checkpoint'ten surer.

Not: native SF kerneli artik cihaz mimarisine gore derlenir (eskiden `sm_86`'ya sabit ve
MSVC bayragi kosulsuzdu; A100/Linux'ta derlenemezdi). Windows/SM86 yolu degismedi (test edildi).
