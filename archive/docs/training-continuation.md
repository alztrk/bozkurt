# Devam Eğitimi (2B / 5B / 10B token) - 50M

1B token koşusu bir değerlendirme kilometre taşıdır; model kapasitesi burada
bitmez. Aynı checkpoint üzerinden devam edilir, sıfırdan eğitim gerekmez.

## Hesap

Tarif: batch 32 x 512 = 16.384 token/adım (A100, compile, SF lr 1,5e-3).

| Hedef token | Adım sayısı (token / 16.384) | ~süre @303K tok/s |
|---|---:|---:|
| 1B | 61.035 | ~55 dk |
| 2B | 122.070 | ~1,8 saat |
| 5B | 305.176 | ~4,6 saat |
| 10B | 610.352 | ~9,2 saat |

## Komut

Aynı konfigürasyonla, yalnız `--steps` büyütülür (`--auto-resume` son
checkpoint'ten devam eder; optimizer, RNG, sampler ve veri imleci korunur):

```python
# VM icinde:
TRAIN_BATCH_SIZE=32 TRAIN_STEPS=122070 TRAIN_LR=1.5e-3 TRAIN_COMPILE=1 \
CKPT_REPO=alztrk/bozkurt-50m-pretrain-v2 python scripts/colab_train/vm_setup.py
```

veya dogrudan:

```
python -m bozkurt.train --data /content/data/tokenized_v7 \
  --vocab /content/bozkurt/data/v6_tokenizer/final_bpe_16k.vocab \
  --model-size 50m --steps 122070 --batch-size 32 --sequence-length 512 \
  --precision bf16 --optimizer schedule_free --native-sf --embedding-scale sqrt_d \
  --learning-rate 1.5e-3 --sf-beta1 0.9 --sf-beta2 0.998 --warmup-steps 1000 \
  --rope-cache --compile --compile-mode default \
  --eval-interval 5000 --eval-batches 10 --checkpoint-interval 5000 \
  --output /content/work/50m_pretrain.pt \
  --checkpoint-mirror-dir /content/work/mirror --checkpoint-mirror-keep 2 \
  --auto-resume
```

## Kurallar

- Resume ayar kontrolü batch, grad-accum, warmup, LR, seed, optimizer, wd ve
  LR programını karşılaştırır; bunlar değiştirilemez. `--steps` değişebilir.
- Schedule-Free'ta harici LR zamanlaması yoktur; devam ederken LR sabit kalır.
- SFT/midtraining için ayrı checkpoint isimleri kullan (`...-mid.pt`, `...-sft.pt`).
- Uzun koşularda `CKPT_REPO` ayrı tutulmalı (ör. `...-2b`) ki aynalar karışmasın.
