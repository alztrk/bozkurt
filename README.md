# Bozkurt

**Alican Öztürk · Mehmet Arda Süzer**

Tek GPU ile sıfırdan eğitilen, Türkçe–İngilizce iki dilli küçük dil
modelleri ailesi (50M–1B parametre). Model, tokenizer, veri filtresi,
alt küme seçimi ve paketleme dahil her bileşeniyle baştan yazıldı;
veri hattının kritik araçları **Rust**, model ve eğitim **Python/PyTorch**.

Makale taslağı: [`archive/docs/paper.md`](archive/docs/paper.md) ·
Proje günlüğü: [`docs/proje.md`](docs/proje.md)

## Öne çıkan sonuçlar

| Ölçüm | Değer |
| --- | --- |
| 50M eğitim hızı (A100, seq2048) | ~308K token/sn |
| 150M eğitim hızı (A100, seq2048) | ~118K token/sn |
| v4 (50M, 5B token) holdout kaybı | 2,085 (kategori ortalaması) |
| Türkçe gramer (107 minimal çift) | %85,0 (91/107) |
| TR bits/byte (referanslara karşı) | 1,26 — en iyi referans 1,62 |

Tasarım seçimleri eşit-token pilotlarıyla doğrulanmıştır: Hibrit FP
(yerel GQA-4 + pencere 512 / küresel tam MHA) ve NorMuon (cubic
Newton–Schulz). Negatif sonuçlar (MTP, annealsız ternary, loop)
de aynı protokolla belgelidir; ayrıntılar makalededir.

## Hızlı başlangıç

Gereksinimler: Python 3.12+, Rust (cargo), (opsiyonel) CUDA'lı GPU.

```bash
git clone <repo-adresi>
cd bozkurt
python -m venv .venv
.venv/bin/pip install -r requirements.txt   # Windows: .venv\Scripts\python.exe
pip install -e .

cd native && cargo build --release && cd ..
```

Windows'ta PyPI varsayılanı CPU-only torch kurar; CUDA için
`requirements.txt` başındaki `--index-url .../cu128` komutu gerekir.
Colab/Linux'ta hazır torch yeterlidir.

Testler:

```bash
python -m unittest discover -s tests
cd native && cargo test
```

## Eğitim (50M pilot tarifi)

```bash
python -m bozkurt.train \
  --data data/subsets/data50m4 --output checkpoints/bozkurt-50m.pt \
  --model-size 50m --steps 2000 --batch-size 32 --sequence-length 2048 \
  --learning-rate 3e-4 --warmup-steps 100 \
  --hybrid-fp --optimizer normuon --muon-lr 0.002 --muon-ns cubic \
  --compile --fused-ce
```

Tam tarif (5B token, 100 tok/parametre) ve 150M varyantı için
`archive/docs/paper.md` §3.4 ve `scripts/colab_train/vm_setup.py`
(VM eğitim tarifi; `TRAIN_MODEL_SIZE`/`TRAIN_STEPS` ortam değişkenleri)
betiklerine bakınız.

## Veri hattı (Rust)

| Araç | İş |
| --- | --- |
| `filter` | kalite + dil tespiti + kopya eleme |
| `tokenizer` | BPE eğitimi ve doküman kodlama (BTID v2) |
| `subset` | hash'li iç içe alt küme seçimi (%5 holdout) |
| `pack` / `unpack` | zlib paketleme (Python ile uyumlu) |
| `fertility` | token/kelime sayımı |
| `classify_append` | anahtar-kelime kategori ekleme |

Derlem: 20,25B token (TR 10,15B / EN 10,10B). Kaynaklar ve lisanslar:
[`archive/docs/paper.md`](archive/docs/paper.md) §3.2 tablosu.

## Değerlendirme

```bash
python scripts/eval_categories.py checkpoints/bozkurt-50m-v4-bf16.pt \
    --data data/subsets/holdout --seq 2048 --batches 8 --batch-size 4
python scripts/ref_benchmark.py eval      # bits/byte + TR gramer + üretim
python scripts/plot_curves.py --validation-only \
    --run "v4=checkpoints/bozkurt-50m-v4.metrics.jsonl" \
    --out archive/docs/figs/validation.png
```

## Lisans

Kod: MIT (bkz. [`LICENSE`](LICENSE)).
Veri kaynakları kendi lisanslarına tabidir (Wikipedia CC BY-SA,
Dolly CC BY-SA, GSM8K/MIT vb. — tam tablo makalededir); eğitilmiş
ağırlıkların dağılımı kaynak lisansları gözetilerek
değerlendirilmelidir.

## Alıntı

```bibtex
@misc{bozkurt2026,
  author = {Öztürk, Alican and Süzer, Mehmet Arda},
  title  = {Bozkurt: Tek GPU ile Sıfırdan İki Dilli Küçük Dil Modelleri},
  year   = {2026},
  note   = {Makale taslağı: archive/docs/paper.md}
}
```
