# 150M Parametre Dağılımı ve Veri Karışımı (CPU pilotları)

Durum: mekanik pilot. 150M aday tablosu yalnız analitik (ve meta cihazda
gerçek modelle doğrulanmış) sayımdır; 5–15M eleme ve karışım pilotu tek seed'lik
CPU koşularıdır. Sonuçlar **yön bilgisi** verir; 150M kalitesinin kanıtı değildir.

Araçlar: `scripts/param_mobilellm.py`, `src/bozkurt/dataset/mixture.py`,
`scripts/mixture_pilot.py`. Tarih: 2026-12-20. Donanım: yalnız CPU
(3 torch thread, paylaşılan CPU, Windows). **GPU kullanılmadı** ve hiçbir koşuda
`torch.cuda` çağrılmadı. torch 2.11.0, numpy 2.5.5.

Referanslar:
- MobileLLM: Liu et al., *MobileLLM: Optimizing Sub-billion Parameter Language
  Models for On-Device Use Cases*, ICML 2024
  ([PMLR v235](https://proceedings.mlr.press/v235/liu24ce.html),
  [arXiv:2402.14905](https://arxiv.org/abs/2402.14905),
  [GitHub](https://github.com/facebookresearch/MobileLLM)).
- DoReMi: Xie et al., *DoReMi: Optimizing Data Mixtures Speeds Up Language
  Model Pretraining*, NeurIPS 2023
  ([arXiv:2305.10429](https://arxiv.org/abs/2305.10429)).

## Hedefli doğrulama (referanslardan ne alındı)

MobileLLM özeti ve README'sinden doğrulanan ilkeler: **derin/ince (deep and
thin) mimari**, **paylaşımlı gömme (tied embedding)**, **GQA** ve **SwiGLU**.
MobileLLM 125M/350M'nin önceki aynı boyutlu SoTA modellere göre sırasıyla
%2,7/%4,3 doğruluk kazandığını raporlar. Somut çapa: yayınlanan MobileLLM-125M
HF konfigürasyonu (`configs/125M/config.json`) hidden **576**, **30 katman**,
9 başlık (**head_dim 64**), 3 KV başlığı (**GQA 3:1**), FFN **1536** (2,67×),
vocab 32.000, `silu` (SwiGLU) ve RMSNorm. Bu, bizim tablomuzda
`L/d ≈ 0,052` ile **dar/derin** bandına düşer. Bizim aday ailemiz aynı ilkeleri
(dense GQA + SwiGLU + tied gömme) sabit tutar; değişken **genişlik/derinlik
dengesi** ve FFN genişliğidir. (HF konfigürasyonunda
`tie_word_embeddings: false` görünür; makale/README gömme paylaşımını savunur;
bu bir paketleme farkı olabilir.)

DoReMi'nin özeti: önce bir proxy modeli domainler üzerinde Group DRO ile
eğitip domain ağırlıkları çıkarır, sonra bu ağırlıklarla yeniden örnekleyip
büyük modeli eğitir. Bu görevde **yalnız basit ağırlıklı örnekleme** ile
başlandı; DoReMi ancak ilk sonuç umut verirse "plan" olarak not edilir.

---

# Bölüm 1 — 150M parametre dağılımı

## Kurulum

- Mimari: dense decoder-only GQA + SwiGLU, tied gömme, yanlılık yok,
  `vocab_size = 16.384`, `head_dim = 64`, GQA oranı 4:1
  (`n_kv_heads = max(1, n_heads/4)`), FFN boyutu 128'in katı.
- Analitik parametre formülü `ModelConfig.parameter_count`:
  katman başına `(n_heads + 2·n_kv)·64·d + d² + 3·d·ffn + 2·d`, ayrıca
  `16.384·d` gömme ve `d` son norm.
- Her gizli boyut `d ∈ {384, 512, 640, 768, 1024}` ve FFN oranı
  `{2; 2,75; 4}` için katman sayısı, |parametre − 150M| en küçük olacak şekilde
  arandı. Tablodaki sapma hedeften yüzde farkıdır.
- Doğrulama: 15 adayın tamamı `--verify` ile meta cihazda gerçek
  `CausalTransformer` kurularak sayıldı; analitik ve gerçek sayım birebir aynı
  (`ModelConfig.parameter_count == model.parameter_count()`).
- FLOP/adım: `6·N·T + 12·d·pairs·L`, `T = 2048` (seq 2048, batch 1),
  `pairs = 2048·2049/2`.

## 150M aday tablosu

Aile, derinlik/genişlik oranına göre etiketlenir:
`L/d ≤ 0,02` geniş/sığ, `≤ 0,04` dengeli, `≤ 0,12` dar/derin, üstü çok
dar/çok derin. Bu etiket bir sınıflandırmadır, kesin bir sınır değildir.

| Aile | d | L | baş | kv | ffn | oran | Parametre | Sapma | Gömme % | FLOP/adım |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| çok dar/çok derin | 384 | 68 | 6 | 1 | 1536 | 4,00 | 150.064.512 | +0,0% | 4,2 | 2,501e12 |
| çok dar/çok derin | 384 | 94 | 6 | 1 | 1024 | 2,67 | 149.592.960 | −0,3% | 4,2 | 2,747e12 |
| çok dar/çok derin | 384 | 117 | 6 | 1 | 768 | 2,00 | 150.151.296 | +0,1% | 4,2 | 2,976e12 |
| dar/derin | 512 | 37 | 8 | 2 | 2048 | 4,00 | 149.067.264 | −0,6% | 5,6 | 2,309e12 |
| dar/derin | 512 | 50 | 8 | 2 | 1408 | 2,75 | 149.342.720 | −0,4% | 5,6 | 2,480e12 |
| çok dar/çok derin | 512 | 64 | 8 | 2 | 1024 | 2,00 | 151.060.992 | +0,7% | 5,6 | 2,681e12 |
| dengeli | 640 | 24 | 10 | 2 | 2560 | 4,00 | 152.074.880 | +1,4% | 6,9 | 2,255e12 |
| dar/derin | 640 | 32 | 10 | 2 | 1792 | 2,80 | 152.085.120 | +1,4% | 6,9 | 2,384e12 |
| dar/derin | 640 | 41 | 10 | 2 | 1280 | 2,00 | 151.605.120 | +1,1% | 6,9 | 2,524e12 |
| dengeli | 768 | 16 | 12 | 3 | 3072 | 4,00 | 149.447.424 | −0,4% | 8,4 | 2,146e12 |
| dengeli | 768 | 21 | 12 | 3 | 2176 | 2,83 | 148.865.280 | −0,8% | 8,5 | 2,235e12 |
| dengeli | 768 | 27 | 12 | 3 | 1536 | 2,00 | 147.989.760 | −1,3% | 8,5 | 2,341e12 |
| geniş/sığ | 1024 | 9 | 16 | 4 | 4096 | 4,00 | 153.635.840 | +2,4% | 10,9 | 2,120e12 |
| geniş/sığ | 1024 | 12 | 16 | 4 | 2816 | 2,75 | 152.069.120 | +1,4% | 11,0 | 2,178e12 |
| geniş/sığ | 1024 | 15 | 16 | 4 | 2048 | 2,00 | 150.502.400 | +0,3% | 11,1 | 2,236e12 |

## Tablo bulguları (temkinli)

- 15 adayın tamamı 150M ± %2,4 içinde; en büyük sapma d1024/L9/ffn4096'da
  (+%2,4), en küçük d384/L68/ffn1536'da (+%0,0).
- **Aynı parametrede geniş/sığ model daha az FLOP harcar:** seq 2048'de
  d384/L117 2,976e12 iken d1024/L9 2,120e12 (yaklaşık %29 daha az). Nedeni
  dikkat maliyetinin katman sayısıyla ve `d` ile ölçeklenmesi; geniş modelde
  katman sayısı çok daha az.
- Gömme payı d384'te %4,2, d1024'te %11,1. 150M'de gömme hâlâ küçük bir pay;
  bu ölçekte "gömmeye yüklen" argümanı 3–6M pilotundaki kadar güçlü değil.
- Derinlik aralığı 9–117 katman. d384/L117 optimizasyon açısından iddialı;
  d1024/L9 ise çok sığ. Aradaki gerçek karar 150M GPU koşusuyla verilmeli.
- Mevcut 3–6M taraması ([param-allocation.md](param-allocation.md)) kısa token
  bütçesinde **geniş/sığ** lehine bir eğilim bulmuştu; MobileLLM ise
  sub-billion ölçekte **derin/ince** lehine. Bu tablo iki görüşü de dayatmaz;
  aşağıdaki 5–15M eleme ve sonrasındaki 150M koşusu hangi rejimin geçerli
  olduğunu test etmek içindir.

## 5–15M CPU eleme

Kurulum: `scripts/param_mobilellm.py --mode pilot`. Dört aile adayı ~8M
parametrede (hedefe en yakın FFN ve katman sayısı):
`geniş/sığ d256 ffn1024`, `dengeli d192 ffn512`, `dar/derin d128 ffn384`,
`çok dar/çok derin d128 ffn256`. Veri: `data/tokenized_v7/en/general` ilk 2
shard; her shard'ın son 4.096 tokeni doğrulama. `seq 128`, `batch 2`,
**400 adım** → aday başına 102.400 token, tek seed (17), sabit eval seed
10128, 3 torch thread. BPB: sözlükten gerçek UTF-8 bayt uzunluğu, özel
belirteçler hariç.

| Aile | d | L | baş | kv | ffn | Parametre | FLOP/adım | Val loss | BPB | Süre (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| geniş/sığ | 256 | 4 | 4 | 1 | 1024 | 7.997.696 | 1,239e10 | 7,0814 | **2,5405** | 65,7 |
| dengeli | 192 | 12 | 3 | 1 | 512 | 7.869.120 | 1,232e10 | 7,2348 | 2,5957 | 79,6 |
| dar/derin | 128 | 30 | 2 | 1 | 384 | 8.003.200 | 1,267e10 | 7,3688 | 2,6412 | 146,8 |
| çok dar/çok derin | 128 | 40 | 2 | 1 | 256 | 8.005.760 | 1,280e10 | 7,4690 | 2,6615 | 221,7 |

Eleme bulguları (tek seed, temkinli):

- Sıralama tekdüze: bu ölçekte **geniş/sığ** en iyi (2,5405), **çok dar/çok
  derin** en kötü (2,6615); fark 0,121 BPB. Dört adayın parametreleri ~8M ve
  FLOP/adım 1,23–1,28e10 (yalnızca %4 fark), yani fark hesaplamadan değil
  dağılımdan geliyor.
- Gömme payı adaylar arasında çok farklı: d256'da %52,4, d192'de %40,0,
  d128'de %26,2. Tied gömme ile geniş model bütçesinin daha büyük kısmını
  gömme/LM başlığına verir; bu, "genişlik iyi" ile "gömme payı iyi"yi
  karıştırır. 150M'de gömme payı yalnız %4–11 olduğu için bu karışma orada
  çok daha zayıftır.
- Dar/derin adaylar aynı token ve parametrede 2–3,4× daha yavaş
  (221,7s vs 65,7s); ardışık küçük matmul CPU'da verimsiz.
- Bu sonuç mevcut 3–6M taramasıyla aynı yönde (geniş/sığ lehine), MobileLLM'in
  sub-billion ölçeğindeki derin/ince bulgusuyla ters. Olası nedenler: çok kısa
  token bütçesi (102.400), kısa bağlam (128) ve derin modellerin bu bütçede
  yeterince optimize edilememesi. Bu pilot MobileLLM'i çürütmez; 150M GPU
  koşusu gerekir.

---

# Bölüm 2 — Veri karışımı

## Havuz kırılımı (V7 manifestleri)

`data/pools_v7/pretraining.json` (ön-eğitim havuzu, mantıksal birimler):

| Eksen | Değerler |
|---|---|
| Toplam | 35.750.809.478 token, 84.474.590 doküman |
| Dil | EN 20.080.195.395 (%56,2), TR 15.670.614.083 (%43,8) |
| Kategori | math 14,48B, web 8,44B, history 4,89B, general 4,79B, culture 2,32B, code 0,84B, science 1,37M, instruction 92,6k |

`data/v7_index/final_index_v7_main.json` (ana indeks, holdout/duplicate/
benchmark dışlanmış eğitim tokenları):

| Kova | Token | Doğal pay |
|---|---:|---:|
| en/code | 767.396.965 | 5,75% |
| en/culture | 1.336.976.413 | 10,02% |
| en/general | 1.814.040.710 | 13,60% |
| en/history | 1.635.044.098 | 12,26% |
| en/math | 554.033.949 | 4,15% |
| tr/culture | 981.300.589 | 7,36% |
| tr/general | 2.973.728.952 | 22,29% |
| tr/history | 3.254.238.998 | 24,40% |
| tr/math | 22.429.822 | 0,17% |

Ana indekste EN 6,11B (%45,8), TR 7,23B (%54,2). Havuzda TR payı daha
düşüktür: havuz ana indekse ek olarak yaklaşık 13,9B token EN matematik
staging'i ve yaklaşık 8,4B token TR web staging'i içerir; EN'e eklenen kütle
daha büyük olduğu için TR payı %54,2'den %43,8'e iner. Pilot yalnız yerel
olarak tokenize edilmiş ana indeks kovalarını örnekleyebilir; bu yüzden
pilotun "doğal" dağılımı ana indeks dağılımıdır (TR %54,2), tam havuz
dağılımı (TR %43,8) değildir. `tr/code` kovası ana indekste yoktur.

## Karışım tanımları ve planlar

`src/bozkurt/dataset/mixture.py`: hedef pay/havuz payı oranıyla göreli çarpan
(`weighted_sampler.py` ile aynı ilke), kova başına `max_repeat = 4` sınırı ve
gerçekleşen pay raporu. Kategori çarpanları **her dilin içinde** uygulanır ve o
dil içinde yeniden normalize edilir; böylece verilen dil hedefi korunur.

| Karışım | Dil hedefi | Beklenen TR/EN | Öne çıkan kategori payları | Cap |
|---|---|---|---|---|
| `natural` | yok (doğal) | TR %54,2 / EN %45,8 | ana indeks doğal dağılımı | yok |
| `tr_en_50_50` | TR/EN %50/%50 | TR %50,0 / EN %50,0 | kategori oranları dil içinde doğal | yok |
| `tr_en_60_40` | TR/EN %60/%40 | TR %60,0 / EN %40,0 | aynı | yok |
| `balanced_math_code` | TR/EN %50/%50 | TR %50,0 / EN %50,0 | EN math %9,5, EN code %13,2, TR math %0,5 | yok |

Not: `balanced_math_code` dil hedefini korur ama matematik/kod ağırlığı EN'de
çok daha büyük bir kütleye denk gelir (TR math havuzu yalnız 22,4M token;
TR code yok). Bu yüzden TR'de math payı %0,5'te kalır.

## Karışım pilotu

Kurulum: `scripts/mixture_pilot.py`. Model `d128 L4 ffn352` =
**2.901.120 parametre** (tied gömme, MHA), her karışımda aynı seed (17) ile
kurulur. Kova başına ilk 2 shard (9 kova, 18 eğitim shard'ı); her shard'ın son
4.096 tokeni doğrulama. Doğrulama dil bazında gruplanır: TR 8 shard, EN 10
shard. `seq 128`, `batch 2`, **600 adım** → karışım başına 153.600 token, tek
seed, sabit eval seed 10128, dil başına 16 doğrulama batch'i. BPB her dilde
ayrı: `Σ nat / Σ bayt / ln2` (özel belirteçler hariç).

| Karışım | Token | Train loss | EN BPB | TR BPB | Makro BPB | Hedef TR/EN | Süre (s) |
|---|---:|---:|---:|---:|---:|---|---:|
| natural | 153.600 | 7,7453 | 2,9352 | 2,8805 | 2,9079 | 54,2 / 45,8 | 145,7 |
| tr_en_50_50 | 153.600 | 7,8985 | 2,9230 | 2,9212 | 2,9221 | 50,0 / 50,0 | 49,2 |
| tr_en_60_40 | 153.600 | 7,8573 | 2,9725 | 2,8935 | 2,9330 | 60,0 / 40,0 | 45,8 |
| balanced_math_code | 153.600 | 7,9218 | **2,9021** | 2,8851 | **2,8936** | 50,0 / 50,0 | 58,5 |

Eşleşmiş fark (natural'a göre, aynı seed ve adım):

| Karışım | Δ EN BPB | Δ TR BPB | Δ makro BPB |
|---|---:|---:|---:|
| tr_en_50_50 | −0,0122 | +0,0406 | +0,0142 |
| tr_en_60_40 | +0,0373 | +0,0130 | +0,0251 |
| balanced_math_code | −0,0331 | +0,0046 | −0,0143 |

## Karışım bulguları (temkinli)

- En büyük fark 0,041 BPB (TR, `tr_en_50_50`); hepsi ≤ 0,05. Tek seed ve
  153.600 token'da bu büyüklük gürültüden güvenle ayırt edilemez. Yine de
  yönler şöyle: dil payını doğaldan uzaklaştırmak iki karışımda da en az bir
  dili kötüleştirdi (`tr_en_60_40` iki dili de). Pay artışının o dile
  doğrudan kazanç sağladığına dair kanıt yok.
- `tr_en_60_40`: TR payı %60'a çıkınca TR BPB +0,013 (kötü), EN BPB +0,037
  (daha kötü); makro en geride. `tr_en_50_50`: EN −0,012 ama TR +0,041.
  Yani dil dengesini zorlamak bu bütçede doğrudan kazanç getirmedi.
- `balanced_math_code` makroda en iyi (−0,014): EN belirgin iyi (−0,033),
  TR neredeyse tabanda (+0,005). Matematik/kod ağırlığı EN'de büyük kütleye,
  TR'de çok küçük kütleye denk geldiği için bu sonuç büyük ölçüde EN
  etkisidir; TR için bir iddia değildir.
- **DoReMi planı:** tek seedlik bu sonuç DoReMi'yi başlatmak için yeterli
  değil. `balanced_math_code` makroda en iyi olduğu için, çok seedli
  doğrulama aynı yönü gösterirse DoReMi (proxy + Group DRO) bir sonraki adım
  olarak planlanabilir; şimdilik yalnız koşullu not.
- Basit ağırlıklı örnekleme yeterli: cap (`max_repeat = 4`) bu bütçede hiçbir
  kovada devreye girmedi.

## Sınırlar

- 150M tablosu yalnız analitik + meta doğrulama; hiçbir 150M modeli eğitilmedi.
- 5–15M ve karışım pilotları: tek seed, 400/600 adım, 102–154k token, kısa
  bağlam (128), küçük model (2,9–8M). Sonuçlar 150M'ye taşınamaz.
- Doğrulama aynı shard'ların sonundan ayrıldı; ayrı kategori holdout'u değil.
- Karışım pilotu kova başına yalnız 2 shard kullanır; manifest payları tüm
  korpus içindir. TR math gibi küçük kovalarda örnek çeşitliliği azdır.
- TR ve EN BPB'leri farklı diller olduğu için **birbirleriyle** değil, yalnız
  aynı dilde karışımlar arasında karşılaştırılmalıdır.
- Süreler paylaşılan CPU'da gürültülüdür (`natural` 145,7s, diğerleri 46–59s;
  aynı model ve benzer token sayısı). Bu karışımın maliyeti değil, CPU
  çekişmesidir; süre sıralaması kullanılmamalıdır.

## GPU'da koşulacak komutlar (bu ortamda koşulmadı)

150M adayları için hazır `--model-size` preseti yok (adaylar `d`, `L` ve `ffn`
olarak özeldir). `TrainSettings.model_config_override` kullanılabilir; örnek
(Linux/GPU kabuğunda):

```bash
# 150M preset taban çizgisi (d768 L19 ffn2112, tied gömme, GQA yok)
python -m bozkurt.train --data data/tokenized_v7 --vocab data/v6_tokenizer/final_bpe_16k.vocab \
  --index-manifest data/v7_index/final_index_v7_main.json \
  --model-size 150m --steps 20000 --batch-size 32 --sequence-length 2048 \
  --learning-rate 3e-4 --warmup-steps 500 --precision bf16 \
  --output checkpoints/150m_baseline.pt

# Aday konfigürasyonu (örn. dengeli d768 L21 ffn2176, GQA 3 KV başlığı)
python -c "
from pathlib import Path
from bozkurt.config import ModelConfig
from bozkurt.train import TrainSettings, train
cfg = ModelConfig(d_model=768, n_layers=21, n_heads=12, ffn_dim=2176,
                  n_kv_heads=3, max_seq_len=2048)
train(TrainSettings(data_dir=Path('data/tokenized_v7'),
                    output=Path('checkpoints/cand_d768_L21.pt'),
                    steps=20000, model_config_override=cfg, batch_size=32,
                    sequence_length=2048, learning_rate=3e-4,
                    warmup_steps=500, precision='bf16'))
"
```

Karışım eğitimi için `train.py`'ye shard ağırlığı girişi henüz yok
(bu görevde mevcut dosyalar değiştirilmedi). `TokenBatcher(shard_weights=...)`
hazır olduğundan entegrasyon sonrası kullanılacak ifade:

```python
from bozkurt.dataset.mixture import MIXTURES, plan_mixture, weights_for_shards
plan = plan_mixture(profile, MIXTURES["tr_en_50_50"])
shard_weights = weights_for_shards(plan, bucket_of_shard)
batcher = TokenBatcher(train_shards, seq, batch, shard_weights=shard_weights)
```

## Yeniden üretim

```powershell
.venv\Scripts\python.exe scripts\param_mobilellm.py --mode table --verify --threads 3
.venv\Scripts\python.exe scripts\param_mobilellm.py --mode pilot --steps 400 --threads 3
.venv\Scripts\python.exe scripts\mixture_pilot.py --steps 600 --threads 3
```

Tüm koşular CPU'da, 3 torch thread ile yapıldı; GPU kullanılmadı.
