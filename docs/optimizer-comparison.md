# Optimizer karsilastirmasi (Asama 1)

Adaylar: **AdamW** (fused baseline), **Muon**, **NorMuon** (mevcut
`HybridMuonAdamW`, `row_norm=True`) ve **SCALE**.
Amac: ayni model/veri/token butcesi/seed ile her optimizer icin bagimsiz LR
tarayip ilk elemeyi yapmak. Bu belge bir kazanan ilan etmez.

> Durum: CPU ilk eleme kosusu `scripts/optimizer_sweep.py` ile **yapildi**.
> GPU kosulari bu oturumda **calistirilmadi**; yalnizca plan olarak asagidadir.

## Protokol

| Alan | Deger |
| --- | --- |
| Model | `CausalTransformer`, d_model=128, 2 katman, 2 bas (head_dim=64), ffn=352, vocab=16384 (tied gomme/head) |
| Parametre | 2.499.200 (~2.5M) |
| Dizi/yigin | seq=128, batch=8 (1024 token/adim) |
| Butce | 500 adim = 512.000 token (tum optimizerlarda ayni) |
| Seed | 17 (tek seed; ilk eleme icin serbest) |
| Veri | `data/tokenized_v7`: `tr/general` + `en/general`, alan basina 2 shard |
| Dogrulama | Her shard'in son 100k tokeni (TR/EN ayri); egitim verisiyle ayni sozluk |
| Sozluk | `data/v6_tokenizer/final_bpe_16k.vocab` (byte-level BPE, 16k) |
| LR programi | 20 adim warmup + cosine, min oran 0.1; butun gruplar ayni carpanla olceklenir |
| Grad clip | 1.0 (norm kirpma oncesi olculur) |
| Weight decay | 0.01 (2B gruplar), 1B norm/skaler gruplarinda 0 |
| Betas | (0.9, 0.999) |

### LR izgaralari

Her optimizer kendi dogal LR olceginde taranir (en az 4 nokta):

| Optimizer | LR noktalari | Not |
| --- | --- | --- |
| AdamW | 1e-4, 3e-4, 1e-3, 3e-3, 1e-2 | tek LR butun gruplara; CPU'da fused degil, CUDA'da `fused=True` |
| Muon | 1e-3, 3e-3, 5e-3, 1e-2, 2e-2, 5e-2 | taranan LR = Muon matris grubu; gomme/1B AdamW grubu 3e-4 (`train.py` varsayilani); 1e-3/3e-3 alt-LR uzatmesi |
| NorMuon | 1e-3, 3e-3, 5e-3, 1e-2, 2e-2, 5e-2 | Muon + satir-bazli ikinci moment normalizasyonu; ayni uzatma |
| SCALE | 3e-4, 1e-3, 3e-3, 1e-2 | tek LR butun gruplara (1B AdamW dahil, `adam_lr` orani 1) |

Muon/NorMuon icin 1e-4..1e-2 araligi AdamW tarzi ortak olcek olarak uygun
degildir: Muon guncellemesi `0.2 * lr * sqrt(numel) / ||u||` ile RMS-eslestirilir,
bu yuzden tipik LR AdamW'ninkinden ~50x buyuktur. Ilk izgara 5e-3..5e-2
secildi; en iyi nokta alt sinirda cikinca 1e-3 ve 3e-3 eklendi.

### Metrikler

- **val loss**: dogrulama tokenlari uzerinde ortalama cross-entropy (nat/token).
- **TR/EN BPB**: gercek UTF-8 bayt basina bit; `sum(CE) / bayt / ln2`.
  Bayt sayisi sozlugun `decode_bytes` uzunlugundan gelir; BOS/EOS/PAD 0 bayt.
  Bu, byte-level sozlukte "gercek UTF-8 BPB"dir (token basina degil).
- **tok/s**: egitim duvar suresi (degerlendirme haric) basina token.
- **opt adim suresi**, **fwd/bwd suresi**, **veri suresi**: adim basina ortalama.
- **grad normu**: kirpma oncesi toplam norm (ortalama/maksimum).
- **loss spike / NaN**: spike = son 25 adimin medyanindan +0.5 ve %20 fazla;
  NaN = sonlu olmayan loss veya grad normu (adim atlanir, sayilir).
- **CPU RSS**: calisma kumesi (anlik) ve surec omru tepe degeri.

## SCALE semantigi (resmi kaynak)

Kaynak: Glentis, Li, Han, Hong, *Memory-Efficient LLM Pretraining via
Minimalist Optimizer Design*, ICML 2026, PMLR 306:35197-35226,
<https://proceedings.mlr.press/v306/glentis26a.html>; resmi kod
<https://github.com/OptimAI-Lab/Minimalist_LLM_Pretraining>
(`mem_eff_pt/pt_scale/scale_optimizer.py`).

Resmi `SCALE.step` semantigi (birebir):

1. **Matris parametreleri ("main" + "secondary")**
   - `g` >2B ise `(cikti, kalan)` seklinde duzlestirilir.
   - Normalizasyon ekseni: `embed_tokens` iceren parametrede `col_dim=0`,
     digerlerinde `col_dim=1`.
   - `s = sqrt(mean(g^2, dim=col_dim, keepdim=True)).clamp_min(1e-8)`; `u = g/s`.
   - Yalnizca **secondary** (son katman/cikti basligi) icin once birinci moment:
     `m <- lerp(m, g, 1-momentum)`, `g <- m`.
   - `p *= (1 - lr*wd)`; `p -= lr*u`.
2. **1B parametreler ("oned")**: AdamW; `m <- lerp(m, g, 1-b1)`,
   `v <- lerp(v, g^2, 1-b2)`, `u = m/(eps+sqrt(v))`,
   `p *= (1-lr*wd)`, `p -= (lr/bc1)*sqrt(bc2)*u`.
3. 1B grubun LR'i `adam_lr/max_lr` oraniyla olceklenir (varsayilan oran 1).

Bozkurt uyarlamasi (`SCALE`, `src/bozkurt/optimizer.py`):

- Roller grup anahtarlariyla acik verilir (`role=main|secondary|oned`,
  `col_dim=0|1`); resmi kodda bunlar parametre adindan cikarilir.
- Tokalı (tied) gomme/head: resmi ad kurali `embed_tokens`'i **main** sayar,
  bu yuzden ayri bir son-katman momentumu olusmaz; bagimsiz bir head varsa
  **secondary** grubuna konur. Bu, algoritmanin degil modelin bir ozelligidir.
- `>2B` gradyan duzlestirmesi korunur; `p.data` yerine `no_grad` altinda
  `p.mul_/p.add_` kullanilir.
- Sayisal dogrulama: resmi kod (yukaridaki kaynaktan) ayni parametreler,
  gradyanlar ve 3 adim ile karsilastirildi; main/secondary/oned/gomme
  gruplarinda maksimum mutlak fark **0.0**.

## Parametre gruplama dogrulamasi

`train.py` (bu snapshot, satirlar 643-670) `--optimizer normuon` icin:

```python
# train.py:646-655
embed_id = id(model.token_embedding.weight)
matrix_params, wd_params, nowd_params = [], [], []
for _name, param in model.named_parameters():
    if param.ndim >= 2 and id(param) != embed_id and not _name.endswith("log_alpha"):
        matrix_params.append(param)
    elif param.ndim >= 2 or _name.endswith("log_alpha"):
        wd_params.append(param)
    else:
        # 1B norm/skaler parametreler: weight decay uygulanmaz.
        nowd_params.append(param)
```

- **Muon grubu** (`train.py:658`): yalnizca 2B matrisler; gomme **haric**.
- **AdamW + weight decay** (`train.py:660-661`): gomme (ve varsa bagimsiz
  cikti basligi / `log_alpha`).
- **AdamW, wd yok** (`train.py:662-663`): 1B norm, bias, skaler.
- Cikti basligi gomme ile **tied**'dir: `CausalTransformer.token_embedding`
  (`model/transformer.py:34`) ve `logits = F.linear(hidden,
  self.token_embedding.weight)` (`model/transformer.py:71`). Yani head ayri
  bir parametre degildir; Muon grubuna degil, gomme ile birlikte AdamW
  grubuna girer.
- Duz AdamW yolu (`train.py:689-694`) tek grup kullanir; 1B parametreler de
  weight decay alir. Tarama, optimizerlar arasi adalet icin normuon
  gruplamasini (1B'de wd=0) kullanir.

### Birlesik qkv_proj / gate_up_proj

`attention.py:246-247` Q, K, V'yi tek `qkv_proj` matrisinde; `ffn.py:24-26`
gate ve up'i tek `gate_up_proj` matrisinde tutar (ffn.py:32 `chunk(2)`).
Optimizer tarafinda bunlar **tek parametre = tek matristir**:

- `HybridMuonAdamW._muon_step` (`optimizer.py:228`) her parametre icin NS'i
  tam sekil uzerinde uygular; `_ns5` (`optimizer.py:15`) satir<=sutun ise sol
  Gram'i (`XX^T`), degilse sag Gram'i (`X^TX`) secer.
- `_muon_step_batched` (`optimizer.py:176`) ayni sekilli parametreleri
  `bmm` icin gruplar; sekil grubu basina NS uygulanir.
- `tests/test_optimizer_scale.py` bunu sabitler: birlesik tensor parcalanmaz,
  q/k/v ayri ayri ortogonalize edilmez; toplu ve sirali NS ayni sonucu verir
  (fark 0); 3 ve 5 adim varyantlari secilebilir.

## CPU sonuclari

Kosu: 20.12.2026, `--device cpu --steps 500`, tek seed 17, 2.5M model.
Ana tarama 17 kosu (`checkpoints/optimizer_sweep/results.jsonl`) + Muon/NorMuon
alt-LR uzatmesi 4 kosu (`checkpoints/optimizer_sweep/results_muon_low.jsonl`).

### En iyi LR (val loss)

| Optimizer | En iyi LR | val loss | TR BPB | EN BPB | Not |
| --- | --- | --- | --- | --- | --- |
| AdamW | 3e-3 | **7.2860** | 2.6186 | 2.4101 | LR ic noktada (1e-2'de bozuluyor) |
| SCALE | 1e-3 | 7.4305 | 2.6740 | 2.4467 | LR ic noktada |
| NorMuon | 1e-3 | 7.7570 | 2.7943 | 2.5690 | Izgaranin alt sinirinda; egilim duzlesti |
| Muon | 1e-3 | 7.7665 | 2.7969 | 2.5724 | Izgaranin alt sinirinda; egilim duzlesti |

### Tum LR noktalari (val loss)

| LR | AdamW | Muon | NorMuon | SCALE |
| --- | --- | --- | --- | --- |
| 1e-4 | 8.4414 | - | - | - |
| 3e-4 | 7.8537 | - | - | 7.6785 |
| 1e-3 | 7.4158 | 7.7665 | 7.7570 | 7.4305 |
| 3e-3 | 7.2860 | 7.7926 | 7.7670 | 7.6186 |
| 5e-3 | - | 7.7925 | 7.7817 | - |
| 1e-2 | 7.6711 | 7.7995 | 7.8002 | 8.0098 |
| 2e-2 | - | 7.8985 | 7.9042 | - |
| 5e-2 | - | 8.1046 | 8.1403 | - |

### Hiz ve kaynak

Sureler paralel calisan diger oturumlar yuzunden gurultulu; bu yuzden
her optimizer icin **en az yuklu kosunun** degerleri verilir (gercek maliyete
en yakin tahmin). RSS, kosularin medyani.

| Optimizer | opt adim min (ms) | fwd/bwd min (ms) | tok/s maks | RSS medyan (MB) |
| --- | --- | --- | --- | --- |
| AdamW | 8.5 | 165.5 | 5813 | 922 |
| Muon | 20.0 | 168.7 | 5317 | 905 |
| NorMuon | 20.6 | 155.8 | 5745 | 918 |
| SCALE | 3.8 | 165.4 | 5980 | 888 |

Yorum: fwd/bwd ve tok/s butun optimizerlarda ayni (ayni model); tek buyuk
fark optimizer adiminda - SCALE (~4 ms) en ucuz, Muon/NorMuon (~20 ms) NS
nedeniyle en pahali, AdamW (~8.5 ms) ortada. RSS farki anlamli degil
(tum kosular 872-935 MB; surec omru tepe degeri, kosular arasi sifirlanmaz).

## Bulgular

- **Siralama (val loss, tek seed):** AdamW (7.286) < SCALE (7.431) <
  NorMuon (7.757) < Muon (7.767). Bu bir "kazanan" ilani degildir; kucuk
  olcek, tek seed ve farkli LR politikalari nedeniyle yalnizca eleme
  sinyalidir.
- **Muon vs NorMuon: ayirt edilemez.** En iyi noktalarda fark 0.010 val
  loss; tek seed gurultusu ve LR platosu mertebesinde. TR/EN BPB'de de fark
  < 0.005.
- **SCALE vs AdamW:** 0.145 val loss farki; tek seed ile anlamlilik
  dogrulanamaz. SCALE'in en iyi LR'i 1e-3, AdamW'ninki 3e-3.
- **Muon/NorMuon LR egilimi:** 5e-3 -> 1e-3 dususu ~0.026 val loss; egilim
  alt sinirda duzlesti. Daha dusuk LR siralalmayi degistirmez (AdamW'ye
  fark ~0.47), ama Muon'un "en iyi LR"i izgara alt siniri olarak raporlanir.
- **TR vs EN:** ayni optimizer icinde TR BPB, EN BPB'den 0.17-0.23 yuksek
  (Turkce bayt basina daha zor); optimizer siralamasi iki dilde ayni.
- **Kararlilik:** NaN yok. SCALE 3e-3'te 4, 1e-2'de 25 loss spike ve
  gradyan normu 10.2 (asiri buyuk LR); AdamW/Muon/NorMuon'da spike yok.
- **Protokol uyarisi:** Muon/NorMuon kosularinda 2.1M parametrelik gomme
  AdamW grubunda sabit 3e-4 ile egitildi; AdamW/SCALE kosularinda gomme de
  taranan LR'i aldi. Bu, Muon aleyhine bir konfound olabilir; sonucu
  "optimizer algoritmasi" degil "uretim tarzi gruplama" olarak okumali.

## Sinirlar

- CPU, kucuk olcek: 2.5M parametre, 512k token, 500 adim, tek seed. Bu
  kosu yalnizca eleme icindir; 50M+ davranisi kanitlamaz.
- LR taramasi optimizer basina tek knob; Muon/NorMuon'un gomme/1B AdamW
  grubu sabit 3e-4. SCALE'in tied-head nedeniyle son-katman momentumu bos
  kalir (bagimsiz head'li modelde dolu).
- Tek seed: kucuk farklar seed gurultusunden ayirt edilemez; tablo
  "ayirt edilemez" isaretlerini bu yuzden kullanir.
- Dogrulama, nihai holdout degil, egitim shard'larinin kuyrugudur;
  hiperparametre secimi icin kullanilmamalidir.
- GPU kosulari bu makinede calistirilmadi (baska oturum GPU'da).

## GPU plani (plan; calistirilmadi)

`scripts/optimizer_sweep.py` `--device cuda` yolunu icerir: fused AdamW,
bf16 autocast ve CUDA seed ayari yalnizca CUDA'da devreye girer.

```powershell
# Ayni protokol, daha buyuk model ve butce (yaklasik 17M parametre, 8.2M token):
.venv\Scripts\python.exe scripts\optimizer_sweep.py --device cuda --dtype bf16 `
  --steps 1000 --batch 32 --seq 256 `
  --d-model 384 --n-layers 6 --n-heads 6 --ffn-dim 1056
```

## Kaynaklar

- SCALE: <https://proceedings.mlr.press/v306/glentis26a.html>,
  <https://github.com/OptimAI-Lab/Minimalist_LLM_Pretraining>
- Muon: <https://kellerjordan.github.io/posts/muon/>
- NorMuon: <https://proceedings.mlr.press/v306/li26dh.html>
