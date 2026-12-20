# Scheduler ve Progressive Context

Durum: CPU pilotu, tek seed, kucuk model, kisa kosu. Tarih: 2026-12-20.
Donanim: yalniz CPU (3 torch thread); **GPU kullanilmadi** (baska bir oturum
GPU'daydi). Bu belgedeki GPU komutlari **PLAN**'dir, calistirilmamistir.

Kod: `src/bozkurt/train.py` (LR zamanlamalari + progressive context),
`tests/test_schedules.py`, `scripts/scheduler_context_pilot.py`.

## Kurulum

- Model: `d_model 128`, 4 katman, 4 baslik, `ffn_dim 384`, tied gomme,
  sozluk 16.384 **2.950.272 parametre**.
- Veri: `data/tokenized_v7/{en,tr}/general` shard'larindan orneklem
  (egitim), `data/subsets_v7/holdout/{en,tr}/general` (degerlendirme;
  ilk 262.144 token). Sozluk `data/v6_tokenizer/final_bpe_16k.vocab`
  (v7 shard parmak iziyle eslesir).
- Butce: kol basina **1.048.576 token**. Sabit 512 kolu 256 adim,
  1024 kolu 128 adim, 2048 kolu 64 adim, progressive kolu 256 adim
  (512 esdegeri token/adim).
- Optimizasyon: AdamW, lr 1e-3, %2 warmup + cosine (pilotun ana tablosu),
  wd 0.01, grad clip 1.0, seed 17, fp32.
- Degerlendirme: her kol icin 512/1024/2048 uzunluklarinda ayri ayri;
  batch uzunlukla olceklenir (token/batch sabit), ayni sabit tohum -> ayni
  pencereler. TR/EN BPB'si dil basina holdout shard'inda ayri hesaplanir.

BPB tanimi (ozel tokenlar dahil):

    BPB = (val_loss / ln 2) * (hedef_token_sayisi / hedef_bayt_sayisi)

Bayt sayisi sozlukten token basina cozulen bayt uzunluguyla toplanir. Ayni
uzunluk/dil icin token/bayt orani tum kollarda aynidir; bu yuzden BPB
karsilastirmasi val loss ile birebir monotondur (mutlak deger degil, siralama
anlamli).

## LR zamanlamalari (formuller)

`step` 0 tabanli, `T = steps`, `peak = learning_rate`,
`min = peak * lr_min_ratio` (varsayilan 0.1).

- **cosine** (mevcut varsayilan, degismedi): `s < w` iken
  `peak*(s+1)/w`; sonra `p = (s-w)/(T-w)` (kirpili),
  `lr = min + (peak-min)*0.5*(1+cos(pi*p))`.
- **linear**: warmup ayni; sonra `p = (s-w)/max(1, T-1-w)` (kirpili),
  `lr = peak - (peak-min)*p`. Son adimda tam `min`.
- **WSD** (Warmup-Stable-Decay): `w = round(0.02*T)`,
  `d = round(0.80*T)`.
  - `s < w`: `peak*(s+1)/w`
  - `w <= s < d`: `peak` (sabit)
  - `s >= d`: `q = (s-d+1)/max(1, T-d)` (kirpili),
    `lr = peak * lr_min_ratio**q` (**ustel**, varsayilan) veya
    `lr = peak - (peak-min)*q` (`--wsd-decay linear`).

WSD decay sekli secimi: varsayilan **ustel**. Gerekce: MiniCPM WSD tarifinde
decay fazi ustel sonum olarak kullanilir ve LR'yi sona dogru yumusak birakir;
lineer secenek ablasyon icin korunur. Ustel ve lineer decay ayni baslangic ve
bitis noktalarina sahiptir; yalniz ara egri farklidir.

CLI:

```
--lr-schedule {cosine,linear,wsd}   # varsayilan cosine (mevcut davranis)
--lr-min-ratio 0.1
--wsd-warmup-frac 0.02 --wsd-stable-frac 0.78
--wsd-decay {exponential,linear}
```

## Progressive context

`--seq-schedule "512:0.6,1024:0.25,2048:0.15"` (varsayilan kapali). Oranlar
**token butcesi** uzerindendir; faz sinirlari adimlara en buyuk-kalan
yontemiyle dagitilir.

- **constant-tokens** (varsayilan): batch, ilk fazin token/adim sayisi sabit
  kalacak sekilde olceklenir (seq x2 -> batch /2, en az 1). Boylece token
  oranlari adim oranlarina esittir ve ayni `--steps` ile toplam token butcesi
  sabit 512 kosusuyla aynidir. Batch 1'in altina inemez; cok kucuk
  batch/seq'lerde bu yuzden butce tam tutmayabilir.
- **constant-batch** (`--seq-batch-mode constant-batch`): batch sabit kalir;
  uzun seq daha cok token/adim tuketir, fazlarin adim sayilari token
  oranlarini tutturmak icin agirliklanir.

Faz gecisinde veri yukleyici yeni `sequence_length` ve batch ile yeniden
kurulur (native motor dahil). Prefetch acikken kuyruk bosaltilip uretici thread
yeniden baslatilir. Resume: faz sinirinda yeni faz deterministik tohumla
sifirdan baslar; faz ortasinda batcher RNG durumu checkpoint'ten geri yuklenir.

Validasyon uzunluklari: `--seq-eval-lengths 512,1024,2048` ile acikca
verilebilir; verilmezse seq schedule aktifken planin tum uzunluklari, aksi
halde egitim uzunlugu kullanilir.

CLI:

```
--seq-schedule "512:0.6,1024:0.25,2048:0.15"
--seq-batch-mode {constant-tokens,constant-batch}
--seq-eval-lengths 512,1024,2048
```

## Pilot komutlari

Ana eleme (tek seed, ~27 dk CPU):

```
.venv\Scripts\python.exe scripts/scheduler_context_pilot.py \
  --token-budget 1048576 --train-shards-per-lang 20
```

Finalistler icin 3 seed:

```
.venv\Scripts\python.exe scripts/scheduler_context_pilot.py \
  --arms progressive --seeds 17,23,29 --token-budget 1048576
```

LR zamanlamasi karsilastirmasi (istege bagli, ayni pilot):

```
.venv\Scripts\python.exe scripts/scheduler_context_pilot.py \
  --arms progressive --lr-schedule wsd
```

## Sonuclar (CPU, tek seed, 1.048.576 token/kol)

Komut: `scripts/scheduler_context_pilot.py --token-budget 1048576
--train-shards-per-lang 20` (seed 17, cosine LR, batch 8, 2.95M parametre).
Holdout loss (TR/EN ortalamasi) ve BPB, egitimde kullanilmayan holdout
shard'larinda 512/1024/2048 uzunluklarinda olculmustur; BPB sutunu
uzunluklarin ortalamasidir.

| Arm | Adim | Holdout 512 | Holdout 1024 | Holdout 2048 | TR BPB | EN BPB | tok/s | Hedef token | RSS MB | Sure s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sabit 512 | 256 | **7.5588** | **7.4662** | **7.5261** | **2.6941** | **2.6552** | 2892 | **655.360** | 1.982 | 399.8 |
| sabit 1024 | 128 | 7.9170 | 7.8492 | 7.8957 | 2.7965 | 2.8189 | 2706 | - | 4.089 | 438.6 |
| sabit 2048 | 64 | 8.1728 | 8.1348 | 8.1709 | 2.8694 | 2.9419 | 2591 | - | 6.434 | 467.6 |
| progressive | 256 | 7.6216 | 7.5275 | 7.6015 | 2.7232 | 2.6730 | **4096** | 917.504 | **1.977** | **279.0** |

Ortalama holdout loss (512/1024/2048): sabit 512 **7.5170**, progressive
**7.5835**, sabit 1024 7.8873, sabit 2048 8.1595. Hedef loss 7.9767
(en iyi final egitim-ici dogrulama x 1.02); "hedef token" ilk kez bu esige
inilen egitim tokenidir.

## LR zamanlamasi mini pilotu (CPU, tek seed, 262.144 token)

Ayni model, sabit 512 baglam, 64 adim, seed 17; yalniz LR zamanlamasi degisir.
Komut: `scripts/scheduler_context_pilot.py --arms 512 --token-budget 262144
--lr-schedule {cosine,linear,wsd}`. Hedef-token sutunu burada verilmez: her
kosu tek arm oldugu icin hedef esigi kendi sonucundan turetilir ve kosular arasi
karsilastirilamaz.

| LR | Holdout 512 | Holdout 1024 | Holdout 2048 | Ortalama | TR BPB | EN BPB | tok/s | RSS MB | Sure s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cosine | 8.2756 | 8.2756 | 8.3026 | 8.2846 | 2.8921 | 3.0100 | 3575 | 1.952 | 80.9 |
| linear | 8.2699 | 8.2619 | 8.2958 | 8.2759 | 2.8899 | 3.0060 | 3266 | 1.923 | 91.7 |
| wsd | **8.1255** | **8.0937** | **8.1642** | **8.1278** | **2.8432** | **2.9470** | 3331 | 1.928 | 94.0 |

## Bulgular

- **Sabit 512 bu butcede en iyi.** Ortalama holdout loss 7.517; 2048'e gore
  0.64 nat daha dusuk. Ayni token butcesinde daha uzun baglam, batch 8'de daha
  az optimizer adimi demek (256'ya karsi 64) ve bu olcekte bu baskin.
- **Progressive 512'ye cok yakın, 1024/2048'den belirgin iyi.** Ortalama loss
  7.584; 512'ye fark 0.067 nat (~%0.9), 1024'e fark 0.30, 2048'e fark 0.58.
- **"Ayirt edilemez": 512 ile progressive arasindaki fark tek seed ve kisa
  kosuda gurultuden ayirt edilemez.** 0.067 nat'lik fark ne 3 seed ne de daha
  uzun kosuyla dogrulanmadi; "esit" de denemez, "ayirt edilemez" en dogrusu.
- **Baglam uzunlugunun etkisi adim sayisindan ayirt edilemez.** Sabit 1024/2048
  kollari ayni token butcesinde 128/64 adim gordu; gozlenen kaybin ne kadari
  uzun baglamdan, ne kadari az adimdan kaynaklandigi bu pilotla ayrilamaz.
  Kontrollu bir kosu icin tum kollarda token/adim sabit tutulmalidir (asagidaki
  plan komutu bunu yapmaz; `--seq-batch-mode constant-tokens` yalniz
  progressive kolda batch'i olcekler).
- **Hiz**: progressive en hizli (4096 tok/s), cunku token/adim sabit ve
  fazlarin cogu 512 baglamda kosar; sabit 2048 en yavas (2591 tok/s).
- **Bellek**: progressive tepe RSS ~1.98 GB, sabit 2048 ~6.43 GB. Fark esas
  olarak batch farkidir: sabit 2048 her adimda batch 8 kosarken progressive en
  uzun fazinda batch 2 kullanir. Sayilar surec basina izole olculmustur
  (memmap ve PyTorch yukleri dahil, saf aktivasyon degil).
- **Hedef token**: 512 hedefe 655.360 token'da, progressive 917.504'te ulasti;
  1024/2048 ulasmadi. Hedef esigi en iyi kolun sonucundan turetildigi icin bu
  olcut daireseldir; yalniz yon bilgisi verir.
- **TR/EN BPB**: yalniz 512'de EN daha iyi (2.655 vs TR 2.694); 1024
  (2.797 vs 2.819) ve 2048'de (2.869 vs 2.942) TR hafif daha iyi. Farklar
  kucuk; tek seed ile dil farki yorumlanmaz.
- **LR zamanlamasi (mini pilot)**: WSD ortalama 8.128 ile cosine (8.285) ve
  linear'dan (8.276) ~0.15 nat daha iyi. linear ile cosine arasindaki 0.009 nat
  fark **ayirt edilemez**. WSD'nin decay fazi yalniz son %20 (13 adim) olmasina
  ragmen kazanci, bu butcede son LR dususunun onemli oldugunu dusundurur; tek
  seed ve 64 adimla dogrulanmasi gerekir.
- LR zamanlamalarinin sinir davranisi birim testlerle dogrulandi
  (`tests/test_schedules.py`).

## Sinirlar

- **CPU, kucuk olcek**: 2.95M parametre, 1.05M token/kol. Bu, gercek pretraining
  olceklerinin cok altinda; siralama yon bilgisi verir, kanit degildir.
- **Tek seed**: ilk eleme tek seed (17). Kucuk farklar gurultuden ayirt
  edilemez; 3 seed secenegi (`--seeds 17,23,29`) finalistler icin vardir ama
  burada kosulmadi.
- **Kisa pilot**: 2048 kolu yalniz 64 adim gorur (ayni token butcesi); uzun
  baglam faydasi ancak daha uzun kosuda ortaya cikabilir. LR mini pilotu ise
  64 adimlik ayri bir kosudur; WSD kazanci bu olcekte kesinlesmis degildir.
- **Sabit kollarda batch 8**: sabit 1024/2048 kollari daha fazla token/adim
  tuketir, yani daha az optimizer adimi gorur. Progressive kol token/adim
  sabit tutar. Bu, baglam uzunlugu ile adim sayisini karistirir; docs'daki
  yorum bu yuzden temkinli.
- **Bellek**: tepe RSS surec basina ayri olculur (her kol alt surecte); ancak
  memmap sayfalarini ve Python/PyTorch yuklerini de kapsar, saf model
  aktivasyonu degildir.
- Hedef loss'a ulasma tokeni, egitim ici dogrulama (`validation_mean`) uzerinden
  hesaplanir; TR/EN BPB nihai holdout degerlendirmesidir.

## GPU plani (calistirilmadi)

Asagidakiler **PLAN**'dir; bu oturumda GPU kullanilmadi.

```
# PLAN: GPU'da daha buyuk modelle progressive context egitimi
python -m bozkurt.train \
  --data data/tokenized_v7 --model-size 50m \
  --steps 20000 --batch-size 8 --sequence-length 512 \
  --seq-schedule "512:0.6,1024:0.25,2048:0.15" \
  --seq-eval-lengths 512,1024,2048 \
  --lr-schedule wsd --warmup-steps 400 \
  --device cuda --precision bf16 \
  --eval-interval 1000 --eval-batches 20 \
  --output checkpoints/progressive_50m.pt
```

Pilot scripti CPU icindir (device sabit `cpu`); GPU karsilastirmasi icin
`train.py` yolu kullanilmalidir.
