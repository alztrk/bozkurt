# GPU Benchmark Protokolu

Durum: P0 metodoloji calismasi. **GPU kullanilmadi** (baska bir oturum GPU'daydi);
bu belgedeki GPU komutlari **PLAN**'dir, calistirilmamistir. CPU duman testi
`tests/test_bench_protocol.py` ile dogrulanmistir.

Kod:

- `scripts/gpu_bench_protocol.py` - olcum harness'i (esit butce, token muhasebesi,
  faz bazli sure/throughput, JSON + Markdown cikti, GPU komut matrisi uretimi).
- `tests/test_bench_protocol.py` - plan/muhasebe/hiz birim testleri + CPU duman kosusu.
- Paylasilan altyapi: `scripts/scheduler_context_pilot.py` (bellek ornekleyici ve
  pilot tarzi tok/s metriği import edilir), `src/bozkurt/train.py`
  (`--seq-schedule` faz plani, LR zamanlamasi, chunked CE).

## 1. Amac

Progressive Context'in sabit seq512'ye gore bildirilen **%41,6 hizli** cikmasinin
nedenini ayristirmak. Kaynak: `docs/scheduler-context.md` CPU pilotu, ayni model
ve 1.048.576 token/kol ile:

| Kol | Adim | tok/s (pilot metriği) | Sure (s) |
|---|---:|---:|---:|
| sabit 512 | 256 | 2892 | 399.8 |
| progressive | 256 | 4096 | 279.0 |

Pilot tok/s orani: `4096 / 2892 - 1 = %41,6`. Duvar suresi ise sabit 512'de
399.8 s, progressive'de 279.0 s: `399.8 / 279.0 = 1.433`, yani sabit 512 %43,3
daha uzun surdu (progressive duvar suresi %30,2 daha kisa). Iki kol da ayni
adim sayisina ve ayni token butcesine sahiptir; bu yuzden "%41,6"yu "daha az
adim" ile aciklamak bu ikili icin mumkun degildir. Yine de ayni tablodaki 1024
ve 2048 kollari daha az optimizer adimi gordu; bu, baglam uzunlugu ile adim
sayisini karistiran ayri bir konfondur.

Harness'in hedefi: ayni soruyu, her konfound ayri ayri olculerek ve mumkunse
elenecek sekilde tekrarlamak.

## 2. Protokol kurallari

**R1 - Esit gercek token butcesi.** Butun kollarda
`steps = token_budget // batch_tokens` ve `planned_tokens = steps x batch_tokens`
ayni. Butce `batch_tokens`a tam bolunmezse artan token kirpilir ve raporda
`remainder_tokens` olarak gorunur. Kollar ayni adim sayisini atar.

**R2 - Esit effective batch.** Her optimizer adiminda tam `batch_tokens` gercek
token islenir. Mikro-batch `micro`, faz seq uzunlugu `seq`, birikim `grad` icin
`micro x seq x grad == batch_tokens`. Uzun seq'te istenen birikim sigmazsa
birikim kuculur, mikro-batch buyur; token/adim degismez. Ornek: batch 2048,
seq 2048, istenen birikim 2 -> efektif birikim 1, mikro-batch 1.

**R3 - Padding throughput'a sayilmaz.** Throughput yalniz gercek tokenlardan
hesaplanir. `TokenBatcher` stream modunda padding uretmez; gelecekte padding
ureten bir yol olursa `--pad-token-id` ile haric tutulur ve `padding_tokens`
alani raporlanir.

**R4 - Yalniz development validasyonu.** Dogrulama dilimi `--data-dir`
(`data/tokenized_v7`) icinden ayrilir: her dil grubunda ilk N shard egitim,
sonraki M shard development. Nihai holdout (`data/subsets_v7/holdout`) hicbir
zaman okunmaz; secim yollarinda "holdout" gecerse harness hata verir.

**R5 - Ayrik sure muhasebesi.** Warmup, validasyon, batcher yeniden kurulum,
checkpoint, veri bekleme, forward, backward ve optimizer ayri birikir. Warmup ve
veri bekleme, adim suresinin alt kumesidir; toplamda iki kez sayilmaz.

**R6 - Durust toplam throughput.**
`total_tokens_per_second = gercek token / toplam sure`; toplam sure kurulum,
warmup, validasyon, yeniden kurulum, checkpoint ve veri beklemeyi kapsar.
Pilot metriği (`_weighted_tokens_per_second`, aralik oranlarinin token-agirlikli
aritmetik ortalamasi) yalniz teshis icin ayrica raporlanir.

**R7 - Faz gecisi muhasebesi.** Her mikro-batch'in 64-bit hash'i, ilk/son token
kimligi ve faz basina ilk-son batch ozeti kaydedilir. Kontroller: faz token
toplamlari planlanan butceye esit, genel toplam = planlanan butce, tekrar eden
batch sayisi raporlanir (rastgele orneklemede mesru tekrar olabilecegi icin
otomatik hata verilmez, sayi gizlenmez).

**R8 - Deterministik faz akisi.** Faz tohumu `seed + 1009 x faz + seq` (uretim
`train.py` ile ayni). Dev validasyon pencereleri her uzunlukta sabit tohumla
reset edilir; kollar birebir ayni pencereleri gorur.

**R9 - Ayni kosu ayarlari.** Model, veri, LR zamanlamasi, batch token, seed
disinda hicbir sey kollar arasinda degismez; tek degisken seq planidir. Eleme tek
seed, finalist en az 3 seed; medyan ve min-maks raporlanir.

**R10 - Etiket ve raporlama.** Her kosu `arm, seed, seq plani, batch token,
optimizer` etiketleriyle JSON + Markdown'a yazilir. Optimizer bu harness'ta
yalniz etikettir; gercek P3 karsilastirmasi GPU'da yapilir.

## 3. Harness kullanimi

Komutlardaki satir devamlari (`\`) bash icindir; PowerShell/cmd'de komutu tek
satirda calistirin.

Kollar (`--arms`):

```
A 512            B 1024             C 2048
D 512:0.60 1024:0.25 2048:0.15
E 256:0.20 512:0.40 1024:0.25 2048:0.15
F 512:0.80 2048:0.20
```

CPU duman testi (kisa, tam pilot degil):

```
.venv\Scripts\python.exe scripts/gpu_bench_protocol.py --device cpu \
  --token-budget 4096 --batch-tokens 2048 --grad-accum 2 --arms A,D \
  --train-shards-per-lang 2 --dev-shards-per-lang 1 \
  --d-model 32 --n-layers 2 --n-heads 4 --ffn-dim 64 \
  --seq-eval-lengths 512 --eval-batches 1 --output-dir checkpoints/bench_smoke
```

Tek GPU kosusu:

```
python scripts/gpu_bench_protocol.py --device cuda --precision bf16 ^
  --data-dir data/tokenized_v7 --dev-validation ^
  --vocab data/v6_tokenizer/final_bpe_16k.vocab --model-size 50m ^
  --arms D --seeds 17 --token-budget 20000000 ^
  --batch-tokens 4096 --grad-accum 2 --optimizer adamw_wsd ^
  --lr-schedule wsd --seq-eval-lengths 512,1024,2048 ^
  --eval-every 500 --eval-batches 20 ^
  --output-dir checkpoints/bench_protocol/P0-50m-eleme
```

Cikti: `--output-dir` altinda `results.json` ve `summary.md`. JSON her kosu icin
`label`, `budget`, `phases`, `timing` (ayristirilmis), `speed` (durust toplam ve
pilot tarzi), `accounting`, `validation`, `memory`, `gradient_norm`, `mfu`,
`events` ve `step_records` alanlarini tasir.

GPU komut matrisini dosyaya yazmak (kosu yapmaz):

```
python scripts/gpu_bench_protocol.py --emit-matrix --matrix-top-arms D,F
```

## 4. %41,6 farki: hipotezler ve dogrulama

| # | Hipotez | Nasil dogrulanir / elenir |
|---|---|---|
| H1 | Farkli adim sayisi | 512 ve progressive ikilisi icin gecerli degil (256/256). Diger kollar icin: JSON `budget.steps`; harness butun kollari ayni `batch_tokens` ve adimda tutar. |
| H2 | Batch farki (progressive uzun fazlarda batch 4/2) | Faz bazli `tokens_per_second`; ayni seq'te farkli batch kontrolu; pilot scriptinde `--seq-batch-mode constant-batch` kontrol kosusu. Token/adim sabit oldugu icin batch farki yalniz kernel sekli etkisidir. |
| H3 | Padding tokenlari | `accounting.padding_tokens == 0`; stream modunda padding yok. `--pad-token-id` verilirse gercek token sayaci paddingi dislar. |
| H4 | Batcher yeniden kurulum suresi | `timing.rebuild_s` ve `phases[].rebuild_s`. Progressive'de 2 gecis vardir; bu yalniz progressive'i yavaslatabilir, hizlandiramaz. |
| H5 | Pilot tok/s metriği artefakti | `speed.pilot_weighted_tokens_per_second` vs `speed.total_tokens_per_second`. Aritmetik ortalama >= harmonik ortalama oldugu icin pilot metriği durust toplamin ustundedir; aralik varyansi buyudukce fark buyur (progressive fazlari daha degisken). CPU dumaninda ayni kosu icin pilot-AM 6414, durust toplam 5485 (+%17). |
| H6 | Kosu sirasi / sayfa onbellegi / tek seferlik baslatma | Ayni kolu tekrarlayip medyan; kollari karisik sirada kos; ilk kosuyu at. CPU dumaninda ilk kolun kurulumu 1.2 s, sonrakiler 0.002 s idi. |
| H7 | Makine yuku / CPU kisilmasi | `timing.cpu_s` ve `cpu_efficiency = cpu_s / total_s`. Tek thread'de 1'e yakinsa is yalniz yurutmede; 3 thread'de 3'e kadar cikabilir; << 1 ise surec beklemede kalmis ya da baska is yuku var. Ayrica tekrar kosu varyansi. |
| H8 | Gercek baglam etkisi (dikkat karesel vs GEMM) | Ayni kosu icinde faz bazli `tokens_per_second`: 512, 1024, 2048. CPU dumaninda 6121, 5677, 5661 tok/s (uzun baglam daha yavas); bu hipotezi progressive lehine desteklemez. GPU'da yon degisebilir; olculur. |
| H9 | Validasyon maliyetinin payi | `timing.validation_s`; validasyon haric hiz `token / (total_s - validation_s)`. Iki kolda mutlak validasyon maliyeti aynidir, ama payi farklidir. |
| H10 | Checkpoint / kaydetme maliyeti | `timing.checkpoint_s`. Pilotun ana tablosunda checkpoint araligi 0'di (yalniz final); harness final checkpoint'i de ayri olcer. |

Ozet: mevcut kanitlar (a) uzun baglamin CPU'da daha yavas oldugu, (b) pilot
metriğinin durust toplamin ustunde oldugu, (c) ilk kosunun tek seferlik
maliyetinin belirgin oldugu yonunde. %41,6'nin tamami bunlardan biriyle
aciklanana kadar hiyerarsik olarak su sira izlenir:

1. Ayni kolu yeniden kos, medyan al (H6/H7).
2. `pilot_weighted` vs `total_tokens_per_second` (H5).
3. Faz bazli tok/s (H2/H8).
4. Validasyon ve rebuild surelerini ayir (H4/H9).
5. Ancak bundan sonra gercek baglam/kernel etkisi yorumu.

## 5. GPU komut matrisi (PLAN)

Ortak ayarlar: `--device cuda --precision bf16 --dev-validation`,
`--vocab data/v6_tokenizer/final_bpe_16k.vocab`,
`--seq-eval-lengths 512,1024,2048`, `--grad-accum 2`, `--batch-tokens 4096`
(P2'de degisir), `--eval-every 500 --eval-batches 20`. 50M asamasinda
`--token-budget 20000000`, 150M asamasinda 5x.

| Asama | Model | Kollar | Seed | Batch token | Optimizer | Butce |
|---|---|---|---|---|---|---|
| P0 eleme | 50M | A, B, C, D, E, F | 17 | 4096 | adamw_wsd | 20M |
| P0 finalist | 50M | en iyi 2 | 17, 23, 29 | 4096 | adamw_wsd | 20M |
| P0 final | 150M | en iyi 2 | 17, 23, 29 | 4096 | adamw_wsd | 100M |
| P2 batch | 50M | en iyi baglam kolu | 17 | 2048, 4096, 8192, 16384 | adamw_wsd | 20M |
| P3 optimizer | 50M | en iyi baglam kolu | 17 | 4096 | adamw_wsd, schedule_free, schedule_free_plus, scale | 20M |

Ilk komut (P0 eleme; %41,6 cifti A vs D ayni kosuda, ayni makine durumunda):

```
python scripts/gpu_bench_protocol.py --device cuda --precision bf16 \
  --data-dir data/tokenized_v7 --dev-validation \
  --vocab data/v6_tokenizer/final_bpe_16k.vocab \
  --model-size 50m --arms A,D --seeds 17 \
  --token-budget 20000000 --batch-tokens 4096 --grad-accum 2 \
  --optimizer adamw_wsd --lr-schedule wsd \
  --seq-eval-lengths 512,1024,2048 --eval-every 500 --eval-batches 20 \
  --output-dir checkpoints/bench_protocol/P0-50m-eleme
```

Tam eleme icin matris A-F'yi ayri komutlar olarak uretir (`--emit-matrix`);
ilk teshis komutu 512 ve progressive'i ayni kosuda ciftler.

P2 dongusu (en iyi kol `D` varsayimiyla):

```
for bt in 2048 4096 8192 16384; do
  python scripts/gpu_bench_protocol.py --device cuda --precision bf16 \
    --dev-validation --model-size 50m --arms D --seeds 17 \
    --token-budget 20000000 --batch-tokens $bt --grad-accum 2 \
    --optimizer adamw_wsd --seq-eval-lengths 512,1024,2048 \
    --output-dir checkpoints/bench_protocol/P2-batch
done
```

P3 dongusu (optimizer yalniz etiket; gercek optimizer GPU kosusunda baglanir):

```
for opt in adamw_wsd schedule_free schedule_free_plus scale; do
  python scripts/gpu_bench_protocol.py --device cuda --precision bf16 \
    --dev-validation --model-size 50m --arms D --seeds 17 \
    --token-budget 20000000 --batch-tokens 4096 --grad-accum 2 \
    --optimizer $opt --seq-eval-lengths 512,1024,2048 \
    --output-dir checkpoints/bench_protocol/P3-optimizer
done
```

Uretim yolu capraz kontrolu (harness sonucu `train.py` ile karsilastirilir):

```
python -m bozkurt.train --data data/tokenized_v7 --model-size 50m \
  --steps 4883 --batch-size 4 --sequence-length 512 \
  --seq-schedule "512:0.6,1024:0.25,2048:0.15" --seq-batch-mode constant-tokens \
  --seq-eval-lengths 512,1024,2048 --gradient-accumulation 2 \
  --lr-schedule wsd --device cuda --precision bf16 \
  --eval-interval 500 --eval-batches 20 --output checkpoints/progressive_50m.pt
```

(`4883 x 4096 = 20.0M token`; constant-tokens modunda ilk fazda 4x512x2 = 4096
token/adim, 2048 fazinda 1x2048x2 = 4096. Bu komut da PLAN'dir ve GPU'da
dogrulanmalidir.)

## 6. Olcum listesi

| Olcum | Harness alani / yontem | Not |
|---|---|---|
| Val BPB, esit token | `validation.final[lang][length].bpb` | BPB = loss/ln2 x token/bayt; dil ve uzunluk ayri |
| Val BPB, esit GPU suresi | Zaman esiginde validasyon (plan) | Farkli hizdaki kollar ayni duvar suresinde karsilastirilir; harness token butcesi kullanir, esit sure icin kosuyu zamanla kesip val alin |
| TR / EN ayri | `validation.final` anahtarlari | Dev dilimleri dil grubuna gore |
| seq 512/1024/2048 val | `--seq-eval-lengths` | Ayni pencereler, batch token sabit |
| Uzun baglam hatirlama | Ayri recall/needle probe (plan) | 512-2048 arasi sentetik geri cagirma; egitim harness'ina dahil degil |
| Hedef loss'a ulasma | `validation.target_reached` (`--target-loss`) | Adim, token ve duvar suresi |
| tok/s | `speed.total_tokens_per_second`, `phases[].tokens_per_second` | Durust toplam + faz bazli; pilot-AM yalniz teshis |
| VRAM | `memory.peak_vram_allocated_gib/reserved_gib` | CUDA'da; CPU'da RSS |
| MFU | `mfu`, `phases[].mfu` (`--peak-tflops`) | 6N + 12LdS yaklasimi; yon bilgisi icin |
| Gradyan normu | `gradient_norm.final/mean/max` | Clip oncesi norm |
| Muhasebe | `accounting.match/phase_match/duplicate_batches` | Planlanan = islenen |
| Padding | `accounting.padding_tokens` | Throughput'a girmez |
| Sure dagilimi | `timing.breakdown` | Warmup/val/rebuild/ckpt ayri |

## 7. Istatistik ve raporlama

- Eleme: tek seed; yalniz kaba ayiklama, "kazandi" denmez.
- Finalist: en az 3 seed; her metrik icin medyan ve min-maks. Ayni seed'ler
  kollar arasinda eslesir (paired).
- Fark, kosular arasi degisimden buyuk degilse "ayirt edilemez" denir.
- Iki farkli metrik asla karistirilmaz: pilot-AM tok/s yalniz gecmis raporlarla
  kopru kurmak icin; kararlar durust toplam ve faz bazli degerlerle verilir.
- CPU ve GPU sonuclari ayni tabloya karistirilmaz.

## 8. CPU duman testi (bu oturumda)

Komut (3 torch thread):

```
.venv\Scripts\python.exe -m pytest tests\test_bench_protocol.py -q
```

Sonuc: **41 test gecti** (~13 s). Kapsam: A-F planlari 2048/4096/8192/16384 batch
token ve 1/2/3/10/257 adim icin esit token/adim/effective batch; birikim
kucultme; padding dislama ve padding ihlalinde durma; batch hash tekrar tespiti; sure
ayristirma toplami; pilot-AM >= durust toplam ornegi; dev/holdout ayrimi ve
holdout reddi; optimizer etiketleri; komut matrisi; 6 kolun tamami minik
modelle 2 adim (JSON+Markdown cikti dahil); D kolu icin 512->1024->2048 faz
gecisi muhasebesi.

Ornek 10 adimlik duman kosusu (minik model, 2048 token/adim): D kolu faz bazli
6121 / 5677 / 5661 tok/s (512 / 1024 / 2048), durust toplam 5485 tok/s,
pilot-AM 6414 tok/s. Bu sayilar ornek niteligindedir; makine yukune gore degisir.
Tam pilot **kosulmadi**.

## 9. Sinirlar

- CPU duman testi yalniz harness'in dogru calistigini gosterir; olcek, GPU
  kernel verimliligi ve gercek model davranisi hakkinda kanit degildir.
- Optimizer etiketi bu harness'ta davranis degistirmez; P3 ancak GPU'da gercek
  optimizer baglandiginda anlamlidir.
- Uzun baglam hatirlama ve esit-GPU-suresi degerlendirmesi bu harness'ta henuz
  uygulanmis degil; protokolde plan olarak tanimlidir.
- Tek makine, tek GPU: MFU ve VRAM degerleri donanima ozgudur.

## A/D sonucu: %41,6 farki cozuldu (Tesla T4, SM75)

50M, kol basina 8M gercek token, batch 4096 + birikim 2 (esit token/adim),
WSD, dev validasyon, tek seed 17. Olculen (2026-12-21):

| Kol | Duzust tok/s | Steady-state | Zirve VRAM | Son val | en BPB (512) | tr BPB (512) |
|---|---:|---:|---:|---:|---:|---:|
| A sabit 512 | 5202 | 5347 | 2,45 GiB | 5,7996 | 1,9927 | 2,1403 |
| D 512:0.6/1024:0.25/2048:0.15 | 4736 | 4853 | 3,68 GiB | 5,8259 | 2,0093 | 2,1585 |

D'nin faz bazli tok/s: 512 -> 5789, 1024 -> 5010, 2048 -> 3976. Yani GPU'da
uzun baglam daha YAVAS; progressive, sabit 512'den ~%9 yavas.

Eski CPU pilotundaki %41,6 "hiz" farkinin aciklamasi: (1) CPU'da token basina
Python/op overhead'i baskindir ve daha buyuk tensor'lar bunu amortize eder -
seq128/1024/2048 fazlari CPU'da gercekten daha hizliydi; GPU'da tersi. (2)
"pilot-AM" metrigi (aralik oranlarinin aritmetik ortalamasi) durust toplamin
%4-5 uzerinde olcuyor. Sonuc: progressive context'in hiz kazanci baglama
degil, olcum yontemine ve CPU overhead amortizasyonuna bagliydi. Kalite:
A her validasyon uzunlugunda biraz daha iyi (tek seed, fark ~0,03 nat).

## A-F baglam elemesi (Tesla T4, 50M, 4M token/kol, tek seed 17)

| Kol | Seq plani | Durust tok/s | Steady-state | Zirve VRAM | Son val |
|---|---|---:|---:|---:|---:|
| A | 512 | **5153** | 5486 | 2,45 GiB | 6,3469 |
| B | 1024 | 4503 | 4763 | 2,86 GiB | 6,3854 |
| C | 2048 | 3672 | 3829 | 3,68 GiB | 6,6636 |
| D | 512:60/1024:25/2048:15 | 4713 | 4966 | 3,68 GiB | 6,3734 |
| E | 256:20/512:40/1024:25/2048:15 | 4802 | 5030 | 3,69 GiB | **6,3220** |
| F | 512:80/2048:20 | 4770 | 5042 | 3,68 GiB | 6,3551 |

- Kalite sirasi: E < A < F < D < B < C. Yalniz 2048 (C) belirgin en kotu
  (+0,32 nat); E ile A arasi 0,025 nat - tek seed'de gurultu olabilir,
  protokol geregi A ve E 3 seed'e tasinir.
- Figurlerde durust tok/s her zaman pilot-AM'in altinda; 2048 fazinda
  tok/s ~3975'e duser (baglam maliyeti GPU'da gercek).
- Not: T4 SM75'tir; tok/s degerleri RTX 3060'a tasinamaz. Kalite
  karsilastirmalari ogrenme egrisi olarak yorumlanir, sinirli tek seed.
