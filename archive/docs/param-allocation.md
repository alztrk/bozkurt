# Parametre Dağılımı Taraması (CPU, kısa koşu)

Durum: mekanik pilot, iki küçük parametre bütçesi (~3M ve ~6M), 400 adım,
3 seed. Bu tablolar parametrelerin **nereye dağıtılacağı** hakkında yön
bilgisi verir; 50M/150M ölçeğinde kalite sıralaması kanıtı değildir.

Araç: `scripts/param_alloc_sweep.py`. Tarih: 2026-12-20. Donanım: yalnız
CPU (8 torch thread, Windows; **GPU kullanılmadı** ve hiçbir koşuda
`torch.cuda` çağrılmadı), torch 2.11.0, numpy 2.5.5.

## Kurulum

- **Veri:** `data/tokenized_v7/en/general` içindeki ilk 4 BTID shard.
  Sözlük `data/v6_tokenizer/final_bpe_16k.vocab` (shard parmak iziyle
  eşleştiği doğrulandı). Her shard'ın son 4.096 tokeni doğrulamaya ayrıldı
  (toplam 16.384 token); geri kalanı eğitimde kullanıldı.
- **Aynı holdout, aynı veri sırası:** Eğitim pencereleri seed'e bağlıdır;
  aynı seed'de tüm varyantlar birebir aynı pencere sırasını ve aynı
  başlangıç ağırlıklarını görür. Doğrulama pencereleri sabit `--eval-seed
  10128` ile çekilir; yani her varyant ve her seed tam olarak aynı 16
  batch (4.096 token) doğrulama penceresiyle değerlendirilir.
- **Bütçe:** `seq 128`, `batch 2`, **400 adım** → varyant/seed başına
  **102.400 token**. Seed'ler: 17, 23, 29 (3 seed). Optimizasyon: AdamW,
  lr 1e-3, %10 warmup + cosine, wd 0.01, grad clip 1.0.
- **BPB:** Sözlükten token başına **gerçek UTF-8 bayt uzunluğu**
  (`Vocab.decode_bytes`) alınır; BOS/EOS/PAD özel belirteç olarak BPB'den
  hariç, UNK 1 bayt. `BPB = Σ nat / Σ bayt / ln2`.
- **Parametre eşleme:** Her varyantta `ffn_dim` (16'nın katı) hedef bütçeye
  en yakın olacak şekilde seçilir; tabloda gerçek parametre sayısı ve
  hedeften sapma dolaylı olarak görülür (çoğu ±%1, FFN ekseninde ±%4).
- **Karar kuralı:** Eşleşmiş ΔBPB (aynı seed'de varyant − referans)
  hesaplanır. Yalnızca 3 seed aynı işarette ve |ortalama| > seed std'si
  ise "ayırt edilebilir" denir; değilse "ayırt edilemez". Bu bir
  istatistiksel test değil, temkinli bir gürültü filtresidir.

## Varyant eksenleri

Aynı toplam parametre bütçesinde tek eksen değişir (diğerleri bütçeyi
dengeleyecek şekilde ayarlanır):

| Eksen | Ne değişir | Referans |
|---|---|---|
| `shape` | `d_model` × `n_layers` (bütçe sabit; `ffn_dim` dengelenir) | orta nokta |
| `head_dim` | 32 / 64 / 128 (aynı `d_model`, `n_heads = d/head_dim`) | `head_dim 64` |
| `qkv` | `n_kv_heads` 1 / 2 / 4 / 8 (MHA'ya kadar; `ffn_dim` dengelenir) | MHA |
| `ffn` | `ffn_dim/d_model` = 2 / 3 / 4 / 8 (ayrıca `n_layers` bütçeye uyar) | oran 4 |

`shape` ekseninde küçük `d_model`'de gömme payı küçük, büyük `d_model`'de
büyüktür (sözlük 16.384 sabit): 3M'de gömme payı %35 → %87,5; 6M'de
%26 → %87.

## Sonuçlar: ~3M parametre bütçesi

400 adım, 3 seed, 102.400 token/varyant/seed. Süre yalnız eğitim
döngüsüdür (3 koşunun ortalaması; paylaşılan CPU'da gürültülüdür).

| Varyant | Eksen | d | L | baş | hd | kv | ffn | oran | Parametre | Gömme % | FLOP/adım | Val loss | BPB | Süre (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| shape_d64_L24 | shape | 64 | 24 | 2 | 32 | 2 | 336 | 5,25 | 2.993.216 | 35,0 | 4,750e9 | 7,5565 ± 0,0231 | 2,7356 ± 0,0028 | 153,7 |
| shape_d96_L11 | shape | 96 | 11 | 3 | 32 | 3 | 320 | 3,33 | 2.994.336 | 52,5 | 4,704e9 | 7,3946 ± 0,0052 | 2,6822 ± 0,0007 | 34,4 |
| shape_d128_L5 | shape | 128 | 5 | 2 | 64 | 2 | 304 | 2,38 | 3.009.920 | 69,7 | 4,687e9 | 7,3111 ± 0,0328 | 2,6540 ± 0,0118 | 20,5 |
| shape_d160_L2 | shape | 160 | 2 | 5 | 32 | 5 | 176 | 1,10 | 2.996.000 | 87,5 | 4,634e9 | 7,2364 ± 0,0316 | 2,6271 ± 0,0114 | 16,9 |
| hdim_32 | head_dim | 128 | 5 | 4 | 32 | 4 | 304 | 2,38 | 3.009.920 | 69,7 | 4,687e9 | 7,3016 ± 0,0351 | 2,6500 ± 0,0119 | 26,2 |
| hdim_128 | head_dim | 128 | 5 | 1 | 128 | 1 | 304 | 2,38 | 3.009.920 | 69,7 | 4,687e9 | 7,3086 ± 0,0282 | 2,6533 ± 0,0099 | 31,7 |
| kv_1 | qkv | 128 | 5 | 4 | 32 | 1 | 368 | 2,88 | 3.009.920 | 69,7 | 4,687e9 | 7,3189 ± 0,0393 | 2,6569 ± 0,0140 | 27,0 |
| kv_2 | qkv | 128 | 5 | 4 | 32 | 2 | 336 | 2,62 | 2.989.440 | 70,2 | 4,655e9 | 7,3265 ± 0,0444 | 2,6591 ± 0,0144 | 21,2 |
| ffn_r2 | ffn | 128 | 6 | 2 | 64 | 2 | 256 | 2,00 | 3.081.856 | 68,0 | 4,810e9 | 7,3235 ± 0,0361 | 2,6578 ± 0,0135 | 25,4 |
| ffn_r3 | ffn | 128 | 4 | 2 | 64 | 2 | 384 | 3,00 | 2.950.272 | 71,1 | 4,582e9 | 7,2801 ± 0,0170 | 2,6423 ± 0,0056 | 27,8 |
| ffn_r4 | ffn | 128 | 3 | 2 | 64 | 2 | 512 | 4,00 | 2.884.480 | 72,7 | 4,469e9 | 7,2738 ± 0,0234 | 2,6404 ± 0,0083 | 29,0 |
| ffn_r8 | ffn | 128 | 2 | 2 | 64 | 2 | 1024 | 8,00 | 3.015.296 | 69,6 | 4,657e9 | 7,2613 ± 0,0316 | 2,6361 ± 0,0107 | 18,9 |

Takma adlar (aynı mimari, tekrar koşulmadı): `hdim_64 = shape_d128_L5`,
`kv_4 = hdim_32`.

Eşleşmiş ΔBPB (referansa göre; 3 seed):

- **shape** (ref. `shape_d160_L2`): `shape_d128_L5` +0,0269 ± 0,0006,
  `shape_d96_L11` +0,0551 ± 0,0117, `shape_d64_L24` +0,1085 ± 0,0093 →
  hepsi **ayırt edilebilir**; d büyüdükçe (gömme payı arttıkça) BPB düşer.
- **head_dim** (ref. `hdim_64`): `hdim_32` −0,0040 ± 0,0008
  (ayırt edilebilir ama çok küçük), `hdim_128` −0,0007 ± 0,0037
  (ayırt edilemez).
- **qkv** (ref. MHA = `hdim_32`): `kv_1` +0,0069 ± 0,0082 (ayırt edilemez),
  `kv_2` +0,0091 ± 0,0030 (kurala göre ayırt edilebilir; etki ~0,01 BPB).
- **ffn** (ref. `ffn_r4`): `ffn_r2` +0,0174 ± 0,0130 (ayırt edilebilir,
  marjinal), `ffn_r3` +0,0019 ± 0,0134 (ayırt edilemez),
  `ffn_r8` −0,0042 ± 0,0070 (ayırt edilemez).

## Sonuçlar: ~6M parametre bütçesi

400 adım, 3 seed, 102.400 token/varyant/seed.

| Varyant | Eksen | d | L | baş | hd | kv | ffn | oran | Parametre | Gömme % | FLOP/adım | Val loss | BPB | Süre (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| shape_d96_L24 | shape | 96 | 24 | 3 | 32 | 3 | 512 | 5,33 | 6.001.248 | 26,2 | 9,446e9 | 7,5264 ± 0,0684 | 2,7240 ± 0,0160 | 86,1 |
| shape_d128_L12 | shape | 128 | 12 | 2 | 64 | 2 | 672 | 5,25 | 5.983.360 | 35,0 | 9,343e9 | 7,3657 ± 0,0225 | 2,6724 ± 0,0079 | 49,4 |
| shape_d192_L7 | shape | 192 | 7 | 3 | 64 | 3 | 448 | 2,33 | 5.987.136 | 52,5 | 9,329e9 | 7,2819 ± 0,0235 | 2,6429 ± 0,0085 | 52,8 |
| shape_d256_L3 | shape | 256 | 3 | 4 | 64 | 4 | 448 | 1,75 | 6.014.720 | 69,7 | 9,315e9 | 7,2291 ± 0,0499 | 2,6235 ± 0,0176 | 29,5 |
| shape_d320_L1 | shape | 320 | 1 | 5 | 64 | 5 | 368 | 1,15 | 6.006.720 | 87,3 | 9,258e9 | 7,1503 ± 0,0368 | 2,5964 ± 0,0130 | 32,7 |
| hdim_32 | head_dim | 256 | 3 | 8 | 32 | 8 | 448 | 1,75 | 6.014.720 | 69,7 | 9,315e9 | 7,2181 ± 0,0433 | 2,6200 ± 0,0149 | 36,8 |
| hdim_128 | head_dim | 256 | 3 | 2 | 128 | 2 | 448 | 1,75 | 6.014.720 | 69,7 | 9,315e9 | 7,2587 ± 0,0198 | 2,6337 ± 0,0070 | 29,1 |
| kv_1 | qkv | 256 | 3 | 8 | 32 | 1 | 592 | 2,31 | 6.002.432 | 69,9 | 9,296e9 | 7,2137 ± 0,0064 | 2,6188 ± 0,0024 | 53,7 |
| kv_2 | qkv | 256 | 3 | 8 | 32 | 2 | 576 | 2,25 | 6.014.720 | 69,7 | 9,315e9 | 7,1893 ± 0,0170 | 2,6103 ± 0,0060 | 68,2 |
| kv_4 | qkv | 256 | 3 | 8 | 32 | 4 | 528 | 2,06 | 6.002.432 | 69,9 | 9,296e9 | 7,2400 ± 0,0808 | 2,6279 ± 0,0288 | 53,5 |
| ffn_r2 | ffn | 128 | 24 | 2 | 64 | 2 | 256 | 2,00 | 6.035.584 | 34,7 | 9,575e9 | 7,4900 ± 0,0727 | 2,7117 ± 0,0238 | 82,8 |
| ffn_r3 | ffn | 128 | 18 | 2 | 64 | 2 | 384 | 3,00 | 5.935.744 | 35,3 | 9,346e9 | 7,4799 ± 0,0520 | 2,7096 ± 0,0180 | 55,2 |
| ffn_r4 | ffn | 128 | 15 | 2 | 64 | 2 | 512 | 4,00 | 6.033.280 | 34,8 | 9,457e9 | 7,4464 ± 0,0614 | 2,6971 ± 0,0167 | 53,8 |
| ffn_r8 | ffn | 128 | 9 | 2 | 64 | 2 | 1024 | 8,00 | 6.228.352 | 33,7 | 9,681e9 | 7,3867 ± 0,0596 | 2,6785 ± 0,0195 | 56,6 |

Takma adlar: `hdim_64 = shape_d256_L3`, `kv_8 = hdim_32`.
Not: `ffn_r8` hedeften +%3,8 sapar (6,23M); diğerleri ±%1,1 içinde.

Eşleşmiş ΔBPB:

- **shape** (ref. `shape_d96_L24`): `shape_d128_L12` −0,0515 ± 0,0167,
  `shape_d192_L7` −0,0811 ± 0,0242, `shape_d256_L3` −0,1005 ± 0,0277,
  `shape_d320_L1` −0,1276 ± 0,0277 → hepsi **ayırt edilebilir**; 3M ile
  aynı yönde, d büyüdükçe BPB düşer.
- **head_dim** (ref. `hdim_64`): `hdim_32` −0,0035 ± 0,0124,
  `hdim_128` +0,0102 ± 0,0165 → **ayırt edilemez**.
- **qkv** (ref. MHA = `hdim_32`): `kv_1` −0,0012 ± 0,0127,
  `kv_2` −0,0097 ± 0,0099, `kv_4` +0,0079 ± 0,0250 → **ayırt edilemez**.
- **ffn** (ref. `ffn_r4`): `ffn_r2` +0,0146 ± 0,0133 (ayırt edilebilir),
  `ffn_r3` +0,0125 ± 0,0252 (ayırt edilemez), `ffn_r8` −0,0186 ± 0,0071
  (ayırt edilebilir; ama parametresi +%3,8 ve FLOP'u daha yüksek).

## Ek koşu: 800 adım (3M, head_dim + QKV)

400 adımda head_dim ve QKV farkları seed gürültüsündeydi; görev tanımının
"farklar yakınsa adım artır" kuralına göre yalnız bu iki eksen 800 adım
(204.800 token) ve 3 seed ile yeniden koşuldu. Diğer eksenler 400 adımda
kaldı; 800 adımlık tablo yalnızca kendi içinde karşılaştırılabilir.

| Varyant | Eksen | d | L | baş | hd | kv | ffn | Parametre | Val loss | BPB | Süre (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| shape_d128_L5 | (= hdim_64) | 128 | 5 | 2 | 64 | 2 | 304 | 3.009.920 | 6,9828 ± 0,0538 | 2,5365 ± 0,0193 | 56,5 |
| hdim_32 | head_dim | 128 | 5 | 4 | 32 | 4 | 304 | 3.009.920 | 6,9706 ± 0,0388 | 2,5320 ± 0,0143 | 54,5 |
| hdim_128 | head_dim | 128 | 5 | 1 | 128 | 1 | 304 | 3.009.920 | 6,9932 ± 0,0349 | 2,5405 ± 0,0126 | 51,5 |
| kv_1 | qkv | 128 | 5 | 4 | 32 | 1 | 368 | 3.009.920 | 6,9848 ± 0,0238 | 2,5374 ± 0,0080 | 51,0 |
| kv_2 | qkv | 128 | 5 | 4 | 32 | 2 | 336 | 2.989.440 | 6,9925 ± 0,0392 | 2,5399 ± 0,0132 | 38,5 |

- **head_dim** (ref. `hdim_64`): `hdim_32` −0,0045 ± 0,0070,
  `hdim_128` +0,0040 ± 0,0082 → **ayırt edilemez**.
- **qkv** (ref. MHA = `hdim_32`): `kv_1` +0,0054 ± 0,0064,
  `kv_2` +0,0079 ± 0,0139 → **ayırt edilemez**.

Adımlar ikiye katlanınca BPB ~2,65'ten ~2,54'e indi ama sıralama
değişmedi: bu eksenlerde fark yok.

## Bulgular (temkinli)

- **En güçlü ve tutarlı eğilim: aynı parametre bütçesinde geniş/sığ model,
  dar/derin modelden daha iyi.** Her iki bütçede de BPB, `d_model` (ve
  gömme payı) arttıkça tekdüze düştü; en dar/derin uç (3M'de d64×24 katman,
  6M'de d96×24 katman) en kötüydü ve farklar seed std'sinin çok dışında.
  3M'de uçlar arası fark 0,11 BPB, 6M'de 0,13 BPB.
- **Dar/derin aynı zamanda çok daha yavaş:** 3M'de d64/L24 koşusu
  d160/L2'den ~9×, 6M'de d96/L24 d320/L1'den ~2,6× daha uzun sürdü
  (aynı token, aynı parametre). Ardışık küçük matmuller CPU'da verimsiz.
- **FLOP'lar neredeyse eşit** (aynı parametre, aynı token): 3M'de
  4,63–4,75e9, 6M'de 9,26–9,45e9. Yani farklar hesaplama miktarından değil,
  dağılımdan geliyor.
- **head_dim (32/64/128) bu ölçekte fark etmiyor:** 6M'de ve 800 adımda
  3M'de ayırt edilemez. 400 adımda 3M'de hd 32 lehine −0,004 BPB'lik bir
  fark göründü; 800 adımda büyüklük benzer kaldı (−0,0045) ama seed'ler
  arasında işaret değiştirdiği için ayırt edilemez sayılır.
- **GQA (n_kv_heads 1/2/4/8) MHA'ya göre kayda değer fark üretmiyor**;
  tüm farklar ~0,01 BPB ve seed std'si içinde. KV başını azaltmak
  parametreyi FFN'e kaydırdığı için ayrıca bir ceza görünmedi.
- **FFN oranı ekseni derinlikle karışık:** sabit `d_model`'de oranı
  büyütmek katman sayısını zorunlu olarak azaltır. Her iki bütçede de en
  sığ + en geniş FFN ucu (r8) en iyi ya da en iyiler arasında; en derin
  + en dar FFN ucu (r2) en kötü. Bu, "derinlik bu token bütçesinde
  ödenmiyor" eğilimini bağımsız olarak destekler.
- **Yorum:** 102.400 token ve 400 adımda modeller yakınsamaktan çok uzak
  (val loss ~7,2–7,5; düzgün dağılım ln(16384) ≈ 9,70). Bu bütçede
  öğrenilen ağırlıklı olarak yerel/istatistiksel yapı; fazladan derinliğin
  getirisi bu yüzden görünmüyor olabilir.

## Sınırlar

- Yalnız 3–6M parametre, 102.400 (ve 800 adımda 204.800) token, kısa
  bağlam (128), tek veri kategorisi (`en/general`), 4 shard. Sonuçlar
  50M/150M'ye taşınamaz.
- Doğrulama aynı shard'ların sonundan ayrıldı; held-out kategori değil,
  aynı dağılımdandır.
- `shape` ekseni aynı anda `d_model`, `n_layers` ve `ffn_dim`'i değiştirir;
  "gömme payı iyi" ile "sığlık iyi" nedensel olarak ayrıştırılamaz. FFN
  ekseni (sabit d) sığlık lehine bağımsız bir işaret verir.
- `ffn` ekseninde parametreler ±%4 sapabilir; `ffn_r8` (6M) +%3,8
  fazladır ve FLOP'u da biraz yüksektir.
- Süreler paylaşılan CPU'da gürültülüdür (aynı varyantın seed'leri
  arasında 2–5× fark görüldü); tablolar ortalama süredir, sıralama
  bilgilendirici ama hassas değildir.
- Üç seed'lik "ayırt edilebilirlik" kuralı kaba bir filtredir; küçük ama
  gerçek etkileri kaçırabilir (özellikle head_dim/QKV eksenlerinde
  ~0,005 BPB'lik etkiler).

## 50m/150m için pilot eğilimi (kesin değil)

- Bu pilotta kazanan uç, bütçenin büyük kısmını gömmeye veren modeldi.
  50M'de gömme payı zaten %16,7, 150M'de %8,4 (tied gömme, d 512/768) —
  yani buradaki %26–87 aralığından çok farklı. "Gömmeye yüklen" bulgusu
  **doğrudan taşınamaz**; bu ölçeklerde gömme payı zaten küçük.
- Taşınabilir tek eğilim **derinlik lehine değil**: kısa token bütçesinde
  dar/derin uzantı kazanmadı. Protokoldeki P0 adayları arasında
  deep-narrow (d512 L44) ile wide-shallow (d1280 L6) karşılaştırılırsa bu
  pilot ikincisini işaret eder; ama bu yalnızca bir eğilimdir ve 50M'de
  2000 adımlık P0 koşusuyla doğrulanmalıdır.
- head_dim 64 ve GQA'yı elemek için bu pilotta hiçbir sebep yok; farklar
  ayırt edilemedi.

## Yeniden üretim

    .venv\Scripts\python.exe scripts\param_alloc_sweep.py --budget 3m --steps 400 --seeds 17 23 29
    .venv\Scripts\python.exe scripts\param_alloc_sweep.py --budget 6m --steps 400 --seeds 17 23 29
    .venv\Scripts\python.exe scripts\param_alloc_sweep.py --budget 3m --steps 800 --names hdim_32 hdim_64 hdim_128 kv_1 kv_2 kv_4 --seeds 17 23 29

Toplam: 26 benzersiz varyant × 3 seed × 400 adım + 5 varyant × 3 seed ×
800 adım = **93 eğitim koşusu**; hepsi CPU'da.
