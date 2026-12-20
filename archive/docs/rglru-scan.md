# RG-LRU Scan: CPU Referansi ve Fused CUDA Kernel Tasarimi

> **Durum.** CPU referans uygulamasi tamam: `src/bozkurt/model/scan.py`,
> `tests/test_scan.py`, `scripts/scan_bench.py`. Asagidaki CUDA bolumu
> **yalnizca TASARIMDIR**: bu gorevde hicbir kernel yazilmadi, derlenmedi ve
> GPU'da calistirilmadi. **Bu calismada GPU kullanilmadi** (baska bir ajan
> GPU'da calisiyor); GPU'ya ait tum sayilar beklenti/tasarim hedefidir ve
> `[tasarim]` olarak isaretlenmistir.

---

## 1. Ozyineleme ve associative operator

RG-LRU zaman karisimi kanal basina bagimsiz bir dogrusal ozyinelemedir:

```
h_t = a_t * h_{t-1} + b_t,        y_t = h_t
```

- `a_t = sigmoid(...) in (0, 1)` decay carpani (RG-LRU'da `a_t` skaler kapidir;
  burada `(B, T, H)` baslik basina ya da `(B, T, H, D)` kanal basina olabilir),
- `b_t = sqrt(1 - a_t^2) * i_t * x_t` drive terimi,
- `h in (B, H, D)` durum (state).

Ozyineleme bir **associative scan**'dir. `h_t = A h_0 + B` ozetini tutan
`(A, B)` cifti uzerinde birlestirme islemi:

```
(A1, B1) o (A2, B2) = (A1 * A2,  B2 + A2 * B1)
```

Bu islem birlesmeli (associative) ve birim elemani `(1, 0)`'dir; dolayisiyla
Blelloch up-sweep/down-sweep ya da Hillis-Steele ile paralel taranabilir.

## 2. Log-space cumsum formulu ve sayisal kararlilik

`A = exp(l)`, `l = cumsum(log a)` yazilirsa klasik formul:

```
h_t = exp(l_t) * ( h_0 + sum_{m<=t} b_m * exp(-l_m) )
```

**Sorun:** `a < 1` icin `l` monoton azalir. `T = 4096`, `a ~ 0.9` icin
`l_4096 ~ -431`; fp32'de `exp(431)` tasar (fp32 ust siniri ~`3.4e38`,
`exp(88.7)`). Tersine `exp(l_t)` alt-tasar ve `0 * inf = NaN` olusur. Bu yuzden
formul dogrudan uygulanamaz.

Kullanilan cozumler:

1. **Bolme yok, `(A, B)` cifti dogrudan.** Birlestirmede `exp(l2) = A2 <= 1`
   oldugundan tasma olmaz; yalnizca zararsiz alt-tasma (cok eski katkilarin
   sifira yuvarlanmasi) olur. `parallel_scan` bunu yapar.
2. **Parcalama (kayan taban).** Uzun dizi `C`'lik parcalara bolunur; parca
   icinde usler parca basina gore sinirlidir, parcalar arasi durum `(B,H,D)`
   boyutunda tasinir. `chunked_scan` bunu yapar.
3. **Kirpma.** `a` `[0, 1]` araligina kirpilir; `a = 0` tam sifirlama demektir
   (`h_t = b_t`) ve hicbir yerde `log(0)` alinmaz.
4. **Segment / reset.** `reset_indexes` ile state sifirlanir; `A` kumulatif
   carpimi sifiri icerdiginden reset sonrasi `h_in` katkisi tam olarak 0'dir.

Segment ayrimi, `a=0` ve cok kucuk `a` degerleri ayni mekanizmayla ele alinir;
ekstra bir "kayan taban" dongusu gerekmez.

## 3. PyTorch referansi (`src/bozkurt/model/scan.py`)

| Fonksiyon | Yontem | Is | Derinlik |
|---|---|---|---|
| `sequential_scan` | duz dongu | `O(T)` | `O(T)` |
| `parallel_scan` / `associative_scan` | `(A,B)` Hillis-Steele, tam vektorize | `O(T log T)` | `O(log T)` |
| `chunked_scan` | parca icinde Hillis-Steele + ikinci seviye parca taramasi | `O(T log C + (T/C) log(T/C))` | `O(log C + log(T/C))` |

Ortak arayuz: `fn(a, b, h0=None, reset_indexes=None) -> (y, h_last)`.

- `b`: `(B, T, H, D)`.
- `a`: skaler, `(T,)`, `(B, T, H)` veya `(B, T, H, D)`'ye yayilabilen bicim.
- `h0`: `(B, H, D)` (varsayilan sifir).
- `reset_indexes`: bool maske `(T,)`/`(B, T)` (True = yeni segmentin ilk
  tokeni) veya tamsayi konumlar `(K,)`/`(B, K)` (`-1` dolgu yok sayilir).
- bf16/fp16 girdi fp32'de hesaplanir; `y` ve `h_last` hesap dtype'inda doner.

`parallel_scan` ve `chunked_scan`, `sequential_scan` ile ayni semantigi
paylasir; autograd uyumludur.

## 4. CPU olcumleri

Kosul: AMD Ryzen 7 5700X (8C/16T), 48 GB RAM, Windows, PyTorch 2.11 CPU,
`B=2, H=4, D=32`, `chunk=64`, 8 iplik, medyan (9 tekrar)
(`python scripts/scan_bench.py --reps 9`).

| T | sequential (ms) | parallel (ms) | chunked (ms) | hiz chunked/seq | max hata |
|---:|---:|---:|---:|---:|---:|
| 128 | 4.65 | 0.83 | 1.04 | 4.48x | 4.8e-07 |
| 256 | 8.56 | 1.69 | 1.25 | 6.83x | 9.5e-07 |
| 512 | 17.66 | 1.72 | 1.97 | 8.96x | 9.5e-07 |
| 1024 | 38.28 | 2.50 | 2.14 | 17.91x | 9.5e-07 |
| 2048 | 72.01 | 3.52 | 4.38 | 16.43x | 9.5e-07 |
| 4096 | 149.66 | 12.44 | 10.16 | 14.74x | 9.5e-07 |

Yorum:

- Siralı dongu Python cagri yukuyle dogrusal buyur; paralel/parcali yontemler
  uzun `T`'de belirgin kazanir. Kisa `T`'de parcalama ek yuku nedeniyle
  paralelden yavas olabilir.
- **Olcumler paylasimli makinede alindi; kosular arasi fark buyuktur**
  (ornegin `chunked` T=4096 ayni ayarlarla 7-29 ms arasinda olculdu). Buyukluk
  sirasi guvenilir, tek tek sayilar degil.
- Hata kolonu, `parallel` ve `chunked` sonuclarinin `sequential`'a gore en
  buyuk mutlak sapmasidir; gozlenen ~1e-6, fp32 icin beklenen mertebededir.
- **Bunlar CPU olcumleridir; GPU beklentisi degildir.** CPU'da darbogaz Python
  dongusu ve bellek erisimidir, GPU'da ise cekirdek baslatma sayisi ve HBM
  bant genisligi olacaktir.

## 5. Fused CUDA scan kernel tasarimi (TASARIM)

> Asagidaki her sey tasarimdir; kod yazilmadi ve hicbir GPU olcumu yok.

### 5.1 Veri yerlesimi

`a, b, y`: `[B, T, H, D]` satir-oncelikli, `D` en hizli boyut (ardisik).
Durum `(B, H, D)` fp32; `H*D = d_model` (ornegin `H=4, D=64`).
Parca boyu `C` (onerilen 64); parca sayisi `N = ceil(T / C)`.

### 5.2 Uc asamali ayrisim

**Kernel 1 - parca ici tarama (chunk-local).**
Izgara: `B * H * N` blok; blok basina `D` is parcacigi (thread) ve `C`
token. Her thread bir kanal icin `(A, B)` ciftini kayitlarda (register)
tasiyip parca boyunca tarar:

```
A = 1, B = 0
for t in chunk:
    if reset(b, t): A = 0, B = 0        # yeni segment
    A = a[t] * A
    B = b[t] + a[t] * B
    y_local[t] = B
summary = (A, B)                        # parca sonu
```

Bu, parca icinde seri fakat `D` kanal ve `B*H*N` blok uzerinden tam paraleldir;
`C = 64` icin thread basina 64 FMA. Alternatif: parca ici Hillis-Steele'i
shared memory'de (veya warp shuffle ile) yapmak - `C` buyudukce (128+)
avantajli olur. Iki varyant da ayni ozeti `(A, B)` uretir.

**Kernel 2 - parca durumlari (chunk-state prefix).**
Izgara: `B * H` blok (veya `B*H*D` is parcacigi); her `(b, h, d)` icin `N`
parca ozeti uzerinde ayni `(A, B)` birlestirmesi taranir. `N = T/C`
(ornegin 32-128) kucuk oldugundan tek blok icinde seri ya da ikinci seviye
Blelloch yeterlidir. Cikti: her parcanin giris durumu `h_in[c]` `(B,H,N,D)`
(fp32, kucuk). Bu asama kritik yoldur: `O(N)` seri derinlik.

**Kernel 3 - duzeltme (apply).**
`y[t] = y_local[t] + A_local[t] * h_in[c]`. `A_local` parca icinde saklanmali
(shared memory'de yeniden hesaplanabilir; `y_local` ile birlikte yazilabilir)
ve reset sonrasi tam 0 oldugundan ek maske gerekmez. Kernel 3, Kernel 1'in
sonunda ayni blokta da calisabilir (Kernel 2 bitince `h_in` okunur) - bu,
`y_local` icin ekstra global bellek turunu kaldirir.

**Tek gecis alternatifi.** Kernel 1 + "decoupled look-back" (Mamba tarzi
chained scan): her blok kendi ozetini yayinlar, onceki bloklarin birlesmis
ozetini bekleyip `h_in`'i hesaplar. Bu, Kernel 2'yi ortadan kaldirir fakat
bellek tutarliligi/ileri-bakma protokolu ve bos bekleme riski getirir.
Oncelik: uc asamali surum (daha basit, belirlenebilir), sonra tek gecis.

### 5.3 Backward (TASARIM)

`y_t = h_t` cikisi icin `g_t = dL/dh_t` ters yonde taranir:

```
g_t = dy_t + a_{t+1} * g_{t+1}        # reset varsa g_t = dy_t
db_t = g_t
da_t = g_t * h_{t-1}
```

Bu da ayni associative taramadir (ters yon, carpan `a_{t+1}`, drive `dy_t`).
`h_{t-1}` gerekir: ileri gecisten parca basi durumlari `h_in[c]` ve `a`
saklanip parca ici yeniden hesaplanabilir (checkpointing); tam `h` dizisini
saklamak bellek-bagimli olur. Ters tarama icin ayrica `dL/dh_T` (son durum
gradyani) `ds_out` olarak alinir; `ds_in` disari verilir.

### 5.4 Bellek-bagimli analiz

Ornek katman: `B=8, T=2048, H=4, D=64` -> `E = 4.19M` eleman.

| Gecis | Trafik | bf16 | 360 GB/s'de ideal |
|---|---|---:|---:|
| ileri (a,b oku, y yaz) | 6 B/eleman | 25.2 MB | ~70 us |
| geri (dy oku, da,db yaz, a tekrar) | ~10 B/eleman | 42 MB | ~117 us |

SM86 (RTX 3060 ~360 GB/s HBM) icin denge noktasi yaklasik
`12.7 TFLOPS / 360 GB/s ~ 35 FLOP/B`'dir. Parca ici tarama eleman basina
~`2*log2(C) ~ 12` FLOP + birkac islem yapar; aritmetik yogunluk ~`2-3 FLOP/B`,
yani **bellek-bagimli**. Bu yuzden beklenen kazanc FLOP azaltmaktan degil,
`T` adet kucuk cekirdek baslatmasini `O(1)` cekirdege indirmekten ve tam
paralelden gelir `[tasarim]`. `log/exp` kullanan cumsum varyanti kanal basina
ek SFU islemi getirir; SM86 SFU hizi (~16/SM/clk) bellek sinirinin uzerinde
kaldigindan yine bellek-bagimli kalir.

Kaba beklenti `[tasarim, OLÇULMEDI]`: PyTorch sirali dongu katman basina
`T` cekirdek baslatmasi (~`3-6 us`/adet) ile milisaniyeler harcar; fused scan
~25 MB trafikle ~`100 us` mertebesine inebilir. Gercek sayi SM86'da olculmelidir.

## 6. `bozkurt_cuda.h` ABI onerisi (TASARIM - derlenmedi)

Mevcut gelenek korunur: `bozkurt_ctx *` (stream + workspace), `bozkurt_dtype`,
`bozkurt_status` donusu, acik isaretciler. WKV-7'ye paralel isimlendirme:

```c
// RG-LRU: h_t = a_t * h_{t-1} + b_t. Tum isaretciler cihaz isaretcisidir.
//   a,b,y,dy,da,db : [B,T,H,D] dtype, ardisik (a skaler ise a=NULL + a_stride=0)
//   s_in/s_out, ds_in/ds_out : [B,H,D] fp32
//   s_ckpt : [B,H,ceil(T/chunk_len),D] fp32   (her parca sonundaki durum)
//   reset_indexes : [B,K] int32 veya NULL; -1 dolgu yok sayilir
BOZKURT_CUDA_API bozkurt_status bozkurt_rglru_scan_forward(
    const bozkurt_ctx* ctx,
    const void* a, const void* b, void* y,
    int64_t B, int64_t T, int64_t H, int64_t D, int64_t chunk_len,
    bozkurt_dtype dtype);

BOZKURT_CUDA_API bozkurt_status bozkurt_rglru_scan_forward_state(
    const bozkurt_ctx* ctx,
    const void* a, const void* b, void* y,
    const float* s_in, float* s_out,
    const int32_t* reset_indexes, int64_t n_resets,
    int64_t B, int64_t T, int64_t H, int64_t D, int64_t chunk_len,
    bozkurt_dtype dtype);

BOZKURT_CUDA_API bozkurt_status bozkurt_rglru_scan_backward(
    const bozkurt_ctx* ctx,
    const void* a, const void* b, const void* dy,
    const void* s_ckpt, const float* ds_out, float* ds_in,
    void* da, void* db,
    int64_t B, int64_t T, int64_t H, int64_t D, int64_t chunk_len,
    bozkurt_dtype dtype);

BOZKURT_CUDA_API bozkurt_status bozkurt_rglru_scan_check_dims(
    int64_t B, int64_t T, int64_t H, int64_t D, int64_t chunk_len,
    bozkurt_dtype dtype);

BOZKURT_CUDA_API size_t bozkurt_rglru_scan_state_bytes(
    int64_t B, int64_t H, int64_t D);
BOZKURT_CUDA_API size_t bozkurt_rglru_scan_checkpoint_bytes(
    int64_t B, int64_t T, int64_t H, int64_t D, int64_t chunk_len);
BOZKURT_CUDA_API size_t bozkurt_rglru_scan_workspace_bytes(
    int64_t B, int64_t T, int64_t H, int64_t D, int64_t chunk_len);
```

Notlar: `check_dims` ve `*_bytes` yalnizca host tarafidir (GPU'ya dokunmaz;
WKV-7'deki gibi). `reset_indexes` icin bool maske yerine `(B,K)` indeks
onerilir (packing'de seyrek). `chunk_len` icin `T % chunk_len == 0` zorunlulugu
konmaz: son parca `a=1, b=0` ile doldurulur (referans boyle yapar).

## 7. Kazanc nasil olculur (SM86, GPU serbestken)

> Bu bolum bir olcum protokoludur; bu gorevde calistirilmadi.

1. **Kapi:** mevcut gelenek gibi `BOZKURT_RUN_GPU_TESTS=1` + CUDA + derlenmis
   eklenti kosulu; GPU baska is tarafindan kullaniliyorsa kosulmaz.
2. **Dogruluk once:** `scan.py` fp64 referansi ile `max |y - y_ref| / scale`
   <= `1e-4` (fp32), <= `2e-2` (bf16); geri yayilim `torch.autograd.gradcheck`
   veya sonlu farklarla `da, db, ds_in` kontrolu.
3. **Zamanlama:** `B=8, H=4, D=64`, `T in {128, 256, 512, 1024, 2048, 4096, 8192}`,
   `chunk in {32, 64, 128}`, fp32 ve bf16. `torch.cuda.Event` ile isinma + 50
   tekrar medyani; ileri, ileri+geri ayri raporlanir.
4. **Karsilastirma:** (i) PyTorch sirali dongu, (ii) PyTorch `chunked_scan`
   (GPU tensorleriyle), (iii) fused CUDA. Olcum yalniz cekirdek suresi ve
   uctan uca (Python dahil) olarak iki ayri sutunda verilir.
5. **Bant genisligi:** etkin `GB/s = (okunan + yazilan bayt) / sure`; RTX 3060
   HBM tepe ~360 GB/s ile oranlanir. Hedef `[tasarim]` > %60.
6. **Profilleme:** `nsys` ile cekirdek baslatma sayisi/suresi, `ncu` ile
   `dram__throughput`, achieved occupancy ve SFU basinci; darboğazin bellek mi
   yoksa ikinci seviye seri tarama mi oldugu ayirt edilir.
7. **Bellek:** `torch.cuda.max_memory_allocated` ile checkpoint'li ve
   checkpoint'siz geri yayilim karsilastirilir.

## 8. Riskler ve sinirlar

- **Sayisal:** cok kucuk `a` degerlerinde `(A, B)` alt-tasmasi zararsizdir
  fakat bf16 saklama + fp32 durum karisimi dikkat ister; durum daima fp32.
- **Seri kritik yol:** ikinci seviye `N = T/C` parca taramasidir; `T` cok
  buyukse Blelloch veya decoupled look-back gerekir.
- **Geri yayilim bellegi:** tam `h` saklamak yerine parca checkpoint'i +
  yeniden hesaplama onerilir; ek maliyet ~1 ileri gecis kadardır.
- **`a` yerlesimi:** `(B,T,H)` yayin bicimi cekirdekte `stride=0` ile
  desteklenmeli ya da cagiran taraf `(B,T,H,D)`'ye genisletmeli (bellek
  maliyeti `D` kati).
- **Reset semantigi:** belge sinirlari ve padding ayni maske ile ifade edilir;
  referansla birebir ayni olmali (test edildi).
- **Windows/MSVC:** mevcut engine `build.ps1` duzeni izlenir; bu gorevde
  `native/cuda/engine` altina dokunulmadi.
