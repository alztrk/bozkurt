# RWKV-7 → Bozkurt CUDA Engine Entegrasyon Planı

> **Durum:** P0 araştırma tamamlandı, uygulama başlamadı. Bu turda hiçbir kernel
> derlenmedi veya GPU'da çalıştırılmadı; ölçüm gerektiren her şey **[plan]** olarak
> işaretlendi.
>
> **İncelenen kaynaklar**
>
> - RWKV-LM: `github.com/BlinkDL/RWKV-LM`, commit `2eebb38` (2026-11-04),
>   yerel klon: `C:\Users\agnes\AppData\Local\Temp\opencode\rwkv7_upstream\RWKV-LM`
> - RWKV-CUDA: `github.com/BlinkDL/RWKV-CUDA`, commit `9b17d5d` (2025-12-10),
>   yerel klon: `C:\Users\agnes\AppData\Local\Temp\opencode\rwkv7_upstream\RWKV-CUDA`
> - Bozkurt CUDA engine: `native/cuda/engine/` (bu repo, commit `3d94247`)
>
> **Neden RWKV-7:** bu ortamda (Windows, RTX 3060 SM86, Triton yok) saf CUDA C++
> ile derlenebilen, PyTorch bağımlılığı olmayan bir alternatif mimari. RWKV-7'nin
> WKV çekirdeği küçük ve tek başına derlenebilir; Bozkurt engine ABI'sine
> (stream + workspace, dtype enum, status dönüşü) doğal oturuyor.

---

## 0. Yönetici özeti

| Başlık | Sonuç |
|---|---|
| Lisans hükmü | **Şartlı uygun.** RWKV-LM Apache-2.0; Bozkurt MIT. Apache-2.0 kodu MIT projesine dahil edilebilir, ancak türetilen dosyalar için Apache-2.0 yükümlülükleri (lisans metni, atıf, değişiklik notu) geçerli kalır. RWKV-CUDA'da ise lisans dosyası yok; oradan kopyalama yapılamaz. |
| Entegre edilecek kerneller | Öncelik: `rwkv7_clampw` (forward+backward), state'li varyantı, `rwkv7_clampw_v3` (preload). Opsiyonel: N=128 preload varyantı. |
| Tahmini iş yükü | **M** (tek geliştirici, ~1–2 hafta; GPU'da sayısal doğrulama ve benchmark'a bağlı). |
| İlk 3 adım | 1) `bozkurt_cuda.h` ABI tasarımı + CPU referans test iskeleti, 2) `bozkurt_wkv7.cu` portu (BF16/FP32, N=64, fwd+bwd), 3) PyTorch/Rust bağlantıları ve doğruluk testleri. |

---

## 1. Kapsam

**Kapsam içi:** WKV-7 çekirdeği (forward, backward, state yönetimi) ve bunun
Bozkurt engine C ABI'sine, PyTorch binding'ine ve Rust FFI crate'ine bağlanması.

**Kapsam dışı (bu plan):** RWKV-7'nin model düzeyi füzyonları (tmix/cmix
kernelleri: `rwkv7_tmix_*`, `rwkv7_cmix_*`, `rwkv7_l2wrap_ce_*`), tam eğitim döngüsü,
RWKV-8, çoklu GPU / context parallelism.

---

## 2. Lisans analizi

### 2.1 Taraflar

| Taraf | Lisans | Kaynak |
|---|---|---|
| Bozkurt | MIT | `LICENSE` (Copyright 2026 Alican Öztürk ve Mehmet Arda Süzer) |
| RWKV-LM (upstream) | Apache-2.0 | `RWKV-LM/LICENSE` |
| RWKV-CUDA | **Lisans yok** | Klonda `LICENSE`/`NOTICE`/`COPYING` yok; README lisans belirtmiyor |

### 2.2 Hüküm: **Şartlı uygun**

Apache-2.0, MIT ile uyumludur: kod MIT lisanslı bir projeye dahil edilebilir,
proje bütünü MIT kalabilir; ancak **dahil edilen/türetilen dosyalar için
Apache-2.0 koşulları yerine getirilmelidir**. Apache-2.0 "aynı lisansla lisansla"
(copyleft) şartı koymaz; yükümlülükler bildirim ve atıf düzeyindedir.

RWKV-LM'de kök seviyesinde NOTICE dosyası **yok** (kontrol edildi), bu nedenle
Apache-2.0 §4(d) NOTICE aktarımı şu an için tetiklenmiyor. Yine de kendi
`THIRD_PARTY_NOTICES` metnimizi eklemek iyi uygulamadır.

### 2.3 Türetilmiş kernel için doğan yükümlülükler

1. **Lisans metni:** Alıcılara Apache-2.0 metninin bir kopyası verilmeli
   (§4(a)). Öneri: `third_party/rwkv/LICENSE-Apache-2.0` veya
   `THIRD_PARTY_NOTICES.md` içine tam metin.
2. **Değişiklik notu:** Değiştirilen her dosya "bu dosya değiştirildi" anlamına
   gelen belirgin bir not taşımalı (§4(b)). Örnek başlık:
   `// Derived from BlinkDL/RWKV-LM (Apache-2.0). Modified by the Bozkurt project.`
3. **Atıf koruma:** Kaynak formdaki telif/atıf bildirimleri korunmalı (§4(c)).
   Upstream kernel dosyalarında başlık yorumu yok denecek kadar az; bu yüzden
   atıfı biz açıkça eklemeliyiz (dosya başlığı + `THIRD_PARTY_NOTICES`).
4. **NOTICE:** Upstream'de NOTICE yok → zorunlu aktarım yok. İleride upstream
   NOTICE eklerse türev dağıtımda okunabilir kopyası bulunmalı (§4(d)).
5. **Lisans başlığı:** Türetilmiş dosyalarda Apache-2.0 başlığı korunmalı;
   proje bütünü MIT kalsa bile bu dosyalar Apache-2.0 kapsamında kalır.
   Kendi değişikliklerimiz için ek lisans şartları koyabiliriz (§4, son paragraf).
6. **Marka:** "RWKV" adı, onay/ortaklık ima edecek şekilde kullanılmamalı (§6).
   Dokümantasyonda yalnızca "kaynak: BlinkDL/RWKV-LM" gibi olgusal atıf uygun.
7. **Binary dağıtım:** `.pyd`/`.lib`/`.dll` dağıtımında da lisans metni ve atıf
   eşlik etmeli.
8. **Patent:** Apache-2.0 patent lisansı verir; ancak patent davası açılırsa bu
   lisans sona erer (§3). Bilgi amaçlı not.

### 2.4 RWKV-CUDA istisnası

RWKV-CUDA deposunda lisans dosyası **yok**. Varsayılan telif hukuku gereği "tüm
haklar saklıdır"; koddan kopyalama/türetme izni yoktur. Bu nedenle:

- `rwkv7_state_clampw.cu` ve `rwkv7_statepassing_clampw.cu` **doğrudan
  kopyalanmayacak**.
- State'li varyant, Apache-2.0 lisanslı `rwkv7_clampw.cu` tabanından kendi
  değişikliğimizle türetilecek (state giriş/çıkışı eklemek ~10 satırlık bir iş).
- Gerekirse yazardan (BlinkDL) açık izin alınması ayrı bir seçenek.

### 2.5 Önerilen lisans dosya düzeni

```
THIRD_PARTY_NOTICES.md            # RWKV-LM atfı + Apache-2.0 kısa özeti
third_party/rwkv/LICENSE-Apache-2.0
native/cuda/engine/src/bozkurt_wkv7.cu   # dosya başında Apache-2.0 türev notu
```

---

## 3. WKV-7 tanımı (matematik ve tensörler)

### 3.1 Özyineleme

Her (batch, head) için durum matrisi `S ∈ R^{N×N}` (fp32). Token `t` için
(kernel çağrısında `a`, `b` olarak geçen vektörlerle):

```
S_t = S_{t-1} · diag(w_t) + (S_{t-1} a_t) b_tᵀ + k_t v_tᵀ
y_t = S_t r_t
```

PyTorch referansı (`RWKV-v7/rwkv_v7_demo.py:183-190`) bunu şöyle yazar:

```python
state = state * w[:, t, :, None, :] + state @ aa @ bb + vv @ kk
out[:, t, :] = (state @ rr).view(B, H, N)
```

CUDA kernelindeki eşdeğeri (`rwkv7_clampw.cu:48-63`) işareti `a` içine katlar:

```cuda
sa += state[j] * a[j];                       // sa = S_{t-1} · a_t
s = s * w[j] + (sa * b[j] + k[j] * vi);      // S_t satırı
y += s * r[j];                              // y_t
```

- `w = exp(-0.6065306597 * sigmoid(w_raw))`, `W_SCALE = -exp(-0.5)`
  (`rwkv7_clampw.cu:16,42`) → `w ∈ [0.545, 1]`. Bu aralık backward'daki
  `1/w` ters özyinelemesini sayısal olarak güvenli kılar.
- Resmi numpy referansı: `RWKV-v7/rwkv_v7_numpy.py:39`
  (`S = S * w.mT - S @ kk * (kk*a).mT + v * k.mT; y = S @ r`).

### 3.2 Tensör boyutları (upstream ABI)

| Tensör | Şekil | Dtype | Rol |
|---|---|---|---|
| `r, w, k, v, a, b` | `[B, T, H, N]` | BF16 (veya FP32) | girdiler |
| `y` | `[B, T, H, N]` | BF16 (veya FP32) | çıktı |
| `sa` | `[B, T, H, N]` | FP32 | forward çıktısı; backward girdisi (`S_{t-1}·a_t`) |
| `s` (checkpoint) | `[B, H, T/CHUNK, N, N]` | FP32 | her chunk sonunda state |

`H = C/N` (C = embedding boyutu). `N` = `HEAD_SIZE` = 64 (varsayılan) veya 128.
Kernel başına thread sayısı `N`'dir; her thread state'in bir **satırını** tutar
(thread `i` → `S[i, :]`).

### 3.3 Inference state

- WKV state: `[B, H, N, N]` fp32 (upstream demoda `B=1`, `[H, N, N]`).
  `wkv7s.cu:16` her thread'i `state + h*N*N + i*N` adresine bağlar; `:62` `B==1`
  assert eder (yani upstream batch'i desteklemez; bizim implementasyon B>1
  desteklemeli).
- Model düzeyinde ayrıca `att_x_prev` ve `ffn_x_prev` vektör state'leri ve
  `v_first` vardır; bunlar WKV çekirdeğinin dışındadır.
- Örnek: `H=32, N=64` → katman başına `32*64*64*4 = 512 KiB`; 24 katmanda
  dizi başına 12 MiB, `B=8` için 96 MiB.

### 3.4 Bellek formülleri

```
s_ckpt   = B · H · (T/CHUNK) · N² · 4 bayt
sa       = B · T · H · N · 4 bayt
state    = B · H · N² · 4 bayt          (inference)
```

| Senaryo | B | T | H | N | CHUNK | s_ckpt | sa |
|---|---|---|---|---|---|---|---|
| Küçük test | 2 | 256 | 4 | 64 | 16 | 2 MiB | 0,5 MiB |
| Orta | 8 | 512 | 8 | 64 | 16 | 32 MiB | 8 MiB |
| 1,5B benzeri | 8 | 2048 | 32 | 64 | 16 | 512 MiB | 128 MiB |
| Inference (state) | 1 | – | 32 | 64 | – | – | 512 KiB/katman |

`CHUNK` büyütmek `s_ckpt`'i doğrusal küçültür (ör. 16 → 64: 4× az bellek), ama
backward'da chunk içi yeniden hesaplama artar. Bu denge **[plan]** olarak
ölçülecek.

---

## 4. Upstream kernel envanteri

### 4.1 WKV-7 çekirdekleri (RWKV-LM, Apache-2.0)

Yollar RWKV-LM köküne görelidir.

| # | Dosya | Satır | Entry point | F/B | Depolama dtype | N | CHUNK | State in/out | Not |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `RWKV-v7/train_temp/cuda/rwkv7_clampw.cu` + `.cpp` | 152 | `cuda_forward` / `cuda_backward` (torch op `rwkv7_clampw`) | F+B | BF16 (varsayılan), FP32 `-D_FP32_` ile | `_N_`=64 | `_CHUNK_LEN_`=16 | yok (sıfırdan); `s` + `sa` çıkış | `model.py`'nin varsayılan WKV op'u |
| 2 | `.../rwkv7_clampw_v3_for_h100.cu` (+ `_alt`) + `rwkv7_clampw_v3.cpp` | 199 | `cuda_forward_v3` / `cuda_backward_v3` (`rwkv7_clampw_v3`) | F+B | BF16/FP32 | 64 | 16 | yok; `s` + `sa` | shared-memory preload; H100'de ~%20 hızlı, bazı consumer GPU'larda da |
| 3 | `.../rwkv7_clampw128_v2.cu` + `.cpp` | 217 | `cuda_forward_128_v2` / backward (`rwkv7_clampw128_v2`) | F+B | BF16/FP32 | 128 (`static_assert`, `:16`) | 16 | yok; `s` + `sa` | N=128 için preload |
| 4 | `.../wkv7_cuda.cu` + `wkv7_op.cpp` | 119 | `cuda_forward` / `cuda_backward` (`wind_backstepping`) | F+B | BF16 | `_C_` | 16 | yok; `s` + `sa` | sadeleştirilmiş eğitim demosu; `z/dz` argümanları ölü |
| 5 | `.../wkv7_cuda_fp32.cu` + `wkv7_op_fp32.cpp` | 119 | aynı | F+B | FP32 | `_C_` | 16 | yok; `s` + `sa` | `rwkv7_train_simplified.py:38` bunu kullanıyor |
| 6 | `RWKV-v7/cuda/wkv7.cu` + `wkv7_op.cpp` | 55 | `cuda_forward` (`wkv7`) | F | FP16 (`at::Half`, `wkv7.cu:5`) | `_N_` | – | yok (state yerel, son state atılır) | demo; ATen bağımlı |
| 7 | `RWKV-v7/cuda/wkv7s.cu` + `wkv7s_op.cpp` | 64 | `cuda_forward` (`wkv7s`) | F | FP16 | `_N_` | – | `state` `[H,N,N]` fp32 giriş/çıkış | `rwkv_v7_demo_fast.py:61` kullanır; `B=1` |

Kernel ABI'leri (kısa):

```c++
// 1: clampw
void cuda_forward(int B,int T,int H, bf*r,bf*w,bf*k,bf*v,bf*a,bf*b,
                  bf*y, float*s, float*sa);
void cuda_backward(int B,int T,int H, bf*r,bf*w,bf*k,bf*v,bf*a,bf*b,bf*dy,
                   float*s, float*sa, bf*dr,bf*dw,bf*dk,bf*dv,bf*da,bf*db);
// 4/5: wkv7_cuda (z kullanılmıyor)
void cuda_forward(int B,int T,int H, bf*w,bf*q,bf*k,bf*v,bf*z,bf*a,
                  bf*y, float*s, float*sa);
```

### 4.2 RWKV-CUDA referansları (lisans yok → kopyalanmaz)

| # | Dosya | Satır | Entry point | F/B | Dtype | State | Not |
|---|---|---|---|---|---|---|---|
| 8 | `rwkv7_fast_fused/cuda/rwkv7_clampw.cu` + `.cpp` | 152 | #1 ile **birebir aynı** (SHA256 doğrulandı) | F+B | BF16/FP32 | yok | RWKV-LM kopyası zaten Apache-2.0 |
| 9 | `rwkv7_fast_fused/cuda/rwkv7_state_clampw.cu` + `.cpp` | 158 | `cuda_forward` / `cuda_backward` | F+B | BF16/FP32 | `s0` giriş, `ds0` çıkış | sadece davranış referansı olarak okunabilir |
| 10 | `rwkv7_fast_fused/cuda/rwkv7_statepassing_clampw.cu` + `.cpp` | 170 | `cuda_forward` / `cuda_backward` | F+B | BF16/FP32 | `s0`→`sT`; `dsT`→`ds0` | segment/context-parallel fikri |

### 4.3 Model çevresindeki diğer füzyonlar (kapsam dışı)

`train_temp/cuda/` altında ayrıca `rwkv7_cmix_bf16_v5`, `rwkv7_tmix_mix6_bf16_v5`,
`rwkv7_tmix_kk_pre_bf16_v5`, `rwkv7_tmix_lnx_rkvres_xg_bf16_v1`,
`rwkv7_tmix_a_gate_bf16`, `rwkv7_tmix_vres_gate_bf16_v3`,
`rwkv7_l2wrap_ce_bf16_v2`, `rwkv7_head_l2wrap_ce_bf16_v4` var. Bunlar WKV-7
çekirdeği değildir; ileride ayrı planlanır.

---

## 5. Chunked eğitim modu (upstream'de ne var?)

Bu klondaki upstream sürümünde "chunked" olan şey **matris-form chunk-paralel
hesap değil, state checkpointing**'dir:

- Forward token-sıralı tarar; her `CHUNK_LEN=16` token'da state `[N,N]` fp32
  olarak `s` dizisine yazılır (`rwkv7_clampw.cu:67-73`).
- Backward chunk sonundan geriye doğru gider; checkpoint'ten yüklediği state'i
  ters özyinelemeyle geri sarar:
  `S_{t-1} = (S_t - k_t v_tᵀ - b_t sa_tᵀ) · diag(1/w_t)`
  (`rwkv7_clampw.cu:111-136`). `1/w ≤ 1.83` olduğundan sayısal olarak kabul edilebilir.
- `T % CHUNK == 0` zorunludur (assert, `rwkv7_clampw.cu:174`).
- Gerçek paralelleştirme (segmentleri bağımsız çalıştırıp birleştirme) için
  upstream'de `(P, C)` özet formu var: `S_out = P ⊙ S_in + C` ve
  `P, C` chunk üzerinden birikimli (`run_rwkv7_context_parallelism.py:54-57`).
  Bu, state-passing ABI'sinin matematiksel temelidir; CUDA tarafında yalnızca
  lisanssız RWKV-CUDA'da (kernel #10) uygulanmıştır.

**Karar noktası:** v1'de token-sıralı tarama + checkpoint yeterli. Gerçek
chunk-paralel matmul formu (T'nin uzun olduğu eğitimde hız için) ayrı ve daha
büyük bir iş (**L**); bu planın dışında, ama ABI buna kapalı değil.

---

## 6. Bozkurt engine ABI eşlemesi

### 6.1 Mevcut kalıp (SwiGLU nasıl bağlanıyor)

1. `include/bozkurt_cuda.h`: C ABI bildirimi (`bozkurt_swiglu_forward/backward`,
   `bozkurt_ctx`, `bozkurt_dtype`, `bozkurt_status`).
2. `src/bozkurt_swiglu.cu`: saf CUDA, `extern "C"` gövde; dtype `switch` +
   templated launcher; `stream = ctx ? ctx->stream : nullptr`; hata
   `cudaGetLastError()` → `bozkurt_status`.
3. `build.ps1:101` `$cuSources` listesi; `bench.py:24-29` `sources` listesi.
4. `bindings/bozkurt_cuda_ext.cpp`: `torch::Tensor` doğrulama,
   `c10::cuda::CUDAGuard`, `make_ctx()` (mevcut stream), `check_status`,
   `C10_CUDA_KERNEL_LAUNCH_CHECK`, `m.def(...)`.
5. `rust/src/lib.rs`: elle `extern "C"` bildirimi + ince güvenli sarmalayıcı;
   `rust/build.rs` statik kütüphaneyi bağlar.

WKV-7 de aynı zinciri izleyecek.

### 6.2 Önerilen C ABI (yeni bildirimler)

`bozkurt_cuda.h` kuralları korunur: saf C, yalnız `cuda_runtime.h` + standart
başlıklar, her entry point `bozkurt_status` döner, stream/workspace açık.

```c
// WKV-7 (RWKV-7). r,w,k,v,a,b,y: [B,T,H,N] contiguous, `dtype`.
// sa: [B,T,H,N] fp32 (forward çıktısı, backward girdisi).
// s_ckpt: [B,H,T/chunk_len,N,N] fp32 (chunk sonu state kayıtları).
BOZKURT_CUDA_API bozkurt_status bozkurt_wkv7_forward(
    const bozkurt_ctx* ctx,
    const void* r, const void* w, const void* k, const void* v,
    const void* a, const void* b,
    void* y, void* sa, void* s_ckpt,
    int64_t B, int64_t T, int64_t H, int64_t N, int64_t chunk_len,
    bozkurt_dtype dtype);

BOZKURT_CUDA_API bozkurt_status bozkurt_wkv7_backward(
    const bozkurt_ctx* ctx,
    const void* r, const void* w, const void* k, const void* v,
    const void* a, const void* b, const void* dy,
    const void* sa, const void* s_ckpt,
    void* dr, void* dw, void* dk, void* dv, void* da, void* db,
    int64_t B, int64_t T, int64_t H, int64_t N, int64_t chunk_len,
    bozkurt_dtype dtype);

// State taşımalı (inference ve segment eğitimi).
// s_in/s_out/s_ckpt/sa NULL olabilir; s_in NULL ise state sıfırdan başlar.
BOZKURT_CUDA_API bozkurt_status bozkurt_wkv7_forward_state(
    const bozkurt_ctx* ctx,
    const void* r, const void* w, const void* k, const void* v,
    const void* a, const void* b,
    void* y,
    const float* s_in, float* s_out,
    void* sa, void* s_ckpt,
    int64_t B, int64_t T, int64_t H, int64_t N, int64_t chunk_len,
    bozkurt_dtype dtype);

BOZKURT_CUDA_API bozkurt_status bozkurt_wkv7_backward_state(
    const bozkurt_ctx* ctx,
    const void* r, const void* w, const void* k, const void* v,
    const void* a, const void* b, const void* dy,
    const void* sa, const void* s_ckpt,
    const float* ds_out, float* ds_in,
    void* dr, void* dw, void* dk, void* dv, void* da, void* db,
    int64_t B, int64_t T, int64_t H, int64_t N, int64_t chunk_len,
    bozkurt_dtype dtype);

// Boyut yardımcıları (workspace / state planlaması için).
BOZKURT_CUDA_API size_t bozkurt_wkv7_state_bytes(int64_t B, int64_t H, int64_t N);
BOZKURT_CUDA_API size_t bozkurt_wkv7_workspace_bytes(
    int64_t B, int64_t T, int64_t H, int64_t N, int64_t chunk_len);
```

**Doğrulama kuralları** (hepsi `BOZKURT_ERR_INVALID_ARG` / `..._UNSUPPORTED_DTYPE`):

- `B,T,H,N > 0`; `N ∈ {64, 128}` (v1: 64); `chunk_len > 0`.
- `s_ckpt != NULL` ise `T % chunk_len == 0`; backward için `s_ckpt` ve `sa` zorunlu.
- `N % 4 == 0` ve `s_ckpt` 16-byte hizalı (backward `float4` okur, `rwkv7_clampw.cu:111`).
- `B*T*H*N` int64 taşması kontrolü (SwiGLU'daki `validate_shape` kalıbı).
- Null pointer kontrolü; dtype `FP32/FP16/BF16` (FP16 v1'de `UNSUPPORTED_DTYPE`
  dönebilir, bkz. §7).

**Stream/workspace kullanımı:**

- Tüm kernel launch'ları `ctx->stream` üzerinde (NULL → legacy default stream);
  çekirdek içinde senkronizasyon yok. SwiGLU ile aynı.
- v1'de workspace **gerekmez**: `s_ckpt` ve `sa` autograd grafiğine bağlı
  aktivasyonlardır, çağıran (PyTorch binding / Rust eğitim döngüsü) ayırır.
- Inference state kalıcıdır, scratch değildir → workspace'e konmaz; çağıran
  tensor'de tutulur.
- İleride preload/transpoze veya `(P,C)` merge varyantı için `ctx->workspace`
  scratch olarak kullanılabilir; `bozkurt_wkv7_workspace_bytes` bunun için.

### 6.3 PyTorch binding (`bindings/bozkurt_cuda_ext.cpp`)

- `wkv7_forward(r,w,k,v,a,b) -> (y, sa, s_ckpt)`; `wkv7_backward(dy, r,w,k,v,a,b, sa, s_ckpt) -> (dr,...,db)`;
  `wkv7_forward_state(r,...,b, s_in) -> (y, s_out)`.
- SwiGLU'daki gibi: `check_tensor` (cuda + contiguous), dtype eşliği,
  `CUDAGuard`, `make_ctx()`, `check_status`, `C10_CUDA_KERNEL_LAUNCH_CHECK`.
- `sa`/`s_ckpt` `torch::empty` ile ayrılır; şekiller §3.2'deki gibi.

### 6.4 Rust FFI (`native/cuda/engine/rust/src/lib.rs`)

- `extern "C"` bloğuna `bozkurt_wkv7_*` bildirimleri (`*const c_void`, `*mut c_void`, `i64`, `BkDtype`).
- Güvenli sarmalayıcılar: `wkv7_state_bytes`, `wkv7_workspace_bytes`, ve
  `BkWorkspace::reserve` ile isteğe bağlı scratch.
- `build.rs` değişmez (statik `bozkurt_cuda` kütüphanesi aynı).

### 6.5 Derleme entegrasyonu

- `build.ps1:101`: `$cuSources` listesine `bozkurt_wkv7.cu` eklenir.
- `bench.py`: `sources` listesine `src/bozkurt_wkv7.cu` eklenir.
- `README.md`: layout ve API özeti güncellenir.

---

## 7. Dtype matrisi

| Yol | BF16 | FP16 | FP32 | Açıklama |
|---|---|---|---|---|
| `rwkv7_clampw` (#1) | ✅ varsayılan | ❌ | ✅ `-D_FP32_` | depolama dtype; hesap her zaman fp32 |
| `rwkv7_clampw_v3` (#2) | ✅ | ❌ | ✅ | aynı |
| `rwkv7_clampw128_v2` (#3) | ✅ | ❌ | ✅ | N=128 |
| `wkv7_cuda.cu` (#4) | ✅ | ❌ | ❌ | |
| `wkv7_cuda_fp32.cu` (#5) | ❌ | ❌ | ✅ | |
| `wkv7.cu` / `wkv7s.cu` (#6/#7) | ❌ | ✅ (`at::Half`) | ❌ | state fp32; `bf16` takma adı yanıltıcı (`wkv7.cu:5`) |
| **Bozkurt hedefi** `bozkurt_wkv7_*` | ✅ P0 | ➕ P1 | ✅ P0 | state/sa her zaman fp32 |

**Değerlendirme:**

- Upstream gerçekten BF16 ve FP32 destekliyor; FP16 yalnızca eski inference demo'larında
  (`at::Half`) var, eğitim yolunda yok.
- Bozkurt ABI'si üç dtype'ı da ilan eder. FP16 eklemek küçük bir iş: SwiGLU'daki
  `VecTraits<__half>` kalıbı gibi `to_float/from_float` köprüleri + dtype switch.
  v1'de FP16 `BOZKURT_ERR_UNSUPPORTED_DTYPE` dönebilir; P1'de eklenir.
- State, `sa` ve checkpoint her durumda fp32'dir (upstream ile aynı).

---

## 8. Test ve benchmark planı **[plan]**

Bu turda hiçbir şey çalıştırılmadı. Aşağıdakiler GPU serbest kaldığında uygulanacak.

### 8.1 Doğruluk: forward (CPU referans)

- Referans: `rwkv_v7_demo.py:183-190` formülünün saf PyTorch (fp64 ve fp32) kopyası;
  ayrıca `rwkv_v7_numpy.py` ile çapraz kontrol.
- Girdi: rastgele `r,w,k,v,a,b [B,T,H,N]`, `B=2, T=64, H=2, N=64`, `CHUNK=16`.
- Karşılaştır: `y`, `sa` ve `s_ckpt` (her chunk sonu state).
- Tolerans önerisi: FP32 için `max|err| < 1e-5` (fast-math etkisiyle `1e-4`'e
  gevşetilebilir); BF16 depolama için göreli `~1e-2`.

### 8.2 Doğruluk: backward

- Referans: aynı PyTorch döngüsü, autograd açık, fp32/fp64 → `dr,dw,dk,dv,da,db`.
- Küçük boyutta (`B=1,T=16,H=1,N=64`) referansın kendisi `torch.autograd.gradcheck`
  ile doğrulanır (double).
- CUDA çıktısı analitik referansla karşılaştırılır.
- Tolerans: FP32 `~1e-3` göreli, BF16 `~2e-2` göreli.

### 8.3 State passing / segment testi

- Forward: tek seferlik `(s0=0)` çalıştırma vs iki segment
  (`seg1: s0=0 → sT1`; `seg2: s0=sT1 → sT2`). `y` ve `sT2` aynı olmalı.
- Backward: tam geri yayılım vs segment zinciri (`dsT` → `ds0` → ...). Gradyanlar
  toplamı eşleşmeli.
- 4 segmentli varyant ve `B>1` ile tekrar.
- `(P,C)` merge formülü (`run_rwkv7_context_parallelism.py:54-57`) ayrıca saf
  PyTorch'ta doğrulanır; CUDA'da uygulanması bu planın dışında.

### 8.4 Inference state yönetimi

- Token-token (`T=1` döngü) vs toplu (`T=128`) ilerleme: son state ve tüm `y` çıktıları eşleşmeli.
- State init (sıfır), kopyalama, sıfırlama; `B>1` için state adresleme doğruluğu
  (upstream `wkv7s` batch'i desteklemez, bu bir regresyon testi olur).
- Uzun bağlam: 4×512 token'lık parçalar hâlinde state taşıma vs 2048 token tek seferde
  (y ve son state tolerans içinde).

### 8.5 Chunk uzunluğu değişmezliği

- Aynı girdiyle `chunk_len ∈ {16, 32, 64}` (T bölünebilir): `y` ve gradyanlar aynı;
  `s_ckpt` boyutu farklı; bellek ölçümü.

### 8.6 SM86 benchmark (GPU serbest kaldığında)

Config'ler (`B,T,H,N`):

| Config | B | T | H | N | Amaç |
|---|---|---|---|---|---|
| küçük | 2 | 256 | 4 | 64 | hızlı regresyon |
| orta | 8 | 512 | 8 | 64 | tipik eğitim |
| büyük | 8 | 2048 | 32 | 64 | 1,5B benzeri |
| N=128 | 4 | 512 | 16 | 128 | clampw128 yolu (varsa) |

- Ölçüm: `bench.py`'deki `bench_events` kalıbı (50 warmup + 200 iter, CUDA event).
- Metrikler: fwd ms, bwd ms, fwd+bwd ms, token/s, tepe VRAM, `s_ckpt`/`sa` boyutu.
- Karşılaştırma: PyTorch referans döngüsü (bilgi amaçlı) ve mümkünse upstream
  `rwkv7_clampw` kernel'inin aynı GPU'daki derlemesi. Upstream derlemesi ayrı bir
  tur ister.
- Ek: `nvcc -Xptxas -v` ile register/spill raporu (derleme turunda), occupancy
  hesabı.

### 8.7 Bellek / hata testleri

- `bozkurt_wkv7_workspace_bytes` formülünün gerçek ayırma ile uyumu.
- Kasıtlı küçük buffer → `BOZKURT_ERR_INVALID_ARG`; yetersiz VRAM senaryosu →
  `BOZKURT_ERR_NO_MEMORY`.
- `ctx = NULL` (default stream) ve açık stream ile aynı sonuç.

---

## 9. Uygulama adımları ve maliyet

| Adım | İş | Dosyalar | Maliyet |
|---|---|---|---|
| A1 | ABI tasarımı, dtype/state/workspace yardımcıları | `include/bozkurt_cuda.h` | **S** (0,5–1 gün) |
| A2 | `bozkurt_wkv7.cu`: temel forward+backward (BF16/FP32, N=64, runtime chunk) | `src/bozkurt_wkv7.cu`, `build.ps1`, `bench.py` | **M** (2–4 gün) |
| A3 | CPU referans + doğruluk testleri (§8.1–8.2) | `bench.py` veya `tests/test_wkv7.py` | **M** (1–2 gün) |
| A4 | State'li forward/backward (`s_in/s_out`, `ds_out/ds_in`) | `bozkurt_wkv7.cu`, ABI | **S** (1 gün) |
| A5 | Preload varyantı (`clampw_v3`) ve/veya N=128 | aynı | **M** (1–2 gün) |
| A6 | FP16 desteği | aynı | **S** (0,5 gün) |
| A7 | PyTorch binding + Rust FFI | `bindings/bozkurt_cuda_ext.cpp`, `rust/src/lib.rs` | **S** (1 gün) |
| A8 | SM86 benchmark + bellek profili (§8.6) | `bench.py` | **M** (1 gün + GPU) |
| A9 | Lisans/atıf dosyaları | `THIRD_PARTY_NOTICES.md`, `third_party/` | **S** (0,5 gün) |

Toplam: **M** (~8–13 gün). Kritik yol A1 → A2 → A3; A4/A7 paralel ilerleyebilir.
S/M/L ölçeği: S ≤ 1 gün, M 1–4 gün, L > 1 hafta.

**İlk üç adım:** A1, A2, A3.

---

## 10. Riskler

| # | Risk | Etki | Olasılık | Azaltma |
|---|---|---|---|---|
| R1 | Performans: 64 thread/blok, 2 blok/SM → çok düşük occupancy; token-sıralı bağımlılık | Yüksek | Yüksek | Önce doğruluk; sonra preload (v3), CHUNK büyütme, N=128; gerçek ihtiyaçta matris-form (L) |
| R2 | Backward'da register baskısı: `stateT/dstate/dstateT` = 3×N float/thread → local memory spill | Orta | Orta-Yüksek | `-Xptxas -v` ile ölç; tiling veya preload; gerekirse state'i shared'a taşımak |
| R3 | Bellek: `s_ckpt` T/CHUNK ile lineer; büyük modelde yüzlerce MB–GB | Orta | Orta | CHUNK büyütme, katman bazlı yeniden kullanım, checkpoint stratejisi |
| R4 | Sayısal: ters özyineleme + fast-math + BF16 depolama | Orta | Orta | `w ∈ [0.545,1]` sınırı iyi; toleranslı testler; FP32 referans |
| R5 | Lisans: Apache-2.0 yükümlülükleri gözden kaçması; RWKV-CUDA'dan kopyalama | Yüksek | Düşük-Orta | A9 adımı; dosya başlıkları; yalnızca RWKV-LM kaynak |
| R6 | `_N_`/`_CHUNK_LEN_` derleme zamanı sabitleri; her N için template şişmesi | Düşük | Orta | `N ∈ {64,128}` switch; chunk runtime |
| R7 | ATen bağımlılıklı demo kernelleri (#6/#7) doğrudan alınamaz | Düşük | Yüksek | Pure CUDA yeniden yazım (zaten plan bu) |
| R8 | `T % chunk_len != 0` ve hizalama hataları | Düşük | Orta | ABI doğrulaması (§6.2), padding yönergesi |

---

## 11. Açık sorular / karar noktaları

1. CHUNK varsayılanı: 16 mı, 64 mü? (bellek ↔ yeniden hesaplama) → A3/A8 ölçümü.
2. N=128 desteği v1'de gerekli mi? (upstream'de ayrı kernel) → model konfigürasyonuna bağlı.
3. `sa` backward'da yeniden hesaplanıp bellekten tasarruf edilmeli mi? (upstream kaydediyor)
4. Preload varyantı (v3) v1'e alınmalı mı, yoksa temel kernel yeterli mi?
5. FP16 P1'de mi? (SwiGLU zaten üç dtype'ı destekliyor)
6. Lisans notları için `third_party/` dizini mi, `THIRD_PARTY_NOTICES.md` mi?

---

## 12. Kaynak listesi

- RWKV-LM: `README.md`, `LICENSE`, `RWKV-v7/README.md`, `RWKV-v7/train_temp/README.md`,
  `RWKV-v7/train_temp/src/model.py`, `RWKV-v7/train_temp/cuda/*`,
  `RWKV-v7/cuda/*`, `RWKV-v7/rwkv_v7_numpy.py`, `RWKV-v7/rwkv_v7_demo.py`,
  `RWKV-v7/rwkv_v7_demo_rnn.py`, `RWKV-v7/rwkv_v7_demo_fast.py`,
  `RWKV-v7/run_rwkv7_context_parallelism.py`
- RWKV-CUDA: `rwkv7_fast_fused/cuda/*` (yalnızca davranış referansı; lisans yok)
- Bozkurt: `LICENSE`, `native/cuda/engine/include/bozkurt_cuda.h`,
  `native/cuda/engine/src/*`, `native/cuda/engine/bindings/*`,
  `native/cuda/engine/rust/*`, `native/cuda/engine/README.md`,
  `native/cuda/engine/build.ps1`, `native/cuda/engine/bench.py`

## 13. Uygulama durumu ve ptxas kaynak profili (SM86)

**Durum:** A1-A3 uygulandi (commit `db3d764`): 4 ABI entry point, `rwkv7_clampw`
fwd+bwd portu (N=64/128, fp32/fp16/bf16 depolama), state'li varyant, PyTorch
binding + Rust FFI, saf PyTorch referansi ve 12 CPU testi (1 GPU testi kapali).
GPU sayisal dogrulamasi ve benchmark henuz yapilmadi.

**ptxas kaynak profili** (`nvcc -Xptxas -v`, yalniz sm_86 hedefi, CPU'da derleme;
GPU'da hicbir kernel calistirilmadi):

| kernel | register | smem | spill store / load |
|---|---:|---:|---:|
| fwd N=64 fp32 | 128 | 1.280 B | 0 / 0 |
| fwd N=64 bf16/fp16 | 137 | 1.280 B | 0 / 0 |
| fwd N=128 fp32 | 197 | 2.560 B | 0 / 0 |
| fwd N=128 bf16/fp16 | 200-202 | 2.560 B | 0 / 0 |
| bwd N=64 fp32 | 255 | 2.304 B | 892 / 540 B |
| bwd N=64 bf16/fp16 | 255 | 2.304 B | 844 / 548 B |
| bwd N=128 fp32 | 255 | 4.608 B | 4.640 / 3.708 B |
| bwd N=128 bf16/fp16 | 255 | 4.608 B | 4.644 / 3.720 B |

**Yorum:** ileri yollar temiz (spill yok). Geri yollar register ust sinirinda (255)
ve N=128'de ~4,6 KB spill ile belirgin bicimde bellek-bagimli olabilir - bu, planin
R1-R2 riskini dogrular. Gercek etki SM86'da olculmeli. Azaltma secenekleri (henuz
uygulanmadi): geri yolu alt-kernel'lere bolmek (dq/dk/dv/dw/da/dg ayri),
`S^T`'yi shared memory'de tutmak, `__launch_bounds__` ile register sinirini
dusurmek. N=64 egitim yolu oncelikli oldugu icin once N=64 bwd profili ele alinmali.
