# Triton bagimliligini asma arastirmasi (Gated DeltaNet / Mamba-2)

Tarih: 2026-12-20. Ortam: Windows 11, RTX 3060 SM86, torch 2.11.0+cu128,
Triton yok, WSL2 var, CUDA 13.2 + MSVC 14.51.

Proje baglami: `docs/research/literature/2026-12-15-sweep.md` (satir 24-29) SSM
hibritlerinde kazanci ancak >=4K (pratikte >=8K) baglamda bekliyor.

## Ozet tablo

| Secenek | Calisir mi | Kanit | Maliyet | Oneri |
|---|---|---|---|---|
| triton-windows | FLA: evet (surtunmeli); mamba-ssm: hayir | triton-windows README (SM86 "Yes"); FLA env.py Windows uyarisi + PR #757; AVA gist (FLA 0.4.2 + triton-windows 3.6.0.post26, sm86) | ~0,5-1 gun + bakim | Ikincil (yalniz FLA) |
| WSL2 (Ubuntu) | Evet, ikisi de | mamba README "Linux"; FLA Linux'ta SM86 destekli | 1-2 gun kurulum; GPU %1-3 yavas | **Birincil** |
| Native CUDA portu | SM86'da egitim (fwd+bwd) icin hazir acik kaynak yok | asagidaki tablo | aylar | **Ertele** |
| Simdilik erteleme | - | 2K baglamda SSM kazanci beklenmiyor | 0 | Su anki varsayilan |

## triton-windows durumu

- `triton-lang/triton-windows` (MIT). PyPI'da; son surum 3.9.0.post30 (Eki 2026).
- torch 2.11 -> Triton 3.6 uyumu garanti (bu kurulumda 3.6.0.post26).
- SM86 (RTX 30xx) README donanim tablosunda destekli; bf16 evet, fp8 hayir.
- FLA pratikte calisir: FLA `utils/env.py` Windows uyarisi PR #757 ile
  triton-windows'u taniyor; AVA gist'i RTX A2000 (sm86) + FLA 0.4.2 egitim
  kosusu gosteriyor. Ekstra: `causal-conv1d` icin sdbds fork'u, `CC=cl.exe`.
- mamba-ssm Windows'ta resmi degil: README "Linux", issue #662 WSL'e yonlendiriyor,
  Mamba-2 SSD tamamen Triton; Windows fork'u (mamba-on-clunkers) yalniz Mamba-1.

## WSL2 yolu

- fla ve mamba-ssm icin resmi Linux yolu; RTX 3060 + WSL2 + CUDA kanitlanmis.
- Compute kaybi %1-3; kernel launch/sync gecikmesi native Ubuntu'dan yuksek
  (kucuk modelde hissedilir). Veri/repo ext4'te tutulmali (/mnt/d yavas).
- WSL icinde ayri gcc + nvcc gerekir; Windows'taki CUDA/MSVC kullanilmaz.

## Native CUDA portu - mevcut acik kaynaklar

Gated DeltaNet (chunkwise):

| Repo | Lisans | SM86 | Chunkwise | Not |
|---|---|---|---|---|
| llama.cpp `ggml-cuda/gated_delta_net.cu` | MIT | Evet | Evet | Yalniz inference (backward yok) |
| kingsleykimm/h100_gdn_cuda | MIT | Hayir (SM90) | Evet (fwd) | Chunkwise yapi referansi |
| InMecha/fla-volta | AGPL-3.0 | Hayir (SM70) | Hayir | Inference monkey-patch |
| NVlabs/GatedDeltaNet | NC (NVIDIA) | PyTorch | FLA'yi cagirir | CUDA portu degil; ticari kullanim yasak |
| inclusionAI/cuLA | Apache-2.0 | Hayir (SM90/100) | KDA (GDN roadmap) | CuTe DSL |
| NVIDIA/TileGym | MIT | Garanti yok (Blackwell/A100) | Mamba-2 SSD fwd+bwd | Linux odakli |
| cuDNN Linear Attention | Tescilli | Hayir (Hopper/Blackwell) | Evet | Kapali kaynak |

Mamba-2 / Mamba-1:

| Repo | Lisans | SM86 | Not |
|---|---|---|---|
| state-spaces/mamba `selective_scan` | Apache-2.0 | Evet (sm80 cubin) | Tek gercek fwd+bwd egitim kernel'i ama Mamba-1 |
| ThunderKittens mamba2 | Apache-2.0 | Hayir (H100) | SSD fwd, Hopper odakli |
| flashinfer SSD | Apache-2.0 | Hayir (SM100+) | CuTe DSL, tcgen05 gerekir |
| quack | Apache-2.0 | Hayir (H100/B200/50xx) | SSD yok |
| silvermpx/mamba-rs | ? | GPU'ya bagli | Rust/NVRTC; PyTorch entegrasyonu yok |

Sonuc: SM86'da chunkwise GDN veya Mamba-2 SSD icin egitim (fwd+bwd) yapan
acik kaynak CUDA implementasyonu yok.

## CUTLASS/CuTe ile yazma maliyeti

| Is | Sure (kidemli kernel muh., dogrulama+autotune dahil) |
|---|---|
| Mamba-2 SSD chunkwise fwd+bwd | 4-8 hafta |
| GDN chunkwise fwd+bwd (WY, gate, intra, state, bwd recompute) | 6-10 hafta |
| Test/parite/autotune/bakim payi | +%30-50 |
| CUTLASS/CuTe deneyimi yoksa carpan | 2-3x |

## Oneri: buyuk porta girmeden once gereken kanit

1. Mimari kanit: >=8K baglamda hibrit SSM'nin ayni butcede anlamli kayip kazanimi.
2. Profil kaniti: Triton GDN/SSD kernel'lerinin egitim adim suresinin >=%30-40'i.
3. Tekrar kullanim: kernel'in birkac egitim kosusunda kullanilacagi kesinlesmesi.
4. Parite plani: PyTorch referansina karsi fwd loss + gradyan normu eslesmesi.
5. Triton yollarının olcmus yetersizligi (WSL2/triton-windows somut engeli belgelendirmeli).

Bu 5 kanit saglanmadan native port, RTX 3060 + 50M olceginde yuksek riskli,
dusuk getirili bir yatirim olur. Ilk adim: WSL2'de FLA/Mamba-2 smoke test.
