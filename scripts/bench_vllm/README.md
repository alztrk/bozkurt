# Bozkurt vLLM benchmark sistemi

Bozkurt checkpoint'lerini vLLM uzerinden OpenAI-uyumlu API ile servis edip
dil modelleme, gramer, bilgi, matematik, mantik, kod, uretim kalitesi, baglam
kullanimi ve talimat/bicim takibi kategorilerinde **deterministik ve kural
tabanli** olarak puanlayan benchmark.

Yargic (judge) LLM **kullanilmaz**: 50M'lik bir base modelin uretimi gurultulu,
bir yargic modelin karari ise deterministik degildir ve her kosuda degisir.
Tum puanlar kural tabanli metriklerden gelir: BPB/NLL, cift tercihi, beklenen
cevap anahtari eslesmesi, tekrar oranlari, baglam erisim kontrolu ve format
uyumu.

## Dosya haritasi

| Dosya | Gorev |
|---|---|
| `hf_model/modeling_bozkurt.py` | Bozkurt HF modeli (`BozkurtConfig`, `BozkurtModel`, `BozkurtForCausalLM`); vLLM Transformers backend'inin yukledigi ozel mimari |
| `prepare_model.py` | Checkpoint safetensors'unu HF/Llama adlariyla model dizinine cevirir (agirliklar degismez) |
| `verify_equivalence.py` | Orijinal Bozkurt modeli ile HF model dizinini sayisal karsilastirir |
| `serve.sh` / `stop.sh` | Tek GPU kuraliyla vLLM sunucusunu baslatir/durdurur (PID dosyasi) |
| `bench_tasks.py` | Tum gorev setleri (sabit veri) |
| `run_bench.py` | vLLM istemcisi + puanlama + JSON/markdown rapor |
| `../../runs/bench_vllm/bench-50m/` | Ornek sonuc dosyalari (JSON + ozet) |

## 1. Ortam

vLLM yalnizca Linux'ta calisir; WSL2 Ubuntu kullanilir. Ana `.venv`'e
**dokunulmaz**; ayri bir WSL venv kurulur:

```bash
uv venv ~/venvs/vllm --python 3.12     # WSL'deki sistem Python'u fazla yeni olabilir
export UV_HTTP_TIMEOUT=900            # buyuk tekerlek indirmeleri icin
uv pip install --python ~/venvs/vllm/bin/python vllm
~/venvs/vllm/bin/vllm --version       # ornek: 0.35.0
```

Kurulum bu calismada su surumlerle dogrulandi: vLLM 0.35.0, torch 2.14.0+cu130,
transformers 5.25.1, Python 3.12. RTX 3060 (12 GB, sm_86) `nvidia-smi` ve
`torch.cuda.is_available()` ile goruldu. `nvcc`/FlashInfer yoksa vLLM Triton
attention'a duser; bu benchmark icin sorun degil.

## 2. Model hazirlama

Checkpoint (torch) once safetensors'a, sonra HF model dizinine cevrilir:

```bash
# Windows ana venv'inde (agirliklari okur, egitim ortamina dokunmaz):
python scripts/colab_train/export_inference.py <ckpt>.pt --out checkpoints/bench_vllm/bozkurt-50m/model.safetensors

# WSL vLLM venv'inde:
cd /mnt/d/projects/bozkurt
python scripts/bench_vllm/prepare_model.py \
    --checkpoint checkpoints/bench_vllm/bozkurt-50m/model.safetensors \
    --out checkpoints/bench_vllm/bozkurt-50m-hf
```

`prepare_model.py` yalnizca **ad eslemesi** yapar (agirlik degistirmez):
`token_embedding` -> `model.embed_tokens`, fused `qkv_proj` -> `q/k/v_proj`,
`gate_up_proj` -> `gate/up_proj`, `blocks.N` -> `model.layers.N`. Mimari
Llama-esdeger olmaktan cikarsa (GQA, pencere, latent KV, SGF, qk-norm, ternary,
loop, MTP, kismi RoPE...) donusturucu acikca hata verir.

Esdegerlik dogrulamasi (CPU'da, GPU'ya dokunmadan):

```bash
PYTHONPATH=src python scripts/bench_vllm/verify_equivalence.py \
    --checkpoint /mnt/c/Users/agnes/AppData/Local/Temp/opencode/remote_ckpt/mirror/50m_pretrain-step061035.pt \
    --hf-dir checkpoints/bench_vllm/bozkurt-50m-hf
# -> max|fark| 0.000e+00, SONUC: ESDEGER
```

## 3. Servis

Sozluk ozel bir byte-level BPE'dir (HF formati degil), bu yuzden vLLM'e
tokenizer olarak verilemez. Sunucu `--skip-tokenizer-init` ile acilir; istemci
metni `bozkurt.dataset.Vocab` ile tokenize edip **token id listesi** olarak
gonderir ve yanit token id'lerini ayni sozlukle cozer.

```bash
scripts/bench_vllm/serve.sh     # tek servis kontrolu + /health bekleme
scripts/bench_vllm/stop.sh      # yalnizca kendi PID'sine SIGTERM
```

`serve.sh` ozunde su komutu calistirir:

```bash
vllm serve checkpoints/bench_vllm/bozkurt-50m-hf \
    --trust-remote-code --skip-tokenizer-init \
    --max-model-len 2048 --dtype float32 \
    --no-enable-prefix-caching \
    --gpu-memory-utilization 0.30 \   # GPU_MEM_UTIL ortam degiskeniyle degisir
    --served-model-name bozkurt-50m --port 8000
```

Model kaydi: `config.json` icinde `architectures: ["BozkurtForCausalLM"]`,
`model_type: "bozkurt"` ve `auto_map` (AutoConfig/AutoModel/AutoModelForCausalLM)
vardir. vLLM mimariyi kayitli bulamayinca `trust_remote_code` ile `auto_map`'ten
HF sinifini yukler ve **Transformers modeling backend**'ine (`TransformersForCausalLM`)
yollar; bu backend Bozkurt'un lineer/norm/attention modullerini vLLM
cekirdekleriyle degistirir. `BozkurtModel(LlamaModel)` yalnizca gomme ciktisini
`sqrt(d_model)` ile olcekler (Bozkurt'a ozgu tek fark); agirliklar tied
embedding olarak orijinaldir.

## 4. Benchmark kosumu

Sunucu ayaktayken, WSL icinde:

```bash
source ~/venvs/vllm/bin/activate
python scripts/bench_vllm/run_bench.py \
    --base-url http://localhost:8000 --model bozkurt-50m \
    --out runs/bench_vllm/bench-50m
# istege bagli: --only grammar context
# istege bagli: --vocab data/v6_tokenizer/final_bpe_16k.vocab
```

Cikti: `bench-50m.json` (tum metrikler + gorev ayrintilari) ve
`bench-50m.md` (insan-okur ozet). Toplam kosu ~5 sn surer.

Istemci neden WSL icinde: bu kurulumda Windows'tan `localhost:8000`'e erisim
yoktu; WSL icinden erisim sorunsuz.

## 5. Puanlama

Her kategori 0-100 arasi bir puandir; toplam, agirlikli ortalamadir.

| Kategori | Agirlik | Sans seviyesi | Metrik |
|---|---:|---:|---|
| `language_modeling` | 20 | 0 (8 bit/bayt) | TR/EN bits-per-byte |
| `grammar` | 15 | %50 | dogru/bozuk ciftte NLL tercihi (token basina) |
| `knowledge` | 15 | %25 | 4 secenekli MC dogruluk |
| `math` | 10 | %25 | 4 secenekli MC dogruluk |
| `logic` | 10 | %25 | 4 secenekli MC dogruluk |
| `code` | 10 | %25 | beklenen devam vs celikticiler (MC) + ilk-token isabeti |
| `generation` | 10 | - | distinct-1/2, repeat-4 |
| `context` | 5 | %25 | iğne testi: kisa (~128) vs uzun (~1400) baglam, 3 konum |
| `instruction_format` | 5 | gorev bazli | bicim regex'i (sozlukten hesaplanan sans) |

Ayrintilar:

- **Gorev sayilari**: bilgi 80 (TR 40 + EN 40), matematik 60, mantik 45, kod 30,
  talimat 16, uretim 20, BPB 5 TR + 5 EN metin.
- **Konum yanliligi**: Her MC maddesinde dogru yanitin konumu rotasyonla
  degisir (bilgi/matematik/mantik maddeleri sirasiyla; kod ve baglam
  kategorilerinde de). Model "hep ilk secenegi sec" ile puan kazanamaz.
  `bench_tasks.validate()` gorev setlerini denetler (yinelenen id/secenek,
  aralik disi cevap, gecersiz regex) ve `run_bench.py` baslangicta cagirir.
- **Dil modelleme**: Her metin `[BOS] + tokenlar` olarak gonderilir; ilk konum
  disindaki tokenlarin `prompt_logprobs` degerlerinden toplam NLL alinir,
  `BPB = NLL / ln(2) / utf8_bayt`. Puan eslemesi sabittir:
  `100 * clamp((8 - bpb) / (8 - 1.5), 0, 100)`; 8 bit/bayt tekduze bayt tabani,
  1.5 bit/bayt GPT-2 sinifi Ingilizce referansidir. Ham BPB de raporlanir.
- **Gramer**: `scripts/ref_benchmark.py` icindeki `GRAMMAR_PAIRS` (elle + uretilmis
  ~107 tekil cift) yeniden kullanilir. Her cumle icin token basina ortalama NLL
  hesaplanir; dogru cumle daha dusuk NLL aldiysa cift dogru sayilir. Marjlar
  (bozuk - dogru) raporda listelenir; `|marj| < 0.01` beraberlikler sayilir.
- **Bilgi/matematik/mantik/kod**: Her secenek `soru + "\n" + secenek` olarak
  puanlanir; secenek tokenlarinin ortalama NLL'i en dusuk olan secilir.
  Sans %25'tir. Kodda ek olarak greedy ilk token'in beklenen devamin ilk
  tokeniyla eslesmesi raporlanir (bastaki bosluk yok sayilir); sans ~1/16384.
- **Uretim kalitesi**: 10 sabit istem, greedy 32 token. `distinct-1`,
  `distinct-2` ve `repeat-4 = 1 - benzersiz 4-gram / 4-gram` hesaplanir;
  istem basina puan `0.5*(1-repeat4) + 0.5*distinct2`. Bu metrik **akiciligi
  degil dejenerasyonu** olcer: rastgele token dizisi de yuksek distinct alir,
  bu yuzden sans seviyesi anlamsizdir ve raporlanmaz. Uretilen metinler JSON'da
  insan incelemesi icin saklanir.
- **Baglam kullanimi**: Sabit dolgu metnine "Gizli kod: <kod>. Gizli sehir: <sehir>."
  ignesi bas/orta/son konumlara, ~128 ve ~1400 tokenlik baglamlara yerlestirilir
  (igne her kombinasyonda farkli kod/sehirden secilir); ardindan "Gizli kod
  nedir?" sorusuna 4 kod secenegi puanlanir. Sans %25.
- **Talimat/bicim**: 8 istem, greedy 8 token; her gorevin bicim regex'i
  (orn. cevabin sayi ile baslamasi, JSON dizesinin kapanmasi, EVET/HAYIR).
  Sans, sozlukteki tek tokenlerin regex'i gecme orani olarak hesaplanir; bazi
  kontroller dogal olarak cok kolaydir (sans ~%99), bu yuzden puan sansla
  birlikte okunmalidir.

## 6. Determinizm

Tum istekler greedy'dir (`temperature=0`) ve sabit istem sirasiyla gonderilir.
Iki bagimsiz kosuda **tum kategori puanlari ve tahminler birebir ayni** cikti.
Ham NLL degerleri ise vLLM CUDA cekirdeklerinin atomik toplama sirasi nedeniyle
~1e-3 duzeyinde oynayabilir (fp32 agirliklarda bile); bu yuzden yaklasik
beraberlikler raporda ayrica isaretlenir. Puan kararlari bu gurultunun cok
uzerindedir. `--no-enable-prefix-caching` kosular arasi onbellek etkisini
kaldirir.

## 7. Ornek sonuc: Bozkurt 50M (1B token pretrain, step 61035)

Toplam: **45.89 / 100**

| Kategori | Puan | Sans |
|---|---:|---:|
| language_modeling | 90.48 | - |
| grammar | 51.40 | 50 |
| knowledge | 36.00 | 25 |
| math | 20.00 | 25 |
| logic | 6.67 | 25 |
| code | 33.33 | 25 |
| generation | 24.37 | - |
| context | 50.00 | 25 |
| instruction_format | 75.00 | 70.19 |

Yorum (abartisiz): model TR/EN metinde tekduze bayt tabaninin cok altinda BPB
elde ediyor (TR 2.90, EN 1.34; Ingilizce belirgin daha iyi) ve kisa baglamdaki
igneyi 3/3 buluyor; ancak uzun baglamda 0/3. Gramer tercihi sans duzeyinde
(%51.4). Bilgi %36 ile sansin hafif uzerinde; matematik (%20) ve mantik
(%6.67) sansin altinda, yani guvenilir bir yetenek yok. Uretim belirgin sekilde
tekrara dusuyor (ortalama repeat-4 ~0.9). 50M parametre / 1B token icin bu
tablo beklentiyle uyumludur.

## 8. Sinirlamalar

- BPB metinleri bu depo icin elle yazildi; kucuk orneklem ve olasi dolayli
  veri sizintisi tam olarak kontrol edilemez.
- MC puanlama seceneklerin NLL sirasina dayanir; secenek uzunlugu token basina
  normalizasyonla dengelenir ama stil farklari tamamen elimine edilmez.
- Uretim kalitesi metrikleri akicilik/olgusallik olcmez; yalnizca dejenerasyonu.
- Talimat/bicim kontrolleri heuristiktir; base modelde beklenti dusuktur.
- Tek GPU, tek kosu, referans model karsilastirmasi yok; mutlak puanlardan cok
  ayni sistemle yapilan model-ici/arası karsilastirmalar anlamlidir.
- vLLM cekirdekleri ile referans PyTorch arasinda ~1e-3 nat/token fark vardir.

## 9. Karsilasilan tuzaklar ve cozumleri

1. **WSL Python 3.14 cok yeni**: `uv venv --python 3.12` ile ayri yorumlayici
   indirildi; ana `.venv`'e dokunulmadi.
2. **HF dinamik modul yukleyici yerel config import'unu reddediyor**
   (`configuration_bozkurt` harici paket sanildi): config ve model tek dosyada
   (`modeling_bozkurt.py`) tanimlandi; `auto_map` hepsi ayni dosyayi gosterir.
3. **`AutoModel.from_config` config_class uyusmazligi**: alt sinif config
   (`BozkurtConfig`), `LlamaModel`'in `config_class`'i ile birebir eslesmiyordu;
   `BozkurtModel.config_class = BozkurtConfig` atandi.
4. **vLLM modulleri degistiriyor**: embedding/linear/norm modulleri vLLM
   katmanlariyla degistirildigi icin modul uzerindeki hook tabanli bir olcek
   kaybolurdu; olcek `BozkurtModel.forward` icinde, cagri noktasinda uygulanir.
5. **Fused checkpoint agirliklari**: `qkv_proj`/`gate_up_proj` HF/Llama adlarina
   bolundu; donusturucu beklenen tensor sayisini (119) dogrular.
6. **Tokenizer yok**: `--skip-tokenizer-init` + istemci tarafinda Vocab;
   yanitta `return_token_ids: true` olmadan `token_ids` gelmiyordu.
7. **`max_tokens=0` reddedildi**: puanlama istekleri `max_tokens=1` +
   `prompt_logprobs=1` ile yapilir; ek token zararsizdir.
8. **Chat template isinma uyarisi**: tokenizer olmadigi icin `/v1/chat/completions`
   isinmasi basarisiz olur; completions yolu etkilenmez.
9. **Windows'tan `localhost:8000` erisimi yok**: istemci WSL icinden calistirilir.
10. **Tek GPU / agac oldurme kurali**: `serve.sh` PID dosyasi tutar,
    `stop.sh` yalnizca o PID'ye SIGTERM gonderir; dogrulandi: kapanma sonrasi
    vLLM/EngineCore sureci kalmaz.
11. **Kernel sayisal oynamasi**: puanlar sabit, ham NLL ~1e-3 oynayabilir;
    `--no-enable-prefix-caching` ve beraberlik raporlamasi eklendi.
