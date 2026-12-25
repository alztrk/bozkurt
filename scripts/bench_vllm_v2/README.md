# Bozkurt vLLM benchmark v2

Bozkurt checkpoint'lerini vLLM üzerinden OpenAI-uyumlu API ile servis edip dil
modelleme, gramer, bilgi, matematik, mantık, kod, üretim kalitesi, bağlam
kullanımı ve talimat/biçim takibi kategorilerinde **deterministik ve kural
tabanlı** olarak puanlayan benchmark'ın ikinci sürümü.

Yargıç (judge) LLM **kullanılmaz**: 50M'lik bir base modelin üretimi gürültülü,
bir yargıç modelin kararı ise deterministik değildir ve her koşuda değişir. Tüm
puanlar kural tabanlı metriklerden gelir: BPB/NLL, çift tercihi, beklenen cevap
anahtarı eşleşmesi, tekrar/entropi/sıkıştırma oranları, bağlam erişim kontrolü,
Türkçe ek uyumu ve biçim regex'leri.

v1 (`scripts/bench_vllm/`) repo'dan kaldırıldı (2026-12); bu dizin tek
benchmark sürümüdür. Aşağıdaki "v1'e göre" tablosu tarihsel karşılaştırmadır.

## v1'e göre ne değişti

| Konu | v1 | v2 |
|---|---|---|
| İstatistik | Tek koşu, GA yok | Bootstrap %95 GA (kategori başına) + Wilson aralığı; `--repeat 2` ile tekrar koşusu ve **gürültü tabanı** |
| Şans | Yalnız ham puan + şans seviyesi | Ham puan **ve** normalize `(puan - şans) / (100 - şans)` (kırpılmış, 0-1) |
| Görev seti | Bilgi 25, matematik 20, mantık 15, kod 12 | Bilgi 48 (24 TR + 24 EN), matematik 40, mantık 32, kod 24 |
| Cevap konumu | Hep 0. indeks | `balance_answer_positions` ile round-robin dengeli (0/1/2/3) |
| Gramer | Yalnız TR (~107 çift, dış modülden) | Kendi içinde 80 çift, TR/EN dengeli, alt kategori etiketli |
| Bağlam | Tek iğne, 2 uzunluk, 3 konum | 3 iğne, 512/1024/2048 toplam istem, 3 konum, mesafe kovaları, tek/çoklu iğne ayrımı |
| Dil modelleme | 4 TR + 4 EN metin | 8 TR + 8 EN belge, dil ve kategori kırılımı, belge bazlı bootstrap GA |
| Checkpoint izleme | Yok | `summarize_checkpoints.py`: tüm `runs/` JSON'larını toplar, tablo/trend üretir, regresyon işaretler |
| Üretim kalitesi | distinct-1/2, repeat-4 | + entropi, normalize entropi, sıkıştırma oranı, en sık 4-gram, boş üretim oranı, TR ek uyumu |
| Throughput | Yok | İstemci tarafı tok/s + vLLM `/metrics` sayaç farkı |
| Süreç | Sabit çıktı adları | `schema_version`, şema doğrulaması, kısmi kayıt (`partial.json`), kategori hatasında devam, çıkış kodu |
| MC ek metrik | - | İlk-token doğruluğu (ek istek yok) ve MRR |
| Native eval | - | `--native-eval` ile `eval_model.py` çıktısıyla çapraz tutarlılık notu |

## Dosya haritası

| Dosya | Görev |
|---|---|
| `bench_tasks.py` | Tüm görev setleri (sabit veri) ve konum dengeleme yardımcıları |
| `scoring.py` | Şans normalizasyonu, bootstrap/Wilson GA, BPB eşlemesi, üretim metrikleri, TR ek uyumu, rapor şeması |
| `client.py` | vLLM istemcisi: yeniden deneme, zamanlama, `/metrics` ayrıştırma |
| `run_bench.py` | Orkestratör: kategoriler, tekrar koşuları, rapor (JSON + markdown) |
| `summarize_checkpoints.py` | `runs/` altındaki tüm benchmark JSON'larını toplar; tablo, trend, regresyon |
| `verify_equivalence.py` | Orijinal model ile HF dizininin logit/NLL eşdeğerliği (varsayılan CPU) |
| `prepare_model.py` + `hf_model/` | Checkpoint'i vLLM Transformers backend'inin okuyacağı HF dizinine çevirir |
| `serve.sh` / `stop.sh` | Tek GPU kuralıyla vLLM sunucusunu başlatır/durdurur (PID dosyası) |
| `per_checkpoint.py` | Yeni mid checkpoint'lerini indirip sırayla benchmark'lar, özeti günceller |
| `tests/` | GPU'suz CPU birim testleri (sahte vLLM sunucusu dahil) |

## 1. Ortam

vLLM yalnızca Linux'ta çalışır; WSL2 Ubuntu kullanılır. Ana `.venv`'e
**dokunulmaz**; ayrı bir WSL venv'i kullanılır (bu repo için `~/venvs/vllm`).

```bash
uv venv ~/venvs/vllm --python 3.12
export UV_HTTP_TIMEOUT=900
uv pip install --python ~/venvs/vllm/bin/python vllm
~/venvs/vllm/bin/vllm --version
```

Kurulum bu repoda vLLM 0.35.0, torch 2.14.0+cu130, transformers 5.25.1 ve
Python 3.12 ile doğrulandı (RTX 3060, 12 GB). `nvcc`/FlashInfer yoksa vLLM
Triton attention'a düşer; bu benchmark için sorun değildir.

## 2. Model hazırlama ve servis

Checkpoint (torch) önce safetensors'a, sonra HF model dizinine çevrilir
(vLLM'e verilecek dizin):

```bash
# WSL icinde, repo kokunde:
python scripts/colab_train/export_inference.py <ckpt>.pt \
    --out checkpoints/bench_vllm_v2/bozkurt-50m/model.safetensors
python scripts/bench_vllm_v2/prepare_model.py \
    --checkpoint checkpoints/bench_vllm_v2/bozkurt-50m/model.safetensors \
    --out checkpoints/bench_vllm_v2/bozkurt-50m-hf
```

`prepare_model.py` yalnızca **ad eşlemesi** yapar (ağırlık değiştirmez):
`token_embedding` → `model.embed_tokens`, füzyonlu `qkv_proj` → `q/k/v_proj`,
`gate_up_proj` → `gate/up_proj`, `blocks.N` → `model.layers.N`. Mimari
Llama-eşdeğer olmaktan çıkarsa (GQA, pencere, latent KV, SGF, qk-norm, ternary,
loop, MTP, kısmi RoPE...) dönüştürücü açıkça hata verir.

Eşdeğerlik doğrulaması (CPU'da, GPU'ya dokunmadan):

```bash
PYTHONPATH=src python scripts/bench_vllm_v2/verify_equivalence.py \
    --checkpoint /mnt/c/Users/agnes/AppData/Local/Temp/opencode/remote_ckpt/mirror/50m_pretrain-step061035.pt \
    --hf-dir checkpoints/bench_vllm_v2/bozkurt-50m-hf
# -> max|fark| ~ 0, SONUC: ESDEGER (logit + token basina NLL karsilastirmasi)
```

Servis (tek GPU kuralı: aynı anda tek vLLM; `serve.sh` başka bir Bozkurt vLLM
süreci varsa başlamayı reddeder, `stop.sh` yalnızca v2'nin kendi PID'sini durdurur):

```bash
MODEL_DIR=$PWD/checkpoints/bench_vllm_v2/bozkurt-50m-hf scripts/bench_vllm_v2/serve.sh
scripts/bench_vllm_v2/stop.sh
```

`serve.sh` özünde şunu çalıştırır:

```bash
vllm serve "$MODEL_DIR" \
    --trust-remote-code --skip-tokenizer-init \
    --max-model-len 2048 --dtype float32 \
    --no-enable-prefix-caching \
    --gpu-memory-utilization 0.80 \
    --served-model-name bozkurt-50m --port 8000
```

Sözlük özel bir byte-level BPE'dir (HF formatı değil), bu yüzden vLLM'e
tokenizer olarak verilemez: sunucu `--skip-tokenizer-init` ile açılır, istemci
metni `bozkurt.dataset.Vocab` ile tokenize edip **token id listesi** gönderir.

## 3. Benchmark koşumu

Sunucu ayaktayken, WSL içinde:

```bash
source ~/venvs/vllm/bin/activate
python scripts/bench_vllm_v2/run_bench.py \
    --base-url http://localhost:8000 --model bozkurt-50m \
    --checkpoint /mnt/d/.../50m_pretrain-step061035.pt --step 61035 \
    --out runs/bench_vllm_v2/bench-50m
```

Önemli seçenekler:

| Seçenek | Varsayılan | Anlam |
|---|---|---|
| `--repeat N` | 2 | Aynı seed'le N koşu; N≥2 ise gürültü tabanı raporlanır |
| `--bootstrap N` | 2000 | Bootstrap örnek sayısı |
| `--only cat...` | tümü | Yalnız seçilen kategoriler |
| `--context-lengths 512 1024 2048` | aynı | Bağlam testi toplam istem uzunlukları |
| `--max-model-len 2048` | 2048 | Bağlam istemleri bu sınırı aşmaz |
| `--native-eval eval.json` | - | `eval_model.py` çıktısıyla çapraz kontrol |
| `--max-retries / --retry-backoff` | 4 / 2.0 | Geçici hata yeniden deneme |
| `--fail-fast` | kapalı | İlk hatada dur (varsayılan: devam et) |

Çıktı: `bench.json` (tüm metrikler + madde ayrıntıları) ve `bench.md`
(insan-okur özet). Uzun koşuda her kategori sonrası `partial.json` güncellenir.
Çıkış kodu: 0 = tümü tamam, 1 = en az bir kategori hata verdi (rapor yine
yazılır), 2 = sunucuya ulaşılamadı.

## 4. Puanlama

Her kategori 0-100 arası bir puandır; toplam, ağırlıklı ortalamadır. Ayrıca
şans seviyesi tanımlı kategoriler için normalize toplam da raporlanır.

| Kategori | Ağırlık | Şans | n (v2) | Metrik |
|---|---:|---:|---:|---|
| `language_modeling` | 20 | 0 (8 bit/bayt) | 16 belge | TR/EN bits-per-byte |
| `grammar` | 15 | %50 | 80 çift | Doğru/bozuk çiftte token başına NLL tercihi |
| `knowledge` | 15 | %25 | 48 | 4 seçenekli MC doğruluk |
| `math` | 10 | %25 | 40 | 4 seçenekli MC doğruluk |
| `logic` | 10 | %25 | 32 | 4 seçenekli MC doğruluk |
| `code` | 10 | %25 | 24 | Beklenen devam vs çeldiriciler (MC) + ilk-token isabeti |
| `generation` | 10 | - | 20 istem | Tekrar/distinct/entropi/sıkıştırma/TR ek uyumu |
| `context` | 5 | %25 | 18 | Çoklu iğne, konum ve uzunluk karşılaştırması |
| `instruction_format` | 5 | görev bazlı | 16 | Biçim regex'i (şans sözlükten hesaplanır) |

Ayrıntılar:

- **Dil modelleme**: Her belge `[BOS] + tokenlar` olarak gönderilir; ilk konum
  dışındaki tokenların `prompt_logprobs` değerlerinden toplam NLL alınır,
  `BPB = NLL / ln(2) / utf8_bayt`. Puan eşlemesi sabittir:
  `100 * clamp((8 - bpb) / (8 - 1.5), 0, 100)`; 8 bit/bayt tekdüze bayt tabanı,
  1.5 bit/bayt GPT-2 sınıfı İngilizce referansıdır. Ham BPB, dil ve kategori
  kırılımı raporlanır.
- **Gramer**: Her çiftte iki cümle ayrı ayrı puanlanır; doğru cümlenin token
  başına ortalama NLL'i düşükse çift doğru sayılır. Marj (bozuk - doğru) ve
  `|marj| < 0.01` beraberlikler raporlanır. TR ve EN alt kümeleri ayrıca
  raporlanır.
- **Bilgi/matematik/mantık/kod**: Her seçenek `soru + "\n" + seçenek` olarak
  bağımsız puanlanır; ortalama NLL'i en düşük seçenek seçilir. Şans %25'tir.
  Ek olarak ilk-token NLL'ine göre doğruluk (aynı yanıttan, ek istek yok) ve
  MRR (1/sıra ortalaması) raporlanır. Seçenek sırası NLL'i etkilemez; yine de
  doğru cevap konumu görev setinde dengelidir.
- **Üretim kalitesi**: 20 sabit istem, greedy 32 token. İstem başına puan
  `0.4*(1-repeat4) + 0.3*distinct2 + 0.3*entropy_norm`; boş üretim 0 puandır.
  Ek metrikler: distinct-1/2/3, en sık 4-gram sayısı, sıkıştırma oranı, boş
  üretim oranı ve Türkçe çıktılarda ek uyumu ihlal oranı. Bu metrikler
  **akıcılığı değil dejenerasyonu** ölçer: rastgele token dizisi de yüksek
  distinct/entropi alır, bu yüzden şans seviyesi anlamsızdır ve raporlanmaz.
- **Bağlam**: Sabit dolgu paragraflarına iğneler yerleştirilir; ardından 4 kod
  seçeneği NLL ile puanlanır. İki koşul vardır: (a) tek iğne, baş/orta/son
  konumlarda; (b) üç iğne, hedef iğnenin şehrine ait kod sorulur (diğer
  iğnelerin kodları çeldiricidir). Her uzunlukta (512/1024/2048 toplam istem)
  her iki koşul da çalışır. Konum, uzunluk, iğne sayısı ve soruya mesafe
  kovalarına göre doğruluk raporlanır.
- **Talimat/biçim**: 16 istem, greedy 8 token; her görevin biçim regex'i
  (ör. cevabın yalnızca sayı olması, JSON dizesinin kapanması, EVET/HAYIR).
  Şans, sözlükteki tek tokenlerin regex'i geçme oranından hesaplanır; şansı
  ~%100 olan görevler normalize puanda ~0 katkı yapar ve raporlanır.

### Şans normalizasyonu

`normalize = clamp((puan - şans) / (100 - şans), 0, 1)`. 0 = şans düzeyi,
1 = tavan. Şansı tanımsız kategoriler (üretim) normalize toplama girmez;
normalize toplam yalnızca şansı tanımlı kategorilerin ağırlıkları üzerinden
hesaplanır. Doğrusal ölçek olduğu ve tavanın keyfî olduğu README'nin
sınırlamalarında not edilir.

### Güven aralığı yöntemi

- **Doğruluk benzeri** kategoriler (MC, gramer, bağlam, talimat): madde bazında
  yüzdelik bootstrap (%95, 2000 örnek, `--seed` ile deterministik). Küçük
  örneklem için Wilson skor aralığı da raporlanır.
- **BPB**: belge bazında bootstrap; her örnekte toplam bit / toplam bayt oranı
  yeniden hesaplanır (bayt ağırlıklı). Puan GA'sı BPB aralığının monoton
  dönüşümüdür.
- **Üretim**: istem başına puanların ortalaması üzerinden bootstrap.
- **Toplam GA**: kategori GA'larından bağımsızlık varsayımıyla yayılır:
  `sqrt(sum((w_i * yarı_genişlik_i)^2)) / sum(w_i)`. Yaklaşık bir aralıktır.
- **Gürültü tabanı**: aynı seed ve greedy kodlamayla `--repeat 2` koşulur; her
  kategoride iki koşunun puan farkı (maksimum mutlak) raporlanır. vLLM
  çekirdeklerinin atomik toplama sırası ~1e-3 nat/token oynayabilir; bu taban
  regresyon eşiğinden küçük olmalıdır. Marjı 0.01 nat/token altında kalan MC
  maddeleri `near_tie` olarak işaretlenir.

## 5. Checkpoint özeti ve regresyon

`runs/` altındaki tüm benchmark JSON'ları (v1 dahil) toplanır; aynı step'in
tekrar koşuları tek satıra indirilir (fark `repeat_spread` olarak saklanır).

```bash
python scripts/bench_vllm_v2/summarize_checkpoints.py --runs runs \
    --threshold 2 --out runs/bench_summary.md --json runs/bench_summary.json
```

- Tablo: her checkpoint için toplam ve kategori puanları; önceki checkpoint'e
  göre eşiği aşan düşüşler `(-fark)` olarak hücreye yazılır.
- Etkin eşik: `max(--threshold, gürültü tabanı, tekrar yayılımı)`; sayısal
  oynama regresyon sanılmaz.
- Trend: ilk/son/en iyi step ve fark.
- `per_checkpoint.py` her yeni checkpoint sonrası özeti otomatik günceller.

## 6. Native eval ile çapraz tutarlılık

`scripts/colab_train/eval_model.py` (GPU ister) holdout shard'larında bf16
autocast ile BPB ölçer. v2 ise sabit elle yazılmış metinlerde fp32 vLLM
çekirdekleriyle BPB ölçer. **Mutlak değerler karşılaştırılamaz**; ama dil sırası
(hangi dil daha iyi) ve checkpoint'ler arası trend tutarlılığı anlamlıdır:

```bash
python scripts/colab_train/eval_model.py <ckpt>.pt --out data/notes/eval-1b.json
python scripts/bench_vllm_v2/run_bench.py ... --native-eval data/notes/eval-1b.json
```

Rapor, native ve v2 BPB'lerini, farklarını, dil sırasının tutarlı olup
olmadığını ve gramer doğruluklarını (farklı çift setleri olduğu notuyla) yazar.

## 7. Throughput, şema ve hata toparlanması

- **Throughput**: her isteğin `usage` sayaçları ve duvar zamanı toplanır
  (`prompt_tokens_per_s`, `completion_tokens_per_s`, p50/p95 gecikme). Ayrıca
  vLLM'in `/metrics` sayaçları koşu öncesi/sonrası okunur ve farkı raporlanır
  (sunucu tarafı gerçek tok/s). İstemci değerleri toplu istekleri tek istekte
  işlediği için sunucu sayaçlarıyla birlikte okunmalıdır.
- **Şema**: rapor üstünde `schema_version: "bench_vllm_v2.1"` bulunur;
  `scoring.validate_report` yapıyı doğrular ve hata varsa `meta.schema_errors`
  yazılır (koşu durmaz).
- **Hata toparlanması**: geçici HTTP hataları (408/429/5xx) ve bağlantı
  hataları üstel geri çekilmeyle yeniden denenir; `Retry-After` saygı görür.
  Kalıcı bir kategori hatası raporda `errors` altına yazılır, diğer kategoriler
  devam eder, `partial.json` korunur ve çıkış kodu 1 olur.

## 8. CPU testleri (GPU gerekmez)

Testler `unittest` ile yazıldı (pytest gerekmez). Gerçek sözlük dosyası ve
sahte bir vLLM HTTP sunucusu kullanılır; GPU'ya dokunulmaz:

```bash
# WSL vLLM venv'i (yalniz CPU):
~/venvs/vllm/bin/python -m unittest discover -s scripts/bench_vllm_v2/tests -v
```

Kapsam: görev seti yapısı ve cevap konumu dengesi, puanlama/GA/metrik
fonksiyonları, istemci yeniden deneme ve NLL hesabı, bağlam kurucusu,
rapor şeması ve markdown, checkpoint özeti/regresyon, ve sahte sunucuyla
**uçtan uca tam benchmark** (tüm 9 kategori, `--repeat 2`).

## 9. GPU'da koşulması gerekenler

Bu sürüm yalnızca CPU'da doğrulandı (görev setleri, puanlama, GA, şema,
sahte sunucuyla uçtan uca). Gerçek modelle sayısal doğrulama ve gerçek vLLM
koşusu GPU ister:

```bash
# === WSL icinde, repo kokunde ===
source ~/venvs/vllm/bin/activate

# 1) HF dizini hazirla (safetensors GPU gerektirmez ama gercek checkpoint ister)
python scripts/colab_train/export_inference.py \
    /mnt/c/Users/agnes/AppData/Local/Temp/opencode/remote_ckpt/mirror/50m_pretrain-step061035.pt \
    --out checkpoints/bench_vllm_v2/bozkurt-50m/model.safetensors
python scripts/bench_vllm_v2/prepare_model.py \
    --checkpoint checkpoints/bench_vllm_v2/bozkurt-50m/model.safetensors \
    --out checkpoints/bench_vllm_v2/bozkurt-50m-hf

# 2) CPU esdegerlik kontrolu (GPU'ya dokunmaz)
PYTHONPATH=src python scripts/bench_vllm_v2/verify_equivalence.py \
    --checkpoint /mnt/c/Users/agnes/AppData/Local/Temp/opencode/remote_ckpt/mirror/50m_pretrain-step061035.pt \
    --hf-dir checkpoints/bench_vllm_v2/bozkurt-50m-hf

# 3) Servisi baslat
MODEL_DIR=$PWD/checkpoints/bench_vllm_v2/bozkurt-50m-hf scripts/bench_vllm_v2/serve.sh

# 4) Tam kosu (tekrar + GA + native eval)
python scripts/bench_vllm_v2/run_bench.py \
    --base-url http://localhost:8000 --model bozkurt-50m \
    --checkpoint /mnt/c/Users/agnes/AppData/Local/Temp/opencode/remote_ckpt/mirror/50m_pretrain-step061035.pt \
    --step 61035 --repeat 2 --bootstrap 2000 \
    --native-eval data/notes/eval-1b.json \
    --out runs/bench_vllm_v2/bench-50m

# 5) Yalnizca agir baglam testi (512/1024/2048)
python scripts/bench_vllm_v2/run_bench.py --only context \
    --context-lengths 512 1024 2048 --out runs/bench_vllm_v2/bench-context

# 6) Durdur
scripts/bench_vllm_v2/stop.sh

# 7) Ozet tablo
python scripts/bench_vllm_v2/summarize_checkpoints.py --runs runs/bench_vllm_v2
```

## 10. Sınırlamalar

- Görev setleri küçüktür (kategori başına 16-80 madde): GA'lar geniştir ve
  güçlü model ayrımı için yeterli değildir; mutlak puanlardan çok aynı
  sistemle yapılan model-içi/arası karşılaştırmalar anlamlıdır.
- BPB metinleri bu depo için elle yazıldı; olası dolaylı veri sızıntısı tam
  kontrol edilemez. 1.5 ve 8.0 BPB referansları sabittir, modele göre değişmez.
- MC puanlama seçeneklerin NLL sırasına dayanır; seçenek uzunluğu token başına
  normalizasyonla dengelenir ama stil farkları tamamen elimine edilmez.
- Üretim metrikleri akıcılığı/olgusallığı ölçmez; yalnızca dejenerasyonu.
  TR ek uyumu sezgiseldir (alıntı sözcükler yanlış pozitif üretebilir).
- Talimat/biçim kontrolleri heuristiktir; base modelde beklenti düşüktür.
- Bootstrap yüzdelik aralıklar küçük n'de yanlı olabilir; Wilson aralığı
  tamamlayıcı olarak verilir. Toplam GA yaklaşıktır (bağımsızlık varsayımı).
- vLLM çekirdekleri ile referans PyTorch arasında ~1e-3 nat/token fark vardır.
- Tek GPU, tek sunucu, referans model karşılaştırması yok.

## 11. v1'den taşınan tuzaklar ve çözümleri

1. **WSL Python çok yeni**: `uv venv --python 3.12` ile ayrı yorumlayıcı.
2. **HF dinamik modül yükleyici yerel config import'unu reddediyor**: config ve
   model tek dosyada (`hf_model/modeling_bozkurt.py`), `auto_map` aynı dosyayı
   gösterir.
3. **`AutoModel.from_config` config_class uyuşmazlığı**: `BozkurtModel.config_class
   = BozkurtConfig` atandı.
4. **vLLM modülleri değiştiriyor**: gömme ölçeği (`sqrt(d_model)`) hook yerine
   `BozkurtModel.forward` içinde, çağrı noktasında uygulanır.
5. **Füzyonlu checkpoint ağırlıkları**: `qkv_proj`/`gate_up_proj` HF/Llama adlarına
   bölünür; dönüştürücü beklenen tensor sayısını doğrular.
6. **Tokenizer yok**: `--skip-tokenizer-init` + istemci tarafında Vocab;
   yanıtta `return_token_ids: true` olmadan `token_ids` gelmez.
7. **`max_tokens=0` reddedilir**: puanlama istekleri `max_tokens=1` +
   `prompt_logprobs=1` ile yapılır.
8. **Windows'tan `localhost:8000` erişimi yok**: istemci WSL içinden çalıştırılır.
9. **Tek GPU / ağaç öldürme kuralı**: `serve.sh` PID dosyası tutar, `stop.sh`
   yalnızca o PID'ye SIGTERM gönderir.
10. **Kernel sayısal oynaması**: puanlar sabit, ham NLL ~1e-3 oynayabilir;
    `--no-enable-prefix-caching`, tekrar koşusu ve beraberlik raporlaması eklendi.
