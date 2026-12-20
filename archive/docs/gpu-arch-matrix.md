# GPU Mimari Matrisi: hibrit yığın, harness ve koşu planı

Durum: harness hazır; bu adımda **yalnız CPU duman testi** koşuldu (GPU başka bir
ajandaydı; CUDA koşusu yapılmadı). `--device cuda` yolu kodda vardır ama bu
ortamda çalıştırılmadı. Amaç, GPU serbest kalınca 5–15M ölçekli mimari
pilotlarının tek komutla, çoklu seed ve etiketli eşit bütçelerle koşulabilmesi.

İlgili dosyalar:

- `src/bozkurt/model/hybrid.py` — katman karışımı, MoE sarmalayıcıları,
  parametre eşitleme ve inference durumu hesabı.
- `scripts/gpu_arch_matrix.py` — CLI harness'i (varyant seti, eşit bütçe
  modları, sentetik uzun bağlam görevleri, JSON + Markdown çıktı).
- `docs/gpu-arch-matrix.md` — bu belge.

## Hibrit yığın (`hybrid.py`)

`HybridConfig`, bir taban `ModelConfig` üzerine karışım alanlarını ekler:

- `recurrent_ratio`: yinelemeli katman oranı (0–1; pilotlarda **%25 / %50 / %75**).
  Yinelemeli katman sayısı `round(n_layers * oran)`.
- `recurrent_kind`: `rwkv7` (WKV-7 zaman karışımı) veya `rglru` (RG-LRU).
- `layout`: `interleaved` (eşit aralıklı), `recurrent_first`, `attention_first`.
  Örnek 4 katman %50: `A R A R` / `R R A A` / `A A R R`.
- `moe`: her katmanın FFN'i `MoEFFN` olur (dikkat katmanında SwiGLU,
  RWKV-7'de kanal-karışımı yerine). RG-LRU katmanlarında MoE reddedilir.
- `rglru_window`: RG-LRU bloğuna yerel pencere dikkati ekler (Griffin tarzı).

Dikkat katmanları `TransformerBlock` ile kurulur; katman indeksi olarak
yığındaki *dikkat sırası* verilir, böylece pencere/global desen yalnız dikkat
katmanlarını etkiler. GQA `base.n_kv_heads` ile ayarlanır (`None` = MHA).

`HybridConfig.parameter_count` analitiktir ve her koşuda
`HybridDecoder.parameter_count()` ile birebir karşılaştırılır (uyuşmazsa koşu
hata verir). `match_parameter_budget` aynı toplam parametreye yaklaşmak için
`d_model` (head_dim 64 sabit) ve `ffn` oranını tarar.

`inference_state_bytes` (ve `HybridConfig.inference_state_bytes`) çıkarım
durumunu bayt cinsinden hesaplar:

- RWKV-7: başlık başına `dv × dk` matris → `batch·H·head_dim²` eleman.
- RG-LRU: kanal başına skaler → `batch·d_model` eleman.
- Dikkat: K ve V → `batch·n_kv·konum·head_dim·2` eleman; yerel pencerede
  `konum = min(seq, pencere)`. RG-LRU pencereli ise ek pencere dikkati (MHA)
  aynı şekilde sayılır.
- MoE ek durum tutmaz.

## Varyant matrisi

`dense_mha` dışındaki karışık varyantlar GQA ile kurulur (`n_kv = n_heads/2`).
`griffin` ayrıca RG-LRU katmanlarına 512'lik yerel pencere ekler.

| Varyant | Yığın (n katman) | Amaç |
|---|---|---|
| `dense_mha` | tam dikkat, MHA | taban |
| `dense_gqa` | tam dikkat, GQA | KV başı katkısı |
| `rwkv7` | tamamı RWKV-7 | yinelemeli zaman karışımı |
| `rglru` | tamamı RG-LRU | hafif yinelemeli zaman karışımı |
| `griffin` | %50 RG-LRU (pencereli) + %50 GQA | dikkat + yineleme karışımı |
| `gqa_rwkv7` | %50 RWKV-7 + %50 GQA | karışım |
| `gqa_rglru` | %50 RG-LRU + %50 GQA | karışım |
| `gqa_moe` | tam dikkat GQA + MoE FFN | seyrek FFN katkısı |
| `rwkv7_moe` | tamamı RWKV-7 + MoE FFN | yineleme + seyrek FFN |
| `gqa_rwkv7_moe` | %50 RWKV-7 + %50 GQA + MoE | birleşik |

`--recurrent-ratio`, `--layout` ve `--moe` seçtikleri bütün varyantlara
uygulanır (ör. `--recurrent-ratio 0.75` dense varyantı da karışıma çevirir);
bu, oran/yerleşim taraması için bilerek böyledir.

## Harness kullanımı

Ölçek preset'leri (`--model-scale`): `5m` (d 192, 6 katman), `15m` (d 256,
13), `50m` (d 384, 24), `150m` (d 512, 44). `--smoke` ölçek yerine minik
konfigürasyonu (d 64, 2 katman) kullanır ve seed sayısını serbest bırakır.

Örnekler (Windows). İlk blok tam matris, eşit parametre, kısa bağlam (ilk GPU
koşusu önerisi); ikincisi uzun bağlam taraması; üçüncüsü CPU duman testi:

    .venv\Scripts\python.exe scripts\gpu_arch_matrix.py --model-scale 5m --seq 512 ^
        --seeds 17 29 41 --equal param --steps 400 --device cuda --amp bf16

    .venv\Scripts\python.exe scripts\gpu_arch_matrix.py --model-scale 5m --seq 8192 ^
        --seeds 17 29 41 --equal flop --steps 200 --device cuda --amp bf16 ^
        --json-out runs\gpu_matrix\ctx8192.json --md-out runs\gpu_matrix\ctx8192.md

    .venv\Scripts\python.exe scripts\gpu_arch_matrix.py --smoke --device cpu ^
        --seq 128 --steps 3 --seeds 17 --batch 1 --shards 1 --val-tokens 512 ^
        --val-batches 1 --synth-batches 1 --synth-batch 2

`--seq` önerilen değerler: 512 / 1024 / 2048 / 4096 / 8192 (herhangi bir
pozitif tamsayı kabul edilir; duman testi 128 kullanır). Varsayılan veri
`data/tokenized_v7/{en,tr}/general` altındaki ilk `--shards` shard'larıdır;
her shard'ın sonundan `max(4096, 2·seq)` token doğrulamaya ayrılır.

`--seeds` gerçek koşularda en az 3 değer gerektirir. Çıktılar: JSON
(`--json-out`: ayarlar, varyant tarifleri, ham koşular, özet) ve Markdown
(`--md-out`; ayrıca stdout'a basılır).

## Eşit bütçe modlarının ayrımı

Her koşu satırı `equal_mode` ve `equal_label` ile etiketlenir; tablolar ve özet
`(equal_mode, varyant)` üzerinden ayrı raporlanır. Aynı komutta tek mod koşulur.

| Mod | Neyi eşitler | Ne değişir | Ne için | Yorum sınırı |
|---|---|---|---|---|
| `token` | eğitim tokenı (`steps·seq·batch`) | parametre, FLOP | aynı veri bütçesinde öğrenme verimliliği | farklı FLOP'lar karşılaştırmaya karışır |
| `param` | toplam parametre (`d_model`/`ffn` taraması) | şekil, FLOP | sabit kapasitede mimari katkısı | eşit parametre ≠ eşit hesap; MoE'de aktif parametre ayrıca raporlanır |
| `flop` | yaklaşık toplam FLOP | adım sayısı | hesap bütçesi adaleti (dikkat karesel maliyeti dahil) | FLOP tahmini yaklaşıktır; farklı adım sayıları verim farkını gizler |
| `gpu_time` | duvar saati (adım süresi kalibrasyonu) | adım sayısı | donanım gerçekliği; uygulama hızı dahil | 1 ısınma + 1 ölçüm adimiyla kalibre edilir; kalibrasyon gürültülüdür ve ek hesap harcar |

`param` modunda `d_model`/`ffn` değiştiği için iki model aynı şekle sahip
değildir: "eşit parametre" farklı birim dağılımı demektir. MoE'de toplam ve
aktif parametre ayrı sütunlardadır. `gpu_time` bir duvar saati vekilidir;
cihazdan bağımsız aynı adı taşır ama CPU'da da kullanılabilir (kalibrasyon
o cihazda yapılır).

## Metrikler

Her koşu için: val loss (nat/token), TR ve EN BPB (sözlükten çözülmüş **gerçek
UTF-8 bayt** sayısı; özel belirteçler hariç), tok/s, MFU tahmini
(`--peak-tflops` ya da bilinen GPU tablosu; CPU'da yok), tepe VRAM (yalnız
`cuda`: `max_memory_allocated`), yinelemeli state / KV cache baytları, eğitim
süresi, gradyan normu (son ve ortalama; kırpma öncesi).

## Uzun bağlam sentetik görevleri

V7 verisinden bağımsız, ayrı değerlendirme setleri (bayt tokenları; anahtar,
değer, dolgu ve iğne aralıkları ayrık):

- `associative_recall`: rastgele anahtar-değer çiftleri bağlama serpiştirilir;
  sonda sorgu anahtarı verilir, değeri istenir (tek hedef konum).
- `multi_query_recall`: aynı anahtara ardışık çoklu sorgu; her yanıt konumu
  değerlendirilir.
- `needle`: dolgu metnine rastgele bir dizi gömülür; sonda dizinin ilk tokenı
  sorgu olarak verilir, devamı istenir (birden çok hedef konum).

Metrik: yalnız hedef konumlarda çapraz entropi ve top-1 doğruluk. Not: bu
görevler in-context geri çağırma gerektirir ve kısa pilotlarda (birkaç yüz adım)
şans düzeyine yakın kalması beklenir; ölçüm göreli mimari karşılaştırma
içindir, mutlak çözüm iddiası değildir.

## Planlanan GPU koşu sırası

1. **Tek bileşen katkıları** (önce bunlar; birbirinden bağımsız eksenler):
   `dense_mha`, `dense_gqa`, `rwkv7`, `rglru`, `griffin`.
2. **Kombinasyonlar**: `gqa_rwkv7`, `gqa_rglru`, `gqa_moe`, `rwkv7_moe`,
   `gqa_rwkv7_moe`.
3. İlk geçiş `--equal param` + `seq 512` + 3 seed + 5m; ardından aynı set
   `--equal flop` ile yinelenir (dikkat karesel maliyetini hesaba katar).
4. Uzun bağlam: `seq 2048 → 8192` taraması, yalnız öne çıkan 3–4 varyantta,
   `--equal flop`; sentetik görev doğrulukları bağlam uzunluğuna göre izlenir.
5. `gpu_time` modu en sona (kalibrasyon ek hesap harcar) ve yalnız finalistlerde.
6. 15m ölçeği yalnız 5m'de ayrışan varyantlarla; 50m/150m yalnız güçlü sinyal
   varsa.

İlk önerilen komut:

    .venv\Scripts\python.exe scripts\gpu_arch_matrix.py --model-scale 5m --seq 512 ^
        --seeds 17 29 41 --equal param --steps 400 --device cuda --amp bf16 ^
        --json-out runs\gpu_matrix\5m_seq512_param.json --md-out runs\gpu_matrix\5m_seq512_param.md

## CPU duman testi (bu adımda koşuldu)

Minik konfig (d 64, 2 katman, 1 başlık, ffn 176), `--steps 3`, seq 128,
1 seed, batch 1, 1 shard/dil, tek değerleme batch'i, sentetik 1 batch:

- 10 varyantın tamamı kuruldu ve 3 adım attı (`GPU_ARCH_MATRIX_TAMAM`).
- Analitik `parameter_count` her varyantta gerçek model sayımıyla eşleşti
  (assert açıktı, hata yok).
- TR ve EN doğrulama BPB'si ayrı hesaplandı; sentetik görevler (recall,
  multi-query, needle) değerlendirildi.
- `--equal param`, `--equal flop` ve `--equal gpu_time` yolları ayrı ayrı
  minik koşularla doğrulandı.
- GPU kullanılmadı; `--device cuda` yolu yalnız kod olarak mevcut.

## Sınırlar

- RWKV-7 tarzı blok birebir RWKV-7 değildir (bkz. `recurrent_alt.py`
  basitleştirmeleri); saf PyTorch'tur ve zaman üzerinde açık döngü yüzünden
  CPU'da yavaştır. GPU'da resmi çekirdeklere göre hız farkı büyük olabilir;
  `gpu_time` modu bu farkı bilerek hesaba katar, diğer modlar katmaz.
- MFU tahmini kaba bir bf16 tepe TFLOPS tablosuna dayanır; gerçek çekirdek
  verimi, batch ve bağlam uzunluğuyla değişir.
- `gpu_time` kalibrasyonu tek adım ölçümüne dayanır; gürültülüdür ve koşu
  öncesi ek hesap harcar.
- Sentetik görevler küçük pilotlarda şans düzeyinde kalabilir; fark yalnız
  daha uzun eğitimde anlam kazanır.
- Duman testi 1 seed ve 3 adımdır: yalnız mekanik doğrulama, kalite kanıtı
  değildir. Gerçek karşılaştırma 3+ seed ve tam matris gerektirir.
- 5m/15m ölçekleri 150m+ davranışına taşınamaz; ölçek atlaması ayrı pilot ister.
