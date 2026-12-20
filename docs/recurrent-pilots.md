# Yinelemeli Alternatif Pilotları (CPU, kısa koşu)

Durum: mekanik pilot, çok küçük ölçek, tek veri kategorisi. Bu tablo mimari
adaylar hakkında **yön bilgisi** verir; model kalitesi sıralaması kanıtı
değildir ve burada "kazanan" ilan edilmez.

Araç: `scripts/recurrent_pilot.py`, blok kütüphanesi
`src/bozkurt/model/recurrent_alt.py`. Donanım: **yalnız CPU** (GPU
kullanılmadı; başka bir ajan GPU'daydı), 2 torch thread, Windows. torch
2.11.0+cu128 (CPU yolu), numpy 2.5.5.

## Kurulum

- Veri: `data/tokenized_v7/en/general` içinden ilk 2 BTID shard, sözlük
  `data/v6_tokenizer/final_bpe_16k.vocab` (parmak izi doğrulanır). Her
  shard'ın son 4.096 tokeni doğrulamaya ayrıldı; geri kalanı eğitimde.
- Aynı veri sırası: her koşuda `TokenBatcher(mode="stream", seed=seed)` aynı
  seed ile kuruldu; bütün varyantlar birebir aynı pencereleri gördü.
- Bütçe: `batch 2`, 4 katman, 3 seed (17, 29, 41).
  - Kısa bağlam (seq 128): **300 adım** → koşu başına 76.800 token.
  - Orta bağlam (seq 512): **75 adım** → aynı token bütçesi (76.800 token),
    daha az adım. Bu, uzun bağlam iddiası değildir; yalnız seq 128 sonuçlarını
    uzun bağlama taşımamak için ayrı bir kontrol noktasıdır.
- Doğrulama: 8 batch × 2 × seq token (sabit seed, her varyantta aynı pencereler).
- Optimizasyon: AdamW, lr 1e-3, %10 warmup + cosine, wd 0.01, grad clip 1.0.
- BPB gerçek UTF-8 bayt sayısından: hedef tokenın sözlükten çözülmüş bayt
  uzunluğu toplanır (BOS/EOS/PAD gibi özel belirteçler hariç;
  BPB = metin nat / metin bayt / ln2).

## Varyantlar

| Varyant | Blok | Not |
|---|---|---|
| `dense` | mevcut `TransformerBlock` (tam nedensel dikkat) | taban |
| `rwkv7` | RWKV-7 tarzı WKV-7 (delta-rule + token-shift + Squared ReLU FFN) | saf PyTorch, C uzantısı yok |
| `rglru` | RG-LRU (Griffin/Hawk skaler özyinelemesi) | Hawk gibi dikkatsiz |
| `rglru_window` | RG-LRU + yerel pencere dikkati (pencere 64) | Griffin tarzı |

`recurrent_alt.py` RWKV-7 makalesine göre bilinçli basitleştirmeler içerir
(tek token-shift, düz delta-rule, sigmoid decay, başlık başına grup normu);
ayrıntı modül docstring'indedir. Bu bir ifade gücü pilotudur, birebir
RWKV-7 yeniden üretimi değildir.

## Parametre eşitleme

Hedef: dense tabanın parametre sayısı (seq'ten bağımsız). `d_model` (64'ün
katları) ve `ffn` oranı (1.0–4.0, 1/8 adım) taranarak hedefe en yakın
konfigürasyon seçildi; `head_dim` 64'te tutuldu.

| Varyant | d_model | ffn_dim | Parametre | Hedefe fark |
|---|---:|---:|---:|---:|
| dense | 128 | 352 | 2.901.120 | 0 |
| rwkv7 | 128 | 336 | 2.904.192 | +3.072 |
| rglru | 128 | 304 | 2.893.440 | -7.680 |
| rglru_window | 128 | 144 | 2.910.336 | +9.216 |

`rglru_window`ta pencere dikkati parametre eklediği için eşitleme FFN'i
küçültür; bu, "eşit parametrede daha az FFN kapasitesi" demektir ve
yorumda dikkate alınmalıdır.

## FLOP/adım tahmini

`T = seq × batch` token/adım:

    F = 6·N·T + F_yineleme + F_duzenek

- `6·N·T`: ağırlık matmulleri (ileri 2NT, geri ~2× ileri).
- RWKV-7 yinelemesi: başlık başına ileri `7·dv·dk + 2·dv` (okuma, delta,
  decay çarpımı, rank-1 yazma, çıktı okuma) + k normalizasyonu ~`3·d`;
  eğitimde ×3.
- RG-LRU yinelemesi: kanal başına ileri ~`7·d` (a·r, 1-a², sqrt, i·x,
  çarpım, toplama); eğitimde ×3. Hızlı tarama uygulaması daha fazla
  aritmetik yapar; burada adil karşılaştırma için *sıralı özyinelemenin*
  matematiksel maliyeti sayılır.
- Pencere dikkati: `12·pairs·d_model` (`pairs` nedensel pencerede izinli
  (q,k) çiftleri; `arch_pilot` ile aynı).

## Sonuçlar

Süre yalnız eğitim döngüsüdür (değerlendirme hariç), 3 seed'in ortalaması.
CPU paylaşıldığı için süreler gürültülüdür; kayıplar deterministiktir
(aynı seed her varyantta aynı veri pencerelerini görür).

| seq | Varyant | Parametre | FLOP/adım | Adım | Val loss (nat) | BPB | Süre (s) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 128 | dense | 2.901.120 | 4,507e9 | 300 | 7,5316 ± 0,0991 | 2,7785 ± 0,1122 | 32,8 |
| 128 | rwkv7 | 2.904.192 | 4,639e9 | 300 | 7,6689 ± 0,1549 | 2,8251 ± 0,1343 | 212,7 |
| 128 | rglru | 2.893.440 | 4,447e9 | 300 | 7,5515 ± 0,1201 | 2,7854 ± 0,1196 | 46,3 |
| 128 | rglru_window | 2.910.336 | 4,511e9 | 300 | 7,6407 ± 0,1169 | 2,8112 ± 0,1163 | 48,1 |
| 512 | dense | 2.901.120 | 1,863e10 | 75 | 7,6853 ± 0,0956 | 2,7631 ± 0,0455 | 23,4 |
| 512 | rwkv7 | 2.904.192 | 1,856e10 | 75 | 7,7002 ± 0,0936 | 2,7689 ± 0,0482 | 179,5 |
| 512 | rglru | 2.893.440 | 1,779e10 | 75 | 7,7314 ± 0,0872 | 2,7759 ± 0,0438 | 36,7 |
| 512 | rglru_window | 2.910.336 | 1,808e10 | 75 | 7,7449 ± 0,0884 | 2,7769 ± 0,0404 | 45,0 |

± değerleri 3 seed üzerinden örnek standart sapmadır (n−1); 3 seed ile bu
tahminin kendisi gürültülüdür.

Seed başına BPB (şeffaflık için; sıra seed 17 / 29 / 41):

- seq 128: dense 2,6643 / 2,7827 / 2,8886; rwkv7 2,6854 / 2,8364 / 2,9534;
  rglru 2,6653 / 2,7864 / 2,9045; rglru_window 2,6929 / 2,8152 / 2,9254
- seq 512: dense 2,7683 / 2,7153 / 2,8058; rwkv7 2,7682 / 2,7211 / 2,8175;
  rglru 2,7756 / 2,7322 / 2,8199; rglru_window 2,7864 / 2,7325 / 2,8117

## Bulgular (temkinli)

- **Hiçbir varyant çifti arasındaki fark seed std'sinden büyük değil; bu
  ölçekte ve bütçede hepsi "ayırt edilemez".** seq 128'de en büyük val loss
  farkı dense→rwkv7 (0,137 nat, BPB 0,047), seed std'si ise 0,10–0,15
  (BPB 0,11–0,13). seq 512'de en büyük fark dense→rglru_window (0,060 nat,
  BPB 0,014). Bu bir "kazanan" iddiası kurmak için yeterli değil.
- **Seed etkisi varyant etkisinden büyük:** seq 128'de aynı seed içinde
  varyantlar arası BPB yayılımı ~0,03 iken aynı varyantın seed'leri arasında
  ~0,22. Yani bu bütçede varyanttan çok başlangıç/veri sırası gürültüsü
  belirleyici.
- **Ortalamalar yön bilgisi verir, ama yalnız o kadar:** RG-LRU dense ile
  neredeyse aynı (7,5515 vs 7,5316); rwkv7 ve pencere ekli RG-LRU hafif
  geride görünüyor. Farklar std içinde; sıralama değişebilir.
- **FLOP/adım yakın:** bütün varyantlar dense tabanın ±%5'i içinde
  (rwkv7 +%3, rglru −%1..−%5). Farkların FLOP farkıyla açıklanabilir bir
  örüntüsü yok.
- **Hız bir mimari değil uygulama bulgusudur:** RWKV-7 saf PyTorch'ta
  ~6–7× yavaş (212,7 s vs 32,8 s), çünkü durum güncellemesi zaman üzerinde
  açık döngüdür ve küçük tensor işlemleri Python/dispatch yüküne takılır.
  RG-LRU parçalı tarama sayesinde ~1,4× yavaş. Gerçek GPU çekirdeklerinde
  bu tablo tersine dönebilir; bu pilot onu ölçmez.
- **seq 512 kontrolü:** aynı token bütçesinde sıralama yine seed gürültüsü
  içinde ve seq 128 ile tutarlı bir uzun-bağlam avantajı göstermiyor. Mutlak
  sayılar seq'ler arasında karşılaştırılamaz (farklı değerlendirme
  pencereleri ve token dağılımı); bu yalnız bir kontrol noktasıdır.
- Mutlak BPB yüksek (2,7–2,9): 2,9M parametreli, 300 adım eğitilmiş bir
  pilot için beklenen; bu sayılar gerçek bir LM kalitesi değildir.

## RWKV-7'nin CUDA motoruna taşınabilirliği (kısa not)

RWKV-7'nin durumu veriye bağımlı bir matris geçişidir; GPU'da token başına
tek tek işlem yapmak çekirdek başlatma gecikmesine takılır. Standart çözüm,
resmi RWKV-7 çekirdeklerinin de yaptığı gibi yığın (chunk) içinde WY
temsiliyle paralel matmul, yığınlar arasında durum aktarımıdır. Bu depodaki
`native/cuda/engine` şu an yalnız ortak/workspace ve SwiGLU TU'ları ile
torch uzantı bağlamasını (`bozkurt_cuda_ext.cpp`, Rust tarafı `lib.rs`)
içerir; WKV çekirdeği yoktur. Taşıma, yeni bir `.cu` TU'su (ileri/geri,
fp32 durum; decay (0,1) aralığında olduğu için durum sınırlı kalır), bağlama
ve bu Python referansına karşı sayısal doğrulama testleri gerektirir. RG-LRU
kanal başına elemanter olduğu için paralel taramaya (dolayısıyla CUDA'ya)
RWKV-7'den daha kolay uyarlanır.

## Sınırlar

- Çok küçük ölçek (~2,9M parametre), koşu başına 76.800 eğitim tokeni,
  yalnız 3 seed ve 300 (seq 128) / 75 (seq 512) adım.
- Tek veri kategorisi (`en/general`), 2 shard; doğrulama aynı shard'ların
  sonundan ayrıldı (held-out kategori değil).
- Saf PyTorch yinelemeli yollar yavaştır (özellikle RWKV-7'de zaman üzerinde
  açık döngü); süreler paylaşılan CPU'da gürültülüdür ve sıralama için
  güvenilmezdir. CPU süresi bu pilotun asıl kısıtıdır: 24 koşunun eğitim
  süresi toplamı ~31 dakika (yalnız RWKV-7 koşuları ~19 dakika); değerlendirme
  ve veri yükleme dahil duvar saati daha uzundur. Bu yüzden daha fazla seed,
  daha uzun bağlam veya daha büyük model bu ortamda pahalıdır.
- 3 seed ile std tahmininin kendisi çok gürültülüdür; "seed std'si içinde"
  ifadesi yalnız ayırt edilemezlik için kullanılır, istatistiksel anlamlılık
  iddiası değildir.
- Seq 128 sonuçları uzun bağlam performansı olarak yorumlanamaz; seq 512
  kontrolü de 512 token ile sınırlıdır.

## Yeniden üretim

    .venv\Scripts\python.exe scripts\recurrent_pilot.py --threads 2 --json-out <gecici\yol>.json
