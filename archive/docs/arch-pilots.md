# Mimari Pilotları (CPU, kısa koşu)

Durum: mekanik pilot, tek seed, çok küçük ölçek. Bu tablo mimari adayları
hakkında **yön bilgisi** verir; model kalitesi sıralaması kanıtı değildir.

Araç: `scripts/arch_pilot.py`. Tarih: 2026-12-20. Donanım: yalnız CPU
(GPU kullanılmadı; başka bir ajan GPU'daydı), 8 torch thread, Windows.
torch 2.11.0, numpy 2.5.5.

## Kurulum

- Taban model: `d_model 128`, 4 katman, 2 başlık (head_dim 64), `ffn_dim 352`,
  tied gömme, sözlük 16.384 → **2.901.120 parametre** (analitik formül
  `ModelConfig.parameter_count`; gerçek model sayımıyla birebir doğrulandı).
- Veri: `data/tokenized_v7/en/general` içinden ilk 2 BTID shard
  (`shard_00000`, `shard_00001`), sözlük `data/v6_tokenizer/final_bpe_16k.vocab`
  (shard parmak iziyle eşleştiği doğrulanır). Her shard'ın son 4.096 tokeni
  doğrulamaya ayrıldı; geri kalanı eğitimde.
- Bütçe: `seq 128`, `batch 2`, **200 adım** → varyant başına **51.200 token**.
  Doğrulama: 8 batch × 2 × 128 = 2.048 token (sabit seed, her varyantta aynı
  pencereler).
- Optimizasyon: AdamW, lr 1e-3, %10 warmup + cosine, wd 0.01, grad clip 1.0,
  seed 17. Her varyant tek başına ve deterministik koşar (tekrarlarda kayıplar
  birebir aynı çıktı).
- MTP varyantında eğitim kaybı = ana LM kaybı + 0,3 × yardımcı MTP kaybı
  (`train.py` ile aynı kaydırma kuralı). Değerlendirme **yalnızca ana başlıkla**
  yapılır; MTP'nin ana kayba etkisi ölçülür.

Varyantlar (tabandan tek değişken):

| Varyant | Değişiklik |
|---|---|
| `dense` | taban (MHA) |
| `gqa` | `n_kv_heads=1` (2 KV başlığı → 1; oran 2) |
| `latent_kv` | `latent_kv_dim=32`, `latent_rope_dim=16` (MLA-benzeri, tüm katmanlar global) |
| `window_hybrid` | `attention_window_size=64`, `global_layer_interval=2` (yarısı pencere, yarısı global) |
| `loop2` | `loop_count=2` (4 benzersiz blok, etkin derinlik 8; parametre aynı) |
| `mtp2` | `mtp_depth=2` (+2 başlık, +33.024 parametre) |

FLOP/adım tahmini (`T = seq × batch = 256`):

    F = 6·N·T + 6·N_gövde·T·(loop−1) + 12·d_model·loop·Σ_l pairs_l

`pairs_l` nedensel maskede izin verilen (q,k) çifti sayısıdır; pencere varsa
kırpılır. İlk terim ağırlık matmulleri (ileri 2NT, geri ~2× ileri), ikinci
terim looped gövdenin tekrar maliyeti, üçüncü terim QK^T + AV skor matrisleridir
(ileri 4·pairs·d_model, eğitimde ~3×).

## Sonuçlar: eşit token bütçesi (200 adım)

Süre: yalnız eğitim döngüsü, 3 deterministik tekrarın en kısası. CPU başka
süreçlerle paylaşıldığı için süreler gürültülüdür; kayıplar deterministiktir.

| Varyant | Parametre | FLOP/adım | Adım | Val loss (nat) | BPB | Süre (s) |
|---|---:|---:|---:|---:|---:|---:|
| dense | 2.901.120 | 4,507e9 | 200 | 7,6228 | 2,7239 | 22,0 |
| gqa | 2.835.584 | 4,406e9 | 200 | **7,6126** | **2,7198** | 12,0 |
| latent_kv | 2.831.488 | 4,400e9 | 200 | 7,6207 | 2,7227 | 10,9 |
| window_hybrid | 2.901.120 | 4,500e9 | 200 | 7,6227 | 2,7239 | 12,4 |
| loop2 | 2.901.120 | 5,792e9 | 200 | 7,7019 | 2,7501 | 13,9 |
| mtp2 | 2.934.144 | 4,558e9 | 200 | 7,6455 | 2,7304 | 20,3 |

Parametreler ±%2,3 içinde zaten yakın; `--match-params` seçeneği `d_model`
(64'ün katları, head_dim 64) ve `ffn` oranını tarayarak tabana daha da
yaklaştırır (örn. `gqa` 2.884.736, `latent_kv` 2.880.640, `mtp2` 2.884.992).
Bu ölçekte fark o kadar küçük olduğu için ayrı bir eşleştirilmiş tablo
koşulmadı.

## Sonuçlar: eşit FLOP bütçesi (`--equal-flop`)

Adım sayısı `200 × F_dense / F_varyant` (en az 1). Böylece her varyant
yaklaşık aynı toplam FLOP harcar; yüksek FLOP'lu varyant daha az token görür.
Taban 200 adım, 2 tekrar.

| Varyant | Parametre | FLOP/adım | Adım | Val loss (nat) | BPB | Süre (s) |
|---|---:|---:|---:|---:|---:|---:|
| dense | 2.901.120 | 4,507e9 | 200 | 7,6228 | 2,7239 | 9,4 |
| gqa | 2.835.584 | 4,406e9 | 205 | **7,6043** | **2,7169** | 10,8 |
| latent_kv | 2.831.488 | 4,400e9 | 205 | 7,6140 | 2,7206 | 12,4 |
| window_hybrid | 2.901.120 | 4,500e9 | 200 | 7,6227 | 2,7239 | 20,0 |
| loop2 | 2.901.120 | 5,792e9 | 156 | 7,7766 | 2,7765 | 11,6 |
| mtp2 | 2.934.144 | 4,558e9 | 198 | 7,6486 | 2,7316 | 19,8 |

## Bulgular (temkinli)

- **GQA, latent KV ve pencere+hibrit bu ölçekte tabana pratikçe eşit.**
  Val loss farkları 0,002–0,012 nat (BPB'de ~0,001–0,004); tek seed ve 200
  adımda seed gürültüsünden ayırt edilemez. GQA en düşük kaybı verdi ama bu
  bir "kazanç" iddiası değildir; parametresi de ~%2,3 daha az.
- **loop2 eşit tokenda %29 daha fazla FLOP harcayıp daha kötü** (7,7019 vs
  7,6228); eşit FLOP'ta ise daha az token gördüğü için fark büyür (7,7766).
  Looped derinliğin avantajı bu bütçede ortaya çıkmıyor.
- **MTP2 ana başlık kaybında hafif kötü** (7,6455 vs 7,6228) ve eşit tokenda
  ek başlık maliyeti nedeniyle daha yavaş. MTP'nin faydası genelde daha uzun
  eğitimde/spekülatif kullanımda beklenir; bu pilot onu ne destekler ne çürütür.
- **Pencere kazancı bu bağlamda görünmez:** seq 128'de pencere 64, FLOP'u
  yalnızca ~%0,15 azaltır (skor matrisi terimi ağırlık matmullerine göre çok
  küçük). Pencere/hibritin gerçek maliyet kazancı uzun bağlamda ölçülmelidir.
- Süre sıralaması güvenilir değil: paylaşılan CPU'da aynı varyantın koşuları
  arasında 2–6× fark görüldü; tablodaki değerler en kısa tekrardır, yine de
  çekisme altında ölçülmüştür.

## Sınırlar

- Çok küçük ölçek (~2,9M parametre), yalnızca 51.200 eğitim tokeni, tek seed,
  200 adım, kısa bağlam (128), tek veri kategorisi (`en/general`), 2 shard.
- Doğrulama aynı shard'ların sonundan ayrıldı; held-out kategori değil, aynı
  dağılımdandır.
- BPB, metin tokenlarında toplam nat / toplam bayt / ln2 olarak hesaplandı
  (BOS/EOS/PAD gibi özel belirteçler hariç; bayt düzeyli sözlük sayesinde
  tokenizer'dan bağımsızdır).
- Sonuçlar 50M/150M ölçeğine taşınamaz; oradaki sıralama için ayrı pilot
  (bkz. `docs/v6-experiment-protocol.md`) gerekir.

## Yeniden üretim

    .venv\Scripts\python.exe scripts\arch_pilot.py --steps 200 --val-batches 8 --repeat 3
    .venv\Scripts\python.exe scripts\arch_pilot.py --steps 200 --equal-flop --val-batches 8 --repeat 2
    .venv\Scripts\python.exe scripts\arch_pilot.py --steps 200 --match-params
