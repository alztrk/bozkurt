# MoE FFN Pilotu (CPU, kısa koşu)

Durum: mekanik pilot, çok küçük ölçek, 3 seed. Bu tablo MoE'nin dense'e göre
kalite kazancı hakkında **yön bilgisi** verir; model kalitesi sıralaması kanıtı
değildir. Projede MoE kolu daha önce iptal edilmişti (`research/dense-vs-moe.md`);
bu pilot o kararı yeniden açmaz, yalnızca izole bir FFN deneyi raporlar.

Araç: `scripts/moe_pilot.py`, modül: `src/bozkurt/model/moe.py`.
Tarih: 2026-12-20. Donanım: **yalnızca CPU** (GPU kullanılmadı; başka bir ajan
GPU'daydı), 8 torch thread, Windows. torch 2.11.0, numpy 2.5.5.

## Kurulum

- Taban model (`scripts/arch_pilot.py` ile aynı): `d_model 128`, 4 katman,
  2 başlık (head_dim 64), `ffn_dim 352`, tied gömme, sözlük 16.384 →
  **2.901.120 parametre**.
- MoE enjeksiyonu izoledir: `CausalTransformer` kurulduktan sonra her blokta
  yalnızca `feed_forward` alanı `MoEFFN` ile değiştirilir; dikkat, norm ve gömme
  aynı kalır. Uzmanlar SwiGLU'dur (`down(silu(gate(x)) * up(x))`), alt-norm MoE
  girişine bir kez uygulanır.
- Router: `Linear(d_model, n_experts)` + softmax. **Kapasite sınırı yok**:
  her token seçtiği uzmanlara gider, token damlanmaz. Top-1'de birleştirme
  ağırlığı router olasılığıdır (Switch); top-2'de seçilen ağırlıklar 1'e
  normalize edilir (DeepSeek tarzı).
- Yük dengeleme: Switch formülü `E · Σ f_i · P_i` (top-k için `f_i` atama
  oranı, `P_i` ortalama router olasılığı), katman başına `aux_coef = 0.01`.
  Dengeli ve tekdüze yönlendirmede değer 1'dir.
- Paylaşılan uzman desteği modülde vardır (`n_shared_experts`); bu koşuda
  karşılaştırma kapsamını şişirmemek için kullanılmadı. Modül ayrıca
  E=4/K=2/2 paylaşılan uzmanla şekil ve gradyan düzeyinde doğrulandı.
- Veri: `data/tokenized_v7/en/general` içinden ilk 2 BTID shard; sözlük
  `data/v6_tokenizer/final_bpe_16k.vocab` (parmak izi shard'larla eşleşir).
  Her shard'ın son 4.096 tokeni doğrulamaya ayrıldı.
- Bütçe: `seq 128`, `batch 2`, **300 adım** → koşu başına **76.800 token**.
  Seed: **17, 23, 29** (3 koşu). Doğrulama: 8 batch × 2 × 128 = 2.048 token,
  sabit seed ile her varyantta aynı pencereler.
- Optimizasyon: AdamW, lr 1e-3, %10 warmup + cosine, wd 0.01, grad clip 1.0.
  Her varyant kendi seed'inde aynı veri sırasını görür (eşleştirilmiş koşu).

İki bütçe ekseni ayrı ayrı kuruldu (`ffn_dim` dense FFN genişliği):

| Eksen | Kural | Uzman genişliği |
|---|---|---|
| `equal_active` | token başına aktif FFN = dense | `352 / top_k` (top-1: 352, top-2: 176) |
| `equal_total` | toplam FFN = dense | `352 / n_experts` (2 uzman: 176, 4 uzman: 88) |

Router parametresi (`d_model · E`/katman) her iki eksende de küçük bir fazlalıktır;
eşitlikler bu yüzden yaklaşıktır. Tam sayılar tablolarda gerçek model sayımıdır.

FLOP/adım tahmini (`T = seq × batch = 256`, `arch_pilot.py` ile aynı yaklaşım):

    F = 6·N_aktif·T + 12·d_model·Σ_l pairs_l

İlk terim aktif parametrelerin ileri+geri matmul maliyeti, ikincisi dikkat skor
matrisleridir. MoE'de hesap aktif parametreye, bellek toplam parametreye göredir.

## Sonuçlar: eşit aktif parametre

3 seed ortalaması ± standart sapma. Süre yalnız eğitim döngüsüdür.

| Model | Toplam par. | Aktif par. | FLOP/adım | Val loss | BPB | Süre (s, ort.) |
|---|---:|---:|---:|---:|---:|---:|
| dense | 2.901.120 | 2.901.120 | 4,507e9 | 7,4110 ± 0,1139 | 2,6928 ± 0,0795 | 22,1 |
| top1_e2 | 3.442.816 | 2.902.144 | 4,508e9 | 7,3990 ± 0,1165 | 2,6882 ± 0,0821 | 50,0 |
| top1_e4 | 4.525.184 | 2.903.168 | 4,510e9 | 7,4123 ± 0,1231 | 2,6930 ± 0,0791 | 66,6 |
| top2_e2 | 2.902.144 | 2.902.144 | 4,508e9 | 7,4013 ± 0,1033 | 2,6890 ± 0,0771 | 26,2 |
| top2_e4 | 3.443.840 | 2.903.168 | 4,510e9 | 7,3919 ± 0,1159 | 2,6858 ± 0,0780 | 25,6 |

Uzman yükü (doğrulama kümesi, katmanlar toplamı, atama oranı %):

| Model | Uzman yükü (%) | İdeal (%) | max/min |
|---|---|---:|---:|
| dense | - | - | - |
| top1_e2 | 50,1 49,9 | 50,0 | 1,00 |
| top1_e4 | 23,2 26,9 20,1 29,7 | 25,0 | 1,48 |
| top2_e2 | 50,0 50,0 | 50,0 | 1,00 |
| top2_e4 | 25,1 25,6 26,9 22,4 | 25,0 | 1,20 |

## Sonuçlar: eşit toplam parametre

| Model | Toplam par. | Aktif par. | FLOP/adım | Val loss | BPB | Süre (s, ort.) |
|---|---:|---:|---:|---:|---:|---:|
| dense | 2.901.120 | 2.901.120 | 4,507e9 | 7,4110 ± 0,1139 | 2,6928 ± 0,0795 | 22,1 |
| top1_e2 | 2.902.144 | 2.631.808 | 4,093e9 | 7,3914 ± 0,1099 | 2,6854 ± 0,0761 | 42,0 |
| top1_e4 | 2.903.168 | 2.497.664 | 3,887e9 | 7,4393 ± 0,1145 | 2,7024 ± 0,0823 | 47,1 |
| top2_e2 | 2.902.144 | 2.902.144 | 4,508e9 | 7,4013 ± 0,1033 | 2,6890 ± 0,0771 | 42,6 |
| top2_e4 | 2.903.168 | 2.632.832 | 4,095e9 | 7,4133 ± 0,1144 | 2,6934 ± 0,0787 | 56,2 |

Uzman yükü:

| Model | Uzman yükü (%) | İdeal (%) | max/min |
|---|---|---:|---:|
| dense | - | - | - |
| top1_e2 | 48,9 51,1 | 50,0 | 1,05 |
| top1_e4 | 25,1 25,8 25,8 23,3 | 25,0 | 1,11 |
| top2_e2 | 50,0 50,0 | 50,0 | 1,00 |
| top2_e4 | 26,5 24,9 24,0 24,6 | 25,0 | 1,11 |

Not: `equal_active:top2_e2` ile `equal_total:top2_e2` aynı konfigürasyondur
(E=2, K=2, uzman genişliği 176); satırları birebir aynı çıkması determinizm
kontrolü olarak beklenen davranıştır.

## Bulgular (temkinli)

- **Hiçbir varyant güvenilir bir kalite farkı göstermedi.** Seed'ler arası
  standart sapma 0,10–0,12 nat iken en büyük varyant farkı 0,03 nat
  (BPB'de ~0,01). Aynı seed'e eşleştirilmiş farklar da çoğunlukla 0,02'nin
  altında; işaretleri seed'den seed'e değişiyor (örn. `equal_total:top1_e4`
  17. seed'de +0,017, 23'te +0,030, 29'da +0,037 kötü; `equal_active:top2_e4`
  her üç seed'de de −0,008…−0,024 iyi ama bu bile 3 seed'le zayıf kanıt).
  Bu ölçekte sıralama **seed gürültüsü içindedir**.
- **Uzman sayısını artırmak kaliteyi otomatik artırmadı.** Eşit aktif
  parametrede top1_e2 → top1_e4 val loss 7,3990 → 7,4123; top2_e2 → top2_e4
  7,4013 → 7,3919. İşaretler tutarsız. Eşit toplam parametrede 4 uzmanlı
  top-1 en kötü (7,4393), ama aktif parametresi de en az (2,50M): daha az
  hesap, aynı token; bu da farkın kalite değil hesap eksikliği olabileceğini
  düşündürür. Yine de fark seed gürültüsünün altında.
- **Eşit token bütçesinde MoE'nin ek kapasitesi ölçülemedi.** Eşit aktif
  parametrede MoE toplam parametresi dense'in 1,0–1,6 katı, ama 300 adımda
  val loss aynı. Bu, "uzman kapasitesi kullanılmıyor" yönünde zayıf bir işaret;
  daha uzun eğitimin toparlayıp toparlamayacağını bu pilot bilemez
  (literatür MoE'nin daha fazla token istediğini söyler).
- **Yönlendirme dengeli.** `aux_coef = 0.01` ile hiçbir varyantta uzman
  çökmesi görülmedi; en dengesiz durum top1_e4/eşit aktif (max/min 1,48,
  %20–30 aralığı). 4 uzmanlı eşit toplam modellerde yük %23–27 bandında.
  Bu yalnızca doğrulama kümesindeki son durumdur; eğitim boyunca yük
  dağılımının izlenmesi bu pilotun kapsamı dışındadır.
- **Süreler güvenilmez.** Paylaşılan CPU'da aynı varyantın seed'leri arasında
  2–4× fark var (örn. top1_e4/eşit aktif 37–99 s). Süre sütunu yalnız bilgi
  amaçlıdır; verimlilik sıralaması olarak okunmamalıdır.

## Sınırlar

- Çok küçük ölçek (~2,9M aktif parametre), 76.800 eğitim tokeni, 300 adım,
  3 seed, kısa bağlam (128), tek veri kategorisi (`en/general`), 2 shard.
- Doğrulama aynı shard'ların sonundan ayrıldı; held-out kategori değil, aynı
  dağılımdandır.
- Seed sayısı 3: standart sapma kaba; sonuçlar 50M/150M ölçeğine taşınamaz.
- `aux_coef`, uzman genişliği ve top-k ayarları taranmadı; 2 ve 4 uzmandan
  fazlası (8 uzman) pilotta koşulmadı (modül destekler).
- BPB metin tokenlarında toplam nat / toplam bayt / ln2 (özel belirteçler
  hariç); bayt sayısı sözlüğün gerçek UTF-8 çözümlemesinden gelir.
- Süre ölçümleri başka süreçlerle paylaşılan CPU'da alındı.

## Yeniden üretim

    .venv\Scripts\python.exe scripts\moe_pilot.py --steps 300 --seeds 17 23 29 --val-batches 8
    .venv\Scripts\python.exe scripts\moe_pilot.py --steps 300 --seeds 17 23 29 --val-batches 8 --json-out moe_pilot.json

Ham koşu kayıtları JSON çıktısında (seed başına val loss, BPB, parametreler,
FLOP, süre, uzman sayımları) saklanır.
