# Düşük Dereceli Optimizerlar: GaLore, ReLoRA, APOLLO, LISA

**Tarih:** 2026-12-20 · **Durum:** CPU pilotu (GPU kullanılmadı)
**Kod:** `src/bozkurt/lowrank_optim.py` · **Test:** `tests/test_lowrank_optim.py` ·
**Pilot:** `scripts/lowrank_pilot.py`

Bu not dört düşük dereceli / alt uzay optimizerının bu repodaki uygulamasını,
bellek muhasebesini ve küçük ölçekli CPU pilotunun sonuçlarını özetler. Amaç
kalite iddiası değil, mekanik bir karşılaştırmadır: aynı model, veri, token
bütçesi ve seed; metrikler val loss, gerçek UTF-8 BPB, optimizer state baytı ve süre.

**GPU VRAM ölçümü yapılmadı.** Pilot CPU'da koştu (`torch.cuda`'ya hiç
dokunulmadı); bellek yalnızca optimizer state'i için, hem teorik formülle hem
de CPU'da gerçek tensor boyutlarıyla ölçüldü.

---

## 0. Kısa cevap

- Dört yöntem de `torch.optim.Optimizer` arayüzüyle uygulandı: `step()`,
  `state_dict()`/`load_state_dict()`, `state_bytes()`, `theoretical_state_bytes()`.
- Pilot 1,8M parametreli bir modelde 300 adım, 3 seed ve rank 8/32 ile koştu.
  Seed başına val loss standart sapması büyük; yöntemler arası farkların çoğu
  bu gürültünün içinde kaldı ve **ayırt edilemez** olarak işaretlendi.
- Optimizer state kazancı gövde matrislerinde belirgin: AdamW gövde state'ine
  göre GaLore ~0,57×, ReLoRA ~0,17×, APOLLO/LISA ~0,07×. Toplam state'te kazanç
  daha küçük çünkü gömme/head bu pilotta tam-rank AdamW'de bırakıldı.
- Hiçbir yöntem "kazanan" ilan edilmedi; bu ölçek ve bütçe buna yetmez.

---

## 1. Uygulanan optimizerlar ve kağıtlardan sapmalar

Hepsi AdamW tabanlıdır: 2B matrisler alt uzayda, 1B parametreler (norm/skaler)
ve `use_lowrank=False` verilen gruplar tam AdamW durumuyla güncellenir.

| Yöntem | Fikir | Tutulan state (2B parametre başına) | Bu repodaki uygulama |
|---|---|---|---|
| **GaLore** (arXiv:2403.03507) | Gradyanın SVD ile en büyük r tekil vektörlerine izdüşüm; her k adımda yenileme | İzdüşüm matrisi P, alt uzayda m/v, (error feedback varsa tam boyutlu artık) | Parametre başına alt uzay; `update_proj_gap`; error feedback açık/kapalı; yenilemede Adam momentleri sıfırlanır |
| **ReLoRA** (arXiv:2307.05695) | Düşük-rank güncelleme A@B biriktir, periyodik merge | Yalnız A, B ve bunların Adam momentleri | Model kodu değişmez; merge `p += BA − B_eski A_eski` ile yerinde; merge'de faktörler ve momentler yeniden başlar |
| **APOLLO** (arXiv:2412.05270) | Rastgele izdüşüm + ikinci momentin ölçek tahmini | Sabit rastgele projeksiyon, alt uzayda m/v | APOLLO-Mini yaklaşımı: sabit QR izdüşümü, tek skaler ölçek `c = ort(g²)/ort(v)` |
| **LISA** (arXiv:2404.05662) | Katman bazlı önem örneklemesi + seyrek güncelleme | Rastgele projeksiyon, seçilen k koordinatta m/v + indeksler | Koordinat düzeyinde: her pencerede yeni rastgele alt uzay, |g|'ye göre top-k seçim; Adam yalnız seçilen k koordinatta |

**Belgelenmiş sadeleştirmeler (docstring'lerde de yazılı):**

- **GaLore:** Alt uzay her yenilendiğinde Adam momentleri sıfırlanır (yeni
  tabanda eski momentler anlamsızdır). Error feedback'in artığı tam boyutludur
  ve `state_bytes()` içinde sayılır; bu yüzden bellek kazancı kağıttaki
  "gradyan/moment tamamen alt uzayda" tablosundan küçüktür.
- **ReLoRA:** Taban ağırlığın ayrı kopyası yok; merge yerinde yapılır. Weight
  decay A/B'ye uygulanır. Bu, "optimizer-only" bir uygulamadır; modelde LoRA
  katmanı açmak gerekmez.
- **APOLLO:** **Tam makale değildir.** APOLLO-Mini'nin ruhu izlenir: sabit
  rastgele ortogonal izdüşüm, alt uzayda Adam ve ikinci moment için skaler
  ölçek düzeltmesi. Kağıttaki kanal bazlı ölçek, periyodik projeksiyon yenileme
  ve varyans düzeltmesi uygulanmadı.
- **LISA:** **Tam makale değildir.** LISA'nın katman bazlı önem örneklemesi
  koordinat düzeyine indirildi: rastgele alt uzay + büyüklük sırasına göre
  top-k seçim. Seçim penceresi `update_proj_gap` kadardır.

**Ortak isteğe bağlı bayraklar:**

- `subspace_norm=True`: Alt uzay güncellemesi `sqrt(max(m,n)/r)` ile ölçeklenir.
  P ortogonal sütunlu olduğu için `||P u|| = ||u||`; r×min koordinatı ~1 iken
  tam uzay RMS'i `sqrt(r/max)` kadar küçüktür. Ölçek, rank 8/32 ile tam-rank
  AdamW'yi aynı adım büyüklüğünde karşılaştırmak içindir; GaLore kağıdı bu
  ölçeği uygulamaz (LR ile telafi eder). Varsayılan kapalıdır; pilotta açıktır.
- `grad_centralize=True`: Adım öncesi `bozkurt.optimizer.centralize_gradients_`.

---

## 2. Bellek muhasebesi

`state_bytes()` optimizer durumundaki tensorlerin gerçek baytlarını toplar;
`theoretical_state_bytes()` aynı sayıyı şekil ve ranktan analitik hesaplar
(testler ikisinin eşitliğini doğrular). Model ağırlıkları ve gradyanlar
sayılmaz. m = max(shape), n = min(shape), r = etkin rank, N = parametre sayısı:

| Yöntem | 2B parametre state'i (fp32, bayt) | AdamW'ye oran (r ≪ n) |
|---|---|---|
| AdamW | 8·m·n | 1 |
| GaLore | 4·(m·r + 2·r·n + m·n)  (son terim error feedback) | ~1/2 |
| ReLoRA | 12·r·(m + n) | ~r/n |
| APOLLO | 4·(m·r + 2·r·n) | ~r/n |
| LISA | 4·m·r + 16·k, k = keep_frac·r·n (8 B indeks + 8 B m/v) | ~r/n |

Pilotun gövdesinde (rank 8) AdamW'nin 1,81 MB state'ine karşı ölçülen
değerler: GaLore 1,03 MB, ReLoRA 0,30 MB, APOLLO/LISA 0,12 MB. Gömme/head
tam-rank AdamW'de kaldığı için toplam state farkı küçüktür; gerçek
modellerde gövde payı büyüdükçe düşük-rank kazancı toplamda da büyür.

---

## 3. Pilot protokolü

- **Model:** `CausalTransformer`, d_model 96, 2 katman, 2 başlık, ffn 264 →
  1.799.136 parametre (gömme/head tied, 1,57M).
- **Veri:** `data/tokenized_v7/en/general`, 1 shard; son 4096 token doğrulama.
  Sözlük `data/v6_tokenizer/final_bpe_16k.vocab`.
- **Bütçe:** 300 adım × seq 128 × batch 2 = 76.800 token; her yöntem/rank/seed
  için aynı.
- **Seed:** 17, 1017, 2017 (3 seed).
- **Rank:** 8 ve 32 (AdamW rank'sız).
- **LR:** AdamW/GaLore/APOLLO/LISA 1e-3, ReLoRA 1e-2 (faktörler); warmup %5 +
  cosine, min LR %10. LR'ler tek seed'lik kısa bir ön taramayla seçildi, tam
  ızgara yok.
- **Yenileme:** GaLore/LISA `update_proj_gap=100`; ReLoRA `merge_every=100`.
- **Metrikler:** val loss (nat/token), gerçek UTF-8 BPB (metin tokenlarında
  toplam nat / toplam bayt / ln2; özel belirteçler hariç), optimizer state
  baytı (teorik + ölçülen), süre.
- **Ortam:** CPU (8 thread). **GPU VRAM ölçümü yapılmadı.**
- **Yeniden üretim:** `python scripts/lowrank_pilot.py --steps 300 --seeds 3 --ranks 8 32`

---

## 4. Sonuçlar

27 koşu (AdamW 3, her düşük-rank yöntem × rank 8/32 × 3 seed). Değerler
3 seed'in ortalaması ± örnek standart sapması. "Gövde state" yalnızca
düşük-rank grubun optimizer state'idir; "toplam state" gömme/head ve 1B
parametrelerin tam AdamW state'i dahildir.

| Yöntem | Rank | Val loss | BPB | Gövde state B | Toplam state B | State/param | Süre (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| AdamW (tam rank) | – | 7,2797 ± 0,1777 | 2,5730 ± 0,2104 | 1.806.368 | 14.393.144 | 2,000 | 12,2 ± 0,7 |
| GaLore | 8 | 7,3191 ± 0,1838 | 2,5857 ± 0,2137 | 1.027.584 | 13.614.336 | 1,892 | 15,5 ± 2,3 |
| GaLore | 32 | 7,3066 ± 0,1819 | 2,5815 ± 0,2120 | 1.400.832 | 13.987.584 | 1,944 | 19,4 ± 10,9 |
| ReLoRA | 8 | 7,3916 ± 0,1687 | 2,6080 ± 0,2123 | 299.520 | 12.886.272 | 1,791 | 11,0 ± 1,2 |
| ReLoRA | 32 | 7,4899 ± 0,2031 | 2,6297 ± 0,2207 | 1.198.080 | 13.784.832 | 1,915 | 18,5 ± 12,8 |
| APOLLO | 8 | 7,4000 ± 0,2010 | 2,6111 ± 0,2194 | 124.416 | 12.711.168 | 1,766 | 15,3 ± 8,5 |
| APOLLO | 32 | 7,3715 ± 0,1896 | 2,6017 ± 0,2162 | 497.664 | 13.084.416 | 1,818 | 10,6 ± 0,3 |
| LISA | 8 | 7,4041 ± 0,1866 | 2,6114 ± 0,2154 | 124.416 | 12.711.168 | 1,766 | 15,0 ± 9,8 |
| LISA | 32 | 7,3490 ± 0,1898 | 2,5937 ± 0,2159 | 497.664 | 13.084.416 | 1,818 | 12,6 ± 3,5 |

Ölçülen ve teorik state baytları dört optimizerın 24 koşusunda birebir eşleşti.
AdamW referansında ölçülen değer 56 B fazladır: torch parametre başına ayrı bir
0-dim `step` skaleri tutar (14 parametre × 4 B); tablodaki toplam ölçümdür.

**Eşleştirilmiş fark (aynı seed = aynı init ve aynı veri sırası).** Pozitif
değer AdamW'den kötü demektir; her satır 3 seed'in ortalaması ± standart sapması:

| Yöntem | Rank | Δ val loss | Δ BPB |
|---|---:|---:|---:|
| GaLore | 8 | +0,0394 ± 0,0090 | +0,0127 ± 0,0038 |
| GaLore | 32 | +0,0269 ± 0,0053 | +0,0085 ± 0,0018 |
| ReLoRA | 8 | +0,1119 ± 0,0253 | +0,0350 ± 0,0047 |
| ReLoRA | 32 | +0,2102 ± 0,0257 | +0,0566 ± 0,0103 |
| APOLLO | 8 | +0,1203 ± 0,0383 | +0,0380 ± 0,0141 |
| APOLLO | 32 | +0,0918 ± 0,0180 | +0,0287 ± 0,0073 |
| LISA | 8 | +0,1244 ± 0,0095 | +0,0384 ± 0,0050 |
| LISA | 32 | +0,0693 ± 0,0129 | +0,0206 ± 0,0058 |

### Bulgular

- **Seed std'si içinde her şey ayırt edilemez.** Val loss ortalamaları
  7,28–7,49 aralığında; seed standart sapması ~0,17–0,20. En iyi ve en kötü
  yöntem arasındaki fark bile yaklaşık bir standart sapma. Basit ortalama ± std
  ölçütüyle AdamW ile düşük-rank yöntemler **ayırt edilemez**.
- **Eşleştirilmiş analiz yönü netleştiriyor ama büyüklük küçük.** Aynı seed
  eşleştirildiğinde 24 düşük-rank koşusunun tamamı kendi AdamW ikizinden
  daha kötü (tüm farklar üç seed'de de pozitif). Farklar eşleştirilmiş std'ye
  göre tutarlı, ama mutlak büyüklük 0,03–0,21 nat; bu ölçekte "gerçek ama
  küçük" bir farktan fazlası söylenemez. **Kazanan ilan edilmedi.**
- **AdamW'ye en yakın: GaLore** (r32 +0,027, r8 +0,039). En uzak: ReLoRA r32
  (+0,21).
- **Rank etkisi yönteme bağlı:** rank 32, LISA (+0,124 → +0,069), APOLLO
  (+0,120 → +0,092) ve GaLore'da (+0,039 → +0,027) iyileşme; ReLoRA'da
  (+0,112 → +0,210) kötüleşme. ReLoRA'nın LR'si rank 8'de seçildiği için bu
  karşılaştırma ReLoRA aleyhine adil olmayabilir.
- **Bellek kazancı gövdede gerçek, toplamda küçük.** AdamW gövde state'ine
  (1,81 MB) göre: GaLore 0,57× (r8) / 0,78× (r32); ReLoRA 0,17× / 0,66×;
  APOLLO ve LISA 0,07× / 0,28×. Toplam state oranı yalnızca 0,88–0,97× çünkü
  gömme/head (parametrelerin %87'si) tam-rank AdamW'de. GaLore'un error
  feedback tamponu tam boyutlu olduğundan gövdede en pahalı düşük-rank
  yöntemdir.
- **Hız:** Ortam paylaşımlı CPU olduğu için süreler gürültülü (std 0,3–12,8 s,
  bazı koşular paralel testlerle çakıştı); güvenilir bir sıralama çıkarılamaz.
  GaLore adım başına ek matmul + SVD maliyetiyle en yavaş eğilimde.
- **BPB val loss ile aynı sırayı izliyor** (2,57–2,63); BPB mutlak değeri bu
  veride ~4,1 bayt/token oranıyla tutarlı.
- **GPU VRAM ölçümü yapılmadı;** yukarıdaki bellek sayıları yalnızca optimizer
  state'idir (CPU'da ölçüldü).

---

## 5. Sınırlar

- **CPU ve küçük ölçek:** 1,8M parametreli model, 76.800 token, 300 adım.
  Büyük ölçekte alt uzay yöntemlerinin davranışı farklı olabilir; bu pilot
  yön bile vermez.
- **Tek veri kategorisi:** yalnız `en/general`. TR/kod/matematik yok.
- **Seed gürültüsü:** 3 seed ile standart sapma büyük; küçük farklar
  ayırt edilemez. Daha fazla seed gerekir.
- **LR ayarı:** Her yöntem için tek LR; tam ızgara taranmadı. Özellikle
  APOLLO/LISA rastgele izdüşümde daha iyi bir LR'ye sahip olabilir.
- **Kısa koşu:** Düşük-rank yöntemlerin merge/yenileme avantajı uzun koşuda
  ortaya çıkar; 300 adım ReLoRA'da yalnız 3 merge demektir.
- **Gömme tam-rank:** Düşük rank yalnız gövdeye uygulandı; toplam state
  farkının küçük olmasının nedeni budur.
- **Sadeleştirilmiş APOLLO/LISA:** Tam makale değiller (bkz. §1); sonuçlar
  orijinal algoritmaların kanıtı sayılmaz.
- **Tek dizi uzunluğu ve batch:** seq 128, batch 2.
- **Bellek:** Yalnız optimizer state'i; aktivasyonlar, master ağırlıklar ve
  gradyanlar sayılmadı. GPU'da gerçek VRAM ölçülmedi.

---

## 6. Kaynaklar

1. Zhao et al., *GaLore: Memory-Efficient LLM Training by Gradient Low-Rank Projection*, ICML 2024, arXiv:2403.03507.
2. Lialin et al., *ReLoRA: High-Rank Training Through Low-Rank Updates*, 2023, arXiv:2307.05695.
3. Zhu et al., *APOLLO: SGD-like Memory, AdamW-level Performance*, 2024, arXiv:2412.05270.
4. Pan et al., *LISA: Layerwise Importance Sampling for Memory-Efficient Large Language Model Fine-Tuning*, 2024, arXiv:2404.05662.
5. Loshchilov & Hutter, *Decoupled Weight Decay Regularization*, ICLR 2019, arXiv:1711.05101.
