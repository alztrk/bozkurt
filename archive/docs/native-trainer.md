# Native Eğitim Motoru — Temel (CPU'da doğrulanabilir parçalar)

**Durum:** Bu turda `native/trainer/` crate'i kuruldu: batcher, statik plan,
workspace, checkpoint ve AdamW CPU'da doğrulandı (35 test). GPU yolları
aşağıda **plan** olarak işaretlidir ve bu turda çalıştırılmadı.

**Kapsam sınırı:** Mevcut ortak CUDA Engine (`native/cuda/engine`) ve Rust FFI
altyapısı olduğu gibi kullanılacaktır; bu turda `native/cuda/engine` altına
dokunulmadı. GPU bu turda kullanılmadı (başka bir ajan GPU'daydı; CUDA koşusu
yok).

## Mimari şeması (metin)

```text
 data/tokenized_v7/*.btok                 native/trainer/src/
 (BTID v2, u16 LE, BOS..EOS)             ┌──────────────────────────────┐
          │ mmap                         │ batcher   shard sırası,     │
          ▼                              │          packing, segment,   │
 ┌──────────────────┐  PackedBatch      │          loss maskesi,       │
 │ BTID shard seti  │ ───────────────►  │          state/restore       │
 └──────────────────┘  input_ids       └──────────────┬───────────────┘
                       targets                        │
                       loss_mask                      ▼
                       segment_ids            ┌──────────────────────┐
                                              │ plan   katman listesi │
                                              │        tensor şekilleri│
                                              │        bellek muhasebesi│
                                              └──────────┬───────────┘
                                                         │ Request listesi
                                                         ▼
                                              ┌──────────────────────┐
                                              │ workspace 256B hizalı │
                                              │ ömür tabanlı yeniden  │
                                              │ kullanım, tepe bellek │
                                              └──────────┬───────────┘
                                                         │ ofsetler
                                                         ▼
                       geri yayılım (GPU planı) ──► gradyanlar
                                                         │
                                                         ▼
 ┌──────────────────┐    TrainState + optimizer durumu  ┌──────────────────────┐
 │ checkpoint       │ ◄──────────────────────────────── │ optimizer (AdamW)   │
 │ safetensors+meta │                                   │ m, v, bias correction│
 └──────────────────┘                                   └──────────────────────┘
```

## Bu turda tamamlanan parçalar (CPU'da doğrulanabilir)

| Modül | İçerik | Doğrulama |
| --- | --- | --- |
| `batcher.rs` | BTID v2 mmap okuyucu; dizin/manifest girdisi; shard yolu sırası; döküman akışını satırlara paketleme; boşluğa sığmayan dökümanı yeni satırda başlatma; `seq_len`'den uzun dökümanı satırlara bölme; segment kimliği ve kayıp maskesi; `PackingState` ile deterministik resume; epoch sarması | segment sınırları, packing boşlukları, uzun döküman, shard sırası, resume eşitliği, bozuk shard reddi, gerçek V7 verisi (16.481 shard, 16.624.835.643 token, vocab 16.384) |
| `plan.rs` | 50m/150m ön ayarları; katman listesi (gömme, her blok için dikkat + FFN, final norm, tied LM başlığı); tensor şekilleri; parametre/aktivasyon baytları; ömür modeliyle workspace'e besleme | 50m = 50.148.864 parametre, 150m = 149.894.400 parametre (`config.py` analitik formülüyle birebir); QKV `[1536, 512]`, FFN `[2816, 512]` / `[512, 1408]` |
| `workspace.rs` | 256B hizalama; istekleri (ad, bayt, ilk adım, son adım) en-iyi-uyumla yerleştirme; serbest blok birleştirme; tepe bellek muhasebesi; isimli dilim görünümleri (`&[u8]`, `&mut [f32]`) | hizalama, yeniden kullanım, çakışma denetimi, geçersiz istek reddi |
| `checkpoint.rs` | safetensors yaz/oku (F32/U8/I64); başlık 8B hizalı; atomik `.tmp` + rename; aralık ve tam kapsama doğrulaması; `TrainState` metadata (adım, seed, scheduler LR, shard/token konumu); f64 bit-tam saklama | Rust roundtrip; ham dosya düzeni; bozuk dosya reddi; PyTorch `safetensors` kütüphanesiyle okuma (bir defaya mahsus çapraz kontrol); yarıda kesip yükleme eşitliği |
| `optimizer.rs` | CPU dilimleri üzerinde tek geçişli fused AdamW; decoupled weight decay; bias correction; `m`/`v` checkpoint kaydı | PyTorch `torch.optim.AdamW` ile üretilmiş sabit referans değerler (iki adım, testte torch çağrılmaz); durum roundtrip'i |
| `lib.rs` | modül bağlantıları ve yeniden dışa aktarımlar | derleme |

**Test sayısı:** `cargo test --release` → 35 test, 35 geçti, 0 başarısız
(+ 0 doc-test).

### Packing politikası (özet)

1. Dökümanlar BOS..EOS olarak shard/yol sırasıyla akar.
2. Satıra sığan dökümanlar ardı ardına eklenir.
3. Sıradaki döküman boşluğa sığmıyorsa boşluk `PAD` ile doldurulur ve döküman
   bir sonraki satırda başlar.
4. `seq_len`'den uzun döküman satırlara bölünür; segment satırlar arasında
   sürer (devam satırı BOS ile başlamaz).
5. Kayıp maskesi `1` yalnızca hedefin aynı segmentte ve satır içinde olduğu
   konumlardadır; segment sonu, satır sonu ve pad konumları `0`'dır.

## GPU gerektirenler (plan)

> Bu başlıklar bu turda **yapılmadı**; GPU serbest olduğunda ele alınacak.

- **cuBLASLt entegrasyonu (plan):** GEMM plan önbelleği, epilogue füzyonu
  (bias/GELU/SwiGLU), f16/bf16 seçimi; mevcut CUDA Engine C ABI'si üzerinden
  çağrı sarmalayıcıları.
- **Mixed precision (plan):** bf16 ileri/geri, fp32 ana ağırlıklar ve
  momentler, kayıp ölçekleme politikası; PyTorch `autocast` semantiğiyle
  karşılaştırma.
- **CUDA Graphs (plan):** sabit şekilli adım için yakalama/yeniden oynatma;
  bellek havuzu ile grafik ömrü uyumu.
- **Native eğitim döngüsü (plan):** `batcher` → plan → workspace →
  ileri/geri (engine FFI) → gradyan biriktirme/kırpma → `optimizer` →
  `checkpoint`; LR çizelgesi `train.py::_lr_at` ile aynı (warmup + kosinüs,
  min LR = %10).
- **50m/150m benchmark (plan):** token/s, tepe VRAM, MFU; PyTorch `train.py`
  ile aynı veri ve adım sayısında karşılaştırma.
- **Dikkat çekirdekleri (plan):** pencere/global softmax dikkat ileri/geri;
  mevcut engine'de SwiGLU ve WKV-7 var, pencere dikkat yolu eklenecek.
- **GPU AdamW çekirdeği (plan):** buradaki CPU algoritmasının birebir aynısı
  (fused, tek geçiş); sayısal eşitlik CPU testiyle sabitlenmiş referansa karşı
  doğrulanacak.

## PyTorch ile aynı matematiksel semantik notu

- **AdamW:** `torch.optim.AdamW` (amsgrad kapalı) formülü:
  `p ← p·(1 − lr·wd)`; `m ← m + (1−β₁)(g − m)`;
  `v ← β₂v + (1−β₂)g²`; `p ← p − (lr/(1−β₁ᵗ))·m/(√(v/(1−β₂ᵗ)) + ε)`.
  Weight decay L2 gradyanına eklenmez, parametreye ayrı uygulanır. Eleman
  aritmetiği f32, skalerler f64 hesaplanıp f32'ye çevrilir; test sabitleri
  PyTorch CPU çıktısından üretilmiştir ve testte torch çağrılmaz.
- **Kayıp:** `train.py` ile aynı çapraz entropi; maskeli yolda normalizasyon
  maskeli token sayısına göredir (`sum(CE·mask) / max(mask.sum(), 1)`).
- **Hedefler:** bir sonraki token kaydırması; segment sınırında hedef
  maskelenir (dökümanlar arası geçiş kayba girmez). Bu, `completion_only`
  maskesiyle aynı "yok say" semantiğidir.
- **Örnekleme farkı:** Python `TokenBatcher` rastgele pencere örnekler
  (yer değiştirmeli); native batcher sıralı akışı paketler ve epoch sonunda
  başa döner. Aynı veri kümesi üzerinde dağılım eşdeğerdir; native taraf
  imleç sayesinde birebir resume edilebilir.
- **Satır sonu:** paketlenmiş satırın son konumunda hedef satır içinde
  olmadığından maskelenir (satır başına 1 token). Klasik pencere yaklaşımında
  bu token bir sonraki pencerede yer alır; kayıp farkı `1/seq_len` mertebesindedir.

## Dosyalar

```text
native/trainer/
  Cargo.toml
  src/lib.rs          modül bağlantıları
  src/batcher.rs      V7 BTID + sequence packing
  src/plan.rs         statik yürütme planı
  src/workspace.rs    aktivasyon workspace allocator'u
  src/checkpoint.rs   safetensors + metadata
  src/optimizer.rs    fused AdamW (CPU)
  src/test_support.rs yalnızca testler için geçici dizin
docs/native-trainer.md bu belge
```

## Çalıştırma

```powershell
cd native/trainer
cargo test --release
cargo build --release
```

Bağımlılıklar: `memmap2` (shard mmap) ve `serde_json` (safetensors başlığı).
