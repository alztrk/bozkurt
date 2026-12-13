# Bozkurt Dokümantasyon ve Proje Tutarlılığı İncelemesi

**Tarih:** 13 Aralık 2026
**Kapsam:** `README.md`, `docs/proje.md`, `research/` altındaki 10 dosya
(`transformer-nedir`, `dense-vs-moe`, `kv-cache-context-memory`,
`turboquant-improvements`, `training-memory-128k`, `dflash-mtp`,
`transformer-research-2026`, `review-qwen-comparison`,
`review-gemma-comparison`, `matrix-representation-options`) ve
`src/bozkurt/` altındaki bütün modül docstring'leri.

**Yöntem:** Her doküman iddiası ilgili kod satırıyla karşılaştırıldı;
ayrıca aşağıdaki doğrulamalar çalıştırılarak yapıldı:

- `MODEL_SIZES` içindeki 6 boyutun analitik parametre sayısı bağımsız
  hesaplandı ve `docs/proje.md` tablosuyla karşılaştırıldı (6/6 birebir).
- Analitik sayı, 9 farklı opsiyonel konfigürasyon varyantında
  (QK-norm, sandwich-norm, gated attention, GQA-2, MTP-2, gömme ölçeği,
  yarı RoPE, NoPE, softcap ve hepsi birlikte) `CausalTransformer`
  gerçek parametre sayısıyla karşılaştırıldı (hepsinde fark 0).
- KV-cache tablosu, dikkat-FLOP-paylaşım tablosu, optimizer/logit bellek
  tabloları ve şaşkınlık (`exp(kayıp)`) değerleri formüllerinden yeniden
  hesaplandı.
- `python -m unittest discover -s tests` çalıştırıldı: **85 testin
  tamamı yeşil** (1,85 sn).
- `src/` içinde `compile`, nicemleme, MoE/router, DFlash ve chunked
  cross-entropy aramaları yapıldı (sonuçlar aşağıda).

Kod değiştirilmedi; bu dosya yalnızca inceleme raporudur.

---

## Yönetici özeti

Sayılar güvenilir, durum anlatıları değil. Parametre, KV ve bellek
tablolarının tamamı yeniden hesaplamayla doğrulandı; asıl sorun,
dokümanların çoğunun kodun **v0.1 anlık görüntüsüne** göre yazılmış
olması ve kod o noktayı çoktan geçtiği hâlde metinlerin "henüz yok /
ileride eklenecek" diliyle kalmasıdır. Buna ek olarak en kritik mimari
kararlardan biri (MoE kolunun iptali) araştırma dosyalarının yarısında
hâlâ "750M/1B'de deney kolu olarak açılacak" diye anlatılmaktadır.
Doküman setinin ikinci temel sorunu hacimdir: aynı aday teknolojiler
(GQA, QK-norm, kısmi RoPE, kapılı dikkat, MTP, Muon) üç ayrı dosyada
neredeyse aynı listelerle tekrarlanmaktadır.

---

## 1. Kod–doküman uyumsuzlukları (önem sırasına göre)

### U1 — Sürüm planı (v0.1–v1.0) ile kodun gerçek durumu örtüşmüyor

`research/transformer-nedir.md:151-165` sürüm planını gelecek zamanıyla
verir ("yazılacak", `:6`). Kodun bugünkü durumu:

| Plan maddesi | Dokümandaki anlatı | Kodun gerçeği | Doğrulama |
| --- | --- | --- | --- |
| v0.1 temel gövde | `transformer-nedir.md:157` | Tamamlandı, aşıldı | `model/transformer.py` (590 satır); 85 test yeşil |
| v0.2 KV cache + üretim | `transformer-nedir.md:158` | Tamamlandı; üstelik statik cache, beam search, tekrar cezası, sol-pad eleme de var | `transformer.py:197-498`, `attention.py:37-104` |
| v0.3 SDPA/flash backend seçimi, `torch.compile` uyumu, YaRN | `transformer-nedir.md:159` | Kısmen: YaRN var (`rope.py:42-67`, `config.py:57-60`); ama açık backend seçimi ve `compile` **yok** — SDPA varsayılan backend'le çağrılıyor (`attention.py:224-259`) | `src/` içinde `compile`/`backend` araması sonuçsuz |
| v0.4 GQA | `transformer-nedir.md:160` | Kodda var ama **varsayılan kapalı**: `n_kv_heads=None` → MHA (`config.py:41,113-114`); altı boyutun hiçbiri GQA kullanmıyor (`config.py:186-193`) | `config.py`, `tests/test_config.py:52-67` |
| v0.5 kademeli bağlam uzatma (32k→128k) | `transformer-nedir.md:161` | Kod tarafı yok: aile en fazla 8192 (`config.py:192`); ince ayar hattı yok | `MODEL_SIZES` |
| v1.0 MTP + DFlash | `transformer-nedir.md:162` | MTP yarı tamam: başlıklar + `forward_with_mtp` + `generate_speculative` var (`mtp.py`, `transformer.py:166-195,463-564`) ama eğitim kaybına bağlı değil; **DFlash kodu hiç yok** | `src/` içinde `DFlash` araması sonuçsuz |

Karışıklığı artıran ikinci katman: kodun kendi sürüm etiketleri de
birbirini tutmuyor — `pyproject.toml:7` ve `src/bozkurt/__init__.py:3`
sürüm `0.1.0`; `model/transformer.py:1` kendini "v0.2" diye tanıtıyor;
`attention.py:1` ve `config.py:40` "v0.4" diyor; `model/__init__.py:1`
hâlâ "v0.1'den itibaren aşamalı kuruluyor". Aynı kod tabanında üç farklı
sürüm etiketi yan yana duruyor.

Aynı bayat gelecek zamanı `README.md:11-12` ("her şey adım adım sıfırdan
yeniden yazılacak"), `README.md:62-70` (yeniden kurulum sırası, 4. madde
transformer'ı gelecek iş gibi listeliyor) ve `docs/proje.md:157-158`
("önce transformer tasarlanacak (v0.1)") içinde de görüyoruz;
`docs/proje.md:175-185`'teki "Sıra" listesinde yalnızca 1. madde
"yapıldı" işaretli, oysa 4. madde (transformer) özünde tamamlanmış ve
2–3. maddeler (veri hattı, tokenizer) hiç başlamamıştır — listenin
durumu güncel değildir.

### U2 — MoE iptal kararı araştırma dosyalarının yarısında hâlâ "deney kolu" diye anlatılıyor

Karar: MoE kolu **tamamen iptal**, büyük boyutlar dâhil
(`docs/proje.md:85-87`). Buna karşın:

- `research/dense-vs-moe.md:4` başlık güncellemesi iptali söylüyor ama
  dosyanın kendi **§4 Karar bölümü (satır 156-173)** hâlâ "750M ve 1B'de
  MoE deney kolu açılır" (`:158-159`), "uzman sayısı gibi alanlar
  `ModelConfig`'e opsiyonel eklenir" (`:164-166`) ve yeniden
  değerlendirme tetikleyicileri (`:167-169`) içeriyor. Aynı dosya kendi
  içinde çelişiyor; tetikleyici maddesi fiilen iptal edilmiş bir kararı
  hayatta tutuyor. (Kodda uzman alanı da yoktur:
  `src/` içinde `expert`/`router` araması sonuçsuz — `:164-166`'daki
  plan gerçekleşmemiştir ve iptal sonrası gereksizdir.)
- `research/transformer-research-2026.md:10` — "MoE yalnızca 750M/1B'de
  deney kolu"; ayrıca `:43-44` ve `:340-341` aynı çerçeveyi tekrarlıyor.
- `research/review-qwen-comparison.md:65` — "MoE kapısı 750M/1B'de …
  deney kolu olarak açık (`docs/proje.md`)"; `:223-229` (§4 madde 9)
  MoE deseninin "ileride" alınacağını yazıyor.
- `research/review-gemma-comparison.md:70` — aynı anlatı karakter
  tablosunda.

Buna karşılık `transformer-nedir.md:162,183` ve `dflash-mtp.md:4`
iptali doğru yansıtıyor. Yani 10 dosyadan 4'ü kararın eski hâlini,
2'si yeni hâlini anlatıyor; okuyucu hangi dosyaya bakarsa o cevabı
alıyor. Bu, tek başına en düzeltme gerektiren tutarlılık sorunudur.

### U3 — `config.py`'deki 17 opsiyonel alan hiçbir ana dokümanda belgelenmemiş

`docs/proje.md:189-202` ve `README.md` yalnızca çekirdek alanları
listeler (boyutlar tabloda doğru, bkz. §2). Oysa `config.py:40-60`
aşağıdaki alanları tanımlar ve hepsinin varsayılanı "kapalı"dır:

`n_kv_heads`, `attention_window_size`, `global_layer_interval`,
`global_rope_base`, `qk_norm`, `sandwich_norm`,
`scale_embedding_by_sqrt_d`, `gated_attention`, `rope_fraction`,
`nope_layer_interval`, `final_logit_softcap`,
`gradient_checkpointing`, `mtp_depth`, `rope_scaling` (+ `yarn_beta_*`,
`original_max_seq_len`).

Bu alanlardan hiçbiri `docs/proje.md`, `README.md` içinde geçmiyor
(arama sonuçsuz). Sonuçlar:

- Yeni başlayan, altı boyutun **hiçbirinin** bu alanları
  kullanmadığını bilemez; tablodaki parametre sayıları yalnızca
  "hepsi kapalı" durumunda geçerlidir (doğrulandı: varyantlar sayıyı
  değiştiriyor, örn. GQA-2 ile 50M 45,0M'a iniyor).
- Her alanın hangi sürüme ait olduğu da belirsiz: yalnızca ilk grup
  "(v0.4 …)" diye etiketli (`config.py:40`); `rope_fraction`/NoPE/
  softcap/checkpointing/MTP/YaRN satırlarında (`:50-60`) sürüm etiketi
  yok. `transformer-nedir.md` planı bunları v0.3 (YaRN), v0.4 (GQA),
  v0.5 (uzun bağlam), v1.0 (MTP) diye dağıtırken kod hepsini tek
  blokta topluyor.
- `config.py:14-15` docstring'i ayrıca bayat: "parametre sayısı
  transformer henüz yazılmadan önce analitik hesaplanır; ileri aşamada
  gerçek modelle karşılaştırılarak doğrulanacaktır" — oysa doğrulama
  yapıldı (bu inceleme: 9 varyantta fark 0; `tests/test_config.py`
  ve `tests/test_transformer.py:20`).

### U4 — Qwen ve Gemma karşılaştırma dosyaları v0.1 anlık görüntüsünü "bugün" diye anlatıyor

İki dosya da 13 Aralık 2026 tarihli ve kodun o günkü hâline göre
yazılmış; kod aynı gün ilerlediği için şu satırlar artık yanlış:

`research/review-qwen-comparison.md`:

- `:62` — "KV önbelleği yok" → var (`attention.py:24-104`,
  `transformer.py:304-324` statik cache ile üretim).
- `:64` — "QK-norm yok" → opsiyonel bayrak var, varsayılan kapalı
  (`config.py:46`, `attention.py:130-157`). "Yok" ile "bayrak var ama
  kapalı" aynı şey değil; A/B kararı için fark önemli.
- `:67` — "`forward` yalnızca logit döner" → `use_cache=True` /
  `static_cache` ile `(logitler, cache)` döner
  (`transformer.py:109-164`); `forward_with_mtp` ayrıca gelecek-token
  logitleri döner (`:166-195`).
- `:252-253` — kaynakça notu "v0.1 bileşenleri doğrulandı" diyor.

`research/review-gemma-comparison.md`:

- `:23` — "bizde v0.1'de henüz MHA" → GQA + hibrit pencere kodu var
  (varsayılan MHA; bkz. U1).
- `:59` — "Kayan pencere yok" → `attention_window_size` +
  `global_layer_interval` var (`config.py:42-43,116-126`,
  `attention.py:192-197,238-239`).
- `:62` — "Tek RoPE, taban 10.000 sabit … tüm katmanlarda aynı" →
  `global_rope_base` + `rope_fraction` + `nope_layer_interval` var
  (`config.py:44,51-52,128-149`); Gemma'nın çift tabanlı deseni
  tam da uygulanmış durumda.
- `:63` — "2 RMSNorm … QK-norm yok; gömme ölçeği yok" → üçü de bayrak
  olarak var (`sandwich_norm`, `qk_norm`, `scale_embedding_by_sqrt_d`;
  `config.py:46-48`, `block.py:19-24`, `attention.py:130-131`,
  `transformer.py:82-83`).
- `:68` ve `:70` — "v0.1'de KV cache yok (v0.2)" ve "MTP ancak üretim
  hızı aşamasında konuşulur" → ikisi de kodda mevcut.

Bu iki dosyanın §4 öneri listeleri ("alabileceklerimiz") de kısmen
uygulanmış durumdadır (bkz. §3); dosyalar "tarihsel karar girdisi"
olarak etiketlenmeden okunursa okuyucu uygulanmış şeyleri yeniden
önerme durumunda kalır.

### U5 — Modül docstring'leri kodun gerisinde

- `model/transformer.py:1-9` — yalnızca v0.2 imzasını anlatıyor.
  `forward`'ın gerçek imzası `static_cache` ve `attention_mask`
  parametrelerini de içerir (`:115-116`); dokümanda yok. `generate`
  için sayılanlar "greedy veya sıcaklık/top-k" (`:8`) — oysa beam
  search (`:330-461`), tekrar cezası (`:566-578`), sol-pad eleme
  (`:231-268`) ve `generate_speculative` (`:463-498`) de var.
  Docstring, dosyanın yaklaşık yarısını kapsamıyor.
- `model/block.py:1` — "ön-norm dikkat + ön-norm FFN" belleği doğru
  ama `sandwich_norm` ek normlarını (`:19-24,41-45`) ve gradient
  checkpointing yolunu (`:73-82`) anmıyor.
- `model/rope.py:1-10` — rotate-half düzeni anlatılıyor; YaRN/NTK-by-parts
  ve `attention_scale` (`:42-67`) docstring'de hiç yok. `cos_sin`
  docstring'i de (`:77`) ölçeklemeyi anmıyor.
- `model/attention.py:1` — sürüm etiketi "v0.4" ama aynı paketin
  `transformer.py:1`'i "v0.2"; hibrit pencerenin KV budanması
  (`:192-197`) docstring'de yok.
- `model/mtp.py:3-5` — "Başlıklar eğitimde ek kayıp olarak …
  kullanılabilir" gelecek zamanlı; kodda bu başlıkları eğiten hiçbir
  kayıp fonksiyonu yok (`forward_with_mtp` yalnızca logit üretir,
  `transformer.py:188-195`). Docstring okuyucuya var olmayan bir
  eğitim yolunu varmış gibi gösteriyor.
- `__init__.py:1` — "iskelet aşamasında" ifadesi artık yanlış;
  `__version__ = "0.1.0"` (`:3`) de U1'deki sürüm karmaşasının parçası.

### U6 — MTP maliyet iddiası ile başlık tasarımı örtüşmüyor

`research/transformer-research-2026.md:249-256` paralel MTP
başlığının "tied embedding ile paylaşılırsa parametre maliyeti
sıfırdır" diyor (koşullu ifade doğru). Ama koşul kodda sağlanmıyor:
her `MTPHead` kendi `d×d` projeksiyonunu ve normunu taşıyor
(`mtp.py:18-19`); 50M'de başlık başına 262.656 parametre
(`config.py:168` analitik sayımı bunu doğru sayıyor — yani sayı
tutarlı, iddia koşulu karşılanmamış). Dosyanın öneri maddesi
(`:333-336`, "150M pilotunda A/B") bu projeksiyon maliyetini hesaba
katmadan yazılmış gibi okunuyor; küçük de olsa ek bir düzeltme notu
gerekir (başlık başına ~0,5M parametre 50M'de ~%0,5).

### U7 — `matrix-representation-options.md` silinmiş ilk koşunun ölçümlerini bugünün modeli gibi sunuyor

Dosya 4 Aralık 2026 tarihli, sıfırlama öncesi (`:3`). Sorunlar:

- `:10` ve `:58` — "BF16, FlashAttention 2 ve derlenmiş model-kayıp
  yolu zaten ölçüldü", "batch 8'de ~52,4K token/s … tepe bellek
  ~2,82 GiB" ve "Model README'sindeki batch 8 BF16 ölçümü" diyor.
  O README ve o kod 13 Aralık'ta silindi (`README.md:7-9`); yeni
  repoda bu ölçümleri üretecek benchmark betiği yoktur
  (`scripts/` yalnızca `check_env.py` ve `smoke_forward.py` içerir).
  Ölçümler ilk koşuya ait tarihsel kayıttır ama dosya bunu
  söylemiyor; `README.md:19` ve `docs/proje.md:172` dosyayı
  "aktif bilgi bankası" diye listeliyor.
- `:4` — "birincil eğitim ortamı Colab" diyor; güncel plan yerel
  12 GB + bulut (`docs/proje.md:209-210`). Çelişki değil ama bayat.
- `docs/proje.md` bu dosyaya hiç atıf vermiyor (yalnızca dizin
  tablosunda adı geçiyor); yani fiilen yetim bir belge.

### U8 — Rust araçları "çalışıyor" algısı ile gerçek iskelet durumu farklı

`README.md:55` `native/` için "`tokenizer` ve `filter` binary'leri"
der; `:59-60` "her iki Rust binary'si derlenip çalışıyor" diye
doğrulanmış gibi yazar. Gerçekte her ikisi de 3 satırlık yerine
geçen (stub) programıdır: yalnızca "henüz uygulanmadı" yazdırırlar
(`native/src/bin/tokenizer.rs:1-3`, `filter.rs:1-3`). "Derlenip
çalışıyor" teknik olarak doğru ama `docs/proje.md:11-12,75-78`'deki
"Rust ile geliştirilir / geliştirilecek" anlatısıyla birlikte
okunduğunda işlevsel araç varmış izlenimi veriyor. Aynı şekilde
`src/bozkurt/dataset/__init__.py:1-5` doğru biçimde iskelet olduğunu
söylüyor — Rust tarafında da aynı açıklık beklenirdi.

### U9 — Küçük ama yanıltıcı maddeler

- **Özel token kimlikleri tanımsız.** `config.py:66` sözlüğün "256 bayt
  + 4 özel kimlik" olduğunu söylüyor ama hangisinin BOS/EOS/PAD/UNK
  olduğu hiçbir dokümanda ve docstring'de yazmıyor. Kod EOS=257,
  PAD=258 kullanıyor (`transformer.py:204,206,468-469`) fakat 256 ve
  259'un anlamı repoda tanımlı değil. Tokenizer adımı başlamadan
  önce bu sözleşmenin yazılması gerekir (bkz. §4).
- **`kv-cache-context-memory.md:48-49`** — "asıl eğitim duvarı Bölüm
  3'teki act. parametre durumlarıdır" cümlesi bozuk bir atıftır:
  Bölüm 3 çıkarım azaltma teknikleridir; eğitim bellek duvarı ayrı
  dosyadadır (`training-memory-128k.md`). Cümle ayrıca yarım kalmış
  görünüyor ("act." kısaltması açımlanmamış).
- **`kv-cache-context-memory.md:163-164`** — "boyut başına KV/token
  tablosu testlerle sabitlenecek" vaadi: testlerde KV/token *boyut*
  tablosunu sabitleyen bir test yoktur (cache eşdeğerliği testleri
  var: `tests/test_transformer.py:172-297`; GiB tablosu testi yok —
  arama sonuçsuz).
- **`training-memory-128k.md:107-109`** — "v0.3'e eklenecekler:
  gradient checkpointing anahtarı" diyor; anahtar artık var
  (`config.py:54`, `block.py:25,73-82`) ama parçalı cross-entropy
  hâlâ yok. Madde yarı bayat.
- **GQA adlandırma belirsizliği.** `review-qwen-comparison.md:70,77-79`
  "GQA-8" derken 32Q/8KV oranını (4×) kastediyor; diğer dosyalar
  "kv=2" (16×) üzerinden konuşuyor (`kv-cache…:60-62,135`).
  "GQA-8" bir yerde 8 KV başlığı, başka literatürde 8 grup oranı
  demek; dosyalar tanım vermeden kullanıyor, okuyucu 4× ile 16×
  arasında gidip gelebilir.
- **`README.md:19` ve `docs/proje.md:172`** — `research/` parantezi
  yalnızca "(matris temsili seçenekleri, dense–MoE araştırması)"
  diyor; diğer 8 dosya hiç anılmıyor. Dizin tablosu bilgi bankasının
  indeks işlevini göremiyor (bkz. §4).
- **`docs/proje.md:5`** — "Bu döküman projenin tek kaynağıdır" iddiası;
  pratikte kararlar 10 araştırma dosyasına ve koda dağılmış durumda
  (U2 bunun kanıtı). İddianın ya yumuşatılması ya da gerçekten tek
  kaynağa bağlanması gerekir.

---

## 2. Sayı iddialarının tutarlılığı

Bağımsız yeniden hesaplamayla doğrulananlar (hepsi tutarlı):

| İddia | Kaynak | Doğrulama sonucu |
| --- | --- | --- |
| Altı boyutun parametre sayıları (50.148.864 … 1.009.858.560) | `docs/proje.md:197-202` | `config.py` analitik değerleriyle 6/6 birebir; 50M ayrıca `tests/test_config.py:22` ile ilk koşuya kilitli |
| Analitik sayı = gerçek model sayısı | `config.py:151-169` | Varsayılan + 9 varyantta fark 0 (bu inceleme) |
| FFN oranı 2,75×, head_dim 64, sözlük 16.384 | `docs/proje.md:189-191` | `config.py:21-27` ile birebir |
| Bağlam kademeleri 2048/2048/4096/4096/8192/8192 | `docs/proje.md:195-207` | `config.py:186-193` ile birebir; "iki boyda bir ikiye katlanma" ifadesi doğru |
| KV/token tablosu (26 KiB … 152 KiB; @128k 3,25 … 19,00 GiB) | `kv-cache…:34-41` | Formül `2×katman×KV başlığı×64×2 bayt` ile 6/6 doğru |
| 1B @128k KV ≈ 19 GiB; GQA kv=2 ile 16× → 1,18 GiB (%93,8) | `docs/proje.md:137-141`, `kv-cache…:131-138` | Doğru. Not: GQA tek başına zaten %93,8 verdiği için "%90 hedefi bileşimle tutar" çerçevesi üst üste biniyor; çarpımlar ayrıca tutarlı |
| Eğitim belleği: 16 bayt/param tablosu (0,75 … 15,05 GiB) | `dense-vs-moe.md:125-132` | 6/6 doğru (gerçek parametre sayılarıyla) |
| Optimizer durumları (1B'de AdamW 7,5 GiB; 8-bit/Muon ~1,9 GiB) | `training-memory…:23-29` | Doğru |
| Logit tablosu (128k'da bf16 4 GiB + fp32 kopya 8 GiB = 12 GiB) | `training-memory…:49-56` | Doğru |
| Dikkat FLOP payı (%35→%97 vb.) | `training-memory…:74-81` | Dosyanın kendi formülü `6N+12·L·d·T` ile 12/12 doğru |
| Şaşkınlıklar `exp(kayıp)` | `docs/proje.md:217-220` | 26,95 / 139,86 / 32,40 / 33,18 — üçü birebir; 139,86, kayıp daha fazla ondalıkla hesaplanmış olmalı (yeniden hesap 139,91; fark önemsiz) |
| İlk koşu: 157K adım, ~1,29B token, derlem 1,37B | `docs/proje.md:18-19` | 8×1024×157K = 1,286B ile tutarlı — ama batch ve bağlam (`dense-vs-moe.md:115`'te geçen 8×1024) `proje.md`'de yazmadığı için okuyucu bunu doğrulayamaz; ima yoluyla tutarlı |

Doğrulanamayanlar (repodan bağımsız, kaynak göstermeden güvenilen):
FLAME-MoE token sayıları (`dense-vs-moe.md:69-77`), Qwen/Gemma model
kartı sayıları (iki review dosyasının tamamı), "yoğun eğitim tavanı
~51 TFLOP" (`docs/proje.md:48-49`), DFlash hızlanma çarpanları
(`dflash-mtp.md:42-46`). Bunlar kodla çelişmiyor; yalnızca bu
incelemenin kapsamı dışında (dış kaynak doğrulaması yapılmadı).
2026 tarihli arXiv numaraları (örn. `2602.06036`, `2607.02770`)
kendi evreninde tutarlı görünüyor ancak repoda doğrulanabilir bir
kaynak kaydı yok.

Yaklaşık değerler: `transformer-research-2026.md:137-139`'daki hibrit
hesabı (~0,25 GiB) 19 katman için küresel/yerel dağılımı belirtmeden
veriliyor; 5:1 desen + 3 küresel katman varsayımıyla ~0,19–0,25 GiB
aralığı çıkıyor — sıra doğru, tek sayı olarak tekrarlanmamalı.

---

## 3. Gereksiz ve tekrar eden içerik — birleştirme önerileri

Hiçbir dosyanın silinmesi önerilmiyor; öneri, üst üste binenlerin
tek metinde toplanması ve geri kalanların "tarihsel/çıktı" etiketiyle
yaşamaya devam etmesidir. Toplam araştırma hacmi ~2.300 satır;
bunun yanında gerçekleştirme tarafı (veri hattı, eğitim) henüz
yok — dengesizlik bundan kaynaklanıyor ve sadeleşme isteğiyle
doğrudan ilgili.

### Küme A — Mimari primer + sürüm planı yerine tek giriş

`transformer-nedir.md` (§1-7 kavram anlatımı) ile
`transformer-research-2026.md` (§2 literatür taraması) aynı konuları
iki ayrı dilde anlatıyor (§6'daki KV/GQA paragrafları ile
2026 dosyasının §2.2'si; §9'daki iki-dil maddesi ile
`proje.md:116-133`).

**Öneri:** `transformer-nedir.md` §1-7 kalsın (öğretici giriş olarak
değeri yüksek). §8'deki sürüm planı `docs/proje.md`'ye durum
tablosu olarak taşınsın (bkz. §4) — plan ile durum aynı tabloda
durursa U1 tipi bayatlama tekrarlanmaz. §9, `proje.md`'deki iki-dil
bölümüne tek cümlelik atıfla indirgensin.

### Küme B — Üç dosyada aynı "aday teknoloji" listesi

GQA, QK-norm A/B'si, kısmi RoPE, kapılı dikkat, MTP, Muon ve hibrit
önerileri şu üç dosyada neredeyse aynı sıralamayla tekrarlanıyor:
`transformer-research-2026.md:302-315` (tablo) ve `:319-341`
(öneriler); `review-qwen-comparison.md:136-229` (§4, 9 madde);
`review-gemma-comparison.md:101-153` (§4, 7 madde). Üstelik bu
listelerin önemli kısmı artık kodda bayrak olarak mevcut (U4) —
yani üç dosyanın §4'ü de kısmen "yapıldı" durumuna geçmiş
öneriler içeriyor.

**Öneri:** `transformer-research-2026.md` sentez dosyası olarak
kalsın; iki review dosyasının §4'ü, sentezdeki tabloya "uygulandı /
bekliyor" sütunu eklenecek şekilde tek listeye indirgensin.
Review dosyalarının benzersiz kısmı §5'teki "açıkça almayacaklarımız"
tabloları (`review-qwen…:233-244`, `review-gemma…:157-169`) ve
aile-özgü ayrıntılardır (PLE, QSA, çift RoPE tabanı) — bunlar
senteze "aile karşılaştırmaları" eki olarak taşınsın; review
dosyalarının kendisi "karar girdisi (uygulandı)" etiketiyle arşiv
niteliğinde dursun.

### Küme C — Bellek üçlemesi

`kv-cache-context-memory.md` (çıkarım), `turboquant-improvements.md`
(nicemleme deney planı), `training-memory-128k.md` (eğitim) ayrımı
kavramsal olarak doğru ve karşılıklı atıflar bunu açıkça söylüyor
(`training…:4-6`). Tekrar, TurboQuant'ın iki kez anlatılmasında:
`kv-cache…:103-127` (§3.2b) ile `turboquant…:11-33` aynı içeriği
paylaşıyor.

**Öneri:** Üç dosya kalsın ama `kv-cache…` §3.2b, üç cümlelik özet +
`turboquant-improvements.md`'ye atıfla kısalsın. Ayrıca üç dosyanın
başına ortak bir "bellek haritası" (hangi duvar, hangi dosya) tek
paragraflak kutu eklensin; `proje.md:135-160` zaten bunu yapmaya
çalışıyor ama atıflarla birlikte üç dosyada da tekrar ediyor.

### Küme D — Kararı iki kez yazan dosyalar

- `dense-vs-moe.md`: Karar metni hem dosyada (§4) hem
  `docs/proje.md:83-114`'te var ve ikisi U2'de çelişiyor.
  **Öneri:** Dosyanın §1-3 kanıt kısmı (FLAME tablosu, bellek
  hesabı) arşiv değeriyle kalsın; §4-5 yerine tek paragraf:
  "Karar 2026-12-13'te iptal olarak kesinleşti; bkz. `docs/proje.md`.
  Aşağıdaki §1-3, karar anındaki gerekçelendirme kaydıdır."
  Böylece dosya silinmeden tutarlılık sağlanır.
- `dflash-mtp.md` §1-3 (spekülatif çözümleme girişi), Küme B'deki
  MTP anlatımlarıyla örtüşüyor; §5 (paralel/aşamalı eğitim
  tartışması) benzersiz ve değerli. **Öneri:** §1-3 özet + Küme B
  sentezine atıf; §5 olduğu gibi kalsın. Kod tarafında
  `generate_speculative` mevcut olduğu için dosya başlığına
  "iskelet kodda var, eğitim yok" notu düşülsün (§4).

### Küme E — Yetim belge

`matrix-representation-options.md` (U7): Konusu (ağırlık temsili:
2:4 seyrek, ternary) başka hiçbir dosyada yok; bu hâliyle tamamen
dışlanmış durumda. **Öneri (silmeden):** Dosya başına "İlk koşu
kaydı: 4 Aralık 2026; ölçümler silinen koda aittir, yeniden
ölçülmeden kullanılmaz" bandı eklensin ve `proje.md` dizin
tablosundan "aktif" listesinden çıkarılıp "tarihsel" diye
etiketlensin. İleride eğitim hattı kurulduğunda canlandırılacak
bir deney önerisi olarak durması yeterli.

### Önerilen hedef yapı (dosya sayısı değişmeden)

| Dosya | Rolü |
| --- | --- |
| `docs/proje.md` | Durum + kararlar (tek giriş noktası) |
| `research/transformer-nedir.md` | Öğretici primer (§1-7) |
| `research/transformer-research-2026.md` | Sentez + aday deneyi tablosu (güncel) |
| `research/review-*.md` (2 dosya) | Aile ekleri / karar girdisi arşivi |
| `research/kv-cache…`, `turboquant…`, `training-memory…` | Bellek (3 dosya, kısaltılmış TurboQuant tekrarıyla) |
| `research/dense-vs-moe.md` | Kanıt arşivi (§4 iptal notuyla) |
| `research/dflash-mtp.md` | Hız kolu (§5 ağırlıklı) |
| `research/matrix-representation-options.md` | Tarihsel kayıt (bantlı) |
| `research/README.md` (yeni) | Hangi soruya hangi dosya + durum etiketi indeksi |

---

## 4. Eksik dokümantasyon — yeni başlayanın cevapsız soruları

### Kurulum

1. **Editable kurulum adımı yazmıyor.** `README.md:59` "paket
   editable kuruldu" diyor ama komut (`pip install -e .`) hiçbir
   yerde yok. `requirements.txt` yalnızca torch+numpy kurar;
   `src/` düzeninin import edilebilmesi için kurulum şart.
2. **CUDA sürümü sabitlenmemiş.** `requirements.txt:8` ve
   `pyproject.toml:11` `torch>=2.4` diyor; `README.md:41-43`'teki
   doğrulanan kombinasyon `torch 2.11.0+cu128`. Taze kurulum üst
   sınıra takılabilir; üst sınır ya da pin önerisi yok.
3. **Rust tarafı tamamen anlatımsız.** Toolchain kurulumu,
   `cargo build --release` komutu, binary'lerin yeri ve
   "henüz iskelet oldukları" (`native/src/bin/*.rs`) hiçbir
   dokümanda geçmiyor; U8'deki algı sorununun kaynağı bu.
4. **Linux/Colab yolu yok.** `proje.md:73-74` Colab uyumunu gerekçe
   gösteriyor ama kurulum adımları yalnızca Windows `.venv`
   yoluna göre (`README.md:34-43`).

### Çalıştırma

5. **`smoke_forward.py` tanıtılmıyor.** Tek çalışan uçtan uca örnek
   (rastgele tokenla 1 adım forward+backward, `scripts/smoke_forward.py:1-39`)
   README'de hiç anılmıyor; oysa yeni başlayan için ilk çalıştırılacak
   şey budur. Komutu bir satırla `README.md` Ortam bölümüne eklenmeli.
   (Not: `check_env.py` komutu `README.md:39`'da var — doğru örnek.)
6. **Üretim API'si belgesiz.** `generate()` zengin bir API'ye sahip
   (sıcaklık/top-k/beam/tekrar cezası/`generate_speculative`,
   `transformer.py:197-498`) ama hiçbir `.md` dosyasında örnek
   kullanım yok; `model/__init__.py` de export etmiyor, okuyucu
   doğru import yolunu koddan çıkarmak zorunda.
7. **Eğitim hattı yok — ve bu açıkça söylenmiyor.** Eğitim döngüsü,
   optimizer adımı, checkpoint kaydetme/yükleme (state_dict
   sözleşmesi) kodda da dokümanda da yok; `proje.md:181`'deki
   "eğitim hattı ve kısa pilot" adımının henüz başlamadığı tek
   bakışta anlaşılmıyor (Sıra listesi U1'deki gibi bayat).

### Sözleşmeler ve mimari kararlar

8. **BTID dosya biçiminin tanımı yok.** İki dilin tek temas yüzeyi
   bu biçimdir (`proje.md:80-81`) ama başlık düzeni, shard
   yapısı, sürüm alanı hiçbir yerde tanımlı değil. Veri hattı
   adımına geçmeden yazılması gereken tek teknik sözleşme budur.
9. **Özel token sözleşmesi yok** (U9).
10. **Ona uygun ADR indeksi yok.** `README.md:57` `docs/` ve
    `research/` için "ADR'ler" diyor ama ADR formatında ayrı bir
    dosya yok; kararlar `proje.md` içine ve araştırma dosyalarının
    başına dağılmış, U2'deki çelişki tam da bu yüzden fark
    edilmemiş. Karar kaydı için `proje.md` içinde tarihli kısa bir
    "Kararlar" tablosu (karar, tarih, dosya atfı) yeterli olurdu.
11. **Mimari şema yok** — `proje.md:226` bunu zaten kendisi
    söylüyor ("şekiller henüz üretilmedi"); `transformer-nedir.md:72-77`
    ve `:135-147`'deki ASCII şekiller geçici çözüm olarak duruyor.
12. **Donanım gereksinim tablosu dağınık.** Boyut başına VRAM
    ihtiyacı `dense-vs-moe.md:125-132` ve
    `training-memory…:63-67`'de var ama `proje.md`'deki Sayılar
    bölümünden (`:187-210`) bunlara atıf yok; okuyucu 1B'nin neden
    bulut gerektirdiğini sayılar tablosunun yanında göremiyor.

### Olumlu taraflar

Eksikliklerin yanında şunlar iyi durumda: test çalıştırma komutu
(`README.md:53`), ortam kontrol komutu (`README.md:39`), CUDA
kurulum uyarısı (`requirements.txt:4-7`), "Hâlâ eksik olanlar"
listesinin dürüstlüğü (`proje.md:222-227`), ilk koşu derslerinin
somut anlatımı (`proje.md:31-65`).

---

## 5. Dil ve üslup (kısa değerlendirme)

Genel izlenim: **`docs/proje.md` insan elinden çıkmış, araştırma
dosyaları aynı gün toplu üretilmiş taslaklar.** Kanıtlar:

- `proje.md` birinci tekil çoğul anlatım, somut anekdotlar ("model
  hâlâ Bolu, Tokat, Göztepe gibi alakasız şeyler söylüyordu",
  `:23-24`) ve ölçülü belirsizlik ifadeleri ("Kanıtlanmış bir neden
  değil, ama…", `:38`) taşıyor; tutarlı, sade bir Türkçe kullanıyor.
- Araştırma dosyalarının 9'u aynı gün (2026-12-13) tarihli;
  şablonları (Tarih/Kapsam/Bağlam başlıkları, numaralı bölümler,
  sonda kaynakça ve "proje içi" atıfları) birebir aynı. Bu, U1/U4'teki
  bayat anlık görüntülerin de açıklaması: metinler kodla aynı gün,
  farklı saatlerde yazılmış.
- Düzeltilmemiş küçük izler: `kv-cache…:151`'de yarım İngilizce cümle
  ("our v0.1 iskeleti buna benzer saflıkta olacak");
  `training-memory…:42` "salnızca" yazım hatası; `:63` "karma
  karışım" bozulması; `transformer-research-2026.md:37` "hitting
  eden" kod değiştirmesi. Bunlar tek başına sorun değil ama
  gözden geçirme turunun yapılmadığını gösteriyor.
- Kod docstring'leri ile `.md` dosyaları arasında iki ayrı yazım
  rejimi var: markdown tam Türkçe karakterli (ğşıöçü), docstring'lerin
  çoğu ASCII'ye katlanmış ("yapilandirma", "baslik",
  `config.py:1-16`; istisna: `rope.py` ve `norm.py` kısmen tam
  karakterli). Büyük harf/karakter tutarlılığı için tek kural
  seçilip uygulanması önerilir.
- Terminoloji genel olarak tutarlı: "bağlam" (context yerine),
  "belirteç" (token yerine), "gövde", "dikkat çanağı" (attention
  sink) her dosyada aynı karşılıklarla kullanılıyor. Karışık
  kullanımlar yalnızca ilk geçişlerde ("KV cache" / "KV önbelleği"
  ikisi de kullanılıyor; `transformer.py:1` ikincisini seçmiş).

Özetle üslup sorunu içerikten çok bakım gerektiriyor: metinler
kötü yazılmamış, yalnızca kodla aynı hızda güncellenmemişler.

---

## 6. En önemli 10 bulgu

1. **Sürüm durumu her yerde farklı anlatılıyor (U1).** Kod v0.4
   özelliklerini ve v1.0'a ait MTP iskeletini içerirken paket
   sürümü 0.1.0, `proje.md` ve README transformer'ı hâlâ yapılacak
   iş gibi yazıyor; `transformer.py` kendini v0.2, `attention.py`
   v0.4 diye tanıtıyor. Tek bir güncel durum tablosu şart.
2. **MoE iptaliyle ilgili dosya içi çelişki (U2).**
   `dense-vs-moe.md` başlığı iptali söylerken kendi §4'ü deney
   kolunu açık tutuyor; 3 araştırma dosyası daha eski kararı
   tekrarlıyor. Projenin en bağlayıcı mimari kararı, dosyaların
   yarısında ters anlatılıyor.
3. **17 opsiyonel config alanı belgesiz (U3).** Parametre tablosu
   yalnızca "her şey kapalı" durumunda geçerli; okuyucu bunu ve
   hangi alanın hangi sürüme ait olduğunu bilemiyor.
4. **İki karşılaştırma dosyası (Qwen/Gemma) uygulanmış önerileri
   hâlâ öneri gibi sunuyor (U4).** KV cache, hibrit pencere, çift
   RoPE tabanı, sandwich norm, QK-norm bayrağı — hepsi kodda var,
   dosyalarda "yok".
5. **Sayılar tam güvenilir.** Parametre tablosu 6/6, KV tablosu 6/6,
   FLOP payları 12/12, analitik=gerçek parametre 9 varyantta fark
   sıfır, 85 test yeşil. Dokümantasyonun güçlü tarafı burası;
   sorun anlatı katmanında.
6. **Eğitim ve üretim yolu kodda yarım, dokümanda belirsiz.**
   `torch.compile`/backend seçimi ve chunked CE yok; MTP başlıkları
   var ama eğiten kayıp yok; `generate` API'si zengin ama hiçbir
   yerde örneklenmiyor; `smoke_forward.py` README'de anılmıyor.
7. **Veri tarafının iki sözleşmesi de tanımsız:** BTID biçimi ve
   özel token kimlikleri (256-259). Tokenizer adımına geçmeden
   yazılmalı; şu an yalnızca kod içindeki varsayılanlardan
   (EOS=257, PAD=258) çıkarılabiliyor.
8. **Rust "binary'leri" yalnızca yazdıran iskeletler (U8);**
   belgeler bunu söylemediği için işlevsel araç varmış algısı
   oluşuyor. Benzer iskelet olan `dataset/` paketi bunu doğru
   beyan ediyor.
9. **Aynı aday listesi üç dosyada tekrarlanıyor (Küme B)** ve
   `matrix-representation-options.md` silinmiş ilk koşunun
   ölçümlerini güncel modelin verisi gibi sunan yetim bir belge
   (U7). Silmeden, etiketleyerek ve tek sentezde toplayarak
   sadeleşme mümkün.
10. **`proje.md`'nin "tek kaynak" iddiası fiilen geçersiz (U9)**
    ve dizin tabloları araştırma klasörünün yalnızca 2 dosyasını
    anıyor. Bir `research/README.md` indeksi (soru → dosya →
    durum etiketi: aktif / uygulandı / tarihsel) bu sorunun en
    ucuz çözümü.

---

*İnceleme sırasında kod değiştirilmedi, commit yapılmadı. Bu rapor
dışındaki tüm dosyalar inceleme öncesi durumuyla bırakıldı.*
