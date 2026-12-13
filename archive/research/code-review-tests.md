# Bozkurt — Test Kapsamı ve Genel Sağlamlık İncelemesi

- **Tarih:** 2026-12-13
- **Kapsam:** `tests/*.py` (6 dosya), `src/bozkurt/**` (11 dosya), `scripts/check_env.py`,
  `scripts/smoke_forward.py`, `pyproject.toml`, `requirements.txt`, `.gitignore`, `.gitattributes`
- **Yöntem:** Kod incelemesi + testlerin çalıştırılması + ek davranış yoklamaları (aşağıda "yoklama" diye anılan zararsız, salt-okunur denemeler). Kod değiştirilmedi, commit yapılmadı.

---

## 1. Çalıştırma sonucu (bizzat koşuldu)

Komut: proje kökünde `.venv\Scripts\python.exe -m unittest discover -s tests -v`

```
----------------------------------------------------------------------
Ran 85 tests in 2.187s

OK
```

85 testin tamamı geçti. Dosya bazında: `test_config` 17, `test_norm` 8, `test_rope` 13,
`test_attention_ffn` 12, `test_transformer` 33, `test_smoke` 2.

Ortam (`scripts/check_env.py` çıktısı): Python 3.12.10, torch 2.11.0+cu128, numpy 2.5.5,
CUDA var (RTX 3060, 12 GiB), GPU matmul sağlıklı. `scripts/smoke_forward.py` da koşuldu:
`params=50,148,864`, `loss=9.8244`, `grads_finite=True`.

**Dikkat:** Test takımının tamamı CPU'da koşuyor; makinede CUDA olmasına rağmen hiçbir
test GPU dalına girmiyor (bkz. bulgu T02).

---

## 2. Olumlu durum

- Erken aşama için kapsam ortalamanın üstünde: nedensellik, cache eşdeğerliği
  (parçalı/token-token/statik), greedy üretimin elle argmax ile ve spekülatif üretimin
  greedy ile birebir karşılaştırılması güçlü özellik testleri.
- Parametre sayıları analitik formül ile gerçek (meta) model üzerinden tüm boyutlarda
  doğrulanıyor; 50M için birebir değer kilitli.
- `ModelConfig` doğrulama yolları (GQA bölünmesi, hibrit katman, YaRN, NoPE, MTP derinliği…)
  sistematik test edilmiş.
- Sol-padding batch, pencere sınırları, repetition penalty formülü gibi kenar davranışlar testli.

---

## 3. Bulgular

Önem ölçeği: **Kritik** > **Yüksek** > **Orta** > **Düşük**.

### 3.1 Test boşlukları

**T01 — Yüksek — Batch durumunda EOS sonrası üretimin semantiği test edilmemiş (ve muğlak).**
`transformer.py:315` döngüyü yalnızca *tüm satırlar* EOS üretince kırıyor (`(next_token == eos).all()`).
Batch=1 EOS testi var (`test_transformer.py:317-325`), batch>1'de bir satır erken bitip diğerinin
devam etmesi test edilmiyor. Yoklama: iki satırdan biri ilk adımda EOS ürettiğinde bile satır
üretmeye devam etti, çıktı genişliği tamamen doldu (EOS sonrası tokenlar yazıldı). EOS sonrası
tokenlar donmalı mı, padlenmeli mi, yoksa bu bilinçli davranış mı — test de dokümantasyon da
bunu kilitlemiyor; ileride biri "düzeltirse" sessiz davranış değişikliği olur.
*Öneri:* Semantiğe karar verin (HF tarzı bitmiş satırı dondurma/padleme ya da mevcut davranış),
iki satırın farklı zamanlarda bittiği bir test ekleyin. Aynı eksik beam search'ün batch'li
EOS durumunda da geçerli.

**T02 — Yüksek — GPU yolu ve bf16 autocast tamamen testsiz.**
`tests/` içinde `cuda`/`autocast` eşleşmesi sıfır; tek bf16 kullanımı RoPE şekil/dtype kontrolü
(`test_rope.py:63-69`). Oysa üretim kodu autocast'e özel dal içeriyor: gömme sonrası dtype
dönüşümü (`transformer.py:80-81`), statik cache dtype seçimi (`transformer.py:291-294, 356-359, 510-513`),
SDPA'nın `enable_gqa` yolu GPU'da farklı backend'lerle çalışıyor. Bu dalların hiçbiri sette yok;
tek "kanıt" elle koşulan `scripts/smoke_forward.py` (takıma dahil değil, assert'i yok).
*Öneri:* `torch.cuda.is_available()` ise koşan `@unittest.skipUnless` işaretli küçük bir GPU
sınıfı: forward+backward sonluluğu, autocast altında `generate`, bf16 cache tampon dtype'ı.
CPU autocast de CPU'da test edilebilir (yoklamada çalıştı:bf16 logit, sonlu, generate tamam).

**T03 — Yüksek — Uzun bağlam şekilleri hiç koşulmuyor.**
Test modelleri `max_seq_len` 16/32/64; RoPE'da en büyük konum ~128 (`test_rope.py:35`).
Üretim bağlamları 2048–8192. Özellikle: büyük `position_offset`'te fp32 açı hassasiyeti,
YaRN entegrasyonunda orijinal uzunluğun ötesine taşma, pencere sınırının uzun dizilerde
sınır davranışı, statik cache'in kapasite dolayında `generate` ile bütünleşmesi test dışı.
*Öneri:* Küçük modelde bile `max_seq_len=2048` ile en az: (a) tam forward vs parçalı cache
eşdeğerliği uzun dizide, (b) offset'li RoPE'da göreli özellik, (c) YaRN'li modelde
`original_max_seq_len` ötesi konumlarda sonluluk/eşdeğerlik testleri.

**T04 — Orta-Yüksek — Statik cache yalnızca batch=1, MHA, fp32 ile testli.**
`test_transformer.py:260-301`: tek boyut kombinasyonu (batch 1, kv heads = heads, fp32, CPU).
Batch>1 statik eşdeğerliği, GQA'lı statik cache, pencereli katmanda statik cache (tam kapasite
ayrılıyor ama yerel katman yalnızca pencereyi görmeli), bf16 statik cache, çok tokenlı adım
boyutları test dışı. (Yoklamada batch=2 statik eşdeğerliği tuttu — ama sette yok.)
*Öneri:* Parametrik: batch ∈ {1,3} × n_kv ∈ {heads, 1, 2} × pencere açık/kapalı için
"statik == tam forward" eşdeğerliği.

**T05 — Orta — `logits_to_keep` hiç test edilmemiş.**
`grep`: testlerde 0 eşleşme. `generate`'in tamamı bu parametreye dayanıyor
(`transformer.py:140-141, 156-157, 305, 371, 430`) ama doğrulama sınırları (0, seq_len'den
büyük) ve "son N logit tam forward'ın kuyruğuna eşit" özelliği kilitli değil.
(Yoklamada doğru çalıştı.) *Öneri:* İki küçük test: kuyruk eşitliği + sınır hataları.

**T06 — Orta — Gradient checkpointing yalnızca en yalın kombinasyonda testli.**
`test_transformer.py:239-258`: masksız, cachesiz forward eşitliği + gömme gradyanının
sonlu oluşu. Eksik: checkpoint gradyanlarının checkpoint'siz gradyanlarla *eşitliği*
(sadece sonluluk bakılıyor), padding maskesiyle checkpoint (kod `block.py:73-82`'de
maske varsa checkpoint'i **sessizce devre dışı bırakıyor** — bu davranış testte yok,
okuyucu checkpoint'in çalıştığını sanabilir), `train/eval` ve `inference_mode` etkileşimi.
(Yoklamada checkpoint+maske backward'ı doğru çalıştı; ama bu, sessiz fallback olduğu için
"çalışıyor" ≠ "checkpoint'li".)

**T07 — Orta — `generate` doğrulama yollarının çoğu testsiz.**
Testli olanlar: `repetition_penalty=0`, beam+temperature/top_k kombinasyonları, all-pad satır.
Testsiz: negatif `max_new_tokens`, negatif sıcaklık, `top_k` sınır dışı, negatif
`beam_length_penalty`, prompt'un `max_seq_len`'i aşması, yanlış ndim/dtype (`forward`'dakiler
testli, `generate`'dekiler değil). Yoklamada hepsi doğru `ValueError` veriyor; risk regresyon
kilidinin olmaması. *Öneri:* Tek tablolu bir hata-durumu testi.

**T08 — Orta — Beam search kapsamı yüzeysel.**
`test_transformer.py:369-395` yalnızca: şekil+determinizm, geçersiz kombinasyonlar,
ilk token'da EOS ile durma (batch=1). Eksik: uzunluk cezasının (`beam_length_penalty>0`)
seçimi gerçekten değiştirmesi, bitmiş havuz varken canlı ışının daha iyi puanla kazanması,
batch>1'de farklı satırların farklı genişlikte bitmesi ve padleme, repetition penalty ile
birleşim, `max_seq_len`'de kırpma. Özellikle uzunluk cezası yolu (`transformer.py:434-449`)
hiç koşulmuyor.

**T09 — Orta — Spekülatif üretim yolunun kenarları.**
Olumlu: greedy ile birebir eşitlik ve batch satır tutarlılığı testli (`:407-434`).
Eksik: taslak bloğu içinde EOS (özel `return` dalı `transformer.py:554-556`), bonus token'ın
EOS olması (`:559-561`), hedef/`max_seq_len` kırpması, satırların farklı uzunlukta bitip
padlenmesi. Bu dallar yanlış kabul/red zincirinde sessizce sonuç değiştirebilir.

**T10 — Orta — Padding maskesi semantiği dar testli.**
`test_transformer.py:101-113` yalnızca sağdan padlenmiş tek satırın ilk 3 konumunu
unpadded ile karşılaştırıyor. Eksik: ikinci satırın kontrolü, sol pad, ara delikler,
pencere+maske birleşimi, tümü sıfır maske satırı (yoklamada çıktı sonlu geldi ama
semantik tanımsız — SDPA backend'ine göre değişebilir), maske dtype çeşitleri (bool/float),
maske ile gradyan. *Öneri:* En azından "ikinci satır da eşit" + sol pad + tümü-sıfır
davranışının kilitlenmesi.

**T11 — Orta — Bayrak entegrasyonları (kısmi/NoPE RoPE, YaRN, softcap+MTP) uçtan uca testsiz.**
Bileşen testleri var (şekil, frekans, parametre sayısı) ama model düzeyinde: kısmi RoPE'lu
ve NoPE'lu modelde cache eşdeğerliği, YaRN'li modelde uzun konum, MTP çıktılarında
`final_logit_softcap` uygulaması (`transformer.py:191-194`), bayrak kombinasyonları
(qk_norm+gated+sandwich) hiç koşulmuyor. Yoklamada ilk üçü tuttu; regresyon kilidi yok.

**T12 — Orta — `state_dict` kaydı/yükleme, dtype/cihaz taşıma testsiz.**
Kaydedip yüklemenin çıktı eşitliği, `.to(dtype)` sonrası forward — hiçbiri sette yok
(yoklamada roundtrip tuttu). Eğitim hattı gelmeden önce checkpoint formatının
(meta tamponların `persistent=False` davranışıyla) kilitlenmesi gerekir.

**T13 — Düşük-Orta — Gradyan testleri "sonlu mu" sorusunu soruyor, "doğru mu" sorusunu değil.**
Norm/RoPE/FFN/attention'da yalnızca gradyanın varlığı ve sonluluğu bakılıyor
(`assertTrue(torch.isfinite(x.grad).all())`). Sayısal gradyan kontrolü (`gradcheck`)
küçük modüllerde ucuz ve bulunan hataların çoğunu yakalar. Ayrıca hangi parametrelerin
gradyan aldığı (ör. gate_proj) kilitli değil.

**T14 — Düşük — Dtype kenarları.**
RMSNorm'da bf16/fp16 girdiyle dtype koruma ve büyük girdide taşma yoklaması yok
(kod fp32'ye çıkıyor, doğru görünüyor); RoPE'da negatif offset hatası
(`rope.py:80-81`), `scaling_factor<1` hatası, beta sıralaması hataları testsiz.

### 3.2 Flaky / yanıltıcı test riski

**F01 — Orta-Yüksek — Aynı-seed karşılaştırmaları RNG tüketim sırasına bağımlı.**
`test_attention_ffn.py:80-102` (qk_norm, gated), `test_transformer.py:69-89` (bayraklar),
`:239-258` (checkpointing): model önce seed'lenip kuruluyor, ikinci model aynı seed ile
kuruluyor ve argüman "ortak ağırlıklar aynı, fark bayraktan" varsayımı. Yoklamayla
şu an geçerli olduğu doğrulandı (örn. gate_proj, qkv/out_proj'den *sonra* kurulduğu için
`attention.py:128-136`). Ama yarın biri `gate_proj`'yi başa alırsa veya sandwich normları
inşa sırasını değiştirirse, test ya anlamsızca geçer (farklı rasgele modeller → `assertFalse`
her halükarda boşta geçer) ya da bayrakla ilgisiz biçimde bozulur. Ayrıca giriş tensorleri
(`x`, `ids`) ikinci modelin kurulumundan *sonra* çekiliyor; sıra değişirse bunlar da değişir.
*Öneri:* Karşılaştırılan modellerin ortak parametrelerini açıkça kopyalayın
(`load_state_dict(strict=False)`), ortak olmayanları sıfırlayın; girişleri ayrı bir
`torch.Generator` ile üretin.

**F02 — Düşük-Orta — Bazı testlerde seed kurulumu yok, dağılıma güveniliyor.**
`RMSNormTests` ve `SwiGLUTests`'in `setUp`'ı yok; `torch.randn` her koşuda farklı.
İddialar sağlam (ölçek değişmezliği vb.) ama `test_rope.py:50`'deki
`assertNotAlmostEqual(..., places=3)` gibi "genelde farklı" tipi iddialar rasgele
girişte çok düşük olasılıkla flaky olabilir. Öte yandan sınıf-içi test sırası unittest'te
alfabetik ve `setUp`'ta seed sıfırlandığı için `CacheAndGenerateTests`/`BeamSearchTests`
güvenli; `test_sampling_is_reproducible_with_seed` her `generate` öncesi yeniden seed'liyor (sağlam).

**F03 — Orta — Toleranslar iki yönde de sorunlu.**
(a) `atol=1e-6` nedensellik/cache eşitlikleri fp32 CPU'da deterministik olduğu için bugün
güvenli; GPU'ya taşınırsa SDPA indirgeme sırası farkıyla flaky olabilir.
(b) "Etki var mı" testleri `assertFalse(allclose(..., atol=1e-4))` — bu, mekanizmayı
doğrulamaz; herhangi bir sapma testi geçirir. Örn. gated attention'da kapının gerçekten
çarpan olarak kullanıldığını değil, çıktının "bir şekilde farklı" olduğunu kilitliyor.
*Öneri:* Mekanizma düzeyi iddialar (kapı ağırlığını sıfırla → çıktı sıfır gibi;
FFN'deki `test_zero_gate_gives_zero_output` iyi örnek).

**F04 — Orta — Meta-device testlerinin kör noktaları.**
`test_transformer.py:20-24, 85-89, 131-135, 160-164`: meta üzerinde yalnızca
`parameter_count()` ve config eşitliği bakılıyor. Parametre sayısı şekil tabanlı olduğu
için bu kullanım doğru; fakat şu konular meta ile *asla* yakalanamaz: ağırlık başlatma
(`_initialize_weights`, `_initialize_residual_projections`), `inverse_frequency` tamponunun
şekil/içeriği, gerçek 50M forward'ın bellek/zamanı, state_dict anahtarları.
Yani "tüm boyutlar meta'da kuruldu" yeşili, gerçek forward'ın çalıştığını kanıtlamaz.
*Öneri:* Meta testlerini parametre sayısıyla sınırlı tutmak doğru; yanına CPU'da küçük
ama gerçek bir "tüm katman tiplerini içeren" forward testi (zaten kısmen var) ve
50M için `smoke_forward`'ın assert'li bir versiyonunu (bkz. S02) ekleyin.

### 3.3 Bağımlılık ve ortam riskleri

**E01 — Yüksek — `torch>=2.4` alt sınırı kodla uyumsuz; üst sınır yok.**
`attention.py:222-259` SDPA'ya `enable_gqa` geçiriyor; bu parametre torch 2.4'te yok
(2.5'te geldi) — yani beyan edilen aralıktaki en düşük sürümde kod çalışmaz.
Öte yandan üst sınır tanımsız: kurulu sürüm 2.11.0+cu128 sorunsuz ama
`torch.is_autocast_enabled(device.type)` gibi API'ler sürümler arası değişiyor/deprecation
alıyor. *Öneri:* Alt sınırı kullanılan API'lere göre düzeltin (`torch>=2.5` gibi),
mümkünse test edilen sürümü kilitleyin (constraints/lockfile).

**E02 — Yüksek — Windows'ta sessiz CPU-only kurulum; `check_env` bunu gizliyor.**
`requirements.txt:4-6` zaten uyarıyor: PyPI varsayılanı Windows'ta CPU torch kurar.
`pyproject.toml:10-13` da aynısını yapar — kullanıcı `pip install .` dese bile CUDA'sız
kalır ve bunu fark etmez; `scripts/check_env.py:21` CUDA yokken bile koşulsuz
`"OK: ortam saglam."` basıyor ve süreç 0 ile bitiyor.
*Öneri:* `check_env.py` CUDA yoksa uyarı + sıfırdan farklı çıkış kodu versin;
CUDA'lı kurulumu ayrı bir dosya/ekstra index ile belgelendirin.

**E03 — Orta — CUDA yoksa davranış tanımsız sayılır.**
Takım CPU'da yeşil (taşınabilirlik iyi) ama GPU'ya özgü hiçbir şey — SDPA backend seçimi,
autocast cache dtype'ı, `.cuda()` taşınabilirliği — koşulmuyor ve dökümante edilmiyor.
`smoke_forward.py:11` sessizce CPU'ya düşüyor. *Öneri:* Cihazı parametrik yapan test
altyapısı (bkz. T02).

**E04 — Orta — Bağımlılık kilidi yok.**
`torch` ve `numpy` sınırsız; lockfile/constraints yok. `numpy` yalnızca
`check_env.py`'de kullanılıyor ama bağımlılık olarak beyanlı. Kurulum tekrarlanabilirliği
zamanla bozulur. *Öneri:* `pip freeze` çıktısını kilit dosyası olarak saklama ya da
`uv`/`pip-tools` ile kilitleme; kullanılmayan bağımlılığı kaldırma.

**E05 — Düşük — Windows'a özgü varsayımlar.**
Komutlar her yerde `.venv\Scripts\python.exe` yolunu kullanıyor (`requirements.txt:2,6`,
README) — Linux/Colab akışında ayrı yol gerekir (yorumda değinilmiş, sorun değil ama
tek kaynak yok). `.gitattributes` (`* text=auto eol=lf`) tutarlı ve doğru seçim.
`.gitignore` eksikleri: `*.pth/*.ckpt/*.safetensors`, veri kümeleri (`*.bin` shard'lar),
`.coverage`, `htmlcov/`, `.pytest_cache/`, `.mypy_cache/`, `.env`, derlenmiş Rust
binary'leri (`native/*.exe` — `native/target/` zaten var ama kökte binary yok).
`colab/*.zip` satırı olmayan bir dizine işaret ediyor (ileriye dönük, zararsız).

### 3.4 Betikler

**S01 — Orta — `check_env.py` doğrulama yapmıyor, bilgi basıyor.**
Sonluluk kontrolü `y == y and abs(y) != inf` ifadesiyle (NaN'ı yakalıyor ama niyet okunaklı
değil); hiçbir assert/çıkış kodu yok, CUDA yokluğu "OK" ile geçiyor (E02). SDPA/autocast/bf16
gibi asıl riskli yüzeyler hiç yoklanmıyor. *Öneri:* Küçük bir `assert torch.cuda.is_available()`
+ aynı yüzeylerin tek forward ile yoklanması.

**S02 — Orta — `smoke_forward.py` test takımının parçası değil ve gevşek.**
Bu incelemede koşuldu ve geçti (GPU, loss 9.8244). Ama: (a) unittest keşfine dahil değil,
CI'da kimse koşmaz; (b) `grad_ok` ifadesi gradyanı `None` olan parametreleri de kabul
ediyor (`scripts/smoke_forward.py:23-26`) — kopuk parametre sessizce geçer;
(c) sonucun beklenen aralığa ilişkin hiçbir iddiası yok. *Öneri:* Betiği ya assert'li
bir entegrasyon testine çevirin ya da en azından `grad is None` durumunu parametre
bazında raporlayın.

### 3.5 Eksik altyapı

**A01 — Yüksek — CI, lint, tip kontrolü, coverage yok.**
`.github/` yok; `pyproject.toml`'da yalnızca build/project/setuptools bölümleri var.
Kod zaten tip ipuçlarıyla yazılmış (mypy/pyright'a elverişli) ama hiçbir denetim kapısı
yok. *Öneri (öncelik sırasıyla):* (1) GitHub Actions: ubuntu+windows, Python 3.12,
CPU torch ile unittest keşfi; GPU adımı self-hosted/opsiyonel. (2) `ruff` (lint+format).
(3) `mypy` veya `pyright` (en azından `src/bozkurt` için). (4) `coverage` ile satır kapsamı
raporu — bu raporun tablo kısmı elle dolduruldu;coverage çıktısı bunu otomatikleştirir.
(5) `pre-commit` kancaları. Hepsi stdlib `unittest` tabanını bozmadan eklenebilir.

**A02 — Düşük — Performans/bellek regresyon koruması yok.**
Cache'in pencereyle sınırlı olduğu şekil düzeyinde testli (iyi), ama bellek kullanımı
ya da adım süresi regresyonuna dair hiçbir ölçüm yok. İleride "statik cache bellek
kazancı" iddiası büyürse bir benchmark betiği gerekir.

---

## 4. Kapsam özeti

✓ = test var · Kısmi = yüzeysel/dolaylı · ✗ = yok

| Bileşen / davranış | Durum | Not |
|---|---|---|
| Config analitik parametre sayısı, boyut aileleri | ✓ | Tüm boyutlar, kesin değerler |
| Config doğrulama (GQA, hibrit, YaRN, NoPE, MTP, softcap) | ✓ | Kapsamlı |
| RMSNorm (değer, ölçek, gradyan, hata) | ✓ | dtype kenarları hariç (T14) |
| RoPE (frekans, kimlik, norm, göreli özellik, offset) | ✓ | Uzun offset yok (T03) |
| YaRN frekans/temperature | Kısmi | Model düzeyi entegrasyon yok (T11) |
| SelfAttention MHA + nedensellik | ✓ | |
| GQA şekil + nedensellik | ✓ | Statik cache ile yok (T04) |
| Hibrit pencere / global katman | ✓ | Uzun dizide yok (T03) |
| QK-norm / gated attention | Kısmi | Şekil + "farklı mı" (F03) |
| Kısmi RoPE / NoPE katmanları | Kısmi | Cache eşdeğerliği yok (T11) |
| SwiGLU | ✓ | Şekil, sıfır kapı, gradyan |
| Transformer forward şekil/sonluluk/nedensellik | ✓ | Yalnızca küçük model |
| Girdi doğrulama (forward) | ✓ | |
| Sandwich norm / sqrt-d gömme | Kısmi | Hook ile sqrt-d ✓, sandwich dolaylı |
| Final logit softcap | ✓ | Sınır değeri |
| Padding maskesi | Kısmi | Bkz. T10 |
| MTP başlıkları (şekil, gövde değişmezliği) | ✓ | Softcap'li MTP yok (T11) |
| Dinamik KV cache (parçalı/token-token/GQA/pencere) | ✓ | En güçlü alan |
| Statik KV cache | Kısmi | Yalnızca batch=1/MHA/fp32 (T04) |
| `logits_to_keep` | ✗ | T05 |
| Gradient checkpointing | Kısmi | T06 |
| Generate: greedy = elle argmax | ✓ | |
| Generate: sampling tekrarlanabilirliği | ✓ | Seed'li |
| Generate: repetition penalty | ✓ | Formül + entegrasyon |
| Generate: sol padding batch | ✓ | |
| Generate: EOS (batch=1) | ✓ | Batch semantiği yok (T01) |
| Generate: hata durumları | Kısmi | T07 |
| Beam search | Kısmi | T08 (uzunluk cezası koşulmuyor) |
| Spekülatif üretim | Kısmi | T09 (EOS blok içi dallar yok) |
| GPU / CUDA yolu | ✗ | T02 |
| bf16 autocast (forward/generate/cache) | ✗ | T02 |
| Uzun bağlam (2048–8192) | ✗ | T03 |
| state_dict kaydet/yükle, dtype taşıma | ✗ | T12 |
| Sayısal gradyan doğruluğu (gradcheck) | ✗ | T13 |
| Eğitim döngüsü / optimizer / kayıp | — | Kod henüz yok |
| Veri hattı / tokenizer | — | Kod henüz yok (paket iskeleti: import testi ✓) |
| `check_env.py` / `smoke_forward.py` | Kısmi | Elle koşuldu, takım dışı (S01/S02) |
| CI / lint / tip kontrolü / coverage | ✗ | A01 |

---

## 5. En önemli 10 bulgu

1. **T02 (Yüksek):** GPU yolu ve bf16 autocast hiç test edilmiyor; takım CUDA'lı makinede bile tamamen CPU'da koşuyor. Autocast'e özel üretim kodları (cache dtype, gömme dönüşümü) kâğıt üzerinde doğru görünüyor ama kilitsiz.
2. **T01 (Yüksek):** Batch>1'de EOS üreten satır üretime devam ediyor (`transformer.py:315` yalnızca tüm satırlar bitince duruyor); bu semantik ne testli ne belgeli.
3. **E01 (Yüksek):** `torch>=2.4` alt sınırı kullanılan `enable_gqa` API'siyle (2.5+) uyumsuz ve üst sınır tanımsız; beyan edilen aralıkta kod çalışmayabilir.
4. **A01 (Yüksek):** CI, lint, tip kontrolü ve coverage altyapısının hiçbiri yok; `pyproject.toml` yalnızca paketleme içeriyor.
5. **T03 (Yüksek):** Uzun bağlam (2048–8192 konum, büyük RoPE offset'leri, YaRN taşması) hiç koşulmuyor; testler en fazla ~128 konum görüyor.
6. **E02 (Yüksek):** Windows'ta PyPI varsayılanı CPU-only torch kuruyor ve `check_env.py` CUDA yokken bile koşulsuz "OK" basıp 0 ile çıkıyor — sağlıksız ortam yeşil görünür.
7. **F01 (Orta-Yüksek):** Aynı-seed karşılaştırma testleri (qk_norm, gated, bayraklar) constructor'ların RNG tüketim sırasına bağımlı; inşa sırası değişirse testler anlamsızlaşır.
8. **T04 (Orta-Yüksek):** Statik cache yalnızca batch=1/MHA/fp32 kombinasyonunda testli; batch>1, GQA ve pencereli statik cache eşdeğerlikleri kilitsiz.
9. **T06 (Orta):** Gradient checkpointing'in padding maskesiyle sessizce devre dışı kalması (`block.py:73-82`) test edilmemiş; gradyan eşitliği yerine yalnızca sonluluk bakılıyor.
10. **T08/T09 (Orta):** Beam search'te uzunluk cezası ve bitmiş/canli havuz seçimi, spekülatif üretimde blok-içi EOS dalları hiç koşulmuyor — iki üretim yolunun en kritik seçim mantıkları kilitsiz.

## 6. Sonuç

85 testin tamamı mevcut ortamda (Python 3.12.10, torch 2.11.0+cu128, RTX 3060) 2.2 saniyede
yeşil geçiyor; temel model davranışları (nedensellik, cache eşdeğerlikleri, greedy/spekülatif
eşitliği) için koruma iyi. Asıl riskler kodun yanlışlığından çok **koşulmayan yollarda**
(GPU/autocast, uzun bağlam, batch EOS semantiği, beam uzunluk cezası, checkpoint+maske)
ve **kurulum tekrarlanabilirliğinde** (sürüm sınırları, CPU-only kurulumun sessizliği,
CI/lint/tip kapılarının yokluğu). Öncelikli sıra: T02, T01, E01/E02, A01, T03.
