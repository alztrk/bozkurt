# Bozkurt Transformer Model Kodu — Derinlemesine İnceleme Raporu

**Kapsam:** `src/bozkurt/model/{norm,rope,attention,ffn,block,mtp,transformer}.py`, `src/bozkurt/config.py`; destekleyici olarak `tests/test_*.py`.
**Yöntem:** Kodun tamamı okundu; mevcut test paketi çalıştırıldı (`PYTHONPATH=src python -m pytest tests -q` → **85 passed**); şüpheli noktalar için ayrıca küçük, izole problar koşuldu (parantez içinde "probe" olarak işaretlenmiştir). Kod değiştirilmedi.
**Önem dereceleri:** kritik = yanlış sonuç / çökme / kullanılamaz yol; orta = kenar durumda yanlış sonuç, sessiz veri bozulması veya ciddi performans kaybı; küçük = bakım, tutarlılık, küçük verim kaybı. Emin olunamayan iddialar **[doğrulanmalı]** olarak işaretlenmiştir.

---

## 1. Önce: Sağlam çıkan noktalar (doğrulananlar)

Bulgulara geçmeden önce, yanlış olduğu sanılabilecek ama probe'larla **sağlam çıkan** noktalar:

- **SDPA bool maske semantiği doğru kullanılmış** (`attention.py:237-259`). PyTorch'ta bool `attn_mask`'te `True` = "katıl" demektir; kod `allowed`'ı bu anlamda üretiyor. Probe: `[True,False]` maskesi yalnızca 0. konuma dikkat çekti; `[False,False]` CPU'da ve CUDA'da (math yolu) softmax NaN'i yerine 0 üretti. Yani nedensel+pencere+padding AND birleşimi (`allowed & key_padding_mask`, satır 241) semantik olarak doğru.
- **Pencere formülü doğru:** `positions >= query_pos - window_size + 1` (satır 239) = kendisi dahil tam `window_size` token. Pencere=1,2,3'te tam-ön yüz, dinamik-cache ve statik-cache parça parça/token-token ön yüzler bire bir eşleşiyor (probe, maks. fark ~1e-7).
- **RoPE offset ve kısmi RoPE konumu doğru:** `cos_sin(position_offset=absolute_offset)` dilimi, tam tablonun dilimiyle bire bir (test_rope.py `test_offset_matches_slice` + kendi probum). Kısmi RoPE ilk `rope_dim`e uygulanıyor, kalanı passthrough (`attention.py:163-176`), `rotate_half` yalnızca dilime uygulanıyor — doğru. Frekans paydası `rope_dim` (HF "partial rotary" geleneğiyle aynı).
- **GQA / `enable_gqa` doğru:** KV, `n_kv_heads` biçiminde saklanıyor (test + probe), SDPA başlık çoğaltmasını çekirdekte yapıyor. `n_heads % n_kv_heads != 0` config'de reddediliyor (`config.py:75-78`).
- **Dinamik cache'de mutlak uzunluk (`KVCache.length`) ile budanmış yerel KV ayrımı doğru tasarlanmış:** yerel katmanda `present` pencereyle budanırken (satır 192-197) o adımın dikkat hesabı tam anahtarla yapılıyor ve `key_start = absolute_offset - stored_past_len` (satır 234) budanmış geçmişin mutlak konumlarını doğru geri yüklüyor. Pencere eşdeğerlik testleri geçiyor.
- **Parametre sayım formülü gerçek modüllerle bire bir** — hem varsayılan boyutlarda hem de qk_norm/sandwich/gated/n_kv/mtp_depth/rope_fraction/nope bayraklarının **144 kombinasyonunun tamamında** `meta` cihazda doğruladım (probe, 0 uyumsuzluk). Formüldeki her terim (`config.py:159-168`) karşılık gelen `nn.Linear`/`RMSNorm` ile eşleşiyor.
- **YaRN NTK-by-parts rampı** (`rope.py:45-66`) HF referansındaki `_yarn_get_b_correction_range` / `linear_ramp_mask` formülüyle ve `attention_scale = 0.1·ln(s)+1` (HF `yarn_get_mscale`) ile uyumlu görünüyor. Düşük indekslerde (yüksek frekans) değişmezlik korunuyor (test + probe).
- **Maskeli sol-padding, maske verilirse konum kaymasına rağmen doğru sonuç veriyor:** RoPE yalnızca göreli mesafeye bağlı olduğundan, pad'ler maskeliyken geçerli token'ların logitleri pad'sız çalışmayla ~4e-8 farkla aynı (probe). Yani `forward(attention_mask=...)` sol padding için de çalışıyor (belgelenmemiş ama doğru).
- **Spekülatif doğrulama algoritması (gf döngüsü) mantıken sağlam:** bonus token, kabul/retdeme sınırları, EOS kesmesi ve statik cache'in üzerine-yazarak geri alma adımları doğru izlendi; test ve softcap'li probelar greedy ile bire bir aynı çıktıyı verdi.

---

## 2. Kritik bulgular

### K1 — Statik cache ile parçalı (chunked) eğitim backward'da çöküyor — **kritik**
- **Konum:** `attention.py:58-59, 182-183` (`copy_` + buffer view); `transformer.py:125-139` (statik cache + eğitim kombinasyonu engellenmemiş).
- **Sorun:** Tek adımlık statik forward'da gradyan `copy_` üzerinden akıyor gibi görünüyor (probe: qkv gradyanı sıfırdan farklı), ama ikinci parçada aynı tampona yazmak, birinci parçanın grafının başvurduğu view'lerin sürüm sayacını artırıyor ve backward şu hata ile çöküyor (probe ile bire bir üretildi): `RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation ... is at version 2; expected version 1`.
- **Öneri:** `forward`'da statik cache kullanılırken `self.training and torch.is_grad_enabled()` ise açık bir `ValueError` fırlatmak (docstring'deki "yalnızca inference" uyarısı, `attention.py:73-74`, çalışma zamanında zorlanmalı). Sessiz bozulan/yarım gradyan yerine net hata.

### K2 — Beam search, statik tamponu her adımda tamamen yeniden ayırıyor — **kritik (performans/bellek)**
- **Konum:** `transformer.py:419-421`.
- **Sorun:** `layer.key_buffer = layer.key_buffer[parent_global]` ileri indeksleme ile her katman için **kapasitenin tamamı** (`prompt+remaining`, örn. 8192) × beam × kv-head × head_dim boyutunda yeni bir tensor üretip tampon değişkenini değiştiriyor. Statik cache'in "kopyalama yok" amacı beam'de tamamen boşa çıkıyor; üstelik üstlenilen referanslar (kullanıcının `cache.layers[i].key_buffer` referansı) geçersiz kalıyor. Adım sayısı × katman sayısı × kapasite büyüdükçe maliyet O(adım·katman·kapasite) oluyor; oysa yalnızca o ana kadar yazılmış `cache.length` kadar dilimin yeniden sıralanması yeterli.
- **Öneri:** Yalnızca `[:, :, :length, :]` dilimini sıralayın ve aynı tamponda yerinde geri yazın (`buf[:, :, :length].copy_(buf[parent][:, :, :length])` geçici kopyayla) ya da `index_select` sonucunu önceden ayrılmış ikinci bir tampona yazıp takas edin.

### K3 — Greedy `generate`, batch>1 iken EOS'tan sonra üretmeye devam ediyor — **kritik**
- **Konum:** `transformer.py:314-316`: `if bool((next_token == eos_token_id).all()): break`.
- **Sorun:** Durma koşulu tüm satırların EOS üretmesini bekliyor; arada EOS üretmiş satır, diğer satırlar bitene kadar **EOS sonrası token'larla** büyümeye devam ediyor ve bunlar çıktıya olduğu gibi giriyor. Probe: EOS=290 üreten satır `[213, 219, 290, 290, 290, 290, 290, 290, 290]` üretti (EOS sonrası 6 sahte token). Beam ve spekülatif yollar bunu satır satır doğru ele alıyor (beam'de finished listesi, spekülatifte satır bağımsız); greedy yol tutarsız.
- **Öneri:** Satır başına bitmiş bayrağı tutup bitmiş satırları dondurmak (üretilen token'ı pad ile doldurmak veya artık forward'a faktörlememek) ve finalde satırları kendi uzunluklarında kesmek — `_speculative_row`'daki desenin aynısı.

---

## 3. Orta önemde bulgular

### O1 — Gradient checkpointing, `absolute_offset`'u sessizce düşürüyor — orta
- **Konum:** `block.py:73-82`.
- **Sorun:** Koruma koşulu `past_key_value is None and key_padding_mask is None` iken `absolute_offset` korunmuyor; `checkpoint(self._forward_impl, x, ...)` yalnızca `x` geçiriyor, geri kalanı varsayılanlara (offset=0) düşüyor. Probe: `absolute_offset=7` ile checkpoint'li blok çıktısı, offset=0 düz çalışmayla **bire bir aynı**, offset=7 ile farklı. `CausalTransformer.forward` üzerinden ulaşılamıyor (past=None ⇒ past_len=0), ama `TransformerBlock` doğrudan API olarak kullanıldığında sessizce yanlış RoPE konumu üretiliyor.
- **Öneri:** Koşula `absolute_offset == 0` eklemek veya `checkpoint`'e `absolute_offset`'u argüman olarak geçmek (`use_reentrant=False` skaler argümanları destekler).

### O2 — `TransformerBlock.forward`'un cache dalında `key_padding_mask` sessizce yok sayılıyor — orta
- **Konum:** `block.py:57-64` (cache dalı `self.attention(...)` çağrısında maskeyi iletmiyor); ayrıca `transformer.py:88-93` statik dalı da aynı şekilde maskesiz.
- **Sorun:** `CausalTransformer.forward` maske+cache kombinasyonunu zaten reddettiği için (`transformer.py:144-145`) model seviyesinde ulaşılamıyor; ama blok/dikkat API'sini doğrudan kullanan biri `use_cache=True` + maske verdiğinde maske kaybolup yanlış sonuç alıyor. Sessiz yok sayma yerine hata gerekir.
- **Öneri:** Cache dalında `key_padding_mask is not None` ise `ValueError`, veya O1 ile birlikte cache dalını `_forward_impl` ile birleştirip tek çağrı yolu bırakmak (bkz. K-küçük-1).

### O3 — Statik cache: offset/length tutarlılığı hiç doğrulanmıyor; atlama hâlinde başlatılmamış bellek okunuyor — orta
- **Konum:** `attention.py:179-186` (`view(absolute_offset + seq_len)`), `transformer.py:159-161` (length ancak logitler hesaplandıktan sonra güncelleniyor), `transformer.py:526, 552` (spekülatif yol length'i elle senkronluyor).
- **Sorun:** (a) Çağıran `absolute_offset`'u `cache.length`'ten farklı verirse (örn. spekülatif geri-alma sonrası ya da doğrudan API kullanımında), `view` aradaki **hiç yazılmamış** (`torch.empty`) bölgeyi KV gibi okur — sessiz, belirlenimsiz bozuk çıktı. (b) Length güncellemesi gövde başarısız olursa (örn. kapasite aşımı bir katmanda) yarı yarıya yazılmış tampon + güncellenmemiş length kalır; bir sonraki kullanım üstüne yazar ama arada kalan durum tanımsız. (c) `_run_trunk`'u doğrudan çağıranlar (spekülatif) length'i elle yönetmek zorunda — kırılgan sözleşme.
- **Öneri:** Statik yazımda `offset == beklenen_length` doğrulaması (dinamik cache'de de `absolute_offset >= stored_past_len` kontrolü, `attention.py:187-190`); length güncellemesini yazmayla aynı yere taşımak veya `StaticKVLayer.write`'a length'i de işletmek.

### O4 — `generate`'de tek satırlık (batch=1) sol padding soyulmuyor — orta
- **Konum:** `transformer.py:233` (`input_ids.shape[0] > 1` koşulu).
- **Sorun:** Sol-pad soyma yalnızca batch>1'de devreye giriyor. Batch=1 + sol pad durumunda pad token'ları gerçek prompt token'ı gibi işleniyor (maske yok); probe'da pad'li/pad'sız son-logit farkı 0.076 ölçüldü (toy modelde argmax aynı zamana denk geldi ama logitler farklı — genel modelde ilk üretilen token değişecektir). Ayrıca sağ padding hiç soyulmuyor; çağıran "prompt sonunda pad" verirse onlar da gerçek token sayılıyor.
- **Öneri:** Koşulu batch'ten bağımsız yapmak (satır sayısından bağımsız soyma), ya da batch=1 sol-pad'i açıkça reddetmek/belgelemek.

### O5 — Beam search erken-durma ve final seçim mantığı **[doğrulanmalı]** — orta
- **Konum:** `transformer.py:393-426` (finished toplama), `434-449` (final seçim).
- **Sorun (kod okumasına dayalı):** (a) Her adımda o adımın en iyi EOS adayı `finished`'e ekleniyor; erken durma (`len(finished) >= num_beams`, satır 425) canlı ışınların hâlâ daha iyi bitmiş hipotez üretebilmesine bakılmadan kesiyor — standart "üst sınır" kontrolü yok. (b) Final havuzunda bitmemiş canlı diziler de yarışıyor (satır 444-447); uzunluk cezası α=0 iken canlı hipotezin kümülatif puanı, aynı önekin EOS'lu adayından her zaman ≥ olacağından, erken durduktan sonra **bitmemiş canlı dizi EOS'lu adayın önüne geçebilir** — yani çıktı EOS'suz bitebilir. Toy modelde 300 EOS seçeneğinin hiçbirinde bu durum gözlenmedi (probe), bu yüzden "çalışma zamanı örneği bulunamadı" olarak işaretliyorum; ama mantık gereği α>0'da da ters yönlü seçimler mümkün. (c) Aynı ışının her adımda EOS'lu kopyası havuza giriyor (yinelenen hipotezler).
- **Öneri:** Erken durmayı "canlı en iyi ham puan ≤ en kötü bitmiş puan (uzunluk cezasıyla)" koşuluna bağlamak; final havuzunu yalnızca bitmiş hipotezlerle sınırlamak (hiç bitmiş yoksa canlıları kullanmak).

### O6 — Tamamen maskeli satırlar (all-zero attention_mask) tanımsız davranışa açık — orta **[doğrulanmalı]**
- **Konum:** `transformer.py:142-150` (satır bazında en az bir geçerli token kontrolü yok), `attention.py:240-250`.
- **Sorun:** Bir satırın tamamı maskeliyse her sorgu konumu tamamen maskeli kalıyor. CPU ve CUDA math SDPA bunu 0 çıktıyla geçiriyor (probe, finite) ama backend'e göre (flash/efficient/genişletilmiş maskeler) NaN üretebilen bir durum; ayrıca eğitimde bu satırın kayıpları NaN → tüm batch kaybı NaN'e bulaşabilir. Sol-pad'li sorguların maskeli satırları da aynı sınıfta (bugün 0 çıktısı tesadüfen zararsız çünkü artık bağlantı+FFN konum-bağımsız).
- **Öneri:** `attention_mask` satır toplamı > 0 doğrulaması; istenirse tamamen maskeli satırlara SDPA öncesi güvenli varsayılan (örn. ilk konum) enjeksiyonu.

### O7 — Cache doğrulaması eksik: cihaz/dtype/batch (dinamik yolda) — orta
- **Konum:** `transformer.py:127-134` (yalnızca katman sayısı), `attention.py:187-190` (cat), `attention.py:54-57` (statik yazma biçimi denetimi var ama tampon↔config uyumu yok).
- **Sorun:** Dinamik cache'in batch/head_dim/cihaz uyumu hiç denetlenmiyor; uyumsuzluklar `torch.cat` veya SDPA içinde kriptik hatalar olarak patlıyor. Statik tampon, config'den farklı `n_kv_heads/head_dim` ile ayrılmışsa hata yazma biçimi denetiminden geliyor ama mesaj config referansı içermiyor. Ayrıca statik tampon dtype'i, autocast altında üretilen K/V ile aynı olmak zorunda değil: `copy_` sessizce cast yapıyor (CPU probe'da çalıştı); CUDA flash SDPA, query/key dtype uyumu isteyebilir **[doğrulanmalı]**.
- **Öneri:** `forward` girişinde cache'in `batch/n_kv_heads/head_dim/device` alanlarını config ve `input_ids` ile karşılaştıran ucuz bir doğrulama; mesajda beklenen/gerçek değerler.

### O8 — Pencere katmanlarında maske her forward'da O(T²) materialize ediliyor; statik cache'de yerel KV budanmıyor — orta (performans)
- **Konum:** `attention.py:233-259` (genel yol bool maske), `attention.py:182-183` (statik `view` tüm geçmişi döndürüyor).
- **Sorun:** (a) Pencere/maskeli her katman genel yola düşüyor ve `[1,1,T,S]` (maskeli hâlde `[B,1,T,S]`) bool maske üretiyor; T=8192'de katman başına ~64 MiB geçici bellek ve SDPA'nın bunu float'a genişletme ihtimali **[doğrulanmalı — backend'e bağlı]**. Hızlı yollar yalnızca penceresiz ve masksiz durumda devreye giriyor. (b) Dinamik cache yerel KV'yi buduyor (192-197) ama statik cache budamıyor: üretim sırasında pencere katmanları kapasitenin tamamını tutuyor ve `_attend` genel yolu her token'da büyüyen maskeyi yeniden üretiyor (bu, O8a'yı decode'da da vuruyor).
- **Öneri:** Statik `view`'ı pencere katmanında son `window_size` konumla sınırlamak (konum hesabı `key_start` zaten mutlak konumu geri yüklüyor); eğitim tarafında flex-attention / blok-maske veya en azından maskeyi dtype genişletilmesine gerek kalmayacak biçimde paylaşmak. Kısa vadede en azından maske konumlarının önceden hesaplanıp tekrar kullanımı.

### O9 — RoPE tabloları her katmanda, her forward'da yeniden üretiliyor — orta (performans)
- **Konum:** `attention.py:159-162`, `rope.py:82-92`.
- **Sorun:** Aynı (base, rope_dim, offset, T, dtype) için cos/sin tablosu katman başına ayrı `RotaryEmbedding` nesnelerinden her çağrıda `outer + cat + cos + sin` ile yeniden üretiliyor. Aynı tabanlı yerel katmanlar özdeş tabloları L kez hesaplıyor. Prefill'de T×D boyutunda L kopya; decode'da T=1'de bile L kez küçük arange/outer (cihaza gönderim senkronizasyonları dahil).
- **Öneri:** `(base, rope_dim, device, dtype)` anahtarlı tablo önbelleği veya `max_seq_len`'e kadar tek seferlik tablo + dilimleme (tablo yalnızca `rope_dim` genişliğinde olduğundan bellek ucuz).

### O10 — Kısmî RoPE'de tam-boyut durumu bile `cat` ile kopyalıyor — orta/küçük (performans)
- **Konum:** `attention.py:163-176`.
- **Sorun:** `rope_fraction=1.0` (varsayılan) iken bile `torch.cat((rotated, x[..., rope_dim:]))` çalışıyor; ikinci parça boş ama cat yine de tam boyutta yeni tensor ayırıyor. Q ve K için her katman/her adım birer gereksiz kopya.
- **Öneri:** `rope_dim == head_dim` ise doğrudan `apply_rotary_embedding` sonucunu kullanmak.

### O11 — `max_new_tokens` sessizce kırpılıyor — küçük/orta (sözleşme)
- **Konum:** `transformer.py:285-289`, `350-354`, `504-507`.
- **Sorun:** İstenen yeni token sayısı, bağlam dolduğunda sessizce azaltılıyor (`remaining = min(...)`); çağıran neden daha az token aldığını anlayamıyor. En azından dönüş uzunluğundan anlaşılıyor ama hata/bilgilendirme yok.
- **Öneri:** Belgelemek veya `remaining < max_new_tokens` iken uyarı.

### O12 — MTP başlıklarında softcap tutarsızlığı **[doğrulanmalı]** — küçük
- **Konum:** `transformer.py:191-194` (eğitim yolunda softcap uygulanıyor) vs `533-536` (spekülatif taslakta `head(...)` çıktısı softcap'siz argmax).
- **Sorun:** Bugün argmax, monoton `tanh` softcap altında değişmez olduğu için spekülatif sonuç etkilenmiyor (probe: softcap'li modelde spec == greedy). Ama taslak logitleri ileride örneklemeye geçerse tutarsızlık görünür hâle gelir. Ayrıca MTP başlık kaydırma sözleşmesi (başlık k'nın t+k+1'i mi t+k+2'yi mi tahmin ettiği) kodda belgelenmemiş; doğrulama kayıpsız olduğu için yanlış sözleşme yalnızca kabul oranını düşürür, çıktıyı bozmaz.
- **Öneri:** Taslak hesabında da `_logits_from_hidden`'dan geçmek (veya en azından softcap'i uygulamak) ve başlık kaydırma sözleşmesini `mtp.py` docstring'ine yazmak.

---

## 4. Küçük bulgular / kod kalitesi

- **Küçük-1 — `TransformerBlock`'ta yinelenen gövde:** `_forward_impl` (`block.py:27-46`) ile cache dalı (`57-72`) aynı rezidüel/norm sıralamasını iki kez yazıyor; O1/O2 gibi uyumsuzluklar buradan doğuyor. Tek gövdeye indirgemek (present döndürecek şekilde) hem bakım hem doğruluk kazancı.
- **Küçük-2 — `_attend`'te üç SDPA çağrısı:** hızlı yol, seq=1 yolu ve genel yol yalnızca maske/is_causal argümanlarında ayrılıyor (`attention.py:224-259`); küçük bir yardımcı fonksiyon gövdeyi sadeleştirir ve `enable_gqa` gibi argümanların tutarlılığını tek yerde toplar.
- **Küçük-3 — `is_causal=True` hızlı yolu gizli varsayıma dayanıyor:** (`attention.py:223`) `absolute_offset == 0` ⇒ "geçmiş yok" varsayımı; çağıran yanlış offset+geçmiş verirse sessizce yanlış hizalama. O3'teki doğrulamayla kapatılabilir.
- **Küçük-4 — Statik yazmada negatif offset denetimi yok:** `attention.py:48-53` yalnızca üst sınırı denetliyor; negatif offset dilimleme davranışı belirsizleştirir.
- **Küçük-5 — `rope_fraction` yuvarlaması sessiz:** `config.py:135-136`: 0.01 → 0 (fiilen NoPE), 0.99 → 62 (probe ile doğrulandı). Beklenmedik NoPE katmanı sürprizini önlemek için sonuç `rope_dim`'i ya doğrulamak ya belgelemek.
- **Küçük-6 — `global_rope_base`, pencere yokken tüm katmanlara uygulanıyor:** `config.py:145-149` + `116-122` (probe: penceresiz kurulumda katman 0'ın bazı 1e6). İsim "global" dese de penceresiz kurulumda her katman global sayıldığı için etki tüm modele yayılıyor — şaşırtıcı; belgelemek veya pencere gerektirmek gerekir.
- **Küçük-7 — YaRN doğrudan API'de `beta_fast > beta_slow` denetlenmiyor:** `rope.py:48-59`'daki clamp'ler ters betaları sessizce eziyor. Config tarafı denetliyor (`config.py:105-106`) ama `RotaryEmbedding`'i doğrudan kullanan korunmasız.
- **Küçük-8 — `RMSNorm` boyut doğrulaması yok; bf16 ağırlıkta her çağrıda kopya:** `norm.py:27` `self.weight.float()` — fp32 ağırlıkta no-op, ama yarı-hassasiyetli modelde her çağrıda cast+kopya. Ayrıca `x`'in son boyutu `dim` ile uyumsuzsa hata yayınlama (broadcast) yoluyla kriptikleşiyor.
- **Küçük-9 — `_run_trunk` final norm'u tüm konumlara uygulayıp sonra dilimliyor:** `transformer.py:107, 156-158`. `logits_to_keep=1` iken T-1 konumun normu boşa gidiyor (ucuz ama gereksiz; dilimlemeyi normdan önce yapmak eşdeğer ve daha ucuz).
- **Küçük-10 — Beam'de adım başına `.tolist()` + `float()` senkronizasyonları:** `transformer.py:395-403` her adımda her satır için GPU→CPU senkronizasyonu ve tam dizi dönüşümü yapıyor. `finished` adaylarını yalnızca durma koşulu yaklaşınca toplamak yeterli.
- **Küçük-11 — Varsayılan config değerlerinin kopyası:** `transformer.py:30-32` 50M değerlerini ikinci kez yazıyor; `get_model_config("50m")` ile tek kaynak olmalı (şu an eşitler ama sürüklenme riski var).
- **Küçük-12 — `_apply_repetition_penalty` satır döngüsü:** `transformer.py:572-577` her satırda `torch.unique` + indeksleme; batch'li üretimde adım başına B senkronizasyonu. Küçük batch'lerde sorun değil, büyük batch'te vektörleştirilebilir.
- **Küçük-13 — Sıcaklık aşırı küçükken taşma riski [doğrulanmalı]:** `transformer.py:586-590` `logits/temperature` — probe'da 1e-8 CPU'da çalıştı (softmax doygunluğu), ama ara değerler inf/NaN üretebilir; `temperature` için makul bir alt sınır veya `log_softmax` üzerinden örnekleme daha güvenli olurdu.
- **Küçük-14 — Spekülatif yolda `cache.length` bonus-EOS dalında güncellenmiyor:** `transformer.py:559-561` — cache atıldığı için zararsız, ama O3'teki kırılgan elle-senkron sözleşmesinin parçası.
- **Küçük-15 — MTP başlığı çift norm:** Gövde `final_norm`'lu gizli durumu veriyor (`transformer.py:107`), `MTPHead` kendi `RMSNorm`'unu bir kez daha uyguluyor (`mtp.py:23`). Mimari tercih olabilir ama belgelenmemiş; iki norm ard arda olması ölçek davranışını etkiler (doğrulanmalı — eğitim tarafı repo'da yok).

---

## 5. Genel sağlık özeti

Model gövdesinin çekirdeği — nedensel dikkat, GQA, kısmi/NoPE RoPE, hibrit pencere, dinamik/statik KV cache eşdeğerliği, YaRN rampı ve analitik parametre sayımı — **matematiksel olarak sağlam ve testlerle iyi kapsanmış** (85 test geçiyor; kritik eşdeğerlikler probe'larla da doğrulandı). Sorunlar çoğunlukla çekirdekte değil, **çevresinde**: üretim yolları (beam tampon yönetimi, batch EOS semantiği), API sözleşmelerinin sessizce yok sayılması (maske/offset düşmeleri), statik cache'in eğitimde ve offset atlamalarında korumasızlığı ve pencere/maske yollarındaki O(T²) materializasyonlar. Kodun geri kalanına göre test kapsamı bu çevresel yollarda daha ince (örn. batch EOS sonrası davranış, checkpoint'li offset, statik+training kombinasyonu test edilmemiş). Öncelik sırası: K1 (çökme), K3 (yanlış çıktı), K2 (performans), sonra O1–O3 (sessiz yanlışlıklar).

## 6. En önemli 10 bulgu (sıralı)

1. **K1** Statik cache ile parçalı eğitimde backward çöküyor (`attention.py:58-59,182-183`) — probe ile üretildi.
2. **K3** Greedy üretim batch>1'de EOS sonrası token üretiyor (`transformer.py:315`) — probe ile üretildi.
3. **K2** Beam search statik tamponu her adımda kapasite boyunda yeniden ayırıyor (`transformer.py:419-421`).
4. **O1** Checkpointing `absolute_offset`'u düşürüyor (`block.py:80-82`) — probe ile bire bir doğrulandı.
5. **O3** Statik cache'te offset/length tutarlılığı yok; atlama başlatılmamış belleği okuyor (`attention.py:182-183`).
6. **O8** Pencere/maske yollarında O(T²) bool maske materializasyonu + statik cache'de pencere budanmaması (`attention.py:233-259, 182-183`).
7. **O4** Batch=1 sol padding soyulmuyor, logitler değişiyor (`transformer.py:233`) — probe ile doğrulandı (fark 0.076).
8. **O2** Cache dalında `key_padding_mask` sessizce yok sayılıyor (`block.py:57-64`).
9. **O5** Beam erken-durma/final seçimde bitmemiş hipotezlerin EOS'luları geçebilmesi **[doğrulanmalı]** (`transformer.py:425, 441-449`).
10. **O9** RoPE tabloları katman başına yeniden üretiliyor (`attention.py:159-162`) — kolay önbellekle büyük kazanç.
