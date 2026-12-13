# 20B Token Hedefi: HF Veri Seti Araştırması

**Tarih:** 2026-12-13
**Hedef yorum:** Toplam ~20 milyar **benzersiz** token havuzu (TR 10B + EN 10B,
beş kategoride). Boyut başına alt kümeler ve epoch tasarımı önceki adımda
belirlendi (Chinchilla ~20 token/parametre görülen token). Bu not hangi
kaynakların gerçekten var olduğunu, lisanslarını ve büyüklüklerini kaydeder.
Lisanslar HF API kartlarından 2026-12-13'te doğrulandı; token tahminleri
bayt/boyut üzerinden kaba hesaptır (±%50), gerçek değer tokenizer sonrası ölçülür.

## Ana bulgu

**Katı MIT kuralıyla 20B (özellikle TR 10B) bugün HF'de mevcut değil.**
İngilizce tarafı MIT kaynaklarla birkaç milyar tokene ulaşabilir; Türkçe
tarafında doğrulanmış MIT metin toplamı ~0,1B token'ın altındadır.
Aşağıdaki iki senaryo bu gerçeğe göre kuruldu.

## 1. İngilizce kaynaklar

| Kaynak | Lisans (API) | Boyut | Kategori | Durum |
| --- | --- | --- | --- | --- |
| `openai/gsm8k` | mit ✓ | 7,5K problem (~4 MB) | matematik | Hazır (scriptte aktif) |
| `EleutherAI/hendrycks_math` | mit ✓ | ~7,5K problem (~10 MB) | matematik | Hazır |
| `segyges/OpenWebText2` | mit ✓ | 35 GB tar, ~17B token (bilinen büyüklük) | genel + tarih/kültür etiketiyle | Akışla örnekleme yazılacak |
| `bigcode/the-stack` | other (içerik izin-veren filtreli, kapılı) | 6 TB | kod | Karar bekleniyor |
| `HuggingFaceTB/cosmopedia` | **apache-2.0** | ~25B token sentetik (185 GB metin) | genel/kültür/matematik (yapılandırma bazında) | MIT değil — istisna adayı |
| `m-a-p/FineFineWeb` | **apache-2.0** | Alan bazlı, toplam 100B+ token | genel/tarih/kültür (alan etiketiyle!) | MIT değil — istisna adayı; alan kategorileri bizim taksonomiye yakın |
| `HuggingFaceTB/finemath` | **odc-by** | 34B token matematik | matematik | MIT değil — elendi |
| `HuggingFaceTB/smollm-corpus` | **odc-by** | Cosmopedia-v2 + FineWeb-Edu + Python-Edu | karışık | MIT değil — elendi |
| `codeparrot/codeparrot-clean` | etiketsiz | 27 GB json.gz, Python dosyaları | kod | Lisans belirsiz — katı kuralda elenir |

## 2. Türkçe kaynaklar

| Kaynak | Lisans (API) | Boyut | Kategori | Durum |
| --- | --- | --- | --- | --- |
| `NumanKaanKaratas/turkish-sentences` | mit ✓ | 1,98M cümle (~25M token tahmini) | genel | ⚠ Kalite: ilk kayıtlar yapay eşanlamlılık cümleleri; doğal metin değil. Denetim şart |
| `BILGEM-AI/GSM8K-TR` | mit ✓ | 8,5K problem | matematik | Hazır (TR alanları) |
| `berhaan/Turkish-gsm8k` | mit ✓ | ~8,5K | matematik | Yedek |
| `metehan777/cc-turkish-fulltext-CC-MAIN-2026-21` | mit (paket) | 31,4M URL indeksi (1 GB) | genel potansiyeli | ⚠ İçerik değil URL listesi; metin Common Crawl WARC'lardan çekilmeli |
| `wikimedia/wikipedia` (tr) | **cc-by-sa-3.0 + gfdl** | TR alt kümesi ~yüz milyonlarca token (tahmini) | genel/tarih/kültür (makale bazlı!) | MIT değil — istisna adayı; en güçlü TR metni |
| `ksolovev/fine-news` (tur_Latn) | etiketsiz | Çokdilli haber derlemi; TR parçası aylık dil dizinlerinde | genel (+güncel tarih) | Lisans belirsiz; haber ağırlıklı |

Türkçe matematik dışında MIT'li, doğal, büyük ölçekli metin fiilen yok.
Bunun nedeni alanın yapısı: Türkçe açık derlemlerin çoğu CC BY-SA (Wikipedia),
CC0 ya da lisanssız web taramalarıdır.

## 3. Senaryolar

### A. Katı MIT (kural aynen)

- EN: OpenWebText2'den akışla ~4–6B genel token + matematik (küçük) +
  kod yok (The Stack elenir; alternatif küçük MIT kod kaynakları aranırsa ~0,1B).
- TR: ~0,03–0,1B benzersiz token (sentences + GSM8K-TR).
- Toplam benzersiz: **~5–6B**, TR/EN eşitliği sağlanamaz (TR ~%2).
  Görülen-token eşitliği ancak TR'nin ~50+ epoch tekrarıyla olur —
  Muennighoff sınırının çok üstü, kalite çöker. **20B hedefi bu senaryoda imkânsız.**

### B. İzin verici aileye esnetme (MIT + Apache-2.0 + CC0; CC BY-SA hariç)

- EN: OpenWebText2 (MIT) + Cosmopedia (Apache) + FineFineWeb alanları (Apache)
  → 10B benzersiz rahatlıkla aşılır.
- TR: Hâlâ zayıf. FineFineWeb/Cosmopedia TR içermez. TR tarafı yine
  turkish-sentences + CC-WET çekimiyle ~0,5–1B'ye çıkar; 10B yine olmaz.

### C. Pratik yol (önerilen)

Lisans kuralını kategoriye göre katmanlandır:

- **Kod ve matematik:** MIT/izin-veren kaynaklar (mevcut plan aynen).
- **Genel/tarih/kültür EN:** MIT kaynaklar (OpenWebText2) yeterli.
- **Genel/tarih/kültür TR:** Wikipedia-TR (CC BY-SA) + istenirse Fine-News TR
  (etiketsiz, mevcut haber metinleri) ile ~0,5–1B benzersiz TR token.
- Toplam benzersiz: EN ~8–10B + TR ~1B ≈ **9–11B**. 20B "görülen token"
  hedefi, alt küme tasarımındaki gibi epoch ≤4 ile karşılanır
  (1B model için 8–10B görülen zaten Chinchilla'nın yarısıdır; havuz
  büyüdükçe oran düzelir).

20B benzersiz token, TR'de ancak Common Crawl WET'ten aylarca çekimle
mümkün olur (31,4M TR URL'lik indeks hazır; WARC kayıt çekimi + filtre
hacmi TB sınırı gerektirir). Bu, ayrı bir mühendislik projesidir ve
lisans gri alanındadır (sayfa içerik lisansları tek tek MIT değildir).

## 4. Depolama ve işleme notu

20B token pipeline'ı: ham metin ~75 GB + filtrelenmiş ~75 GB (aynı içerik,
ayrı kopya) + tokenize 40 GB ≈ 190 GB çalışma alanı; yerel D: üzerinde
178 GB boş var — akışlı işleme (kaynak shard işlendikçe silme) şarttır.
Büyük indirme Colab VM'inden de yapılabilir (HF CDN'e yakınlık nedeniyle
genelde yerel bağlantıdan hızlıdır); ancak VM diski geçicidir, kalıcı çıktı
Drive'a yazılmalıdır. İki yol da akışlı silmeyi gerektirir; sıkıştırılmış
tokenize saklama (yukarıda) transferi ~11 GB'a indirir.

**Sıkıştırma ölçümü (2026-12-13):** GSM8K'nın tamamı (14.973 kayıt, 2,70M
token, bizim tokenizer'la kodlanmış) üzerinde zlib seviye 6, ham uint16
akışını **3,70×** sıkıştırdı (5,40 MB → 1,46 MB); ham metnin kendisi 3,11×
sıkışıyor. Yani 20B tokenize akış ~40 GB yerine ~11 GB tutulup taşınabilir.
Bu, salt arşiv/transfer kazancı değildir: blok bazlı sıkıştırmalı BTID v3
(örn. 1M token'lık bloklar + zstd), okuyucuda blok önbelleğiyle
mmap'siz rastgele erişimi de mümkün kılar; ancak eğitim okuyucusu bunu
şimdilik uygulamıyor (BTID v2 ham uint16). Ölçüm küçük sözlükle yapıldı;
gerçek 16K sözlükte oran değişebilir, zstd zlib'den tipik olarak biraz
daha iyidir.

**Transfer akışı (kararlaştırılan):** Yerelde hazırla → tokenize et →
shard'ları zlib ile paketle (`scripts/pack_dataset.py`, ~3,7×) → HF Hub'a
gizli repo olarak yükle → Colab'da indirip aç (`scripts/unpack_dataset.py`) →
eğitim mmap ile. Sıkıştırılmış veri eğitimde VRAM'i etkilemez: açma CPU/disk
tarafında olur, GPU yalnızca batch'leri görür. VRAM duvarı model +
optimizer + aktivasyonlardır; veri tarafında karşılığı gradient
checkpointing, parçalı CE ve micro-batch'tir (bkz. training-memory-128k).

## 5. Öneri

1. **Faz 1 (şimdi):** Senaryo C'nin MIT kısmı — EN matematik + TR matematik +
   TR cümleler kalite denetimiyle + OpenWebText2 akış örneklemesi.
   Hedef benzersiz havuz: ~1–2B token (-TR payı küçük).
2. **Karar A:** Wikipedia-TR (CC BY-SA) TR genel/tarih/kültürün bel kemiği
   olsun mu? (Tek güçlü seçenek budur.)
3. **Karar B:** Kod için The Stack istisnası (kapılı, izin-veren içerik) kabul mü?
4. **Karar C:** Fine-News TR (lisans etiketsiz haberler) kullanılsın mı?
5. Faz 2: Kararlara göre havuzu 20B görülen-token bütçesine ölçeklemek
   (benzersiz + ≤4 epoch tasarımıyla).

## 6. Kaynaklar

HF API kartları (2026-12-13): `openai/gsm8k`, `EleutherAI/hendrycks_math`,
`segyges/OpenWebText2`, `bigcode/the-stack`, `HuggingFaceTB/cosmopedia`,
`HuggingFaceTB/smollm-corpus`, `HuggingFaceTB/finemath` (elendi),
`m-a-p/FineFineWeb`, `NumanKaanKaratas/turkish-sentences`,
`BILGEM-AI/GSM8K-TR`, `berhaan/Turkish-gsm8k`,
`metehan777/cc-turkish-fulltext-CC-MAIN-2026-21`, `wikimedia/wikipedia`,
`ksolovev/fine-news`, `codeparrot/codeparrot-clean` (etiketsiz).
Ölçek yasası: Muennighoff ve ark., 2023 (arXiv:2305.16264).
