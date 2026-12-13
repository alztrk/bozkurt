# Derlem Planı: İki Dil, Dört Kategori, MIT Lisansı

**Tarih:** 2026-12-13
**Kararlar:** Yalnızca MIT lisanslı Hugging Face veri setleri; Türkçe ve
İngilizce token sayısı eşit; her dilde kod, matematik, tarih ve kültür
kategorileri. Lisanslar bu not yazılırken HF API kartlarından tek tek
doğrulandı (2026-12-13).

## 1. Düzen

```
data/raw/
├── tr/{code,math,history,culture}/
└── en/{code,math,history,culture}/
    shard_00000.txt ...
```

Filtre her dil+kategori dizinine ayrı koşulur; dil etiketleri
`language_manifest.csv` ile taşınır. Tokenizer, manifest üzerinden iki dili
eşit bayt bütçesiyle örnekler.

Kategori kotaları eğitim karışımında hedeflenir (bire bir derlem oranı
değil): kültür/genel %45, kod %20, tarih %20, matematik %15. Matematik
kaynakları küçük olduğu için kotası tekrarla (oversampling) karşılanır;
derlem tarafında kopya üretilmez.

## 2. Doğrulanmış adaylar

### İngilizce

| Kategori | Veri seti | Lisans | Boyut | Not |
| --- | --- | --- | --- | --- |
| matematik | `openai/gsm8k` (train 7.473) | **MIT** ✓ | ~4 MB | Soru+çözüm metni olarak yazılır |
| matematik | `EleutherAI/hendrycks_math` (train ~7.500) | **MIT** ✓ | ~10 MB | Alan bazlı config'ler |
| kültür/genel | `segyges/OpenWebText2` | **MIT** ✓ | 35 GB tar | Tümü indirilmez; ilk N kayıt akışla alınır |
| kod | `bigcode/the-stack` | ⚠ `other` (izin veren lisanslarla filtreli içerik, kapılı erişim) | 6 TB | Katı "MIT etiketli" kuralına uymuyor — bkz. §3 |
| tarih | — | — | — | Ayrı MIT tarih derlemi bulunamadı; genel web metninden anahtar-kelime etiketlemesiyle ayrıştırma planı |

### Türkçe

| Kategori | Veri seti | Lisans | Boyut | Not |
| --- | --- | --- | --- | --- |
| kültür/genel | `NumanKaanKaratas/turkish-sentences` | **MIT** ✓ | 1,98M satır, ~102 MB | Cümle kayıtları; hazırlıkta ~600 karakterlik belgelere birleştirilir. Kaynak/provenance kartta zayıf — içerik denetimi şart |
| matematik | `BILGEM-AI/GSM8K-TR` | **MIT** ✓ | 8,5K örnek | EN orijinali de içeriyor; yalnız TR alanları kullanılır |
| matematik (yedek) | `berhaan/Turkish-gsm8k` | **MIT** ✓ | ~8,5K | Topluluk çevirisi; BILGEM tercih edilir |
| kod | — | — | — | MIT'li Türkçe kod derlemi bulunamadı |
| tarih | — | — | — | Genel Türkçe metin yokluğu (bkz. §3) |

Dışlananlar: `HuggingFaceTB/finemath` lisansı **ODC-BY** (MIT değil, elendi);
`metehan777/cc-turkish-fulltext...` içerik değil yalnız URL indeksi (kullanılamaz);
`Skylion007/openwebtext` **CC0** (MIT değil; istenirse istisna kararı gerekir).

## 3. Bilinçli karar bekleyen üç nokta

1. **Kod kategorisi (EN):** The Stack içerik olarak izin veren lisanslı
   (MIT/Apache/BSD) kodlardan filtreli ama HF etiketi `other` ve kapılı
   (e-posta + şart kabulü). Katı MIT kuralı istenirse alternatif küçük
   MIT kod derlemleri aranmalı; esnetilirse The Stack'ten akışla örnekleme
   (örn. ilk ~2 GB Python dosyası) yeterlidir.
2. **Türkçe genel metin kıtlığı:** Katı MIT altında TR kültür/tarih için tek
   hazır aday `turkish-sentences` (kalite denetimi şart). Daha güçlü bir TR
   metni istenirse lisans kuralının esnetilmesi gerekir (örn. CC BY / CC BY-SA
   Wikipedia-TR) — bu kullanıcı kararıdır, varsayılan MIT kalır.
3. **Kodun dili:** Kod çoğunlukla İngilizce yorum/içerik taşır. Tasarım
   önerisi: kod kategorisi `en/code` altında toplanır; TR tarafının token
   eşitliği, kültür/tarih payı artırılarak tutturulur. Alternatif: kod iki
   dile de sayılır ama TR kod kotası Türkçe yorumlu dosya taramasıyla doldurulur.

## 4. Hedef büyüklük (1. faz)

- Toplam tekil token hedefi: ~1 milyar (dil başına ~500M), 50M modelin
  Chinchilla bütçesine uygun; büyük boyutlar aynı derlemi çoklu dönemle
  tekrarlayacak ya da derlem genişletilecek.
- Kategori token payları (dil başına): kültür/genel ~225M, tarih ~100M,
  kod ~100M, matematik ~75M (küçük kaynaktan tekrarla).

## 5. İndirme scripti

`scripts/download_corpus.py` (bağımlılık: `requirements-corpus.txt`):

- Kayıt defteri yalnızca lisansı doğrulanmış ve etkin adayları içerir;
  kapılı/esnetme bekleyenler `enabled=False` işaretli ve açıklayıcı hata verir.
- Matematik: "Soru/Cevap" (TR) ve "Question/Answer" (EN) metin biçimi.
- Cümle derlemi: ardışık cümleler ~600 karakterlik belge hâline birleştirilir.
- Shard yazımı ~4 MB'da bir dönüşümlü (`shard_00000.txt`...), kayıtlar boş
  satırla ayrılır (filtre/tokenizer sözleşmesiyle aynı).

## 6. Kaynaklar

HF API kartları (2026-12-13 doğrulaması): `openai/gsm8k`, `EleutherAI/hendrycks_math`,
`segyges/OpenWebText2`, `bigcode/the-stack`, `NumanKaanKaratas/turkish-sentences`,
`BILGEM-AI/GSM8K-TR`, `berhaan/Turkish-gsm8k`, `HuggingFaceTB/finemath` (elendi).
