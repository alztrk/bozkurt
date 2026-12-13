# Bozkurt — Sıfırdan Yeniden Başlangıç

**Alican Öztürk** (öğrenci)

Bu proje, yaklaşık 50 milyon parametreli decoder-only bir dil modelinin tek GPU ile
sıfırdan geliştirilmesi çalışmalarıdır. İlk koşu (10K → 100K → 157K adım) tamamlandı ve
sonuçları `docs/proje.md` dökümanında belgelenmiştir. İlk koşunun kodu,
verisi ve checkpoint'leri 2026-12-13'te tamamen silindi (12,9 GB); geriye yalnızca
döküman kayıtları kaldı.

Transformer mimarisi sıfırdan yeniden yazıldı ve tamamlandı (v0.4: dense gövde,
GQA/hibrit dikkat, KV cache, üretim ve MTP başlıkları; 94 test yeşil).
Sıradaki adım veri hattıdır.

## Ağırlık nicemleme

Eğitimde mevcut komuta `--ternary --quant-scheme sym15` ekleyerek
15 seviyeli simetrik nicemlemeyi seçebilirsiniz. Her satırın kırpma sınırı
RMS değerinin 2,5 katıdır. Karşılaştırma için `sym13` satırın ortalama
mutlak değerinin üçte birini adım olarak kullanır. İki şema da sıfırı
korur ve `--quant-ratio` değerinden bağımsızdır.

Bu seçenekler ileri geçişte ağırlıkları nicemler. Eğitim FP32 ana
ağırlıkları korur ve standart matris çarpımı kullanır. Checkpoint dosyası
4 bit paketlenmez. `--ternary` tek başına üç seviyeli şemayı seçer.

## Bilgi Bankası (aktif)

| Yol | İçerik |
| --- | --- |
| `docs/proje.md` | Tek döküman: proje özeti, ilk koşudan dersler, yeni kurulum planı ve özet sayılar |
| `research/` | Araştırma notları (matris temsili seçenekleri, dense–MoE araştırması) |

## İlk Koşu Kayıtları

Kod, veri ve checkpoint'ler silindi. Ölçümler `docs/proje.md` içindeki özetlerde duruyor.

## İlk Koşudan Özet Dersler

- Doğrulama kaybı 100K adımdan sonra plato yaptı; üretim kalitesi düzelmedi.
- Yapısal veri filtresi anlamsal kaliteyi elemiyor; dil etiketi yoktu.
- YaRN, 4K ekstrapolasyon şaşkınlığını ~140'tan ~32'ye indirdi (eğitilmiş uzun bağlam değildir).
- Ölçüm disiplini: boşta GPU, tekrarlı benchmark, doğru MFU paydası, kirlenme denetimi.

Ayrıntılar `docs/proje.md` içindedir.

## Ortam

Sanal ortam proje kökündedir (`.venv/`, Python 3.12). Kullanım: komutlarda
`.venv\Scripts\python.exe` doğrudan verilir; `Activate.ps1` gerekmez.

    .\.venv\Scripts\python.exe scripts\check_env.py   # ortam + CUDA saglama kontrolu

Bağımlılıklar `requirements.txt` içindedir. Windows'ta PyPI varsayılanı CPU-only
torch kurar; CUDA için dosyanın başındaki `--index-url .../cu128` komutu gerekir
(2026-12-13'te doğrulandı: torch 2.11.0+cu128, RTX 3060, GPU matmul çalışıyor).

## Yeni Dizin Düzeni (iki dilli)

Dil kararı: `docs/proje.md` içindeki "Dil kararı" bölümü — eğitim Python/PyTorch, veri araçları Rust.

| Yol | Dil | İçerik |
| --- | --- | --- |
| `src/bozkurt/` | Python | Model, eğitim ve değerlendirme paketi |
| `src/bozkurt/dataset/` | Python | Veri seti paketi (BTID shard okuma ve veri yükleme kodu burada olacak) |
| `tests/` | Python | Birim testleri (`python -m unittest discover -s tests`) |
| `scripts/` | Python | Ortam kontrolü gibi yardımcı betikler |
| `native/` | Rust | `tokenizer` ve `filter` binary'leri (Cargo projesi) |
| `checkpoints/` | — | Eğitim çıktıları (gitignore'lu) |
| `docs/`, `research/` | — | Makale, deney günlüğü, ADR'ler, araştırma notları |

İskelet doğrulandı (2026-12-13): paket editable kuruldu ve smoke testi yeşil,
her iki Rust binary'si derlenip çalışıyor.

## Yeniden Kurulum Sırası (plan)

1. Proje iskeleti ve araç zinciri (Python ortamı, test düzeni) — kök dizinde
2. Veri hattı: derlem toplama, dil etiketleme, filtreleme
3. Belirteçleyici (tokenizer)
4. Transformer mimarisi (en küçük çalışan sürümden başlayarak)
5. Eğitim hattı ve kısa pilot koşu
6. Değerlendirme ve üretim örnekleri
7. Uzun koşu ve uzun bağlam aşaması

Her adımda bir öncekinin testleri yeşil olmadan sonrakine geçilmez.
