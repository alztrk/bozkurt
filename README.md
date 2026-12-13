# Bozkurt — Sıfırdan Yeniden Başlangıç

**Alican Öztürk** (öğrenci)

Bu proje, yaklaşık 50 milyon parametreli decoder-only bir dil modelinin tek GPU ile
sıfırdan geliştirilmesi çalışmalarıdır. İlk koşu (10K → 100K → 157K adım) tamamlandı ve
sonuçları `docs/research-paper.md` makale taslağında belgelenmiştir. İlk koşunun kodu,
verisi ve checkpoint'leri 2026-12-13'te tamamen silindi (12,9 GB); geriye yalnızca
makale, deney günlüğü ve metrik arşivi kayıtları kaldı.

Artık her şey — transformer mimarisi de dâhil — adım adım sıfırdan yeniden yazılacak.
Bu kök dizin bu nedenle bilerek boştur: yeni kod, yeni yapılandırma ve yeni veri hattı
sıralı adımlarla burada kurulacaktır.

## Bilgi Bankası (aktif)

| Yol | İçerik |
| --- | --- |
| `docs/research-paper.md` | İlk koşunun deneyimlerini anlatan makale taslağı (yayın öncesi eksikler Ek B'de) |
| `docs/research-log.md` | Kronolojik benchmark ve deney kayıtları |
| `research/` | Araştırma notları (matris temsili seçenekleri), temiz-validation manifesti, silinen checkpoint'lerin metrik arşivi |

## İlk Koşu Kayıtları

Kod, veri ve checkpoint'ler silindi. Makale ve deney günlüğündeki ölçümler ile
`research/metrics-archive/` altındaki metrik günlükleri, ilk koşudan kalan kanıtlardır.

## İlk Koşudan Özet Dersler

- Doğrulama kaybı 100K adımdan sonra plato yaptı; üretim kalitesi düzelmedi.
- Yapısal veri filtresi anlamsal kaliteyi elemiyor; dil etiketi yoktu.
- YaRN, 4K ekstrapolasyon şaşkınlığını ~140'tan ~32'ye indirdi (eğitilmiş uzun bağlam değildir).
- Ölçüm disiplini: boşta GPU, tekrarlı benchmark, doğru MFU paydası, kirlenme denetimi.

Ayrıntılar makale taslağındadır.

## Ortam

Sanal ortam proje kökündedir (`.venv/`, Python 3.12). Kullanım: komutlarda
`.venv\Scripts\python.exe` doğrudan verilir; `Activate.ps1` gerekmez.

    .\.venv\Scripts\python.exe scripts\check_env.py   # ortam + CUDA saglama kontrolu

Bağımlılıklar `requirements.txt` içindedir. Windows'ta PyPI varsayılanı CPU-only
torch kurar; CUDA için dosyanın başındaki `--index-url .../cu128` komutu gerekir
(2026-12-13'te doğrulandı: torch 2.11.0+cu128, RTX 3060, GPU matmul çalışıyor).

## Yeni Dizin Düzeni (iki dilli)

Dil kararı: `docs/adr-0001-languages.md` — eğitim Python/PyTorch, veri araçları Rust.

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
