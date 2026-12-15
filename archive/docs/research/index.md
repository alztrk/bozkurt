# Bozkurt Araştırma Bilgi Tabanı

Sürekli araştırma döngüsünün kalıcı kaydı. Her kayıt: soru, hipotez,
kaynaklar (+tarih), kanıt düzeyi, uygulanabilirlik, hesaplar,
implementasyon, deney, sonuç, sınırlar, sonraki adım.

## Dizinler
- `literature/` — tarama notları (kaynak + kanıt düzeyi etiketli)
- `architectures/` — aday tasarımları ve hesapları
- `training/` — eğitim stratejisi çalışmaları
- `optimization/` — performans mühendisliği (Faz 0 vb.)
- `inference/` — çıkarım/KV/latency çalışmaları
- `quantization/` — düşük-bit çalışmaları (ternary yeniden başlatılmayacak)
- `experiments/` — CPU mikro-deneyleri ve pilot sonuçları
- `negative-results/` — başarısız deneyler ve gerekçeleri
- `decisions/` — mimari karar kayıtları
- `gpu-ready/` — GPU kuyruğu (script+konfig hazır deneyler)

## Ana dokümanlar
- `../v6-research.md` — ana araştırma raporu
- `../v6-experiment-protocol.md` — pilot protokolü
- `../v6-architecture-designs.md` — aday hesapları (doğrulanmış)
- `../v6-small-models.md` — 135M sınıfı strateji özeti
- `../v6-readiness-audit.md` — Faz 0/SFT/checkpoint denetimleri
- `../dataset-agent-handoff.md` — veri tarafı devri
- `../perf-plan.md` — performans planı (Faz 0 hazır)

## Güncel durum (2026-12-15)
- GPU bütçesi yok (0 CU); Faz 0 ilk GPU işi olarak hazır bekliyor.
- CPU mikro-deneyleri: loop adayları mikro ölçekte kararsız (aşağı bkz).
- Sıradaki: roadmap.md
