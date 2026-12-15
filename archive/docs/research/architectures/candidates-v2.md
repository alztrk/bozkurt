# Aday Kombinasyonlar (tur 2)

Temel adaylar: `../../v6-architecture-designs.md`. Buradakiler
birleşimlerin parametre/FLOP karşılıkları (meta-cihaz sayımı,
2026-12-15; FLOP kalibrasyonu kontrolle aynı).

| Kombinasyon | Param | Train FLOP/tok ≈ | Infer FLOP/tok ≈ | Not |
| --- | --- | --- | --- | --- |
| Kontrol | 142,2M | 1,04G | 0,35G | referans |
| Deep-narrow + MTP2 (d512 L44) | 142,4M | ~1,22G | 0,36G | MTP pilotu deep gövdede |
| Wide + Loop2 (d1280 L6 ×2) | 134,9M | ~1,92G | 0,64G | etkin derinlik 12, geniş gövde |
| Recurrent d1024L10×3 + MTP1 | 139,0M | ~3,05G | loop'a göre | MTP bağımsız değişken olarak |
| Deep + Loop2 (d512 L44 ×2) | 141,9M | ~2,14G | 0,72G | en derin etkin (88); aktivasyon en yüksek |

Tasarım notları:
- **Shared FFN + bağımsız attention / tersi:** config'de karşılığı yok;
  implementasyon blok-seviyesinde yeni parametre (paylaşılan modül
  referansı) ister. MobileLLM-LS'nin ardışık-blok paylaşımı (her bloğu
  iki kez koşmak) bizim loop_count ile zaten ifade edilebilir —
  paylaşım granülaritesi seçimi P1 değişkenidir.
- **Hybrid attention + selective recurrence:** pencere katmanlarda loop,
  global katmanlarda tek geçiş gibi karışık desenler kodda loop'un
  katman-seçmeli uygulanmasını ister (yeni flag tasarımı, Faz-2).
  Önce tekdüze loop pilotları.
- **Dynamic depth (adaptive exit):** PonderNet/ACT başlığı yeni kod ister;
  önce sabit-loop çıkarım taraması (r=1..4) eğrisinin şekli görülür.
- **Mixture of Depths / Hyper-Connections / SSM hibritleri:** literatür
  taramasındaki gerekçeyle bu ölçekte ertelendi (bkz. ../literature/).
  Yeniden açılma koşulları roadmap'te yazılı.
