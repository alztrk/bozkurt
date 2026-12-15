# Negatif Sonuçlar

- **Loop arası detach (truncated backprop, her geçişte):** gradyan
  sıçramalarını giderdi (max 302→7) ama mikro görev öğrenmesini
  yok etti (recall şans seviyesi). Elendi; stabilite için lr ölçeği
  ve loop embedding sıradaki adaylar. (experiments/2026-12-15-micro.md)
- **Zero-shot loop (eğitim sonrası):** holdout 2,575→2,924 bozuldu;
  RK damped varyant kazanç vermedi. Baştan eğitilen loop'tan ayrıdır.
- **SGF-lite:** yerel testlerde kazanç yok (parklı; gerekçe paper §7).
- **MTP (bizim pilot):** 2000 adımda +0,077 nat ve +%65 süre ile elendi;
  literatür ölçek-koşullu olduğu için aday olarak düşük öncelikle kaldı.
- **Ternary++:** pilotlarda çöküş (5,70-5,78); düz asym2+anneal yolu seçildi.

Ertelenen mekanizmalar (kanıt yetersizliği bu ölçekte):
Mixture of Depths, Hyper-Connections/mHC, SSM hibritleri (bağlam ≥8K koşulu),
Differential Attention (≤830M kanıt yok).
