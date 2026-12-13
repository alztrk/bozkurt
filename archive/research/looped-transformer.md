# Looped Transformer: Parametre Paylaşımı ve Yinelemeli Derinlik

**Tarih:** 2026-12-13
**Bağlam:** Bozkurt boyut ailesi (50M–1B) nominal olarak **saklanan benzersiz
parametre** sayısıyla tanımlıdır. Looped transformer, aynı blokları birden
kez çalıştırarak etkin derinliği parametre sayısından ayırır.

## 1. Fikir

Klasik transformer'da derinlik ve parametre sayısı birlikte büyür: 24 katman
için 24 ayrı blok gerekir. Looped (yinelemeli) transformer'da bloklar
paylaşılır; gizli durum aynı blok(lar)dan birden kez geçer. Etkin derinlik =
benzersiz katman × yineleme sayısı; saklanan parametre yalnızca benzersiz
katmanlara göredir.

Tarihçe: Universal Transformer (Dehghani ve ark., 2018) parametre paylaşımı +
ACT (adaptive computation time) ile adım adım durma fikrini getirdi. Yang ve
ark. (2023) ile Giannou ve ark. (2023), looped transformer'ların algoritmik
hesaplamayı (ör. kopyalama, aritmetik) standart transformer'lardan daha iyi
öğrenebildiğini gösterdi. 2025'te Geiping ve ark. (Huginn) bunu dil modeline
taşıdı: 2 katmanlık prelude + 4 katmanlık yinelemeli çekirdek + 2 katmanlık
coda; eğitimde değişken yineleme sayısıyla eğitildi, çıkarımda yineleme
sayısı artırılarak **test-zamanı hesap ölçekleme** sağlandı (token üretmeden
gizli uzayda daha çok düşünme).

## 2. Varyantlar

| Varyant | Yapı | Not |
| --- | --- | --- |
| Tam yığın tekrarı | L benzersiz bloktan oluşan yığın K kez çalışır | Bizim uyguladığımız ilk biçim: mevcut kodda en küçük değişiklik |
| Tek/blok çekirdek (Huginn tarzı) | Prelude + paylaşılan çekirdek ×K + coda | Çıkarımda K serbest; giriş/çıkış katmanları uzmanlaşır |
| Blok başına yineleme | Her blok art arda K kez | Daha yerel yineleme; yığın tekrarıyla karıştırılmamalı |
| Katmana özel düzeltme | Paylaşılan ağırlığa küçük düşük-rank ekler (Looped-LoRA çizgisi) | Paylaşımı esnetir, parametre ekler |

## 3. Kazanç ve bedeller

**Kazançlar:**
- Aynı saklanan parametreyle daha derin hesap; küçük modellerde kapasite/hesap
  dengesini ayarlama esnekliği.
- Çıkarımda yineleme sayısını artırma olanağı (değişken sayıda yinelenerek
  eğitilirse): zor soruda daha çok hesap, kolayda az.
- Eğitimde aktivasyon belleği checkpointing ile yineleme başına sınırlanabilir.

**Bedeller:**
- Token başına hesap yineleme sayısıyla çarpılır (gecikme artar).
- KV cache **küçülmez**: her yineleme ayrı KV durumu üretir; cache boyutu
  etkin derinlikle ölçeklenir. %90 KV hedefiyle looped tek başına çelişir —
  GQA/hibrit yineleme sayısıyla birlikte hesaplanmalı.
- Geri yayılım yinelemeler boyunca akar; gradyan checkpointing ve ön-norm
  olmazsa kararlılık zorlaşır.
- Eğitilen yineleme sayısının ötesinde çıkarımda yinelemeyi artırmak her
  zaman işe yaramaz; çalışmalar ölçeklemenin eğitilen derinlik civarında
  durduğunu, değişken yinelemeyle eğitim gerektiğini gösteriyor.

## 4. Bozkurt uygulaması (v0.1 sonrası)

`ModelConfig.loop_count` (varsayılan 1): `n_layers` benzersiz blok sayısıdır,
etkin derinlik `n_layers × loop_count`. Parametre sayımı benzersiz
parametreleri sayar; boyut ailemizin nominal değerleri bu anlamda korunur.
Cache, etkin katman başına girer (uzunluk = etkin katman sayısı).

Deney planı (eğitim hattı kurulduktan sonra, sıralı):
1. Aynı benzersiz parametreyle loop=1 (baz) vs loop=2 vs loop=4 ilk koşular
   (50M/150M pilot): kayıp eğrisi ve tokens/sn karşılaştırması.
2. Değişken yinelemeli eğitim (batch başına rastgele K) + çıkarımda
   K taraması — Geiping tarifinin küçük ölçekli kopyası.
3. Huginn tarzı prelude/core/coda ayrışması ancak (1)–(2) umut verirse.

## 5. Kaynaklar

1. Dehghani ve ark., *Universal Transformers*, 2018. https://arxiv.org/abs/1807.03819
2. Yang ve ark., *Looped Transformers are Better at Learning Learning
   Algorithms*, 2023. https://arxiv.org/abs/2310.10402
3. Giannou ve ark., *Looped Transformers as Programmable Computers*, 2023.
   https://arxiv.org/abs/2301.13196
4. Geiping ve ark., *Scaling up Test-Time Compute with Latent Reasoning:
   A Recurrent Depth Approach*, 2025. https://arxiv.org/abs/2502.05171
5. Proje içi: `docs/proje.md`, `research/kv-cache-context-memory.md`.
