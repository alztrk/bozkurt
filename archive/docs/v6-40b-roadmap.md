# V6 40B Havuz Yol Haritası (ölçülen durumdan)

Ölçülen havuz (2026-12-19): **25.709B token** (TR 13.236B / EN 12.473B).
40B hedefine kalan: **+14.291B**. %50/%50 için 40B'de TR 20B, EN 20B →
TR +6.764B, EN +7.527B.

## Kaynak bütçesi (doğrulanmış, lisanslı)

| Kaynak | Lisans | Kalan kapasite (kart) | Önerilen yeni dilim |
|---|---|---:|---:|
| hasankursun/turkish-corpus-100b | Apache-2.0 | ~100B token | TR 4–5 × 2M doküman ≈ 7,6–9,5B |
| open-web-math | ODC-By | ~14B token | EN 2–3 × 150K doküman ≈ 0,7–1,0B |
| finemath (3+) | ODC-By | ~33B token | EN 4–6 × 300K doküman ≈ 2,1–3,2B |
| mevcut diğer açık setler (kod, talimat) | çeşitli açık | sınırlı | EN 0,2–0,5B |

TR web üç dilimi (3M doküman) TR'yi 13,24B'ye taşıdı. 4 dilim daha TR'yi
~20B'ye getirir. EN için OpenWebMath+FineMath devam dilimleri ~3–5B ekler;
kalan EN açığı (≈3–4B) için yeni doğal bilim/kod kaynakları gerekir.

## Disk ve süre

- Ölçülen: 1,9B TR dilimi ≈ 15,3GB (metin + BTID), ~3 saat akış.
- 8 dilim için ≈ 120GB ek disk ve ~24 saat arka plan işlem. D: boş alan
  raporlama anında 177GB; ana ajanın eşzamanlı kullanımı için en az 30GB
  güvenlik payı bırakılır.
- Disk dolmaya yaklaşırsa: ara metinler tokenize edildikten sonra silinir
  (yeniden üretilebilir: HF streaming) veya BTID+zstd (2,02×) kullanılır.

## Kalite kuralları

- Her dilim önceki tüm math/TR koleksiyonlarına karşı exact dedup edilir.
- Genel web payını kontrolsüz büyütmemek için dilimler arasında
  matematik/bilim/kod/instruction kaynakları önceliklendirilir.
- Karantina/doğrulanmamış sentetik veri ana havuza girmez.
- Eval holdout her dilimde ayrı tutulur; toplam eğitim token'ına sayılmaz.

## Tokenizer etkisi

Yeni tokenizer seçilirse 40B hedefi yeniden tanımlanır: BPE-24K ölçümü
mevcut metni −%22,7 küçültüyor (20.277B → 15.671B). Yani 40B "yeni tokenizer
tokenı" ≈ 51,7B eski-token eşdeğeri metindir. Hedef belirlenirken hangi
tokenizer'ın tokenıyla sayıldığı açıkça yazılmalıdır.

## Durum

- tr_web_v3 (2M doküman) arka planda başlatıldı.
- Sıradaki: openwebmath_v3, finemath3_v4, ardından yeni EN bilim/kod kaynakları.
