# V6 Tokenizer Karşılaştırması (8K–32K, gerçek BPE)

Durum: **KARAR VERİLDİ (2026-12-19): Bozkurt V6 150M için nihai üretim
tokenizer'ı gerçek BPE 16.384'tür.** Tokenizer boyutu araştırması bu aşamada
sonlandırıldı; bu belge kararın kanıtlarını korur.

Nihai sözlük: `data/v6_tokenizer/final_bpe_16k.vocab` (257,8MB dengeli TR+EN
örneklemde eğitildi) · **fingerprint `7704091608306739673`** · 15.740 öğrenilmiş
girdi, toplam 16.000 · doğrulama: 256/256 byte fallback, tüm Unicode roundtrip
(TR harfler, ZWJ emoji, bayrak, birleşik aksan, ligatür, CRLF, matematik, kod),
fertility **TR 1,974 / EN 1,667** token/kelime. Doğrulama raporu:
`data/v6_tokenizer/final_bpe_16k.json` (`tokenizer_finalize.py`).
Eski checkpoint uyumluluğu korunmaz; corpus yeni tokenizer ile yeniden
tokenize edilir (`data/tokenized_v6`).

## Karar özeti (ana eğitim ajanı için)

- **Ölçülen:** 8K–32K gerçek BPE; token/kelime, hız, eğitim süresi, peak RAM,
  Unicode roundtrip, TR morfoloji ve gömme/VRAM maliyeti (tam corpus etkisi
  24K için doğrulandı: −%22,7 token).
- **En büyük kazanç algoritmada:** gerçek BPE-16K, mevcut sezgisel 16K v2'ye
  göre −%25,5; 16K→24K → −%6,3; 24K→32K → −%10,2 (örneklemde).
- **150M için öneri:** 24K (gömme dışı kapasite kaybı %4,7). 32K yalnız
  ≥300M'da. 8K/12K elenmeli.
- **Karar için gereken:** eşit-FLOP küçük eğitim deneyi (protokol §7) ve
  VRAM/FLOP onayı. Bu belge karar vermez; kalıcı yeniden tokenization
  başlatılmadı. Tüm sözlükler aynı 128MB dengeli örneklemde (TR/EN genel,
EN matematik, kod, TR matematik, talimat) `tokenizer train-bpe` ile eğitildi;
ölçümler eğitimde kullanılmayan ayrı shard'larda yapıldı.

## 1. Sözlük eğitimi

| Vocab | Süre (s) | Peak RAM (MB) | Sözlük dosyası (bayt) |
|---:|---:|---:|---:|
| 8.000 | 52,3 | 485 | 45.067 |
| 12.000 | 40,6 | 487 | 72.360 |
| 16.000 | 42,0 | 558 | 100.920 |
| 24.000 | 44,2 | 596 | 161.075 |
| 32.000 | 45,8 | 586 | 223.743 |

Eğitim süresi vocab boyutuyla neredeyse sabittir (artımlı BPE); sözlük dosyası 32K'da
bile 0,22MB'dir.

## 2. Alan bazında token/kelime (bayt/token)

| Vocab | TR genel | EN genel | TR matematik | EN matematik | Kod | Talimat |
|---:|---:|---:|---:|---:|---:|---:|
| 8K | 2,385 | 1,863 | 2,031 | 1,949 | 6,955 | 2,161 |
| 12K | 2,203 | 1,727 | 1,873 | 1,814 | 6,691 | 2,004 |
| 16K | 2,085 | 1,644 | 1,772 | 1,731 | 6,537 | 1,912 |
| 24K | 1,938 | 1,547 | 1,700 | 1,632 | 6,333 | 1,789 |
| 32K | 1,850 | 1,487 | 1,650 | 1,572 | 6,203 | 1,710 |

Not: "Kod" satırında kelime sayısı uzun tanımlayıcılar nedeniyle büyüktür; mutlak
değerden çok vocab boyutları arasındaki göreli fark anlamlıdır. TR genel 8K→32K
−%22,4, EN genel −%20,2, TR matematik −%18,8, EN matematik −%19,3,
talimat −%20,9.

Kazanç eğrisi: 8K→16K ~%12–13; 16K→24K ~%4–7; 24K→32K ~%4–5. Azalan getiri
16K'dan sonra belirginleşir.

## 3. Encode hızı (M tok/s; süreç başlatma dahil, 4 worker)

| Vocab | TR genel | EN genel | EN matematik | Kod | Talimat |
|---:|---:|---:|---:|---:|---:|
| 8K | 44,0 | 48,2 | 54,0 | 56,8 | 10,4 |
| 12K | 39,9 | 47,9 | 49,0 | 83,8 | 9,9 |
| 16K | 38,8 | 40,1 | 46,7 | 75,6 | 6,9 |
| 24K | 31,2 | 44,3 | 36,4 | 78,0 | 8,8 |
| 32K | 30,0 | 35,6 | 41,9 | 61,3 | 8,2 |

Küçük dizinlerde süreç başlatma ve küçük doküman sayısı baskın olduğundan bu satırlar
gürültülüdür; belirgin bir vocab-boyutu hız cezası ölçülmedi. Talimat seti çok sayıda
kısa doküman içerdiği için doküman-başına maliyetle en yavaştır.

## 4. Unicode doğruluğu

Özel test metni (Türkçe harfler, ZWJ emoji, bayrak, birleşik aksan, ﬁ ligatürü,
CRLF, matematik sembolleri): **beş vocabda da OK** (decode edilen metin beklenenle
aynı; 2 karakterlik fark EOS'un "\n\n" olarak çözülmesinden gelir ve belge sonu
sözleşmesidir).

## 5. Türkçe morfoloji

Eklemeli biçimler (ev/evler/evlerden/evimizdekiler, kitap/…/kitaplığımızdakilerinden,
çalış/…/çalıştırmayacaklardı, matematikçilerden vb., ~33 kelime):

| Vocab | Token | Token/kelime |
|---:|---:|---:|
| 8K | 46 | ~1,39 |
| 12K | 46 | ~1,39 |
| 16K | 45 | ~1,36 |
| 24K | 43 | ~1,30 |
| 32K | 38 | ~1,15 |

En büyük morfolojik kazanç 24K→32K arasında (−%12); bu Türkçe ek zincirlerinin
daha uzun sözlük girdileriyle birleşmesini yansıtır.

## 6. Maliyet analizi (150M model, d_model=768, tied embedding)

| Vocab | Gömme parametresi | Pay (150M'a) | Logit FLOP/token (ileri) | Logit belleği bf16 (8×2048 token) | CE FLOP/token (yaklaşık) |
|---:|---:|---:|---:|---:|---:|
| 8K | 6.144.000 | %4,1 | 12,3M | 262 MB | 40K |
| 12K | 9.216.000 | %6,1 | 18,4M | 393 MB | 60K |
| 16K | 12.288.000 | %8,2 | 24,6M | 524 MB | 80K |
| 24K | 18.432.000 | %12,3 | 36,9M | 786 MB | 120K |
| 32K | 24.576.000 | %16,4 | 49,2M | 1.049 MB | 160K |

Trade-off: 24K, 16K'ya göre ~%5–7 daha az token (daha fazla metin/token) karşılığında
+6,1M parametre ve +262MB logit belleği getirir. 32K'da logit belleği 1GB'ı aşar;
150M model için bu, eğitim adımı başına bellek ve FLOP maliyetini ciddi biçimde
artırır. 8K ise TR morfolojisinde açıkça zayıf.

## 7. Eşit FLOP bütçesinde öğrenme kalitesi

**ÖLÇÜLMEDİ.** Bu, GPU eğitimi gerektirir (bu ortamda GPU bütçesi yok). Önerilen
protokol (ana ajan uygulayabilir): aynı metin bütçesi ve aynı toplam FLOP ile
8K/16K/24K/32K vocab kullanarak 4 küçük model eğit; sabit benchmark setinde
(tokenizer'dan bağımsız puanlama) doğruluk/verimliliği karşılaştır. Token başına
FLOP farkı logit katmanından geldiği için eşit FLOP'ta büyük vocab daha az token
görür; bu, "daha iyi tokenizer" avantajını kısmen dengeleyebilir.

## 8. Ön öneri (karar değil)

- **150M hedef model için 24K** en dengeli seçenek görünüyor: 16K'ya göre
  matematik/genel metinde %5–7, morfolojide %4 daha verimli; logit belleği hâlâ
  786MB (bf16, 8×2048).
- **32K** yalnızca ≥300M modeller veya bellek bütçesi rahatsa; Türkçe morfoloji
  kazancı burada en yüksek.
- **8K ve 12K elenmeli** (TR morfolojisi ve genel metinde belirgin kayıp).
- Nihai karar ana eğitim ajanının VRAM/FLOP değerlendirmesiyle verilmeli; karar
  verilmeden tüm corpus'un kalıcı yeniden tokenization'ı başlatılmadı.

## 9. Model boyutuna göre öneri matrisi (karar desteği)

Gömme parametresi = V·d_model (tied); yüzde, ilgili hedef parametre sayısına orandır.

| Model | d_model | 16K | 24K | 32K |
|---|---:|---:|---:|---:|
| 50M | 512 | 8,4M (%16,8) | 12,3M (%24,6) | 16,4M (%32,8) |
| 150M | 768 | 12,3M (%8,2) | 18,4M (%12,3) | 24,6M (%16,4) |
| 300M | 1024 | 16,4M (%5,5) | 24,6M (%8,2) | 32,8M (%10,9) |
| 1B | 2048 | 32,8M (%3,3) | 49,2M (%4,9) | 65,5M (%6,6) |

Öneri: 50M → 16K; 150M → 24K (16K alt sınır); 300M → 24K–32K; 1B → 32K.
Küçük modellerde büyük sözlük gömme bütçesini orantısız yer; büyük modellerde
maliyet payı küçülürken token verimliliği kazancı korunur. Nihai karar VRAM,
çıktı projeksiyonu ve cross-entropy maliyetiyle birlikte ana eğitim ajanınındır.

## 10. Eşit-FLOP / sabit parametre analizi (teorik)

Eğitim FLOP'u token başına yaklaşık `6·N` (tied gömme dahil; ileri 2N, geri 4N).
**Toplam parametre sabitken** FLOP/token vocab boyutundan bağımsızdır; büyük
vocab aynı sayıda token işler ama her token daha fazla metin temsil ettiği için
eşit FLOP'ta **daha fazla metin** görülür. Bedeli: gömme payı büyüdükçe
transformer dışı-gömme kapasitesi küçülür.

150M hedef (d=768, toplam ~142,2M):

| Vocab | Gömme | Gömme payı | Gömme dışı kapasite | 16K'ya göre gömme dışı |
|---:|---:|---:|---:|---:|
| 16K | 12,29M | %8,6 | 129,94M | — |
| 24K | 18,43M | %13,0 | 123,80M | **−4,7%** |
| 32K | 24,58M | %17,3 | 117,65M | **−9,5%** |

Yorum: 150M'da 32K, gömme dışı kapasitenin yaklaşık onda birini götürür; bu,
ölçülen %10'luk token kazancını büyük olasılıkla dengeler veya aşar. 24K'da
kapasite kaybı %4,7 iken token kazancı %6–7 (16K'ya göre) olduğundan net etki
muhtemelen pozitiftir. 300M'da (d=1024) aynı 32K'nın gömme payı %10,9 ve
gömme dışı kaybı yalnız %3,8'tir → 32K orada savunulabilir.

Eşit FLOP'ta (sabit toplam parametre) işlenen token sayısı aynıdır; görülen metin
baytı = token × bayt/token. Ölçülen bayt/token ortalamasıyla (TR+EN genel)
16K'ya göre görülen metin: 8K 0,88× · 12K 0,95× · 16K 1,00× · 24K 1,07× ·
32K 1,12×. Yani büyük sözlük eşit FLOP'ta %12'ye kadar daha fazla metin görür,
buna karşılık gömme dışı kapasiteden %9,5'e kadar feragat eder. Hangisinin
baskın geldiği ampirik bir sorudur (aşağıdaki protokol).

Bu analiz **teoriktir**; kesin karar eşit-FLOP eğitim protokolüyle (bkz. §7)
ana eğitim ajanında ölçülmelidir. Bu belge bir öneri sunar, karar vermez.

## 11. Sınırlılıklar

- Örneklemler web ağırlıklı; ölçümler tek oturum ve sıcak/soğuk önbellek
  karışıklığı içerebilir.
- Sözlükler 128MB örneklemde eğitildi; tam corpus örneklemiyle daha iyi olabilir.
- Kod alanında "kelime" tanımı kabaca boşluk tabanlıdır.
- BPE eğiticisi kelime düzeyinde çalışır; çapraz kelime birleşmeleri öğrenilmez.
