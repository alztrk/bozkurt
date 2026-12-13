# Bozkurt İçin "Mükemmel" Yapı: Hibrit Latent-Ternary Tasarımı

**Tarih:** 2026-12-13
**Durum:** Araştırma önerisi — mevcut 50M koşusu sürerken hazırlandı, koşu bitince
deney kapılarından geçirilerek karara bağlanacak.
**Tasarım hedefleri (sıralı):** (1) A100'de tok/sn, (2) eşit bütçede kayıp,
(3) KV-cache baytı/token (128K bağlama uzantıda −%90 hedefi), (4) çıkarım
ağırlık boyutu, (5) uygulanabilirlik riski.

## 1. Tasarım ilkesi

Önceki analizlerin hepsi aynı noktaya çıkıyor: her bileşen tek başına biliniyor
(MLA, hibrit pencere, GQA, BitNet ternary) ama **sıkıştırma tüm katmanlara
yayılmak yerine cache'in gerçekten büyüdüğü yere konulmalı**. Önerilen yapı
bunu ilke edinir: pencere katmanları zaten cache'i 512 token'da sabitler —
onlara latent sıkıştırma uygulamak israf; latent KV yalnızca cache'i bağlamla
büyüyen global katmanlara konur.

Adı: **HLT (Hibrit Latent-Ternary)**.

## 2. Spesifikasyon (50M eşdeğeri üzerinden)

| Bileşen | Seçim | Gerekçe |
| --- | --- | --- |
| Katmanlar | 13 katman; 9'u pencere (512), 4'ü global (her 4'te 1 + son katman) | Dikkat FLOP'unun %35'ini budar; global katmanlar uzun menzili taşır |
| Pencere katmanlarında KV | GQA, KV başı = baş/4 (kvdim 128) | KV projeksiyonu ve cache zaten küçük |
| Global katmanlarda KV | Latent KV (MLA-lite): ortak `c_KV` 128d + decoupled RoPE anahtarı 64d saklanır; K/V gerektiğinde yukarı projeksiyonla türetilir | Cache/token katman başına 1024 eleman → 192 eleman |
| FFN + Q/O + projeksiyon matrisleri | Ternary STE: ağırlık ileri geçişte `α·{-1,0,+1}`, α satır absmean'i; geri yayılım STE; gizli fp32 kopya tutulur | Çıkarımda 1,58-bit; eğitimde kayıp etkisi G2'de ölçülür |
| Gömme + LM-head | bf16, tied (ternary dışı) | Küçük sözlükte (16K) gömme zaten ucuz; faz-1'de risk alma |
| Aktivasyonlar | bf16 (int8 A8 ileri geçişi faz-2 araştırma kolu, bkz. §5) | `torch._int_mm` QAT yolu ayrı spike |

Kodda pencere/GQA/global-aralık bayrakları hazır; yeni iş: latent-KV dikkat
modu + `TernaryLinear` bayrağı.

## 3. Hesaplanan etkiler (50M, seq2048, d512/L13 baz alınarak)

| Ölçüm | Mevcut | HLT | Oran |
| --- | ---: | ---: | ---: |
| Parametre | 50,14M | 45,29M | %90 |
| FLOP/token | 464M | 350M | **%75** |
| Tok/sn (aynı MFU'da, kuramsal) | 351K (ölçülen) | ~465K | +%32 |
| KV cache @2048 bağlam | 54,5 MB | 5,5 MB | **−%90** |
| KV cache @128K bağlam | 3.490 MB | 204 MB | **−%94** |
| Ağırlık boyutu (çıkarım) | 90,6 MB (bf16) | 26,0 MB (matrisler ternary 2-bit paketli + gömme bf16) | −%71 |

Notlar: tok/sn tahmini ternary dequantize yükünü içermez (beklenen gerçek:
~430-450K). Parametre tasarrufu isterse FFN oranını 2,75→~3,1 yaparak 50M
bandına geri doldurulabilir (ablasyon varyantı).

## 4. reddedilen alternatifler

- **Saf ternary matrisin eğitim hızı vermesi:** STE+dequantize yolunda GEMM
  bf16 kalır; hız kazancı yok, hafif kayıp var. Ternary'nin getirisi
  çıkarımda (ağırlık boyutu/bant genişliği), eğitimde değil.
- **Literal `{0.3, 1}` (negatifsiz) kümesi:** işaret bilgisini yok eder;
  ternary gücü {-α,0,+α} simetrisindedir.
- **Looped (paylaşılan) katmanlar:** güncel meta-analizler sabit FLOP'ta
  tekrarın taze parametreden değersiz olduğunu gösteriyor; çekirdek tasarıma
  alınmadı (`loop_count` opsiyonu kodda duruyor).
- **Her katmanda MLA:** pencere katmanlarında projeksiyon FLOP'u ekler,
  cache kazancı yok (zaten sabit).
- **FP8:** A100'de donanım FP8 yok.
- **MoE:** kullanıcı kararıyla iptal.

## 5. Deney kapıları (mevcut koşu bitince, aynı A100 oturumu)

- **G1 — Hız bench'i:** HLT şekli vs mevcut şekil, eşit batch; tok/sn ve
  tepe bellek. Beklenti: ≥430K tok/sn @seq2048/b32.
- **G2 — Eşit token pilotu (131M token, 2000 adım b32):** dört kol —
  (a) mevcut fp, (b) HLT tam, (c) HLT ternarysiz, (d) yalnız ternary.
  Karşılaştırma ölçütü: validation kaybı. Kapı: HLT tam ≤ fp + 0,05 nats.
- **G3 — Karar:** G2 geçerse HLT, 150M config'ine işlenir (parametre
  doldurma varyantıyla). Ternary kolu ayrıca değerlendirilir: kayıp küçükse
  çıkarım kazancı için açık kalır, büyükse yalnız çıkarım fazında yine
  nicemleme (PTQ) ile denenir.
- **G4 — Faz-2 spike (opsiyonel):** int8 aktivasyon + ternary ağırlık ile
  `torch._int_mm` eğitimde ileri geçiş; A100 int8 tavanı bf16'nın 2 katı
  olduğundan tek gerçek "ternary eğitim hızı" yolu bu. Risk yüksek, ayrı
  araştırma başlığı.

## 6. Yeni yapı iddiası (dürüst sınırlarıyla)

Bileşenlerin hiçbiri tek başına yeni değil. Özgünlük: (i) latent
sıkıştırmayı yalnız cache'i büyüyen katmanlara tahsis eden tasarım ilkesi,
(ii) 50-150M bandında TR+EN için ternary gap'inin eşit-bütçe ölçümü
(literatür paritesi ~3B üstünde iddia ediyor; küçük ölçek TR+EN açık),
(iii) −%90 KV hedefinin hibrit+latent bileşimiyle seq2048'den 128K'ya
kesintisiz sağlanması. Makale hikâyesi bu üçlü üzerine kurulur; "mükemmel"
sıfatı ancak G1-G3 kapıları geçerse hak edilir.

## 7. Kaynaklar

1. DeepSeek-V2 (MLA): KV cache −%93,3 (baz modeline göre); latent KV + decoupled RoPE.
2. Gemma 2/3, Mistral: hibrit/local-global dikkat ve 5:1 pencere-global oranları.
3. BitNet b1.58 (Microsoft): ternary {-1,0,+1}×α, W1.58A8 çıkarım kernel'leri;
   GPU matmul hızlanmaları şekle bağlı 1,3-3,2× (yalnız çıkarım).
4. Looped transformer meta-analizleri (2025-26): sabit FLOP'ta tekrar < taze parametre.
5. Proje içi ölçümler: `research/training-memory-128k.md`, `research/optimization-100k.md`.
