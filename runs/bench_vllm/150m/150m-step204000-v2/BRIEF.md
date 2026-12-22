# Bozkurt 150M - Benchmark Brief (step 204000)

Bu dosya, sonuclari baglamdan bagimsiz bir ajana yorumlatmak icin hazirlandi.
Yalnizca olgular ve olcum tanimlari icerir; yorum icermez.

## Model

- Bozkurt, 150M parametreli, decoder-only Transformer (d_model 768, 19 katman,
  12 bas, head_dim 64, max 2048 token baglam).
- Turkce + Ingilizce karisik veriyle on egitim gordu; bu checkpoint ~3,34B token
  islenmis halidir (~204.000 adim x 16.384 token).
- Optimizer: Schedule-Free AdamW; checkpoint'teki agirliklar SF'nin ortalamali
  (eval, x) agirliklaridir.
- Veri havuzu 16,6B token (en 8,4B + tr 8,2B); bu checkpoint havuzun ~%20'sini gormus.

## Olcum altyapisi

- vLLM 0.35.0 ile servis edildi (fp32 agirlik, greedy decoding, temperature=0,
  seed sabit). Yargic LLM kullanilmadi; tum puanlar kural tabanlidir.
- Coktan secmeli (MC) gorevlerde her secenek ayri puanlanir ve ortalama NLL'i en
  dusuk secenek isaretlenir. Dogru yanitin konumu maddeler arasinda doner
  (konum yanliligi yok).
- Ayni checkpoint iki kez kosuldugunda kategori puanlari birebir ayni cikti;
  ham NLL ~1e-3 oynayabilir (vLLM cekirdekleri).
- Toplam, kategori puanlarinin agirlikli ortalamasidir (agirliklar asagida).

## Sonuclar (toplam 49,67 / 100)

| Kategori | Agirlik | Puan | Sans | Olcum |
|---|---:|---:|---:|---|
| language_modeling | 20 | 89,44 | 0 | TR+EN bits-per-byte (ort. BPB 2,186) |
| grammar | 15 | 50,47 | 50 | 107 TR cumle cifti: dogru cumle daha dusuk NLL aldi mi (54/107, ort. marj +0,017) |
| knowledge | 15 | 26,25 | 25 | 80 soru, 4 secenek (21/80) |
| math | 10 | 23,33 | 25 | 60 soru, 4 secenek (14/60) |
| logic | 10 | 15,56 | 25 | 45 soru, 4 secenek (7/45) |
| code | 10 | 36,67 | 25 | 30 Python tamamlama, 4 secenek (11/30) |
| generation | 10 | 53,26 | - | 20 istem, 32 token; distinct-1/2 ve repeat-4 |
| context | 5 | 66,67 | 25 | igne testi: 128 ve 1400 token baglam, 3 konum (4/6) |
| instruction_format | 5 | 81,25 | ~61,4 | 16 istem; bicim regex'i (13/16) |

Dil modelleme detayi: EN BPB 1,359; TR BPB 3,013.

## Bilinen sinirlamalar

- Kucuk model: bilgi/matematik/mantik problarinda sansa yakin sonuclar beklenir.
- generation metrigi akiciligi degil dejenerasyonu (tekrara dusmeyi) olcer.
- instruction_format kontrolleri heuristiktir (bicim, icerik dogrulugu degil).
- MC puanlama NLL sirasina dayanir; secenek stili tamamen notr degildir.

## Ham veri

- `runs/bench_vllm/150m/150m-step204000-v2/bench-50m.json` - tum maddeler,
  model cevaplari, NLL'ler, uretilen metinler.
- `runs/bench_vllm/150m/150m-step204000-v2/bench-50m.md` - insan-okur ozet.
- Karsilastirma icin onceki checkpoint: `runs/bench_vllm/150m/150m-step113000/`
  (eski gorev seti - soru havuzu sonradan genisletildi, birebir kiyaslanamaz).
