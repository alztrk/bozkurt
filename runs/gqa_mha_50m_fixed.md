# GPU Mimari Matrisi - Kosu Raporu

Cihaz: `cuda` | olcek: `50m` | seq: 512 | esitlik: `token` | seed: 3

## Ayarlar

| alan | deger |
|---|---|
| command | scripts\gpu_arch_matrix.py --variants dense_mha dense_gqa --model-scale 50m --seq 512 --seeds 17 23 29 --steps 300 --equal token --device cuda --amp bf16 --peak-tflops 23.53 --json-out runs\gqa_mha_50m_fixed.json --md-out runs\gqa_mha_50m_fixed.md |
| device | cuda |
| model_scale | 50m |
| seq | 512 |
| batch | 2 |
| steps | 300 |
| seeds | [17, 23, 29] |
| equal | token |
| d_model | 384 |
| n_layers | 24 |
| n_heads | 6 |
| ffn_dim | 1056 |
| moe_experts | 4 |
| moe_top_k | 2 |
| lr | 0.001 |
| weight_decay | 0.01 |
| data_dir | D:\projects\bozkurt\data\tokenized_v7 |
| languages | ['en', 'tr'] |

## Varyant matrisi

| varyant | plan | tarif |
|---|---|---|
| dense_mha | `A A A A A A A A A A A A A A A A A A A A A A A A` | taban: tam dikkat, MHA |
| dense_gqa | `A A A A A A A A A A A A A A A A A A A A A A A A` | tam dikkat, GQA (n_kv = n_heads/2) |

## Sonuclar (seed ortalamasi +/- std)

BPB gercek UTF-8 baytindan; synth: hedef konumlarda top-1 dogruluk.

| varyant | plan | params (aktif) | adim | val loss | BPB EN | BPB TR | tok/s | MFU | VRAM MB | yineleme B | KV B | recall | multi-q | needle |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense_mha | `A A A A A A A A A A A A A A A A A A A A A A A A` | 49,662,336 (49,662,336) | 300 | 7.9145 +- 0.0292 | 2.7530 +- 0.0129 | 3.2964 +- 0.0140 | 10021.1 | 0.133 | 1522 | 0 | 37,748,736 | 0.000 | 0.000 | 0.000 |
| dense_gqa | `A A A A A A A A A A A A A A A A A A A A A A A A` | 46,123,392 (46,123,392) | 300 | 7.8582 +- 0.0798 | 2.7280 +- 0.0347 | 3.2789 +- 0.0260 | 8619.2 | 0.107 | 1419 | 0 | 18,874,368 | 0.000 | 0.000 | 0.000 |

## Notlar

- Parametre sayisi analitik `HybridConfig.parameter_count`; her kosuda gercek model sayimiyla assert edilir.
- Aktif parametre MoE'de token basina calisan kismidir (router + top-k uzman).
- MFU tahmini kaba bir bf16 tepe TFLOPS tablosuna dayanir; CPU'da yoktur.
- Tepe VRAM yalniz cuda'da olculur (`max_memory_allocated`).
- Yineleme state / KV cache baytlari batch=1, fp32, verilen seq icin `inference_state_bytes` ile analitik hesaplanir.
- Sentetik gorevler V7 verisinden bagimsiz degerlendirme setleridir; egitim verisine karismaz.
- RWKV-7 tarzi blok saf PyTorch'tur (zaman uzerinde acik dongu) ve GPU'da resmi cekirdeklere gore yavastir; sureler mimari karsilastirmasi icin temkinli okunmalidir.
