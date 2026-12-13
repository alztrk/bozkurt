# Veri düzeni

| Alt dizin | İçerik |
| --- | --- |
| `raw/` | Ham metin shard'ları |
| `filtered/` | Rust filtresinden geçmiş metin shard'ları |
| `tokenized/` | BTID biçiminde belirteç shard'ları (eğitimin okuduğu girdi) |
| `*.vocab` | Öğrenilmiş sözlük dosyası (bu dizinin kökünde) |

Bu dizindeki dosyalar `.gitignore` ile dışarıda tutulur; yalnızca bu README izlenir.

## Provenance (doldurulacak)

- Kaynak: [TBD]
- Lisans: [TBD]
- Diller ve oranları: [TBD — TR/EN kararı veri adımında verilecek]

Dil etiketi: ham dosyalar tek başına dil bilgisi taşımaz. Filtre adımında
kayda dil etiketi/dağılımı eklenmesi planlanıyor; ayrıntılar veri hattı
adımında netleşecek.
