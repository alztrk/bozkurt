# BTID Biçimi — Belirteç Dosyası Sözleşmesi

**Durum:** v2 (yeni kurulumun tek biçimi; ilk koşunun dosyaları silindi, geriye dönük uyumluluk yok)

BTID, tokenize edilmiş metin shard'larını taşıyan ikili dosyadır. Üretici Rust
`tokenizer` aracıdır; tüketici Python `dataset` paketidir. Bu sözleşme ikisini
bağlar: format değişirse sürüm artar, sessiz değişiklik olmaz.

## Dosya yapısı

| Ofset | Boyut | Alan | Açıklama |
| ---: | ---: | --- | --- |
| 0 | 4 | magic | ASCII `BTID` |
| 4 | 2 | version | `u16` little-endian, şu an **2** |
| 6 | 2 | reserved | `u16`, 0 (ileride kullanım için) |
| 8 | 4 | vocab_size | `u32` little-endian |
| 12 | 8 | vocab_fingerprint | `u64` little-endian (aşağıda) |
| 20 | ... | token akışı | `u16` little-endian token kimlikleri |

Başlık toplam 20 bayttır. Dosya boyutu 20'den küçük olamaz ve
`(boyut - 20)` çift olmak zorundadır.

## Token kimlikleri

- `0..=255`: ham bayt kimlikleri (byte fallback; her bayt temsil edilebilir).
- `256`: BOS (doküman başı), `257`: EOS (doküman sonu), `258`: PAD, `259`: UNK.
- `260..vocab_size`: öğrenilmiş sözlük girişleri.
- Tüm kimlikler `< vocab_size` olmak zorundadır; `vocab_size >= 260` şartı vardır.
- Dokümanlar akışta üst üste gelir: `BOS ... EOS BOS ... EOS`. Boş satır
  ayırıcıları akışa girmez; doküman sınırları yalnızca BOS/EOS ile işaretlenir.

## Sözlük parmak izi

`vocab_fingerprint`, sözlük dosyasının ham baytları üzerinde **FNV-1a 64-bit**
özetidir (offset basis `14695981039346656037`, prime `1099511628211`).
Okuyucu, açtığı shard'ın başlığındaki boyutu ve parmak izini, eğitimde
kullanılan sözlük dosyasıyla karşılaştırmak zorundadır; uyumsuzlukta hata
verilir. Amaç sessiz yanlış-eğitimi önlemektir.

## Okuyucu sözleşmesi (Python `dataset` paketi)

- Dosya bellek-eşlemeli (mmap) açılır; başlık doğrulanır (magic, sürüm,
  boyut hizası, parmak izi).
- Token'lara salt-okunur `uint16` görünümü sağlanır.
- Doküman sınırları BOS/EOS üzerinden bulunur; bozuk sınır (EOS'siz BOS
  birikimi vb.) denetim aracının işidir, okuyucunun değil.

## Sürüm geçmişi

| Sürüm | Not |
| ---: | --- |
| 2 | Yeni kurulum (bu sözleşme) |
| 1 | İlk koşu biçimi — silindi, desteklenmez |
