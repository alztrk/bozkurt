# V6 Corpus Snapshot ve Kritik Doğrulamalar

Nihai tokenizer: **gerçek BPE 16.384**, fingerprint `7704091608306739673`,
vocab `data/v6_tokenizer/final_bpe_16k.vocab` (16.000 toplam, 15.740 öğrenilmiş).

## 1. 40,157B ile 16,697B arasındaki fark

| Bileşen | Token (nihai tokenizer) |
|---|---:|
| Ana corpus (`data/tokenized_v6`) | **16.697.225.413** |
| Staging (`data/dataset_expansion/*`) | **~23,46B** (kesin sayım `final_token_audit.py` ile) |
| **Toplam (train) | **40,157B** |

`data/tokenized_v6` yalnızca `data/filtered` metninden üretilen **ana corpus**'tur.
Staging koleksiyonları (TR web dilimleri, FineMath/OpenWebMath, sentetik, OpenStax…)
ayrı dizinlerde durur. 40,157B iki kaynağın toplamıdır; tek bir dizinde görünmemesi
bir eksiklik değil, depolama düzenidir.

**Çözüm:** `scripts/dataset_expansion/snapshot.py` tek bir sürümlenmiş manifest
üretir (`data/SNAPSHOT_v6.json`): ana corpus BTID başlıklarından birebir, staging
`final_token_audit.py` çıktısından (train/eval ayrık). Fiziksel kopya yoktur;
`snapshot.py verify` her şeyi yeniden tarayıp karşılaştırır.

## 2. Fingerprint doğrulaması

`data/tokenized_v6` içindeki **16.481/16.481 shard** aynı başlığı taşıyor:

```
b'BTID', 2, 16000, 7704091608306739673
uyumsuz: 0
```

Staging shard'ları eski 16K-v2 sözlüğüyle üretilmiştir (BTID başlıkları farklı);
staging metni snapshot'ta nihai tokenizer ile *sayılır*, shard başlığına güvenilmez.

## 3. Yeni holdout ve izolasyon

- `subset.exe data/tokenized_v6 <geçici> 300m 16 0` ile üretildi.
- Holdout: **835.894.456 token** = havuzun **%5,006**'sı (TR 414,2M / EN 421,7M),
  konum `data/subsets_v6/holdout`.
- Holdout seçimi, subset seçimiyle aynı hash bandıdır: `hash < 0,05` holdout,
  `hash >= 0,05` train. Bu nedenle **train ∩ holdout = ∅ inşa gereği**.
- `subset_identity` ile ölçülen havuz ∩ holdout = 2.415.588 tekil doküman
  çıkar; bu **beklenen**dir çünkü havuz (master) holdout'un kaynağıdır.
  İzolasyon, eğitim alt kümesine karşı tanımlıdır, havuza karşı değil.
- Eski `data/subsets/holdout` (eski tokenizer) kullanılmamalıdır.

## 4. Öğretmen LLM kaynakları

- Kesin öğretmen (NuminaMath çevirisi, OpenCodeInstruct, self-oss, Magicoder) ve
  şüpheliler ayrılıp silindi; `quarantine/` dizini yok.
- Staging'de kalan tek ilgili dizin `tr_science_v1` idi; doğrulanmış sürümü
  varken süperseded olduğu için silindi (53,4 MB).
- Kaynak kartı belirsiz olan SFT verileri artık yok; varsa bile pretraining'e
  karıştırılmaz (pretraining/midtraining/SFT/RLVR havuzları ayrı yönetilir).

## 5. Snapshot kullanımı

```powershell
python scripts/dataset_expansion/snapshot.py build `
  --staging-final-tokens data/v6_tokenizer/staging_final_tokens.json `
  --out data/SNAPSHOT_v6.json
python scripts/dataset_expansion/snapshot.py verify --snapshot data/SNAPSHOT_v6.json
```

Snapshot immutable kabul edilir: yeni veri geldiğinde mevcut dosya değiştirilmez,
yeni sürüm (`SNAPSHOT_v6_1.json`) üretilir.
