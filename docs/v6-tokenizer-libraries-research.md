# Tokenizer Kütüphaneleri Karşılaştırması (web araştırması)

Kaynak: paralel araştırma ajanı, 2026-12-19. Hız iddiaları farklı donanım ve
birimlerdedir; bizim ölçümlerimizle birebir kıyaslanamaz.

## Karşılaştırma

| Kütüphane | Algoritma | Hız iddiası (yayınlanmış) | Lisans | Olgunluk |
|---|---|---|---|---|
| HuggingFace Tokenizers | BPE, Unigram, WordPiece, WordLevel | GPT-2 ~24,8 MB/s (EPYC); "1 GB < 20 s" | Apache-2.0 | Olgun, aktif |
| SentencePiece | BPE, Unigram, char/word | T5 Unigram 27,4 MB/s (1 thread) → 127,6 (24 thread); Gemma BPE 7,4 → 52,4 | Apache-2.0 | Çok olgun |
| tiktoken | Byte-level BPE | GPT-2 36 MB/s (EPYC); HF'den 3–6× hızlı iddiası | MIT | Olgun |
| TokenMonster | "Ungreedy" + damıtma | 5–13 MB/s tek thread (Go bench) | MIT | Niş |
| Gigatoken | BPE + SIMD pretokenization + cache | GPT-2 24,53 GB/s vs HF 24,8 MB/s (144 çekirdek EPYC) | MIT | Yeni, hızlı gelişiyor |
| YouTokenToMe | BPE (+dropout) | "HF/fastBPE/SentencePiece'ten 60×'e kadar" iddiası | MIT | Durgun (doğrulanmadı) |
| Tekken (Mistral) | BPE (tiktoken tabanlı) | Doğrulanmadı | Apache-2.0 | Aktif |
| Qwen tokenizer | Byte-level BPE | Doğrulanmadı | Apache-2.0 (bazı boyutlar hariç) | Aktif |
| **Bozkurt (bizimki)** | Bayt tabanlı öğrenilmiş BPE; trie greedy encoder | **28,3M tok/s (1w) · 118,8M (8w) · decode 76M** | İç proje | BPE eğiticisi yeni |

## Bizim ölçülenler (RTX'e bağlı değil; CPU)

| Yol | Hız | Not |
|---|---:|---|
| Rust encode, 1 worker | 28,31M tok/s (~72 MB/s) | 111,8MB / 43,9M token |
| Rust encode, 8 worker | 118,76M tok/s (~302 MB/s) | %45 CPU (16 mantıksal çekirdek) |
| Rust decode | 76M tok/s | |
| Python `Vocab.encode` | 0,78M tok/s (~2 MB/s) | pack.py'de kullanılıyor |

Donanım farklı olduğu için HF/TikToken sayılarıyla çekirdek-başına kıyas
"doğrulanmadı" sayılmalıdır; ancak aynı büyüklük sınıfında rekabetçi görünüyor.

## Güçlü / zayıf yönler

Güçlü: kompakt BVOC + u16 ID + parmak izi; bağımlılıksız saf Rust; OOV'suz bayt
tabanı; yüksek encode/decode hızı; deterministik trie.

Zayıf: 16K vocab eklemeli TR için küçük (TR fertility 2,443); yalnız BPE+greedy
(Unigram, WordPiece, subword regularization, BPE-dropout yok); SIMD
pretokenization/pretoken cache yok; dış benchmark yok.

## Benimsemeye değer ilk 3 fikir

1. **Gigatoken tarzı SIMD pretokenization + katmanlı pretoken cache** (trie
   öncesi en büyük darboğazı kaldırır).
2. **Unigram + subword regularization / BPE-dropout** (eklemeli dilde nadir ek
   dizilerine dayanıklılık).
3. **TokenMonster tarzı vocab damıtma / EM pruning** (aynı boyutta daha az token).

## Vocab-algoritma önerisi (araştırma ajanının)

- Bayt-BPE omurgası + özel tokenlar korunmalı.
- TR+EN karışık hedef için **48K–56K**; `u16` sınırı 65.535 olduğundan 64K'da durma.
- Eğitim: Unigram (EM+pruning) veya BPE + morphology-aware seed merges;
  çıkarım: mevcut trie korunup Unigram'da Viterbi.
- Hedef fertility: TR ~1,8–2,2 · EN ~1,3–1,5 (32K+).

## Bizim ölçümlerimizle çelişki (dürüst not)

Eşit-FLOP deneylerimiz bu öneriyi küçük ölçekte desteklemiyor: 50M'de en iyi
ortalama 16K (TR büyük vocab'tan kazanıyor, EN kaybediyor); 150M tek-seed'de
32K iyi göründü. 48K/64K pilotları sürüyor. Karar ölçümler tamamlanınca verilir.

## Kaynaklar

github.com/huggingface/tokenizers · github.com/google/sentencepiece ·
github.com/openai/tiktoken · github.com/alasdairforsythe/tokenmonster ·
github.com/marcelroed/gigatoken · github.com/VKCOM/YouTokenToMe ·
github.com/rsennrich/subword-nmt · github.com/mistralai/mistral-common ·
qwen.readthedocs.io · arXiv:1808.06226 (SentencePiece) · arXiv:2602.06942
(Optimal Turkish Subword Strategies, 2026)
