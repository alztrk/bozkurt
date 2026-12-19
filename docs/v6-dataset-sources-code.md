# V6 İngilizce Kod Veri Kaynağı Araştırması

HF API kart doğrulaması, 2026-12-19. Hiçbir dosya indirilmedi. Kararlar:
KULLAN / KAPI-GEREKLI / RED.

## KULLAN (lisans uygun, gated değil)

| id | Lisans | Boyut | Not |
|---|---|---|---|
| `tokyotech-llm/swallow-code-v2` | Apache-2.0 | ~5,2 TB | Python/EN ağırlıklı, yüksek kalite |
| `openbmb/UltraData-Code` | Apache-2.0 | ~1,2 TB | L0–L3 kalite katmanları; L2–L3 alınmalı |
| `nvidia/OpenCodeReasoning` | CC-BY-4.0 | ~9,7 GB | Problem–çözüm–reasoning (öğretmen üretimi, etiketlenmeli) |
| `nvidia/OpenCodeInstruct` | CC-BY-4.0 | ~6,9 GB | 5M SFT örneği (öğretmen üretimi, etiketlenmeli) |
| `nvidia/Nemotron-Pretraining-Code-v3` | CC-BY-4.0 | ~1,2 GB | İçerik doğrulanmadı |
| `m-a-p/CodeFeedback-Filtered-Instruction` | Apache-2.0 | ~0,5 GB | Filtrelenmiş geri bildirim |
| `ise-uiuc/Magicoder-OSS-Instruct-75K` | MIT | ~291 MB | GPT-3.5 üretimi; OpenAI şartlarına dikkat |
| `ise-uiuc/Magicoder-Evol-Instruct-110K` | Apache-2.0 | ~1,4 GB | Evol-instruct |
| `bigcode/self-oss-instruct-sc2-exec-filter-50k` | ODC-By | ~90 MB | Çalıştırmayla doğrulanmış Python |
| `BAAI/TACO` | Apache-2.0 | ~10 GB | Yarışma problemleri; eval kontaminasyon riski |
| `open-r1/codeforces-cots` | CC-BY-4.0 | ~7,4 GB | Codeforces; benchmark örtüşme riski |
| `Nan-Do/code-search-net-python` | Apache-2.0 | ~8 GB | Permissive CodeSearchNet alt kümesi |
| `sahil2801/CodeAlpaca-20k` | CC-BY-4.0 | ~3,3 MB | Küçük, sentetik, düşük öncelik |

## KAPI-GEREKLI

`bigcode/the-stack-v2` (otomatik kapı; kaynak başına lisans), `bigcode/starcoderdata`
(otomatik kapı; ~783 GB), `nampdn-ai/tiny-codes` (MIT ama otomatik kapı),
`m-a-p/CodeFineTyper` (401; lisans doğrulanamadı).

## RED

`HuggingFaceTB/stack-edu` (lisans etiketi yok), `codeparrot/github-code` (lisans
filtresi yok), `codeparrot/codeparrot-clean` (lisanssız),
`HuggingFaceH4/CodeAlpaca_20K` (belirsiz "cc").

## Kontaminasyon riski (eğitime sokma)

`openai/openai_humaneval` (MIT), `google-research-datasets/mbpp` (CC-BY-4.0),
`evalplus/mbppplus` (Apache-2.0), `bigcode/bigcodebench` (Apache-2.0); ayrıca
TACO ve codeforces-cots problem ifadeleri bunlarla örtüşebilir → decontamination
uygulanmadan eğitime alınmaz.

## Önerilen alt kümeler

Stack/StarCoder: Python, JavaScript, TypeScript, Java, Go, C, C++, Rust, PHP,
Ruby, SQL, Shell, Markdown, Kotlin, Swift, C#, Scala, Lua; `is_vendor` ve
`is_generated` satırlarını at; dedup'lu sürümü tercih et; notebook/commit düşük
ağırlık. UltraData-Code: L2–L3. Swallow-code-v2: Python ağırlıklı.
