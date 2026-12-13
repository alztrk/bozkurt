# Bozkurt arastirma gunlugu

Bu dosya model/README.md icinden tasinan kronolojik olcum ve deney kayitlaridir (benchmarklar, YaRN karsilastirmalari, checkpoint degerlendirmeleri, korpus denetimleri). Kullanim kilavuzu icin bkz. model/README.md.

Not: buradaki eski checkpoint adlari (orn. bozkurt_50m_200k.pt) tarihsel kayitlardir; guncel adlandirma icin kok README.mdye bak.
### RTX 3060 result

Measured locally on an RTX 3060 12 GB with PyTorch 2.11.0+cu130, BF16,
sequence length 1,024, FlashAttention 2, fused AdamW, compiled model-plus-loss
objective, and real token windows from the current .btok dataset. Each result
measures 40 forward, loss, backward, and optimizer steps after 3 warmups; CUDA
is synchronized only around the timed window:

| Batch | Timed steps | Tokens/s | Peak allocated VRAM | Peak reserved VRAM |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 40 | 52.5K | 2.82 GiB | 3.05 GiB |
| 16 | 40 | 54.8K | 4.95 GiB | 5.13 GiB |
| 24 | 40 | 56.5K | 7.06 GiB | 7.47 GiB |

The batch-8 setting meets the target while using 4.42 GiB less reserved memory
than batch 24. Compiling model and cross-entropy together raised the batch-8
result from 49.7K to 52.4K
tokens/s on synthetic batches and reduced reserved VRAM from 4.32 to 3.05 GiB.
At the measured batch-8 and batch-24 rates, an approximate dense training
FLOP count of 6 * parameter_count + 4 * layers * sequence_length * d_model
is 17.3 and 18.5 TFLOP/s respectively. This is a model-operation estimate,
not a hardware-counter MFU measurement. For a dense BF16 MFU denominator,
estimate 51.0 TFLOP/s from 28 SMs, 512 dense FP16/BF16 FMA operations per SM
per clock, two FLOPs per FMA, and NVIDIA's 1.78 GHz reference boost clock.
NVIDIA's RTX 3060 specification lists 3,584 CUDA cores and 1.78 GHz; its GA10x
architecture whitepaper documents 512 dense FMA operations per SM and twice
that throughput with supported sparsity. Therefore the commonly quoted
101-TFLOP figure must not be used as dense training peak; the 51.0 value is a
derived theoretical ceiling, not sustained measured throughput. See [RTX 3060
specifications](https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3060-3060ti/)
and [NVIDIA Ampere GA10x architecture whitepaper](https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.1.pdf).
Use `--peak-tflops 51.0` to record estimated MFU; the numerator remains the
trainer's approximate operation-count estimate.
The main Python environment remains on PyTorch cu128; FlashAttention was tested
in an isolated environment with PyTorch 2.11.0+cu130, flash-attn 2.8.3, and
triton-windows 3.6.0.post26. The Windows wheel is an unofficial community build
based on upstream FlashAttention and includes RTX 30-series architecture 8.6.
PyTorch's built-in Flash SDPA kernel is not compiled into the main Windows
wheel, so the model's optional direct FlashAttention path is used instead.
The benchmark includes real shard window sampling and device transfer, but
excludes validation, checkpoint I/O, and initial compilation; the trainer logs
over intervals without synchronizing after every optimizer step. Reproduce:

    python -m model.benchmark --batch-size 8 --sequence-length 1024 --steps 40 --compile --attention-backend flash --data datasets/tokenized_16k_v2

A same-condition attention-backend comparison (batch 8, 40 steps, real token
windows, compiled objective) measured 52,492 tokens/s with direct FlashAttention
2 and 48,391 tokens/s with PyTorch SDPA. FlashAttention was 8.5% faster in this
run; both reported 2.82 GiB allocated and 3.05 GiB reserved. Final losses were
8.7054 and 8.7057 respectively. This is one local run per backend, so treat the
difference as an observed result rather than a variance-controlled estimate.
An independent repeat on 2026-12-04 with seed 41 measured 52,183 tokens/s for
FlashAttention and 48,355 for SDPA (7.9% higher for FlashAttention), with the
same 2.82/3.05 GiB allocated/reserved peaks. Its final losses were 8.7029 and
8.7033. The two paired runs show a consistent direction, but are still short
benchmark samples rather than a full variance study.

A four-step CUDA profiler sample at batch 8, sequence length 1,024, compiled
FlashAttention found the Transformer matrix-multiplication kernels and
FlashAttention backward among the largest individual CUDA entries. The
FlashAttention forward kernel accounted for 3.7% of the profiler's self-CUDA
time and backward for 10.4%; compiled graph wrapper rows overlap their child
kernel timings, so those parent rows must not be added to the kernel totals.
This suggests further attention-forward micro-optimization has limited room;
the FFN and vocabulary projection GEMMs remain important candidates for
profiling-led work.
The isolated FlashAttention environment uses a community Windows wheel; the
main project Python environment was not modified. Reproduce the SDPA comparison
by replacing `--attention-backend flash` with `--attention-backend sdpa`.

The `reduce-overhead` compile mode, which uses CUDA Graphs where supported,
measured 52,752 and 52,847 tokens/s in two 120-step repeats at batch 8. The
default compiled mode measured 52,346 tokens/s in the same earlier sweep, so
the observed gain is below 1% and does not justify making graph capture the
default. `max-autotune` measured 53,208 tokens/s once, but PyTorch warned that
the GPU had too few SMs for its GEMM autotuning mode. Under `reduce-overhead`,
PyTorch's allocator reported 0.57 GiB peak allocated and 2.96 GiB reserved;
one concurrent `nvidia-smi` sample during steady-state reported 3,408 MiB total
GPU use, including the desktop. Treat allocator allocation figures under CUDA
Graphs as incomplete for total device memory; use device-level observation for
the complete footprint.

### Extended batch sweep

The follow-up sweep tested larger batches with the same compiled FlashAttention
path and real token windows. Forty-step explorations measured batch 28 at
56,872 tokens/s (8.16 GiB allocated, 8.69 GiB reserved), batch 32 at 56,722
(9.19/9.84 GiB), and batch 36 at 51,115 then 57,021 on a repeat (10.29/11.07
GiB on both). The large spread in the short batch-36 measurements prompted a
120-step confirmation run. All confirmation runs used identical settings apart
from batch size:

| Batch | Timed steps | Tokens/s | Peak allocated VRAM | Peak reserved VRAM |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 120 | 52,346 | 2.82 GiB | 3.05 GiB |
| 16 | 120 | 54,870 | 4.95 GiB | 5.13 GiB |
| 24 | 120 | 56,105 | 7.06 GiB | 7.47 GiB |
| 28 | 120 | 56,671 | 8.16 GiB | 8.69 GiB |
| 36 | 120 | 56,668 | 10.29 GiB | 11.07 GiB |

Batch 28 was the fastest tested in the longer sweep, but its 1.0% gain over
batch 24 costs 1.22 GiB more reserved VRAM. Batch 36 offered no speed gain over
batch 28 and used 2.38 GiB more. Batch 8 is the low-memory setting that still
clears 50K tokens/s; batch 24 is the better speed/memory balance, and batch 28
is the measured throughput choice when extra VRAM is available. Results include
token-window sampling and transfer, and exclude validation, checkpoint I/O, and
initial compilation. Reproduce a confirmation run by changing the batch in:

    python -m model.benchmark --batch-size 24 --sequence-length 1024 --steps 120 --compile --attention-backend flash --data datasets\tokenized_16k_v2

A later repeat on 2026-12-04 was affected by concurrent desktop GPU use (25%
GPU utilization while the benchmark was idle). Batch 8 measured 52,417 tokens/s
at 2.82/3.05 GiB allocated/reserved, consistent with the earlier batch-8 runs.
Batch 28 measured 46,049 tokens/s at 8.16/8.69 GiB, while batch 36 measured
20,194 tokens/s at 10.29/11.07 GiB; during the batch-36 run, total device memory
use reached 12,079 of 12,288 MiB. These constrained repeats are not directly
comparable to the earlier 56.7K batch-28/36 measurements, but show that pushing
batch size against the remaining VRAM headroom can cause severe performance
loss under desktop memory pressure. Do not use these results to claim a new
steady-state maximum; repeat large-batch measurements only with a controlled,
low-background GPU state.

## Long-context RoPE scaling

The model supports fixed-factor YaRN based on NTK-by-parts frequency
interpolation and rotary amplitude scaling. Configure training above the
original context with `--rope-scaling yarn`, for example:

    python -m model.train --steps 10000 --batch-size 1 --sequence-length 4096 --rope-scaling yarn --original-sequence-length 1024 --compile --attention-backend flash

The scale factor is target context divided by original context. YaRN beta
defaults are 32 and 1, respectively. Scaling stays fixed for the run, so the
KV cache remains position-consistent during cached decoding. This enables the
extended position calculation; useful long-context behavior still requires
training on long examples and validation on a held-out long-document set. The
frequency interpolation and attention scale follow [YaRN](https://arxiv.org/abs/2309.00071).
For target sequences above 1,024 tokens, trainer validation samples windows
that fit wholly inside a single BOS/EOS-delimited document. Training remains
packed across documents with their boundary tokens intact.

Before a new training run, audit document boundaries, exact token-level
train/validation duplicates, high-overlap sampled-shingle candidates, and the
availability of documents long enough for the selected context:

    py -3.12 -m model.data_audit datasets/tokenized_16k_v2 --context-length 4096

The audit uses the same every-20th-shard validation split as the trainer and
fails on malformed boundaries or mixed vocabularies. For the overlap signal it
samples up to 32 deterministic 13-token shingles per document and reports
validation documents with at least 80% of 16 or more unique sampled shingles
present somewhere in the training corpus. This is a candidate signal rather
than proof that all matches belong to one source document; it can miss copies
that differ substantially or shift their content, and common corpus phrases can
raise overlap. Review candidates against source text before changing the split.
The JSON result includes each candidate's token shard, zero-based document
index, corpus-wide matched sample count, overlap fraction, and best matching
single training document. A single-document high-overlap count is reported
separately. Shingles appearing in more than 4,096 training documents are
ignored for the single-document score because they are not source-specific.
The 2026-12-04 exact-duplicate audit found
1,167,564 training documents, 58,069 validation documents, and no exact
validation documents duplicated in training. It found 35,162 training and
1,768 validation documents longer than 4,096 tokens, and 11,274 training and
596 validation documents longer than 8,192 tokens. Documents must be longer
than the target input length to provide the next-token target.
The exact check uses complete token-sequence equality. The sampled-shingle
check is a lightweight near-copy screen, not a semantic contamination audit.

The 2026-12-04 audit found 25 corpus-wide overlap candidates; six also had at
least 80% sampled-shingle overlap with one training document. Source-text review
and full 13-token-shingle comparisons confirmed these six pairs at Jaccard
similarities from 0.815 to 0.974. The separate clean-validation dataset below
removes only those six documents. Re-auditing it found zero exact duplicates
and zero validation documents above the single-training-document threshold;
19 corpus-wide candidates remained below that threshold and were not treated
as confirmed copies.
After reviewing confirmed candidates, create a separate validation-clean copy
without changing the dataset used by an active trainer:

    py -3.12 -m model.filter_validation datasets/tokenized_16k_v2 datasets/tokenized_16k_v2_clean_validation --exclude shard_00020.btok:639 --exclude shard_00020.btok:4912 --exclude shard_00060.btok:3710 --exclude shard_00160.btok:1808 --exclude shard_00180.btok:2832 --exclude shard_00180.btok:5432

The command copies the original shards, removes only the selected validation
documents, and writes a manifest that records the source and exclusions. It
refuses to overwrite an existing output directory or remove a training
document.

At the 66,000-step checkpoint, a 524,288-token evaluation measured loss 3.3788
on the original split and 3.3480 on the clean split, with token accuracy 35.27%
and 35.60% respectively. Although both runs used the same seed and token count,
removing documents changes the window-index mapping, so this is not a paired
estimate of the contamination effect. The near-copy exclusions make the
validation split cleaner; the metric difference alone does not establish a
quality change.

### 4K-context runtime check

RTX 3060, BF16, FlashAttention 2, compiled objective, batch 1, 4,096 sequence
length, 120 measured steps after 3 warmups, same seed and real token windows:

| RoPE | Tokens/s | Peak allocated VRAM | Peak reserved VRAM |
| --- | ---: | ---: | ---: |
| Unscaled RoPE extrapolation | 38,101 | 1.80 GiB | 1.83 GiB |
| YaRN, 4x from 1,024 | 37,556 | 1.80 GiB | 1.83 GiB |

The measured YaRN overhead was about 1.4%, with no measurable memory change.
The benchmark uses randomly initialized weights and is a runtime/memory check,
not evidence of language quality or long-context retrieval. Final losses
(8.7746 and 8.7702) are not useful quality comparisons because both runs update
random weights under different positional schemes. Unit checks verify the
unscaled and interpolated frequency bands, rotary amplitude, finite gradients,
cached decoding equivalence, and FlashAttention agreement with SDPA.
Reproduce either row using `model.benchmark` with `--batch-size 1
--sequence-length 4096 --steps 120 --compile --attention-backend flash --data
datasets/tokenized_16k_v2 --seed 41`; add `--rope-scaling yarn
--original-sequence-length 1024` for the YaRN row.

### Fixed-window attention throughput experiment

`model.benchmark` accepts `--attention-window-size` to measure causal local
attention through the FlashAttention backend. The default remains full causal
attention. Training accepts the same option and stores the window in the
checkpoint's model configuration. Evaluation reads it from the checkpoint by
default; its CLI can override it for ablation. The candidate model must be
trained with the selected attention pattern before treating the longer context
as useful.

On the RTX 3060, BF16, FlashAttention 2, compiled objective, fused AdamW, and
real token windows, a 4,096-token sequence with batch 8 and a 512-token window
measured 47,144 tokens/s at 9.19 GiB allocated / 9.84 GiB reserved VRAM. A
1,024-token full-attention batch-8 run immediately after it measured 41,939
tokens/s at 2.82 / 3.05 GiB. Average GPU utilization was 66.8% and 58.5%
respectively; both runs ranged from 1% to 100%, so the rates are a promising
throughput comparison under shared desktop load, not an idle-GPU speed claim.

Other 4K batch-8 runs measured 25,174 tokens/s with a 1,024-token local window,
29,839 and 28,836 with a 256-token window, and 39,009 then 47,144 with a
512-token window. The variation follows changing desktop GPU load and kernel
shape. A 256-token window across 13 layers has at most about 3,328 positions of
layer-to-layer receptive field, so it cannot relay information across the
entire 4K sequence. A 512-token window can theoretically relay information
across more than 4K positions, but useful long-range recall still needs a
quality evaluation. The 4K, batch-8 runs used the same 9.19 / 9.84 GiB peak
allocated / reserved memory regardless of local window size.

To estimate the immediate quality cost without retraining, the 200K checkpoint
was evaluated on the same 32 deterministic validation batches per length with
full attention and with a 512-token window. This checkpoint was trained with
full attention at 1,024 tokens, so this is an attention-pattern ablation, not
the expected quality of a model trained with local attention:

| Context | Attention | Loss | Perplexity | Token accuracy | Evaluation tokens/s |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,024 | Full | 3.2334 | 25.37 | 37.95% | 13.8K |
| 1,024 | 512-token window | 3.2940 | 26.95 | 37.21% | 13.0K |
| 4,096, YaRN 4x | Full | 3.4672 | 32.05 | 33.88% | 75.1K |
| 4,096, YaRN 4x | 512-token window | 3.5077 | 33.37 | 34.06% | 89.2K |

At 4K, the window raised perplexity by about 4.1% and evaluation throughput by
about 18.9% in this run. Treat the quality gap as an initial signal only; the
checkpoint was not trained with this attention pattern. These evaluation runs
used a temporary override; new checkpoints preserve the window setting.

Reproduce the 4K local-window run with:

    python -m model.benchmark --batch-size 8 --sequence-length 4096 --steps 120 --compile --attention-backend flash --data datasets\tokenized_16k_v2 --rope-scaling yarn --original-sequence-length 1024 --attention-window-size 512

Start a short 4K local-window fine-tune from the 200K checkpoint with:

    python -m model.train --init-from checkpoints\bozkurt_50m_200k.pt --output checkpoints\bozkurt_50m_200k_yarn4k_window512.pt --steps 500 --batch-size 1 --sequence-length 4096 --rope-scaling yarn --original-sequence-length 1024 --attention-window-size 512 --learning-rate 1e-5 --precision bf16 --attention-backend sdpa --eval-interval 500 --checkpoint-interval 500

### 28K-checkpoint extrapolation comparison

The 28,000-step checkpoint was evaluated with 32 deterministic validation
batches per length, batch size 1, BF16, and FlashAttention 2. Both positional
schemes used the same sampled windows. This checkpoint was trained only at
1,024 tokens, so the 4K results measure zero-shot extrapolation, not 4K training:

| Context | RoPE | Loss | Perplexity | Token accuracy | Evaluation tokens/s | Peak allocated / reserved VRAM |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1,024 | Unscaled | 3.435 | 31.03 | 34.96% | 12,796 | 0.353 / 0.463 GiB |
| 1,024 | YaRN, 4x | 3.477 | 32.35 | 34.65% | 12,852 | 0.353 / 0.463 GiB |
| 4,096 | Unscaled | 4.924 | 137.52 | 17.56% | 33,599 | 0.822 / 1.338 GiB |
| 4,096 | YaRN, 4x | 3.646 | 38.34 | 31.83% | 33,919 | 0.822 / 1.338 GiB |

YaRN substantially improves this checkpoint's 4K next-token extrapolation while
slightly worsening its 1K loss. The evaluation VRAM figures are per process and
do not include the concurrently running trainer or desktop use. A separate
YaRN 4K fine-tune and long-document validation are still required before
claiming trained long-context quality.

The same 4K comparison on the 34,000-step checkpoint used 32 fixed batches
(131,072 tokens) per setting. Unscaled RoPE scored loss 4.915 / PPL 136.36 /
17.44% accuracy; YaRN scored loss 3.627 / PPL 37.61 / 31.97% accuracy. Both
used 0.822 GiB peak allocated and 1.154 GiB peak reserved in the evaluation
process. The trainer shared the GPU during this measurement, so evaluation
throughput is omitted as a standalone speed comparison.

At 70,000 steps, the same 32-batch comparison on the clean-validation split
used 131,072 tokens per setting. Unscaled RoPE scored loss 4.916 / PPL 136.46 /
17.96% accuracy; YaRN scored loss 3.512 / PPL 33.52 / 33.38% accuracy. Both
used 0.822 GiB peak allocated and 1.154 GiB peak reserved. Evaluation speed was
25,161 tokens/s unscaled and 25,048 with YaRN while training shared the GPU;
the observed 0.45% difference is not a standalone inference throughput result.
The 70,000-step checkpoint's 512-batch clean 1K evaluation scored loss 3.338 /
PPL 28.17 / 35.76% accuracy. A 32-token Turkish prompt sample still did not
produce a coherent answer, so pretraining quality remains insufficient for the
language-generation goal. At 74,000 steps, the same clean 512-batch evaluation
scored loss 3.328 / PPL 27.88 / 35.87% accuracy. Both evaluations used 524,288
tokens and the same seed; throughput was measured while the trainer also used
the GPU, so it is not a standalone evaluation speed figure.

At 80,000 steps, the same clean 1K evaluation (512 deterministic batches,
524,288 tokens, seed 2026) scored loss 3.317 / PPL 27.57 / 36.07% token
accuracy. Evaluation throughput was 25,129 tokens/s while the trainer shared
the GPU; it is not a standalone inference speed result. The training log at
this checkpoint reported validation loss 3.2763 and PPL 26.48 using its
separate periodic validation batches, so those figures are not directly
interchangeable with the larger fixed evaluation sample. A fixed-seed 32-token
sample for `Türkiye'nin başkenti` produced a fluent-looking but incorrect
continuation about a Bolu mayor and İstanbul; this still fails the factual
language-generation goal.

At 90,000 steps, the same clean 1K evaluation scored loss 3.302 / PPL 27.17 /
36.22% token accuracy. Evaluation ran while training shared the GPU (25,392
tokens/s). The fixed-seed Turkish prompt still produced a fragmentary,
off-topic continuation, so the small metric improvement is not yet useful
generation quality.

At 95,000 steps, the same fixed clean evaluation scored loss 3.298 / PPL
27.06 / 36.31% token accuracy. The trainer shared the GPU during measurement
(25,297 tokens/s), so this is comparable as a quality check, not as a standalone
inference speed result.

The 102,000-step continuation checkpoint scored loss 3.293 / PPL 26.93 /
36.38% accuracy on the same 524,288 fixed clean validation tokens as the 100K
checkpoint (loss 3.294 / PPL 26.95 / 36.38%). This is effectively flat over
2,000 more steps; that evaluation shared the GPU with training. The smaller
periodic validation batches use a different deterministic window sampler, so
their lower loss values are not directly comparable with this fixed evaluation.
A repeated fixed-seed prompt remained fragmented and off-topic. The 104K and
106K continuation checkpoints scored losses 3.292 and 3.290 respectively on
the same fixed sample; both runs shared the GPU with training. This is a small,
steady change, not a meaningful generation-quality improvement yet. The 110K
checkpoint scored loss 3.288 / PPL 26.79 / 36.43% accuracy on that same sample;
its prompt continuation remained incoherent. The 114K checkpoint scored loss
3.287 / PPL 26.75 / 36.49% accuracy, another small fixed-sample improvement.
At 118K, fixed-sample loss was 3.284 / PPL 26.68 / 36.49%; at 120K it was
3.283 / PPL 26.66 / 36.51%. The fixed-seed generation remained the same
fragmented, off-topic continuation, so next-token metric gains have not yet
translated to useful output. At 124K, the fixed evaluation scored loss 3.281 /
PPL 26.60 / 36.53%; a repeated prompt remained fragmented and incorrect.
At 128K, the same fixed evaluation scored loss 3.279 / PPL 26.56 / 36.56%.
Its fixed-seed generation remained incorrect and locally repetitive.
At 132K, fixed-sample loss was 3.278 / PPL 26.52 / 36.59%; the prompt sample
remained incoherent. At 136K, fixed-sample loss was 3.276 / PPL 26.48 /
36.61%; the prompt continuation was still locally repetitive and incorrect.
At 140K, fixed-sample loss was 3.275 / PPL 26.45 / 36.65%. The fixed-seed
sample continued the same incorrect Tokat-related text.
At 144K, fixed-sample loss was 3.274 / PPL 26.41 / 36.66%. The generation
sample changed wording but remained disfluent and factually incorrect.
At 148K, the same 524,288-token fixed evaluation scored loss 3.273 / PPL
26.38 / 36.69% accuracy. The fixed-seed sample was still disfluent and
factually incorrect (it began with an unrelated Tokat sentence). Training was
active during evaluation, so the measured evaluation throughput is not directly
comparable to the isolated 100K evaluation above.
At 150K, fixed-sample loss was 3.271 / PPL 26.35 / 36.69%; evaluation ran
alongside training and measured 25.3K tokens/s. This is only a 0.0011 loss
improvement from 148K, with unchanged rounded accuracy. Three repeated prompt
samples remained unrelated or incoherent: the capital prompt mentioned
Göztepe and travel to Italy, the greeting response repeated the same broken
technical phrase, and the astronomy prompt produced an unrelated fragment.
The 150K run is still in progress; the small validation gain has not improved
the observed generation quality.
At 154K, fixed-sample loss was 3.271 / PPL 26.33 / 36.68%, compared with
3.271 / 26.35 / 36.69% at 150K. The fixed-seed capital prompt again produced
an incorrect Tokat-related continuation. The four-thousand-step change is
within a near-plateau and has not improved generation quality.
At 156K, fixed-sample loss was 3.270 / PPL 26.32 / 36.72%; the same capital
prompt produced the same Tokat and Çaykova continuation as at 154K. The small
metric gain has not changed this observed generation failure.

### Training-corpus quality audit

The 4.62 GiB raw corpus is filtered by `tools/filter.c` using structural rules
for record length, word count, letter ratio, UTF-8 validity, control characters,
repeated characters, and exact duplicates. The rejection report contains 1,622
records: 1,554 duplicates, 31 with too few words, 30 too short, 6 with control
noise, and 1 with repeated characters. Manual spot checks confirmed that a long
speculative cosmology passage and old live-match forum records also pass into
the filtered corpus. The current filter does not assess source reputation,
language balance, or semantic quality. This is a plausible contributor to the
poor generations, but the audit does not prove causation; the active training
run continues on its existing tokenized data and will not be affected by this
finding.

### 100K checkpoint evaluation

The 100,000-step checkpoint was evaluated on the clean validation shards with
BF16 and FlashAttention 2. The 1K result used 512 batches (524,288 tokens); the
long-context rows used 131,072 tokens each and identical validation windows
within each RoPE pair. Evaluation ran after training had stopped.

| Context | RoPE | Loss | Perplexity | Token accuracy | Evaluation tokens/s | Peak allocated / reserved VRAM |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1,024 | Unscaled | 3.294 | 26.95 | 36.38% | 66,577 | 0.353 / 0.463 GiB |
| 4,096 | Unscaled | 4.941 | 139.86 | 17.92% | 46,909 | 0.822 / 1.154 GiB |
| 4,096 | YaRN, 4x | 3.478 | 32.40 | 33.71% | 47,025 | 0.822 / 1.154 GiB |
| 8,192 | Unscaled | 5.352 | 211.12 | 13.33% | 43,116 | 1.447 / 2.109 GiB |
| 8,192 | YaRN, 8x | 3.502 | 33.18 | 33.59% | 42,572 | 1.447 / 2.109 GiB |

YaRN reduced 4K loss by 29.6% and 8K loss by 34.6% versus unscaled RoPE,
without increasing measured evaluation VRAM. Measured throughput was 0.25%
higher at 4K and 1.3% lower at 8K with YaRN. These are zero-shot context extrapolation measurements;
the model was trained only at 1,024 tokens, and neither row demonstrates
long-context retrieval or generation quality. The fixed-seed 32-token prompt
sample at 100K still produced an incorrect, fragmented continuation, so the
checkpoint does not yet meet the language-generation quality goal.

