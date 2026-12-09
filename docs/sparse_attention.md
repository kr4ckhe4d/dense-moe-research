# Sparse attention at long context: exact top-k on Qwen3.8-27B costs more than a q8_0 KV cache (2026-12-09)

**Bottom line: stop. A perfect selector costs too much quality, and the most it could save is small.**
The test kept only the most-attended cache entries in Qwen3.8-27B's 16 full-attention layers,
choosing them exactly from the true attention scores. That still loses more quality than a q8_0
KV cache does.

At 120K context the test kept the exact top 4,096 keys per query (3.4% of the cache). One set per
layer, as llama.cpp's sparse attention kernel takes them, gives KLD 0.0052 against full attention.
That is 7x what a q8_0 KV cache costs (0.0007) and 2.6x the KLD of UD-Q6_K weights. Exact selection
gets under the q8_0-KV bar only when it keeps about a quarter of the cache.

Quest, a practical selector, is 9-12x worse than exact selection at the same budget, and
StreamingLLM fails. The needle probes see none of this: with exact selection all 60 needle
answers were unchanged even at 256 keys.

**The question.** The 27B decodes more slowly as the context grows. Each token reads the whole
KV cache of the 16 attention layers (`docs/depth.md`). Sparse attention reads only part of it.
Before anyone writes a selector or a kernel: how much quality does even a perfect selector cost
on this model, and at what budget? This is a research question about a dense-trained hybrid
model, not a tuning run for one workload.

**What it could buy is small on the patched build.** From 2K to 120K an MTP step gets 11.6 ms
slower, and the attention kernel accounts for about 8.2 ms of that. A free selector reading
4,096 rows would make 120K about 14% faster. Exact selection has to read all of K, so it gets
about 6%.

Code: `src/dense_to_moe/longctx/` (attention hook and runner), `scripts/longctx_prompts.py`,
`scripts/modal_longctx_sparse.py`, `scripts/longctx_analyze.py`, `scripts/longctx_local.py`
(local dry runs on Qwen3.5-9B), `tests/test_longctx_sparse.py`. Raw:
`experiments/results/longctx_sparse/results.jsonl` (one line per question), `summary.json`,
`prompts_manifest.json`. Logs: `experiments/logs/longctx_sparse/`.

Prior work:
- **The selectors tested.** Quest ([arXiv 2406.10774](https://arxiv.org/abs/2406.10774)) scores
  pages of keys by an upper bound built from each page's per-channel minimum and maximum.
  StreamingLLM ([arXiv 2309.17453](https://arxiv.org/abs/2309.17453)) keeps attention sinks plus
  a recent window.
- **Probes.** They follow RULER ([arXiv 2404.06654](https://arxiv.org/abs/2404.06654)).
- **The tail.** MagicPIG ([arXiv 2410.16179](https://arxiv.org/abs/2410.16179)) argues that
  top-k attention is biased when attention is not sparse enough, and samples keys instead. The
  long tail measured here is that effect.
- **llama.cpp.** Upstream has sparse flash attention for models trained with it.
  - A fused top-k mask for QSA layers
    ([ggml-org/llama.cpp PR 30640](https://github.com/ggml-org/llama.cpp/pull/30640)).
  - Sparse kernels for HIP on GCN
    ([ggml-org/llama.cpp PR 30370](https://github.com/ggml-org/llama.cpp/pull/30370)), CUDA with
    a q8_0 cache ([ggml-org/llama.cpp PR 33682](https://github.com/ggml-org/llama.cpp/pull/33682))
    and Vulkan ([ggml-org/llama.cpp PR 29639](https://github.com/ggml-org/llama.cpp/pull/29639)).
  - PR 33682 notes that QSA keeps about 2,000 cells per query at decode.
  - The CUDA/HIP path takes one mask shared by all heads of a layer.
- **This machine's llama.cpp branch.** An RDNA4 kernel for head size 256 serves the same QSA
  layers (commit `a8543d6ee`, not upstream). It engages only when at most a quarter of the cache
  is kept, or under an eighth for multi-token batches.

## Method

- **Model.** Qwen3.8-27B in BF16, transformers 5.20.2, on one Modal H200 (revision `3756181`).
  - 64 layers. The 16 full-attention layers (3, 7, ..., 63) have 24 query heads over 4 KV heads,
    head size 256. The other 48 are Gated DeltaNet.
  - Only the attention layers are made sparse.
- **Prompts** (`scripts/longctx_prompts.py`, fixed seeds). Contexts of 31-32K, 59-64K and
  114-120K tokens, three natural kinds and two probe haystacks:
  - *code:* llama.cpp C++ source, the corpus of `docs/depth.md`. Questions: explain the last three
    functions; outline everything above.
  - *prose:* a PG19 test-set novel (Harold Frederic, The Lawton Girl, 1890). Questions:
    summarize by chapter; what became of the first chapter's characters.
  - *agent:* a coding-agent session of tool calls that list, read and grep the transformers
    source, then a request to explain what was read and write a patch.
  - *probes,* hidden in code comments and in the novel: 8 single needles (key -> 7-digit value),
    one key with 4 values, and a 5-step variable chain. 10 questions per haystack.

  That makes 15 natural questions (5 per length) and 60 probe questions.
- **Protocol.**
  - For each prompt: a dense prefill of the shared context. For each question: a dense greedy
    answer (256 tokens for natural questions, 24-64 for probes), then that answer teacher-forced
    once per attention config.
  - The reference is the same teacher-forced pass with full attention in fp32. Each config also
    computes attention in fp32 from exact scores, then keeps a subset of rows. The answer's own
    KV entries are written under that config, as they would be in real decoding.
  - Per answer position: KLD(full ‖ config) of the next-token distribution, and top-1 agreement.
  - Per answer: *identical*, meaning every argmax is unchanged, so greedy decoding would give the
    same output.
  - Means are over questions, each question weighted equally.
- **Configs.** The budget B is the number of KV rows each query attends to in each attention
  layer, including 16 sink rows and the 64 most recent. B runs from 256 to 8,192; 28 configs.
  - *Exact top-B ("oracle"):* chosen by the true attention probabilities at three granularities.
    - Per layer: one set for all 24 query heads, by summed probability. This is the mask
      llama.cpp's CUDA/HIP sparse path takes.
    - Per KV head: one set per group of 6 query heads.
    - Per query head: each head picks its own set, and the KV head reads the union.
  - *Quest:* pages of 16 or 64 keys, ranked by the bound q⁺·k_max + q⁻·k_min. The best pages up
    to B are kept, per layer or per KV head.
  - *StreamingLLM:* 16 sinks plus the most recent B − 16 rows.
  - *bf16 SDPA* over all rows: the numerical floor of this setup against the fp32 reference.
  - *Per-layer sweep* (natural questions at 120K): one layer at exact top-512, the other 15
    full.
- **Yardsticks.** These were measured elsewhere, in llama.cpp on wikitext. Different text and
  setup, so they give the scale, not a same-protocol comparison.
  - q8_0 KV cache 0.0007 and q4_0 KV 0.0039, against f16 KV (27B UD-Q3_K_XL, 32K context,
    local-llm-benchmarks `turboquant.md`).
  - UD-Q6_K weights 0.0020 and UD-IQ4_XS 0.018, against BF16 (local-llm-benchmarks README).

## Results

The 27B answered all 60 probe questions correctly with full attention, at every length.

### 1. Exact top-k: the KLD roughly halves per doubling of keys, and grows with context

Mean KLD against full attention, natural questions, exact top-B chosen per layer:

| Keys per query (share of the 120K cache) | 32K | 64K | 120K | Top-1 agreement at 120K |
|---|---:|---:|---:|---:|
| 256 (0.2%) | 0.0274 | 0.0386 | 0.0444 | 0.947 |
| 512 (0.4%) | 0.0137 | 0.0216 | 0.0252 | 0.963 |
| 1,024 (0.9%) | 0.0071 | 0.0120 | 0.0154 | 0.975 |
| 2,048 (1.7%) | 0.0035 | 0.0063 | 0.0090 | 0.980 |
| 4,096 (3.4%) | 0.0015 | 0.0031 | 0.0052 | 0.984 |
| 8,192 (6.8%) | 0.0006 | 0.0014 | 0.0026 | 0.990 |
| all keys, bf16 SDPA | 0.0003 | 0.0003 | 0.0003 | 0.996 |

- **Under the q8_0-KV bar only at about a quarter of the cache.** At 32K, 8,192 keys (25%) gives
  0.0006. At 120K, extrapolating the last doubling gives about 0.0007 at 32K keys, which is 27%
  of the cache.
- **The budget has to grow with the context.** At a fixed number of keys the KLD rises 1.6-4.3x
  from 32K to 120K. At a fixed share of the cache it barely moves: 3.1-3.4% of the cache gives
  0.0071, 0.0063 and 0.0052 at 32K, 64K and 120K. Holding KLD at 0.0026 takes about 2,600 keys at
  32K (interpolated) and 8,192 at 120K. The keys that matter grow almost in proportion to the
  context. They do not settle on a fixed set.
- **Every question agrees.** No question is under the bar at 8,192 keys at 120K; the best is
  0.0012:

| Question at 120K | Answer tokens | 1,024 | 2,048 | 4,096 | 8,192 | 95th pct at 8,192 | Max at 8,192 |
|---|---:|---:|---:|---:|---:|---:|---:|
| code, explain | 256 | 0.0038 | 0.0025 | 0.0018 | 0.0012 | 0.0054 | 0.028 |
| code, outline | 256 | 0.0102 | 0.0056 | 0.0031 | 0.0014 | 0.0064 | 0.042 |
| prose, summary | 256 | 0.0408 | 0.0236 | 0.0128 | 0.0058 | 0.0263 | 0.154 |
| prose, characters | 256 | 0.0139 | 0.0079 | 0.0049 | 0.0026 | 0.0117 | 0.034 |
| agent, patch | 108 | 0.0083 | 0.0056 | 0.0033 | 0.0019 | 0.0117 | 0.022 |

- **Greedy output does not work as a criterion.** bf16 rounding alone, with all keys, changes a
  256-token answer after 72-205 tokens on average.

### 2. The needle probes do not see it

With exact selection, all 60 probe answers stay identical at every budget, granularity and
length. That includes 256 keys per query at 120K. The largest probe KLD of any exact config was
0.0048, on a variable chain.

Finding a few exact facts needs few keys. Summaries and explanations need many. Needle tests
cannot gate a KV-cache approximation: the same was found for KV quantization in
local-llm-benchmarks `turboquant.md`.

### 3. One set per KV head is the best granularity per row read

KLD at 120K by who chooses the rows:

| Keys per query | Per layer (llama.cpp's mask) | Per KV head | Per query head (rows read per KV head) |
|---:|---:|---:|---:|
| 512 | 0.0252 | 0.0199 | 0.0139 (1,508) |
| 1,024 | 0.0154 | 0.0122 | |
| 2,048 | 0.0090 | 0.0072 | 0.0048 (6,039) |
| 4,096 | 0.0052 | 0.0037 | |
| 8,192 | 0.0026 | 0.0019 | 0.0015 (20,945) |

- **Per KV head:** 20-29% lower KLD than per layer for the same rows. That is worth about 1.4x
  the budget.
- **Per query head:** the KV head reads the union of its 6 heads' picks, 2.6-2.9x the rows. Per
  row read it is worse than per KV head: 6,039 rows for 0.0048, against 4,096 rows for 0.0037.

### 4. Prose costs 3-4x as much as code or agent text

Mean KLD at 120K by kind (two questions each for code and prose, one for agent):

| Config | code | prose | agent |
|---|---:|---:|---:|
| exact top-1,024, per layer | 0.0070 | 0.0274 | 0.0083 |
| exact top-4,096, per layer | 0.0024 | 0.0089 | 0.0033 |
| exact top-8,192, per layer | 0.0013 | 0.0042 | 0.0019 |
| exact top-8,192, per KV head | 0.0009 | 0.0030 | 0.0018 |
| Quest, 16-key pages, 4,096 | 0.0526 | 0.0440 | 0.0367 |
| StreamingLLM, 8,192 | 0.5046 | 1.0872 | 0.4096 |
| all keys, bf16 SDPA | 0.0002 | 0.0004 | 0.0003 |

A chapter-by-chapter summary of a novel attends broadly. It is the worst single question at
every budget.

### 5. Quest and StreamingLLM

At 120K. *Mass kept* is the share of full attention's probability on the rows read. *Probes
identical* is the share of 20 probe answers unchanged.

| Selector | Rows read per query | Mass kept | KLD | Probes identical, 32K / 120K |
|---|---:|---:|---:|---:|
| exact top-1,024, per layer | 1,024 | 0.77 | 0.0154 | 1.00 / 1.00 |
| exact top-4,096, per layer | 4,096 | 0.88 | 0.0052 | 1.00 / 1.00 |
| Quest, 16-key pages, 1,024 | 986 | 0.46 | 0.1918 | 0.50 / 0.50 |
| Quest, 16-key pages, 4,096 | 4,046 | 0.61 | 0.0460 | 0.95 / 0.55 |
| Quest, 16-key pages per KV head, 4,096 | 4,052 | 0.61 | 0.0448 | 0.90 / 0.55 |
| Quest, 64-key pages, 4,096 | 4,016 | 0.55 | 0.1194 | 0.75 / 0.55 |
| StreamingLLM, 2,048 | 2,048 | 0.42 | 0.9502 | 0.00 / 0.00 |
| StreamingLLM, 8,192 | 8,192 | 0.50 | 0.7186 | 0.20 / 0.00 |

- **Quest's 4,096 rows are worth about as much as exact selection's 256.** They hold 61% of the
  attention mass where the exact 4,096 hold 88%. Its KLD (0.046) is about that of exact
  selection at 256 keys (0.044). It also has to read the page bounds: 2 vectors per 16 keys, an
  eighth of K.
- **Quest finds needles in prose but not in code.** At 4,096 keys every prose probe answer is
  unchanged at every length. In code it is 9, 2 and 1 of 10 at 32K, 64K and 120K. Why was not
  examined.
- **Choosing per KV head does not help Quest** (0.0448 against 0.0460).
- **StreamingLLM fails.** The first 16 and last 8,176 rows hold half the attention mass at 120K.
  Its KLD is 0.72, and no probe answer survives at 120K. Even keeping 25% of the cache this way
  (8,192 at 32K) gives 0.73.

### 6. Per layer: every layer costs something, and the costs add up

At 120K, with only one layer at exact top-512 and the other 15 full:

| Layer | KLD | Mass kept by top-512 | KLD per unit of dropped mass |
|---:|---:|---:|---:|
| 3 | 0.0007 | 0.685 | 0.0022 |
| 7 | 0.0007 | 0.704 | 0.0024 |
| 11 | 0.0011 | 0.686 | 0.0034 |
| 15 | 0.0008 | 0.693 | 0.0025 |
| 19 | 0.0007 | 0.766 | 0.0029 |
| 23 | 0.0013 | 0.762 | 0.0053 |
| 27 | 0.0016 | 0.830 | 0.0092 |
| 31 | 0.0019 | 0.807 | 0.0097 |
| 35 | 0.0022 | 0.826 | 0.0127 |
| 39 | 0.0013 | 0.811 | 0.0067 |
| 43 | 0.0025 | 0.795 | 0.0121 |
| 47 | 0.0025 | 0.787 | 0.0116 |
| 51 | 0.0020 | 0.803 | 0.0102 |
| 55 | 0.0018 | 0.744 | 0.0069 |
| 59 | 0.0014 | 0.761 | 0.0059 |
| 63 | 0.0010 | 0.788 | 0.0048 |

- **No layer is free.** Each layer alone at 512 keys costs 0.0007-0.0025. The most tolerant
  layers (3, 7 and 19, at 0.00068-0.00070) each use about the whole q8_0-KV budget (0.00074) on
  their own.
- **The costs add.** The 16 single-layer KLDs sum to 0.0233. All 16 layers sparse at once give
  0.0252.
- **Concentration does not predict sensitivity.** Early layers 3-15 spread their attention the
  most (top-512 keeps 69-70% of the mass) and cost the least (0.0007-0.0011). Layers 27-51
  concentrate it the most (79-83%) and cost the most (0.0013-0.0025). Per unit of dropped mass,
  layers 35-47 are 5-6x as sensitive as layer 3. Across layers, dropped mass and KLD correlate at
  −0.66.
- **So budget by concentration is backwards here.** Top-p selection, or giving more keys where
  attention is spread, would put the keys in the layers that need them least.

## What it could buy

These figures are for the patched build in `docs/depth.md` section 10: R9700, UD-Q6_K, MTP, q8_0
KV. An MTP step costs 56.9 ms at 2K and 68.5 ms at 120K (44.8 tok/s). One attention layer takes
546-561 us per call over 122,624 rows, against 33-37 us over 4,096 rows. So the 16 layers account
for about 8.2 ms of the 11.6 ms.

- **A free selector reading 4,096 rows** saves at most 8.2 ms: about 51 tok/s at 120K (+14%), at
  KLD 0.0052.
- **Exact selection** must score every key, which reads all of K, half the cache. It saves at
  most about 4 ms (+6%), plus whatever the top-k step itself costs.
- **At 32K** the whole prize is under 2 ms per step (+3%).
- **The RDNA4 sparse kernel on this machine's branch would not engage** at the budget the q8_0
  bar needs, about a quarter of the cache.
- **Bytes against quality.**
  - Exact top-4,096 at 120K reads all of K plus 3.4% of V, about half the cache's f16 bytes, at
    0.0052. A q8_0 cache reads 53% of the bytes at 0.0007.
  - Quest at 4,096 reads about 10% of the bytes (page bounds, plus 3.4% of K and V) at 0.046.
    q4_0 KV reads 28% at 0.0039.

  With the caveat that the yardsticks come from another setup: on this model, quantizing the
  cache costs less quality per byte saved than any selector measured here, the exact one
  included.

## What this means

1. **Retrofitting sparse attention onto Qwen3.8-27B for speed is not worth it.** At any budget
   where it could pay, even a perfect selector costs more quality than q8_0 KV. On the patched
   build the most it could save at 120K is 14%.
2. **Sparse attention works when the model is trained for it.** QSA layers keep about 2,000
   cells per query at decode. This dense-trained model, given the exact 2,048 best keys at 120K,
   loses KLD 0.009.
3. **To test a KV-cache approximation, measure KLD on long natural tasks.** Needle and
   multi-value probes saturate: summaries, explanations and agent turns show the loss; needles
   do not.
4. **For post-hoc selectors in general:**
   - Choose per KV head, not per layer. It is worth about 1.4x the budget, and llama.cpp's
     CUDA/HIP sparse path takes only the per-layer form.
   - Do not hand out budget by attention concentration: here the diffuse layers are the least
     sensitive.

## What would change the answer

- **A selector that estimates the dropped tail instead of discarding it.** Exact top-k bounds
  only the methods that drop the tail. At 4,096 keys the dropped 12% of the attention mass is
  what costs the KLD. Sampling (MagicPIG), or page summaries for the unselected keys, could do
  better. Not tested.
- **Training the attention layers for sparsity,** as models with QSA or DSA layers are trained.
  That is a training project, not a decode setting.
- **A build where long context costs more.** On stock llama.cpp, MTP at 120K runs at 29.1 tok/s
  against 44.8 patched (`docs/depth.md`). The prize is bigger there, but the quality cost is the
  same, and the kernel fix gets the speed without it.

## Limits

- **Sample.** One model, BF16, in transformers. 15 natural questions (3,424 answer positions), 5
  per length, 3 kinds.
  - The large effects (about 2x per doubling of the budget, 9x for Quest) point the same way for
    every question.
  - Differences of 20-30%, such as per layer against per KV head, rest on 5 questions per length.
- **Length and content are mixed.** Each length has its own prompt, built from the same sources,
  so the length trend mixes context length with content.
- **What the bound covers.** Exact top-k chooses by the true probabilities of each query. It is a
  bound for selectors that drop the tail, not for every sparse method.
- **Quest's granularity.** Quest was run with one page set per layer or per KV head. Its paper
  chooses pages per head, on models without grouped-query attention.
- **Yardsticks.** They come from llama.cpp on wikitext, at 512 tokens (weights) and 32K (KV
  cache), on other files. They give the scale.
- **Speed.** The speed figures are bounds derived from measured kernel timings. No sparse kernel
  was run.
- **Per-layer sweep.** It covers one budget (512 keys) and the natural questions at 120K only.

## Cost

Modal: about $2.15; the month's metered cost went from $7.76 to $9.91. That covers one
19.5-minute H200 run (peak 77 GiB of GPU memory) and the image build. Locally, the R9700 ran the
tests and the Qwen3.5-9B dry runs.

## Reproduce

The prompts need the llama.cpp b12164 source (`4b77dee05`) at `~/llama.cpp-b12164-mmvq`, the
PG19 test set (`emozilla/pg19-test`) at `cache/longctx/pg19/test.parquet`, and the 27B tokenizer
under `cache/hf`.

```bash
.venv/bin/python scripts/longctx_prompts.py
```

```bash
.venv/bin/python -m pytest tests/test_longctx_sparse.py -q
```

```bash
modal volume put longctx-sparse cache/longctx/prompts.json prompts.json
```

```bash
modal run --detach scripts/modal_longctx_sparse.py --run run1
```

```bash
modal volume get longctx-sparse run1/results.jsonl experiments/results/longctx_sparse/results.jsonl
```

```bash
.venv/bin/python scripts/longctx_analyze.py experiments/results/longctx_sparse/results.jsonl
```

The run takes 19.5 minutes on one H200. A 120K prefill takes 21-23 s once the kernels are
compiled.
