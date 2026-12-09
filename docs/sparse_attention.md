# Sparse attention at long context on Qwen3.8-27B: exact top-k costs more than a q8_0 KV cache, even with the dropped tail estimated (2026-12-09)

**Bottom line: stop. A perfect selector costs too much quality, estimating what it drops does not
close the gap, and the most it could save is small.** The test kept only the most-attended cache
entries in Qwen3.8-27B's 16 full-attention layers, choosing them exactly from the true attention
scores. That still loses more quality than a q8_0 KV cache does.

At 120K context the test kept the exact top 4,096 keys per query (3.4% of the cache). One set per
layer, as llama.cpp's sparse attention kernel takes them, gives KLD 0.0052 against full attention.
A q8_0 KV cache measured the same way costs 0.0003 (run 2), so that is 17x. Against llama.cpp's
own q8_0 figure, from wikitext (0.0007), it is 7x, and it is 2.6x the KLD of UD-Q6_K weights. No
exact selection tested gets under the same-protocol q8_0 bar: a quarter of the cache (8,192 keys
at 32K) still costs 1.4-2x as much.

**Estimating the dropped tail (run 2) cuts the loss 3-4x, not enough.** Keep the same 4,096 keys
per KV head and estimate the other 10% of the attention from per-page sums of the dropped keys
and values: 120K gets 0.0009-0.0013, 3-4x q8_0, and every 120K question stays above q8_0. 1,024
sampled rows on top get to 1.7x. By the bar set before the run (llama.cpp's 0.0007), only a tail
estimate on 8,192 keys, or the sampled tail, gets under.

**What does match q8_0 is a precision fix, not sparsity.** Read every row from a q4_0 copy of the
cache except the top 1,024 per KV head, which are ranked by the q4_0 scores and read at full
precision. KLD is 0.0003 at every length, the same as q8_0, from 55% of q8_0's bytes; q4_0 alone
costs 8x. It needs the full-precision cache kept as well, and it buys what a q4_0 cache would: at
most about 6% at 120K on the patched build.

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
`scripts/modal_longctx_sparse.py`, `scripts/longctx_analyze.py`, `scripts/longctx_tail_analyze.py`
(run 2), `scripts/longctx_local.py` (local dry runs on Qwen3.5-9B), `tests/test_longctx_sparse.py`.
Raw: `experiments/results/longctx_sparse/results.jsonl` (run 1, one line per question),
`results_tail.jsonl` (run 2), `summary.json`, `summary_tail.json`, `prompts_manifest.json`. Logs:
`experiments/logs/longctx_sparse/`.

Prior work:
- **The selectors tested.** Quest ([arXiv 2406.10774](https://arxiv.org/abs/2406.10774)) scores
  pages of keys by an upper bound built from each page's per-channel minimum and maximum.
  StreamingLLM ([arXiv 2309.17453](https://arxiv.org/abs/2309.17453)) keeps attention sinks plus
  a recent window.
- **Probes.** They follow RULER ([arXiv 2404.06654](https://arxiv.org/abs/2404.06654)).
- **The tail.** MagicPIG ([arXiv 2410.16179](https://arxiv.org/abs/2410.16179)) argues that
  top-k attention is biased when attention is not sparse enough, and samples keys instead. The
  long tail measured here is that effect. Run 2 tests sampling and page summaries for it.
- **Low precision instead of dropping.** MiKV ([arXiv 2402.18096](https://arxiv.org/abs/2402.18096))
  keeps the entries an eviction policy would drop, at low precision. Run 2's mixed scheme does that
  per query. QuantSpec ([arXiv 2502.10424](https://arxiv.org/abs/2502.10424)) stores a 4-bit cache
  plus a 4-bit residual, so either 4 or 8 bits can be read.
- **Approximate keys as the selector.** ShadowKV
  ([arXiv 2410.21465](https://arxiv.org/abs/2410.21465)) ranks chunks with a compressed copy of K
  and reads the chosen ones exactly. Run 2's q4_0 copy of K is the plain version of that.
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
- **Yardsticks.** Run 2 measured q8_0 and q4_0 KV caches in this same harness (section 7): q8_0
  costs 0.0003 and q4_0 0.0024-0.0028. The others were measured elsewhere, in llama.cpp on
  wikitext. Different text and setup, so they give the scale, not a same-protocol comparison.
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
| all keys, q8_0 K and V (run 2) | 0.0003 | 0.0003 | 0.0003 | 0.998 |

- **Not under the q8_0-KV bar at any budget run.** Measured the same way (run 2), a q8_0 cache
  costs 0.0003 at every length. At 32K, 8,192 keys (25%) gives 0.0006, twice that. Against
  llama.cpp's wikitext figure (0.0007) it would pass at about a quarter of the cache: at 120K,
  extrapolating the last doubling gives about 0.0007 at 32K keys, which is 27% of the cache.
- **The budget has to grow with the context.** At a fixed number of keys the KLD rises 1.6-4.3x
  from 32K to 120K. At a fixed share of the cache it barely moves: 3.1-3.4% of the cache gives
  0.0071, 0.0063 and 0.0052 at 32K, 64K and 120K. Holding KLD at 0.0026 takes about 2,600 keys at
  32K (interpolated) and 8,192 at 120K. The keys that matter grow almost in proportion to the
  context. They do not settle on a fixed set.
- **Every question agrees.** No question at 120K is under even llama.cpp's q8_0 figure at 8,192
  keys; the best is 0.0012:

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

- **No layer is free.** Each layer alone at 512 keys costs 0.0007-0.0025, 2-8x what a q8_0 cache
  costs in all 16 layers at once (0.0003, run 2). Even the most tolerant layers (3, 7 and 19, at
  0.00068-0.00070) each cost about llama.cpp's whole q8_0 figure (0.00074) on their own.
- **The costs add.** The 16 single-layer KLDs sum to 0.0233. All 16 layers sparse at once give
  0.0252.
- **Concentration does not predict sensitivity.** Early layers 3-15 spread their attention the
  most (top-512 keeps 69-70% of the mass) and cost the least (0.0007-0.0011). Layers 27-51
  concentrate it the most (79-83%) and cost the most (0.0013-0.0025). Per unit of dropped mass,
  layers 35-47 are 5-6x as sensitive as layer 3. Across layers, dropped mass and KLD correlate at
  −0.66.
- **So budget by concentration is backwards here.** Top-p selection, or giving more keys where
  attention is spread, would put the keys in the layers that need them least.

## Run 2: estimating the dropped tail

Exact top-4,096 at 120K keeps 83% of the attention mass in layer 3, the first attention layer,
and 90% averaged over all 16. The rest is spread over the other 116K keys, and it is what costs
the KLD. Run 2 keeps the same top rows and estimates the rest. It uses the same 75 questions,
the same dense answers (reused from run 1) and the same harness: 30 configs
(`runner.tail_configs`), one 18-minute H200 run.

**Estimators.** The kept rows are always exact. Except where noted, the rows below the 64 most
recent are cut into pages of 16. A page's dropped rows are replaced by their mean value, with an
estimated total weight. Their mean key and value come from stored page sums minus the kept rows,
so a kernel would read only the page sums and the kept rows.
- *Exact page weights* (diagnostic): each page's true dropped attention, with the mean value. It
  shows what page-mean values cost when the weights are right. It needs every exact score, so it
  reads all of K.
- *Mean key:* weight n·exp(q·k̄) for a page's n dropped rows with mean key k̄. Since exp is
  convex, this underestimates.
- *Mean key and variance:* also × exp(½·Σ q_d²σ_d²), the lognormal correction with the page's
  per-channel key variance.
- *Exact score variance* (diagnostic): × exp(½σ²) with the true variance of the dropped scores,
  as if the scores in a page were Gaussian.
- *q4_0 selector:* rows ranked by scores from a copy of K rounded through llama.cpp's q4_0
  blocks. The dropped rows' weights come from the same scores, their values from page means. No
  oracle.
- *q4_0 for the rest:* rows ranked by the q4_0 scores, the kept rows read exactly, and every
  other row read from q4_0 copies of K and V. No oracle.
- *Sampling:* 1,024 dropped rows drawn at random, uniformly or (diagnostic) in proportion to
  their true weight, each weighted by 1 / its chance of being drawn, as in MagicPIG.
- *Whole pages:* pages chosen by the softmax of their mean keys, or (diagnostic) by their true
  attention, plus the mean-key tail.
- *Yardsticks in this harness:* full attention over K and V rounded through q8_0 or q4_0 blocks
  (32 values, an fp16 scale). Like the sparse configs, they apply to the answer tokens; the
  prefill is exact.

*Bytes read* is the share of an f16 cache that one query reads in one attention layer at 120K:
the kept rows, page sums (a sixteenth of K or V each) and q4_0 copies (18 bytes per 32 values,
28% of f16), as each config needs them. A *free* selector is exact top-k taken as given; its own
cost is not counted.

Mean KLD against full attention, natural questions, one set of kept rows per KV head:

| Config | Selector | Bytes read at 120K | 32K | 64K | 120K | × q8_0 at 120K |
|---|---|---:|---:|---:|---:|---:|
| q8_0 KV, every row | none | 53.1% | 0.00031 | 0.00030 | 0.00030 | 1.0 |
| q4_0 KV, every row | none | 28.1% | 0.00281 | 0.00267 | 0.00242 | 8.0 |
| exact top-1,024, rest dropped | free | 0.9% | 0.00549 | 0.00947 | 0.0122 | 40.6 |
| exact top-4,096, rest dropped | free | 3.4% | 0.00113 | 0.00234 | 0.00379 | 12.6 |
| exact top-4,096 + exact page weights | exact scores | 54.8% | 0.00038 | 0.00055 | 0.00088 | 2.9 |
| exact top-8,192 + exact page weights | exact scores | 56.6% | 0.00030 | 0.00038 | 0.00048 | 1.6 |
| exact top-1,024 + mean-key tail | free | 7.1% | 0.00186 | 0.00374 | 0.00497 | 16.5 |
| exact top-4,096 + mean-key tail | free | 9.7% | 0.00047 | 0.00091 | 0.00128 | 4.3 |
| exact top-8,192 + mean-key tail | free | 13.1% | 0.00034 | 0.00048 | 0.00069 | 2.3 |
| exact top-4,096 + mean key and variance | free | 12.8% | 0.00043 | 0.00061 | 0.00092 | 3.1 |
| exact top-4,096 + exact score variance | diagnostic | | 0.0245 | 0.0743 | 0.1977 | 658 |
| exact top-4,096 + 1,024 uniform samples | free | 4.3% | 0.00029 | 0.00040 | 0.00050 | 1.7 |
| exact top-4,096 + 1,024 samples by true weight | diagnostic | 4.3% | 0.00028 | 0.00032 | 0.00034 | 1.1 |
| q4_0-ranked top-4,096, rest dropped | q4_0 copy of K | 17.5% | 0.00112 | 0.00230 | 0.00380 | 12.6 |
| q4_0-ranked top-4,096 + page tail | q4_0 copy of K | 20.6% | 0.00036 | 0.00056 | 0.00089 | 3.0 |
| q4_0-ranked top-1,024 exact, rest q4_0 | q4_0 copy of K | 29.0% | 0.00031 | 0.00033 | 0.00030 | 1.0 |
| q4_0-ranked top-4,096 exact, rest q4_0 | q4_0 copy of K | 31.6% | 0.00029 | 0.00031 | 0.00027 | 0.9 |
| pages by mean key, 4,096 + mean-key tail | page mean keys | 9.7% | 0.00761 | 0.0104 | 0.0155 | 51 |
| pages by true attention, 4,096 + mean-key tail | diagnostic | 9.7% | 0.00182 | 0.00445 | 0.00676 | 22 |

The full table, with pages of 64, one set per layer and top-1 agreement, is printed by
`scripts/longctx_tail_analyze.py`.

### 7. A q8_0 cache costs 0.0003 here, the bf16 floor

- **The same at every length.** Rounding K and V through q8_0 costs 0.00030-0.00031 at 32K, 64K
  and 120K (at 120K: code 0.00021, prose 0.00040, agent 0.00028). That is what computing all-key
  attention in bf16 instead of fp32 costs (0.0003, run 1). q4_0 costs 8-9x as much.
- **Lower than llama.cpp's figure.** llama.cpp's q8_0 KLD on wikitext (0.0007) is 2.5x this. It
  also covers the quantized prefill, and llama.cpp quantizes Q for the dot products. This harness
  rounds only the cache the answer tokens read, as it applies every sparse config.
- **So the bar is lower than run 1 assumed.** Exact top-4,096 at 120K costs 12.6x q8_0 per KV
  head and 17x per layer, not 7x. Exact selection gets under it at no budget run (section 1).

### 8. Page summaries cut the loss 3-4x, not enough

- **Not under q8_0 at 4,096 keys.** Per question, the tail estimate cuts exact top-4,096's KLD
  by a median 3.7x with exact page weights and 2.7x with mean keys. At 120K that leaves
  0.0009-0.0013, and every 120K question stays above q8_0 (1.6-5.8x).
- **The page-mean values are the limit.** With every page's exact dropped weight, 4,096 keys
  give 0.00088 (2.9x q8_0) and 8,192 give 0.00048 (1.6x). What is lost is the spread of the
  values inside a page.
- **The weight estimate matters less.** The mean key gets 27-52% of the true tail mass, yet
  lands within 1.5x of exact weights (0.00128 against 0.00088 at 120K). The variance correction
  gets 74-110% of the mass and 0.00092, about what exact weights give.
- **The scores in a page are far from Gaussian.** With the exact variance of the dropped scores,
  the lognormal formula overshoots the tail mass by a factor of 10^6-10^9, and the KLD reaches
  0.20 at 120K: the variance comes from rows that carry little weight. The per-channel
  correction works because it is much smaller than the true variance.
- **Page size and granularity.** Pages of 64 are about 1.2x worse (0.00104 and 0.00156 at
  120K). One set per layer is 1.45x worse than one per KV head with the mean-key tail (0.00186).

### 9. Sampling gets closer, not under

- **1,024 uniform samples** on top of the exact 4,096 give 0.00050 at 120K (1.7x q8_0), reading
  4.3% of the cache. 4 of the 15 questions get under q8_0, none of them at 120K.
- **Sampling by the true weight,** which no real sampler has (MagicPIG approximates it with
  locality-sensitive hashing), gives 0.00034 (1.1x). On top of only 1,024 exact keys it still
  gives 0.00039, where uniform samples give 0.0019.

### 10. A q4_0 copy of K selects as well as exact scores; whole pages do not

- **The selector is not the problem.** Ranking rows by q4_0 scores gives the same KLD as exact
  ranking (median ratio 0.99 per question, range 0.91-1.12); in layer 3 it keeps 99.9% of the
  attention that exact ranking keeps. With the page tail added it gives 0.00089, against 0.00088 with exact weights. The q4_0
  copy reads 14% of an f16 cache.
- **Whole pages are too coarse.** 16-key pages chosen by their mean keys keep 75% of layer 3's
  attention with the same number of rows, where the exact top rows keep 83%. With the tail
  estimate that costs 0.0155 at 120K, 4x exact top-k with no tail at all. Even pages chosen by
  their true attention give 0.0068.

### 11. q4_0 for all but the top rows matches q8_0

- **Same KLD as q8_0.** With the top 1,024 rows per KV head exact and every other row from q4_0
  copies, the KLD is 0.00030 at 120K, the same as q8_0 (median ratio 1.00 per question, range
  0.90-1.47; 0.96-1.09 at 120K). With the top 4,096 it is 0.00027, under q8_0 on 11 of 15
  questions. Top-1 agreement is 99.5-99.9%.
- **A few rows carry q4_0's error.** q4_0 alone costs 8x q8_0. Reading the top 1,024 rows
  exactly, 0.9% of the cache at 120K, brings it down to q8_0's level: a row's quantization error
  counts in proportion to the attention it gets.
- **Bytes and memory.** It reads 29% of an f16 cache at 120K (q4_0 K and V plus the exact rows),
  55% of what q8_0 reads. The exact rows have to be stored somewhere, though: next to an f16
  cache the q4_0 copy makes 1.28x f16's memory, 2.4x q8_0's. Whether top rows at 8-bit precision
  (a q8_0 main cache, or a 4-bit residual as in QuantSpec) keep q8_0 quality was not tested.
- **Prior art.** This is MiKV's idea, low precision instead of dropping, applied per query, with
  the exact rows chosen again for each token from the q4_0 scores.

### 12. Dropped tails compound, and the probes still see nothing

- **Errors spread attention in later layers.** At the same 1,024 rows, layer 63's top rows hold
  79% of its attention when the rest is dropped and 85% when the rest is read at q4_0. In layer
  3, before any sparse layer, they hold 75% either way. Dropping the tail makes the later layers'
  attention more diffuse, so they lose more mass at the same budget.
- **Probes.** All 60 probe answers stay identical under every config except two: the
  exact-variance diagnostic (18 of 20 at 120K) and 64-key pages chosen by mean key (19 of 20 at
  64K and at 120K).
- **Run 1 reproduces.** The three exact top-k configs, run again, give the same KLD within 2% at
  every length.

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
- **The mixed q4_0 scheme of section 11** reads 55% of q8_0's bytes at q8_0's KLD. That is what a
  q4_0 cache would save: at most about 4 ms per step at 120K (+6%) and about 1 ms (+1.5%) at 32K,
  before the cost of the ranking pass and the gather. It needs a two-pass attention kernel and
  the full-precision cache in memory.
- **Bytes against quality** at 120K, as shares of an f16 cache's bytes, with run 2's
  same-protocol yardsticks:
  - A q8_0 cache reads 53% at 0.0003. q4_0 reads 28% at 0.0024.
  - Exact top-4,096 per layer reads all of K plus 3.4% of V, about half, at 0.0052.
  - Quest at 4,096 reads about 10% (page bounds, plus 3.4% of K and V) at 0.046.
  - A q4_0 copy of K ranking the rows, plus the top 4,096 and a page-mean tail, reads 21% at
    0.0009: fewer bytes than q4_0 at a third of its KLD, but 3x q8_0's.
  - The same ranking with every other row read at q4_0 reads 29% at 0.0003.

  On this model nothing that reads less of the cache matches q8_0, except reading all of it at
  lower precision with the most-attended rows exact.

## What this means

1. **Retrofitting sparse attention onto Qwen3.8-27B for speed is not worth it.** At any budget
   where it could pay, even a perfect selector costs more quality than q8_0 KV, and estimating
   the dropped tail from page summaries or samples (run 2) does not close the gap. On the patched
   build the most it could save at 120K is 14%.
2. **Sparse attention works when the model is trained for it.** QSA layers keep about 2,000
   cells per query at decode. This dense-trained model, given the exact 2,048 best keys at 120K,
   loses KLD 0.009.
3. **The top rows are worth reading exactly, and the rest at low precision.** q4_0 everywhere
   except the 1,024 rows a q4_0 copy of K ranks highest matches q8_0 at 55% of its bytes. That is
   a precision scheme, and it saves what a q4_0 cache saves: at most 6% at 120K here.
4. **To test a KV-cache approximation, measure KLD on long natural tasks, and measure the
   yardsticks the same way.** Needle and multi-value probes saturate: summaries, explanations and
   agent turns show the loss; needles do not. And in this harness q8_0 KV costs 0.0003, not the
   0.0007 llama.cpp reports on wikitext, which more than doubled the gap run 1 reported.
5. **For post-hoc selectors in general:**
   - Choose per KV head, not per layer. It is worth about 1.4x the budget, and llama.cpp's
     CUDA/HIP sparse path takes only the per-layer form.
   - Do not hand out budget by attention concentration: here the diffuse layers are the least
     sensitive.

## What would change the answer

- **For the mixed scheme, a two-level cache.** It reads the top rows at full precision, so it
  keeps the f16 cache as well. A q4_0 cache plus a 4-bit residual, QuantSpec's layout, needs
  q8_0's memory: every row's 4-bit part is read, and the residual only for the top rows. Whether
  8-bit top rows keep q8_0 quality is untested; one more run of this harness would tell. It would
  not change the speed bound.
- **Training the attention layers for sparsity,** as models with QSA or DSA layers are trained.
  That is a training project, not a decode setting.
- **A build where long context costs more.** On stock llama.cpp, MTP at 120K runs at 29.1 tok/s
  against 44.8 patched (`docs/depth.md`). The prize is bigger there, but the quality cost is the
  same, and the kernel fix gets the speed without it.

## Limits

- **Sample.** One model, BF16, in transformers. 15 natural questions (3,424 answer positions), 5
  per length, 3 kinds. Run 2 reuses the same answers.
  - The large effects (about 2x per doubling of the budget, 9x for Quest) point the same way for
    every question.
  - Differences of 20-30%, such as per layer against per KV head, rest on 5 questions per length.
- **Length and content are mixed.** Each length has its own prompt, built from the same sources,
  so the length trend mixes context length with content.
- **What the bound covers.** Exact top-k chooses by the true probabilities of each query. It is a
  bound for selectors that drop the tail, not for every sparse method. Run 2 adds estimates of
  the tail; nothing here covers attention trained to be sparse.
- **Run 2's diagnostics.** Exact page weights, the exact score variance, sampling by true weight
  and pages chosen by true attention use quantities a real kernel does not have. They locate the
  loss; they are not designs.
- **Quest's granularity.** Quest was run with one page set per layer or per KV head. Its paper
  chooses pages per head, on models without grouped-query attention.
- **Yardsticks.** llama.cpp's come from wikitext, at 512 tokens (weights) and 32K (KV cache), on
  other files; they give the scale. Run 2's q8_0 and q4_0 round K and V the way llama.cpp's
  blocks do, but not Q, and only in the cache the answers read; a real quantized cache also
  changes the prefill.
- **Speed.** The speed figures are bounds derived from measured kernel timings. No sparse kernel
  was run, and run 2's bytes read are a model.
- **Per-layer sweep.** It covers one budget (512 keys) and the natural questions at 120K only.

## Cost

Modal: about $2.15 for run 1; the month's metered cost went from $7.76 to $9.91. That covers one
19.5-minute H200 run (peak 77 GiB of GPU memory) and the image build. Run 2 cost about $2.20 more:
one 18-minute run, peak 80 GiB. Locally, the R9700 ran the tests and the Qwen3.5-9B dry runs.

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

Run 2 reuses run 1's answers, which are on the volume:

```bash
modal run --detach scripts/modal_longctx_sparse.py --run run2 --suite tail --answers-from run1
```

```bash
modal volume get longctx-sparse run2/results.jsonl experiments/results/longctx_sparse/results_tail.jsonl
```

```bash
.venv/bin/python scripts/longctx_tail_analyze.py experiments/results/longctx_sparse/results_tail.jsonl experiments/results/longctx_sparse/results.jsonl
```

Run 1 takes 19.5 minutes on one H200, run 2 18 minutes. A 120K prefill takes 21-23 s once the
kernels are compiled.
