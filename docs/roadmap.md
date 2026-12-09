# Roadmap

## Reopened (2026-11-11): candidate tests beyond the closed findings

The sparsity results stand. These are the tests that could still change decode speed, on
llama.cpp b12164 (4b77dee05). Only ideas with a plausible gain are listed; a trained tiny router
and other fixed neuron groupings (including overlapping ones) are not, because the oracle router
and the 8-neuron block result already bound them.

Done (`docs/depth.md`, F10):
- **Patch re-check on b12164.** Upstream's own MMVQ rework (#30517) made stock faster, and the
  patch still helps on top (UD-Q6_K: 6-token batch 56.7 -> 48.8 ms, 8-token 70.8 -> 54.3 ms;
  1 token unchanged).
- **Decode against context depth** (27B UD-Q6_K, R9700, 2K-120K). Acceptance holds at depth; the
  time goes to attention. The q8_0 KV cache takes 4.2x its bandwidth-ideal time, f16 runs at the
  ideal. Switching to f16 KV: +22-31% at 120K for 3.3 GiB.

- **Quantized-KV attention kernel** (`docs/depth.md` section 6, F11,
  `patches/llama.cpp-rdna4-fattn-q8-tile.patch`). The tile kernel now reads q8_0 K/V directly:
  one layer at 120K 2073 -> 944 us; 27B with q8_0 KV at 120K +24% plain, +14-17% with MTP.

- **Patched build on the two-card daily preset** (`docs/depth.md` section 8, F12). Same gains as
  on one card (MTP +15% at 120K), no measurable change in code quality over 12 seeds. f16 KV on
  the two-card layout: +22% over stock q8_0 at 120K for 2.8 GiB.

- **Attention patch extended** (`docs/depth.md` section 9, F13): q4_0 KV and head sizes 64 / 128.
  27B with q4_0 KV at 120K: plain +94%, MTP +11%. Open follow-up: f16 decode at head sizes
  64 / 128 is slower than the patched quantized path, so the tile kernel may help there too.

- **Lenient draft acceptance** (`docs/lenient.md`, F14). r=0.3: +10% at temperature 0, +17% at
  temperature 1.0, 1-6% of tokens not the target's top choice; code-quality suite unchanged
  within noise. Kept as an opt-in experiment. Open: a quality measure for prose, and combining
  it with probabilistic draft sampling.

- **Verify batches at the cost of one token** (`docs/depth.md` section 10, F15). No new kernel
  was needed: the matrix-core kernel now scans each K/V head once, runs twice the blocks and
  reads q8_0 / q4_0 directly. 27B with MTP and q8_0 KV at 120K: 34.0 -> 44.8 tok/s (+32%; stock
  29.1). Open: the same for 4 Q heads per K/V head (Qwen3.5-9B) and head sizes 64 / 128.
- **Cheaper MTP drafting** (`docs/shortlist.md`, F16, `patches/llama.cpp-mtp-draft-shortlist.patch`).
  A drafted token cost 3.13 ms, 80% of it reading the 1.29 GiB output layer. Scoring a
  65,536-token shortlist makes it 1.56 ms with the output unchanged: +7% at draft 3, +12% at
  draft 4, +16% at draft 8 with p-min 0.5 (six-prompt mean 52.4 -> 60.7 tok/s). Open: the daily
  two-card preset, a Q4 copy of the shortlist rows, adding context tokens to the list, DFlash.
- **Prior-work search** (`docs/prior_work.md`, F17): the two RDNA4 kernel fixes and the drafter
  shortlist had been shipped or proposed elsewhere first.

- **The fork against stock and this repo's build** (`docs/fork_grid.md`, F18). On the two-card
  preset the fork's step is 10-12% shorter than this repo's build at the same draft length;
  +15-24% over stock at 2K and +62-97% at 120K. Its adaptive drafter is the fastest at 2K and
  slower than a fixed draft 3 at 120K. Its prefill is 12-23% slower than stock.

- **`-sm tensor`** (`docs/tensor_split.md`, F19). Both cards work on every layer. On stock
  +43-50% at 2K and +60-78% at 120K with the flag alone; the fork with it is at 91 / 99 tok/s
  at 120K on UD-Q4_K_XL v3.1, about 3x the preset. Code quality unchanged over 12 seeds. The
  shortlist patch does not work under it.
- **Fork settings** (`docs/fork_grid.md`): a larger `-ub` does not fix its layer-split prefill;
  its draft-vocabulary option is +5-13% at draft 3 under the layer split and nothing under the
  tensor split; draft 3 is the best fixed length at 120K.

- **Trial presets** (local-llm-benchmarks `r9700+rx9070.md`, "Trial presets"): two `-tensor`
  presets beside the daily ones. Probe suite, a 118K ten-turn session (recall 8 of 8, cache
  reused every turn) and two parallel slots all pass on stock and on the fork. The fork's 33 of 50
  on the suite's code-quality run is one deterministic sample from its seed spread
  (37.8 ± 4.7, same as stock). UD-Q6_K under the tensor split leaves 589 MiB on the
  9070 XT at 128K; `-ts 2,3` leaves 3.4 GiB at 78.3 tok/s against 87.1.

- **Per-context neuron subsets, per request** (`docs/request_subsets.md`, F20): candidate 2,
  tested as one GRIFFIN-style subset per prompt. Fail: 0.033 at 94% of the FFN kept; even a
  subset chosen from the answer itself needs ~90% to reach IQ4_XS's KLD. This also bounds a
  tiny-LLM router at the request level. Training request-level masks back is not recommended.

- **Chain-tuning the MTP head** (`docs/mtp_chaintune.md`, F21): the Qwen4 chain-tune recipe
  applied to the dense 27B's head, trained on Modal. Fail: no held-out gain for any kind of
  text with soft, hard or sharpened targets; the head overfits its training answers instead.
  Qwen already trains it multi-step. Free text keeps its short draft chains with this head.

- **Draft trees from the MTP head** (`docs/mtp_tree.md`, F22): +12-14% tokens per verify step on
  chat and instructions with 12 nodes, but verify time steps up past 8 tokens on these cards, so
  the best tree is 0-5% faster than the best chain (0% on agent text and code). Not built.

- **Sparse attention at long context** (`docs/sparse_attention.md`, F23, F24): the quality
  ceiling, on Modal, for reading only part of the KV cache in the 16 attention layers. Stop: even
  exact top-k costs 13-17x the KLD of a q8_0 cache measured the same way at 4,096 keys of 120K, and
  estimating the dropped rest from page summaries or samples still leaves 1.7-4x. Quest is 9-12x
  worse, and needle probes see none of it. On the patched build the most it could save at 120K is
  14%. A q4_0 cache with the top 1,024 rows per KV head read exactly matches q8_0 from 55% of its
  bytes, but it needs the full-precision cache too and could buy at most about 6% at 120K. Not
  built.

**Next (2026-11-12):** use the trial presets under a real agent harness for a working session,
then the MoE presets and 256K under the tensor split. Thinking on was not tested with
the fork or the tensor split.
Candidates 1 and 3 below are kernel work the fork already covers; they are dropped unless a
measurement on the fork shows a gap.

Candidates, in the order I would run them:

| # | Test | Why it could matter | Cheap first step |
|---|---|---|---|
| 1 | **The section 10 rule for other shapes** | Qwen3.5-9B (4 Q heads per K/V head) and head sizes 64 / 128 still use the tile kernel for 2-4 tokens, which is compute-bound at depth. The same block count and direct quantized loading may give them the 27B's gain | Kernel timings for those shapes with the rule widened; the 9B end to end |
| 2 | **Per-context neuron subsets** | One neuron subset per kind of text (code, prose, JSON), chosen per neuron from recorded usage. Unlike per-token masks it is stable across the verify batch, so it could stack with MTP / DFlash. Ceiling ~1.2x on top of quantization. Untested: only whole-expert static pruning was measured (KLD 0.395 at 75%) | Offline: per-domain subsets at 50% / 75% kept, same KLD protocol, plus routing of held-out prompts. Needs activations regenerated (~half a day in all). Pass bar: near IQ4_XS's 0.018 at 50% |
| 3 | **Shared-dequant verify kernel** | The multi-column MMVQ loop dequantizes each weight block once per drafted token. Smaller than first estimated: with the patch a 6-token batch costs 1.18x one token on UD-Q6_K (Q3_K_M 1.47x, Q8_0 1.06x), so ~10% of a verify step on Q6_K. Re-measured 2026-11-12 on the 27B: 4 tokens cost 45.4 ms against 40.9 for one, so the whole prize is 4.4 ms of a 57 ms step (under 8%) at best. Upstream merged the same idea for OpenCL (#31758) | Prototype for Q6_K only, time with `llama-bench -p 1..8` |
| 4 | **Drafter fine-tuned on the user's workload** | DFlash drafters are 1.3-2B parameters and trainable on the R9700; output stays lossless. Targets the weak domains (prose, instructions) without changing the output | Measure acceptance on real agent transcripts first |

## Final status (2026-10-24, F9): project closed

All open items from the 27B milestone were done (`docs/dflash.md`). The closing summary,
recommendations per GPU size, and limits are in `docs/conclusions.md`.
- MMVQ patch: neutral or faster on both RDNA4 cards, the 9B, Gemma 4 31B and two MoE models.
  Upstream evidence on b11719 is in `docs/upstream_mmvq.md`. Opening the PR is left to the user:
  llama.cpp requires the contributor to write it and disclose AI use.
- DFlash at long context (+3-6% over MTP), sampling (+14-18%), editing with n-gram (5.4-5.7x),
  4 users (+3-6%).
- The 9B has its own DFlash drafter (+12-29% over MTP).
- Under offload MTP wins, except for a 27B that is mostly in RAM.

Left open, none planned:
- Real smaller GPUs and slower host RAM. Budgets were simulated on a fast card with DDR5.
- Shrinking the DFlash drafter's VRAM use with `-ngld 0`.
- Prefill-heavy workloads under offload.
- Training a sparse model (requirements stages 2-3).

## Status after the 27B speed milestone (2026-10-24, F8)

On a 32 GB RDNA4 card the 27B runs at 62.6 tok/s at UD-Q6_K quality (was 51.2) and 81.9 at
IQ4_XS: DFlash2 drafter at draft length 5, plus a tuned RDNA4 MMVQ kernel for 2-8 token batches.
See `docs/fast27b.md`.

Open:
- Upstream the MMVQ patch (needs RDNA4 numbers on more shapes and MoE models).
- DFlash2 at long context and at temperature 1.
- DFlash2 + n-gram drafting for editing; DFlash2 under offload on 16 GB cards.
- The same kernel check on the 9070 XT and for the 9B.

## Status after the offload milestone (2026-10-23, F7)

For limited-VRAM users: MTP always (1.7-2.5x when offloaded), quantize until it fits, offload
whole layers when nothing fits. CPU-side activation sparsity is capped at +14-26% without MTP and
~0 with it. See `docs/offload.md`.

Open:
- Real smaller GPUs (lower VRAM bandwidth).
- Slower host RAM (DDR4, single channel).
- Prefill-heavy workloads under offload.
- MTP + n-gram for editing under offload.


## Status after MTP tuning (2026-10-23, F6)

MTP defaults are already near-optimal on the R9700 (tuning: <= +2% except BF16 +5%). Recommended
setups: Q6_K + MTP (114 tok/s, KLD 0.0028) or IQ4_XS + MTP (136 tok/s, KLD 0.018), with
`--spec-draft-sampling probabilistic` at temperature > 0. See `docs/mtp_tuning.md`.
Open: long-context and repetitive-editing workloads, the 9070 XT, concurrent requests.


## Status after Phase 3 milestone 1 (2026-10-23): predictive neuron sparsity (F5)

| Gate | Result |
|---|---|
| G1: blocks of >= 8 neurons at <= 50% kept reach IQ4_XS quality (oracle) | **Fail.** B=8: KLD 0.115 |
| G2: a deployable selector reaches IQ4_XS quality at <= 60% of FFN bytes | **Fail (narrow).** TEAL needs ~70% |
| G3: single-token ceiling beats the dense quant ladder | **Paper pass only.** +4-12%, ideal kernel + re-layout + additivity assumed |
| Stretch: beat IQ4_XS + MTP | **Fail.** <= +0.3%: 4-token mask unions cover the whole FFN |

Recommendation: stop FFN-sparsity work on this model (`docs/phase3_findings.md` G). Remaining
options, if any:
1. **Close the project** with the Phase 1-3 negative results and the measured bar.
2. **MTP tuning** (draft length, per-domain acceptance, R9700 runs): the only lever that moved
   decode speed by more than 1.2x.
3. **TEAL in llama.cpp without MTP** (transposed, output-dim-quantized FFN + column-sparse kernel):
   at most +5-12%, multi-week. Measure quant+sparsity KLD additivity first (cheap).


## Status after milestone 1 (2026-10-22)

| Gate | Question | Result |
|---|---|---|
| Kernel (Gate 2) | Can k-of-E expert FFNs approach the bytes-saved speedup at batch 1? | **Yes.** 82-98% of ideal in Triton (8/2: 3.3x per layer). Prefill is slower than dense with current grouped GEMM (implementation-limited) |
| Quality (Gate 1) | With a perfect router, is quality acceptable? | **No.** Oracle 8/6 (1.18x ceiling) costs KL 0.14 / PPL +12%; 8/4 costs KL 0.46 / PPL +47% |

The original hypothesis, training-free dense-to-MoE for faster inference, is not supported for
Qwen3.5-9B. The block-structured approximation is the problem. Neuron-level dynamic sparsity at
the same budget is >10x better in KL.

## Status after milestone 2 (2026-10-23): the quantization bar (F4)

| Option | Quality (KLD vs BF16, val) | Decode 9070 XT |
|---|---|---|
| Q8_0 | 0.0016 | 57.5 tok/s |
| Q8_0 + MTP (lossless) | 0.0016 | 115.8 tok/s |
| IQ4_XS + MTP | 0.0184 | 148.0 tok/s |
| best training-free MoE (oracle 8/6, BF16) | 0.117 | ceiling ~1.18x of its base |
| FFN bytes cut to 37% on top of IQ4_XS (speed proxy) | n/a | 105.8 tok/s (1.18x) |

Option A is done. Sparse FFN is dominated on quality and can add at most ~1.2x on top of
quantization, while MTP gives 1.67-2x losslessly. Anything further has to beat
**IQ4_XS + MTP** or **Q8_0 + MTP** and stack with MTP.

## Options for the next milestone (updated)

Remaining sparse directions, re-ranked by expected value against the bar:
1. **Close the project with a write-up** (negative result plus the measured bar). Lowest cost.
2. **B1, exact down-proj skipping in llama.cpp**: lossless-ish at 75% kept (KLD 0.0013), but saves
   ~8% of bytes, a few percent of decode at best, and it interacts badly with MTP batch-verify.
   Not recommended.
3. **B2/B3, TEAL or a predictor**: could reach the 1.1-1.2x the proxy allows, but needs a GGML
   kernel, and the quality cost has to stay below IQ4_XS's 0.018. Research-grade, multi-week.
4. **C, MoE + distillation**: expected value is low (oracle 8/6 is already 6x IQ4_XS's KLD before
   any router error, and the speed ceiling is ~1.2x on top of quantization).

## Original options (milestone 1)

### A. Establish the quantization bar: DONE, see F4
Convert Qwen3.5-9B to GGUF and measure Q8_0 / Q6_K / Q4_K_M / IQ4_XS: KLD vs BF16 on our eval
text, plus decode/prefill tok/s on both GPUs. Every alternative has to beat this curve. MTP
speculative decoding goes on the same table.

### B. Neuron-level dynamic sparsity (most promising sparse direction)
1. Exact down-proj column skipping: no quality loss beyond the neuron oracle (KL 0.0014 at 75%,
   0.013 at 50%). Saves at most 1/3 of FFN bytes, a ~1.1-1.2x model ceiling.
2. TEAL input thresholding on gate/up/down (+ attention): training-free, published 1.2-1.6x batch-1.
3. Low-rank predictor for gate/up skipping (Deja Vu / SVD predictors): small training.
Reuses our Triton gathered-GEMV infrastructure (column-sparse instead of expert-sparse).
llama.cpp has no kernel for it, so integration would mean writing a GGML op.

### C. MoE with training recovery (requirements stages 2-3)
Shared + routed experts, distillation from the dense teacher. The literature suggests 10B+ tokens
(DSMoE) for ~40% sparsity with a visible PPL hit. Needs a measured tokens/hour estimate on the
R9700 before committing. The expected value is low given Gate 1.

### D. Combine: quantization + B
If B gives a gain on top of Q4/Q6, that's the real deliverable.
