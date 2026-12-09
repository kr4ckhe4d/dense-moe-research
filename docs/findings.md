# Findings (measured)

Every number here is measured on this workstation unless labelled otherwise. The raw data is in
`experiments/results/`.

## F1. Reconstruction invariant holds (2026-10-22, commit 3423c31)

`pytest`: 61 passed. These cover:
- Weight mapping dense -> experts -> dense is **bitwise exact** (bf16) for every strategy and E ∈ {4, 8, 16}.
- All-experts output matches dense to fp64 1e-12 and fp32 rel < 1e-6 (synthetic). On real layer-15 weights and real dims, fp32 rel < 1e-5.
- bf16 partitioned error vs an fp32 reference is no worse than dense bf16 error (within 1.5x).
- Dropping expert e removes exactly that expert's neurons' contribution.
- Every inference kernel (loop, gather, Triton, prefill loop, grouped_mm) matches the reference for k ∈ {1, 2, 4, 8}.
- The fused Triton router selects the same experts as `torch.topk`.

## F2. Single-layer kernel latency (real layer-15 weights, BF16, batch 1)

`benchmarks/kernel_latency.py`, 8 rotating layer copies, 50 repeats, CUDA-graph replay.
Std < 1% everywhere (see JSON). Router: random-init linear router fused with top-k in Triton,
included in every sparse time. Files: `kernel_latency_9070xt.json`, `kernel_latency_r9700.json`.

### Decode (T = 1), RX 9070 XT

| Path | µs/layer | GB/s achieved | vs best dense |
|---|---|---|---|
| dense, torch `F.linear` (hipBLASLt) | 680 | 444 | 0.76x |
| dense, Triton GEMV (E=1) | 527 | 573 | 0.98x |
| **dense-equivalent, Triton E=4 k=4 (best dense)** | **516** | **585** | **1.00x** |
| E=8 k=8 (all experts) | 565 | 535 | 0.91x |
| E=4 k=3 | 398 | 570 | 1.30x (ideal 1.33x) |
| E=8 k=6 | 433 | 523 | 1.19x (ideal 1.33x) |
| E=4 k=2 | 279 | 541 | 1.85x (ideal 2.0x) |
| E=8 k=4 | 301 | 502 | 1.71x (ideal 2.0x) |
| E=16 k=8 | 279 | 542 | 1.85x (ideal 2.0x) |
| E=8 k=2 | 157 | 482 | 3.29x (ideal 4.0x) |
| E=16 k=4 | 146 | 518 | 3.53x (ideal 4.0x) |

The R9700 is within 1-2% on every row (same gfx1201 die, same memory bandwidth class).

**Observations**
- At batch 1 the sparse FFN layer gets 82-98% of the ideal bytes-saved speedup. Kernel quality
  isn't the obstacle for decode.
- The fixed cost per layer is ~6 µs for the fused router, plus lower efficiency on small slabs.
  A torch router (`F.linear` + `topk` + cast) costs 28-33 µs, which would erase ~20% of the top-2/8 gain.
- Naive paths are far worse. A host-sync loop gets 271-358 GB/s. Gathering weights with `w[idx]`
  copies them first, getting 170-190 GB/s and running **slower than dense at k=8**.
- **Cache artefact**: timing one layer copy shows top-2/8 at 157 µs instead of 189 µs (an extra +20%),
  because the 64 MB Infinity Cache holds most of a 75 MB expert pair. Benchmarks must rotate layers.

### Prefill (T = 512, 2048), torch `_grouped_mm` (best available), RX 9070 XT

| Config | T=512 µs | vs dense | T=2048 µs | vs dense |
|---|---|---|---|---|
| dense (hipBLASLt, ~106 TFLOP/s) | 1,466 | 1.00x | 5,962 | 1.00x |
| E=8 k=8 (same FLOPs as dense) | 4,427 | 0.33x | 16,412 | 0.36x |
| E=8 k=4 | 2,695 | 0.54x | 8,733 | 0.68x |
| E=8 k=2 | 2,135 | 0.69x | 4,584 | 1.30x |
| E=16 k=4 | 2,596 | 0.56x | 7,682 | 0.78x |

**Prefill is an implementation bottleneck.** At equal FLOPs (k = E), the grouped path is 2.7-3x
slower than dense. Token gather/scatter, `index_add`, and ROCm `_grouped_mm` on short ragged groups
make up the overhead. Only top-2/8 at T=2048 beats dense. That calls for a proper fused grouped GEMM
(e.g. Triton), or for llama.cpp's `mul_mat_id`, which should be measured separately.

## F0. Tooling hazard: expandable_segments corrupts tensors (ROCm)

With `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True`, torch 2.14.1+rocm7.2 changes tensors that
are never written, after unrelated large frees plus `torch.cuda.empty_cache()`
(`scripts/repro_expandable_segments.py` reproduces it in ~20 lines on the 9070 XT). I set this flag
in an early `scripts/env.sh`. It corrupted the first oracle run: E=8/16 results looked
partition-independent. Now removed, and `import dense_to_moe` refuses to run with it. Cached
activations were re-collected without it and are bit-identical (64/64 layer files). Collection
never calls `empty_cache`. Kernel timings don't depend on weight values. All oracle results below
come from clean runs.

## F3. Gate 1: oracle bound on real activations — FAILS for MoE without training

Data: 12,288 calibration tokens per layer and 4,096 held-out validation tokens (disjoint by
document hash). Six domains: prose, math, chat instructions, C++, Python, JSON. Partitions are fit
on calibration and scored on validation. "Oracle" selection sees the true expert outputs, so no
learned router can beat it. Files: `oracle_analysis.json` (32 layers), `oracle_e2e.json`,
`oracle_granularity.json`.

### Per-layer FFN relative error (mean of 32 layers, best oracle = exhaustive or greedy)

| E/k (kept) | contiguous | random | kmeans gate W | kmeans co-activation | kmeans contribution |
|---|---|---|---|---|---|
| 4/3 (75%) | 0.402 | 0.402 | 0.336 | 0.314 | 0.315 |
| 8/6 (75%) | 0.382 | 0.382 | 0.315 | 0.299 | **0.300** |
| 8/4 (50%) | 0.575 | 0.575 | 0.493 | 0.464 | **0.462** |
| 16/8 (50%) | 0.548 | 0.548 | 0.466 | 0.445 | 0.444 |
| 8/2 (25%) | 0.754 | 0.754 | 0.686 | 0.637 | 0.631 |
| 16/4 (25%) | 0.726 | 0.726 | 0.650 | 0.614 | 0.609 |
| **neuron-level oracle** | 75%: **0.031** | 50%: **0.111** | 25%: **0.264** | | |

- Activation-informed partitions help (contribution / co-activation k-means beats contiguous by
  ~20%), but nowhere near enough. Contiguous and random are indistinguishable.
- **Selection barely matters.** At 8/4, oracle 0.462, static (one fixed subset = pruning) 0.511,
  random 0.689. Most of the oracle's gain is static: at 8/4 it picks one expert for nearly every
  token (max load 1.95x uniform, against a ceiling of 2.0).
- **Sum-to-1 gating (llama.cpp `qwen35moe` semantics) is much worse** than unweighted sum. At
  8/6: 0.785 vs 0.300. This confirms the research doc's concern.
- Layer sensitivity: middle layers (3-17) are hardest (~0.52-0.56 at 8/4). Layers 0-2 and
  26-31 are easier; layer 31 is at 0.13.
- SwiGLU contributions are spread out: the top 25% of neurons per token carry 64% of |contribution|,
  the top 50% carry 87%.
- **Granularity doesn't rescue it** (layers 4/15/26, norm oracle, kmeans contribution). At 50%
  kept, E=8: 0.50 / 0.50 / 0.33 -> E=256 (48-neuron experts): 0.44 / 0.43 / 0.28, against
  neuron-level 0.11-0.12. Important neurons are token-specific and don't form stable groups.

### End-to-end: every FFN replaced, 12 held-out sequences x 1024 tokens (12,276 predictions)

| Variant (all 32 layers) | FFN kept | KL(dense‖variant) | PPL (dense 4.111) | top-1 agree |
|---|---|---|---|---|
| oracle 8/6 | 75% | 0.142 | 4.591 | 0.874 |
| oracle 4/3 | 75% | 0.178 | 4.721 | 0.852 |
| oracle 8/4 | 50% | 0.459 | 6.042 | 0.763 |
| oracle 16/8 | 50% | 0.362 | 5.593 | 0.793 |
| oracle 16/4 | 25% | 1.296 | 13.64 | 0.611 |
| oracle 8/2 | 25% | 1.668 | 19.45 | 0.568 |
| static 8/6 (pruning) | 75% | 0.395 | 5.724 | 0.784 |
| static 8/4 (pruning) | 50% | 1.212 | 12.59 | 0.638 |
| neuron oracle | 75% | 0.0014 | 4.106 | 0.987 |
| neuron oracle | 50% | 0.0129 | 4.133 | 0.964 |
| neuron oracle | 25% | 0.0784 | 4.343 | 0.908 |

**Reference point (not measured on this model):** in `~/code/local-llm-benchmarks`, Qwen3.8-27B
KLD vs BF16 is 0.018 at IQ4_XS and 0.002 at Q6_K. Weight quantization to ~4 bits roughly halves
decode bytes for the *whole* model at ~1/8 the KL of oracle 8/6. Oracle 8/6 cuts only FFN bytes by
25%, about a 1.18x model-level ceiling. **It has to be re-measured on Qwen3.5-9B before being
quoted as a comparison.**

### Verdict on Gate 1

- **Training-free dense-to-MoE fails on Qwen3.5-9B**, even with a perfect router. The mildest useful
  config (8/6, ~1.18x model-level ceiling) costs KL 0.14 and +12% perplexity.
- The configs that would give real speed (8/2, 16/4: ~1.8x ceiling) are 3-5x worse in perplexity.
- A learned router can only do worse than these numbers.
- The loss is caused by block structure, not by sparsity itself. Per-token neuron selection at the
  same 50% budget is 35x better in KL (0.013 vs 0.459). Recovering MoE quality would need training
  that reshapes the FFN into block-sparse form. The literature puts that at 10B-200B tokens
  (DSMoE, LLaMA-MoE), which this workstation can't do in reasonable time.
- **Caveat on the neuron oracle:** it ranks neurons by their true activation h = silu(W_g x)·(W_u x).
  Computing h reads all of gate/up, so with exact selection only `down_proj` (1/3 of FFN bytes)
  can be skipped. Getting more needs predicting active neurons *before* gate/up (Deja Vu-style
  predictors), or TEAL-style input thresholding, which has its own, different error profile.

## F4. The quantization bar, and how sparse FFN variants compare to it (2026-10-23)

All GGUFs were built here from the same HF snapshot (`convert_hf_to_gguf.py` → BF16 → `llama-quantize`,
llama.cpp b11434). Everything below Q8_0 uses an imatrix computed on our **calib** split only.
```bash
PYTHONPATH=~/llama.cpp/gguf-py .venv/bin/python ~/llama.cpp/convert_hf_to_gguf.py <snapshot> \
    --outtype bf16 --outfile /mnt/fast/models/Qwen3.5-9B-BF16.gguf
HIP_VISIBLE_DEVICES=1 llama-imatrix -m .../Qwen3.5-9B-BF16.gguf -f cache/corpus/calib.txt -c 512 \
    -ngl 99 -o cache/gguf/imatrix-calib.gguf                      # 295 chunks, 5.7 min
llama-quantize [--imatrix cache/gguf/imatrix-calib.gguf] .../Qwen3.5-9B-BF16.gguf .../Qwen3.5-9B-$Q.gguf $Q 16
```
KLD follows llama.cpp's protocol, which is also the convention in `~/code/local-llm-benchmarks`:
`-c 512`, 100 chunks, the last 255 tokens of each chunk scored (25,500 predictions), against
llama.cpp BF16 logits. **val** is our hash-disjoint val split (6 domains, 9 × 1024 tokens
each); **wiki** is wikitext-2 test.

`scripts/sparse_kld_vs_gguf.py` scores the PyTorch variants against **the same base file**: same
tokens, windows and compressed base log-probs, and llama.cpp's KL formula. It is one table, not
two experiments. PyTorch BF16 dense against llama.cpp BF16 gives the implementation noise floor.

### Quality (val split; wiki in `experiments/results/gguf/summary.json`)

| Variant | Bytes read / token vs BF16 | Mean KLD | p99 KLD | same-top | PPL (base 3.725) |
|---|---|---|---|---|---|
| torch BF16 dense (noise floor) | 100% | 0.0004 | 0.002 | 0.987* | 3.726 |
| Q8_0 | 53% | 0.0016 | 0.008 | 0.988 | 3.727 |
| Q6_K | 41% | 0.0028 | 0.023 | 0.981 | 3.728 |
| Q5_K_M | 36% | 0.0151 | 0.165 | 0.959 | 3.742 |
| IQ4_XS | 29% | 0.0184 | 0.182 | 0.953 | 3.787 |
| Q4_K_M | 31% | 0.0228 | 0.234 | 0.949 | 3.767 |
| Q3_K_M | 26% | 0.0581 | 0.582 | 0.915 | 3.897 |
| neuron oracle 75% (BF16) | ~92% † | 0.0013 | 0.009 | 0.985 | 3.731 |
| neuron oracle 50% (BF16) | ~85% † | 0.0103 | 0.099 | 0.963 | 3.748 |
| neuron oracle 25% (BF16) | ~77% † | 0.0703 | 0.676 | 0.907 | 3.914 |
| oracle MoE 8/6 (BF16) | ~87% | 0.1170 | 1.240 | 0.881 | 4.079 |
| oracle MoE 4/3 (BF16) | ~87% | 0.1484 | 1.560 | 0.865 | 4.206 |
| oracle MoE 16/8 (BF16) | ~73% | 0.2951 | 2.714 | 0.813 | 4.846 |
| oracle MoE 8/4 (BF16) | ~73% | 0.3755 | 3.262 | 0.786 | 5.228 |

\* Same-top has a floor of about 98.7% even for identical-precision engines: near-tied top tokens,
plus the 16-bit compression of the base log-probs. Read it relative to that floor.
† Exact selection only skips `down_proj` columns (1/3 of FFN bytes). The byte column assumes the
whole FFN shrinks, which needs a predictor, so it is optimistic.

**The oracle MoE configs are 6-20x worse in KLD than IQ4_XS while saving fewer bytes, and they
are upper bounds.** Oracle 8/6 is worse than Q3_K_M. No training-free MoE config is on the
quality/bytes frontier. Wikitext-2 gives the same ordering, with everything about 1.3-1.7x higher
(oracle 8/6 0.187 vs IQ4_XS 0.025, neuron 75% 0.0016 vs Q8_0 0.0014). Full table:
`experiments/results/gguf/summary.md`.

### Speed (llama-bench, `-fa 1`, 5 reps; 700-token probe for MTP)

| Quant | GiB | tg128 9070 XT | pp2048 9070 XT | + MTP tg (accept) 9070 XT |
|---|---|---|---|---|
| Q8_0 | 9.10 | 57.5 | 4397 | **115.8** (79%) |
| Q6_K | 7.03 | 70.3 | 2374 | **117.4** (70%) |
| Q5_K_M | 6.18 | 77.0 | 3546 | — |
| Q4_K_M | 5.37 | 84.0 | 3577 | **141.9** (80%) |
| IQ4_XS | 4.95 | 89.6 | 4435 | **148.0** (75%) |
| Q3_K_M | 4.40 | 88.9 | 3667 | — |

The R9700 runs 2-3% faster on every quant (IQ4_XS 92.1, Q8_0 59.4 tok/s); BF16 there gets 34.7 tok/s
(`bench_r9700.md`). MTP is the in-file `blk.32.nextn` head,
`--spec-type draft-mtp`. With temperature 0, speculative decoding verifies every draft, so
**MTP is lossless and doubles decode** (Q8_0: 57.5 → 115.8). Q6_K prefill is 45% slower than Q8_0
on ROCm, which is a kernel artifact.

### What sparse FFN could add on top of IQ4_XS (measured proxy)

To get a speed bound without writing a GGML kernel, I re-quantized only the FFN tensors of layers
0-31 to lower bit widths, keeping everything else at IQ4_XS, then measured decode
(`bench_ffn_proxy_9070xt.md`). Fewer FFN bytes stands in for skipping FFN bytes. Quality is
irrelevant here.

| FFN bytes kept (vs IQ4_XS FFN) | File GiB | tg128 9070 XT | Speedup |
|---|---|---|---|
| 100% (IQ4_XS) | 4.95 | 89.6 | 1.00x |
| 62% (FFN at Q2_K) | 4.01 | 97.2 | 1.09x |
| 37% (FFN at IQ1_S) | 3.44 | 105.8 | 1.18x |

At this size about half of the 11.2 ms per token doesn't scale with weight bytes: launches, the
Gated DeltaNet recurrence, small ops and sampling. Removing 63% of FFN bytes (like a 8/3 MoE with
a free router) buys **1.18x**, against MTP's lossless **1.67x** on the same file.

### Verdict

- The bar is IQ4_XS + MTP: **148 tok/s at KLD 0.018**, or Q8_0 + MTP at 116 tok/s, KLD 0.0016,
  versus 57.5 tok/s for plain Q8_0.
- Training-free MoE is dominated on both axes: worse quality than Q3_K_M, and at most ~1.2x on top
  of quantization even with ideal kernels.
- Neuron-level sparsity at 75% kept is the only sparse variant within the quant noise (0.0013 ≈
  Q8_0), but the saving it can realize without a predictor is ~8% of bytes, a few percent of decode.
- Sparse FFN would also have to coexist with MTP: the verify step runs 2+ tokens per pass, and
  token-dependent sparsity loses part of its saving when the union of active experts or neurons
  across the batch is read.

## F5. Phase 3: predictive neuron sparsity, block granularity, MTP union (2026-10-23)

Full report: `docs/phase3_findings.md`. Raw data: `experiments/results/phase3/`.

- **Phase 1 numbers reproduce exactly** (dense 0.00040, neuron 75% 0.00133, 50% 0.01030 KLD).
- **Blocks destroy the per-neuron advantage**, even with a perfect choice. FFN rel. error at 50%
  kept, mean of 32 layers: B=1 0.111, B=8 0.325, B=16 0.376, B=64 0.453, B=1536 0.577. Full model:
  B=1 0.0104, B=8 0.115, B=16 0.168 KLD. Greedy reconstruction and k-means-clustered blocks improve
  this by only 8-16%. No hot blocks: 0.5-1% of blocks are chosen by >90% of tokens at 50%.
- **Training-free input sparsity (TEAL; WINA is identical here)** is the best deployable method:
  KLD 0.0011 / 0.0093 / 0.0316 / 0.091 at 90 / 75 / 62.5 / 50% of x and h kept. It beats the
  gate-only (CATS-like) predictor at every byte budget. The GGUF-quant-block-aligned variant
  (32-channel groups) costs KLD 0.40 at 75%.
- **MTP erases it.** The union of 4 consecutive tokens' masks (MTP verifies ~4 tokens per step)
  reads 89-100% of the FFN at every budget tested, 99-100% at the budgets with acceptable quality.
- **Speed ceilings** (llama.cpp decode minus skipped FFN bytes, ideal kernel, free mask): +4-12%
  single-token at comparable quality (e.g. TEAL 75% on Q6_K, 78.6 vs 70.3 tok/s, if KLD adds), and
  +0.0-0.3% on top of MTP. Even removing the whole FFN caps IQ4_XS at 118-141 tok/s, below IQ4_XS +
  MTP's 148.
- **Verdict:** gates G1 and G2 fail, G3 passes only on paper, MTP stretch fails. Stop investing in
  FFN sparsity for this model.

### F5a. Tooling hazard: hipBLASLt bmm returns garbage past batch 65535 (ROCm)
On torch 2.14.1+rocm7.2, `torch.bmm` (hipBLASLt path) silently returns wrong values for every
batch index >= 65536, on both GPUs. No error is raised. `torch.einsum("tnb,nbc,tnc->tn")` lowers to
such a bmm when t*n > 65535, and it produced wrong block scores in the first sweep attempt.
`TORCH_BLAS_PREFER_HIPBLASLT=0` (rocBLAS) is correct. Repro: `scripts/repro_bmm_batch_limit.py`.
Fixed in `sparsity/blocks.py` (batch = number of blocks), with a GPU regression test. All
Phase 1/2 batched matmuls have batch <= 20,000 and are unaffected.

## F6. MTP tuning on the R9700 (2026-10-23)

Full report: `docs/mtp_tuning.md`. 660 generations over six domains, 512 tokens each.

- Default MTP (draft 3), six-domain harmonic mean: BF16 34.3 -> 49.9, Q8_0 58.8 -> 104.8 (1.78x),
  Q6_K 70.9 -> 113.7, Q4_K_M 84.8 -> 124.2, IQ4_XS 91.0 -> 135.9 tok/s.
- Domain dominates: IQ4_XS + MTP ranges from 115 (prose, 49% acceptance) to 172 tok/s (JSON, 90%).
  The Phase 2 single-prompt 148 tok/s is the code prompt, not the average.
- Tuning barely helps. Draft 3 is best or within noise for Q8_0/Q6_K/IQ4_XS (draft 2 for Q4_K_M,
  +1.9%). Longer drafts lose (draft 8: -22% on IQ4_XS). `p_min` and `n_min` don't beat the default
  except on BF16 (+5%). Adding n-gram drafters changes nothing on these prompts.
- Temperature 0.7: 0-4% slower than greedy. `--spec-draft-sampling probabilistic` is 1-4% faster
  than greedy drafts there (one seed).
- MTP output is deterministic but not token-identical to plain decoding (batched-verify numerics).
  Quality is the quant's.
- Follow-up (docs/mtp_tuning.md):
  - On repetitive editing (returning a whole file with small changes), `draft-mtp,ngram-mod` gives
    5.0x over plain decoding (Q6_K 353, IQ4_XS 451 tok/s), vs ~2x for MTP alone.
  - MTP keeps ~1.5x at 28k tokens of context.
  - With 4 concurrent requests it gives 1.25x aggregate.
  - Probabilistic drafts are +2-3% at temperature 0.7 (3 seeds).
  - The 9070 XT matches the R9700 within 2%.

## F7. Offloading to system RAM: what to do on smaller GPUs (2026-10-23)

Full report: `docs/offload.md`. Simulated 4-16 GB budgets on the RX 9070 XT, DDR5-6000, Qwen3.5-9B
and Qwen3.8-27B.
- Each GiB of weights in RAM costs 15-20 ms per token (52-70 GB/s), ~10x a GiB in VRAM. Whole-layer
  offload is equal or 3-12% faster than FFN-only offload.
- Quantizing until the model fits beats offloading a better quant:
  - 9B on 6 GB: IQ4_XS on the GPU 136 tok/s vs Q6_K partly in RAM 48.
  - 27B on 16 GB: IQ4_XS 69 vs UD-Q6_K 18 (with MTP).
- MTP gains more when weights are in RAM: 1.7-2.5x at the same budget (lowering -ngl 2-3 layers
  for the draft context), vs 1.5-1.6x fully on the GPU.
- CPU-side activation sparsity (TEAL on the RAM-resident FFN rows) has a ceiling of +5-9% (90% of
  rows read) / +14-26% (75%) without MTP, and ~0 with MTP (4-token union). Not worth building.
- New 27B quants (requantized from Q8_0, imatrix from calib), KLD vs Q8_0 on wikitext-2:
  UD-Q6_K 0.0023, IQ4_XS-rq 0.0185, Q3_K_M-rq 0.054.

## F8. Faster 27B on one 32 GB card: DFlash2 drafter + RDNA4 MMVQ tuning (2026-10-24)

Full report: `docs/fast27b.md`. Qwen3.8-27B fully on the R9700, six domains x 512 tokens, t=0.
- Plain decoding is near the bandwidth limit (UD-Q6_K 24.4 tok/s, ~84% of peak). Gains come from
  more tokens per weight read.
- DFlash2 (block-diffusion drafter, 2 GB) with `--spec-draft-n-max 5` beats the in-file MTP head
  at every quant, by 4-28% at each one's best draft length.
- On RDNA4, llama.cpp's MMVQ kernel used 1 warp x 1 row per block for 2-8 token batches, so
  verifying 6 tokens on K-quants cost 1.5-1.7x one token (Q8_0 1.12x). 2 warps x 4 rows cuts that
  by 17-21% for K-quants and Q4_0, 10% IQ4_XS, 4% Q8_0 (`patches/`, test-backend-ops passes).
- Best per quant, tuned build (KLD vs Q8_0): Q8_0 DFlash2 n=7 61.9 (0), UD-Q6_K n=5 62.6
  (0.0023), Q5_K_M 64.5 (0.0066), IQ4_XS 81.9 (0.0185), Q4_0 85.0 (0.0297). Against UD-Q6_K + MTP
  n=3 on the stock build (51.2): +22% at the same quality.


## F9. DFlash beyond short greedy prompts, the 9B, offloading; the MMVQ patch elsewhere (2026-10-24)

Full report: `docs/dflash.md`. Closing summary of the project: `docs/conclusions.md`.
- **The MMVQ patch helps or is neutral everywhere measured.**
  - Verify batches of 6-8 tokens are 14-23% faster on K-quants (9B, 27B Q3_K_M, Gemma 4 31B) on
    both the R9700 and the RX 9070 XT.
  - MoE models (Qwen3.6-35B-A3B, gpt-oss-20b): 0-5%. Batch 1: +-2%.
  - test-backend-ops passes on both cards.
  - On upstream master b11719 (`docs/upstream_mmvq.md`):
    - End to end, the 27B UD-Q6_K goes from 57.1 to 67.5 tok/s with DFlash (+18%) and from 52.3
      to 56.2 with MTP (+7%).
    - Nine more quant types (IQ1_M, IQ2_*, IQ3_*, Q2_K, Q3_K, Q5_K, IQ4_NL; `--pure` 9B) are
      10-23% faster at 6 columns, including the "complex vec_dot" types.
    - Perplexity is identical. The one failing MUL_MAT test (f16, n=2.1M) also fails on stock
      master.
- **The 9B has a DFlash drafter** (z-lab/Qwen3.5-9B-DFlash, 1.3B parameters, GGUF Q8_0 1.38 GB).
  It beats MTP by 12-29%:
  - Q8_0 + DFlash n=7: 133.8 tok/s (MTP 104.5).
  - IQ4_XS + DFlash n=5: 164.5 (MTP 141.1).
  - Same on both cards.
- **Where DFlash's lead over MTP holds:**
  - Sampling at temperature 0.7 and 1.0 (default top-k/top-p/min-p): +14-18%.
  - Long context (4k-28k): +3-6%.
  - 4 concurrent requests: +3-6%.
  - Editing with `draft-dflash,ngram-mod`: 5.4-5.7x plain, +2-7% over `draft-mtp,ngram-mod`.
- `--spec-draft-sampling probabilistic` has no effect on DFlash: only the simple and MTP drafters
  read it.
- **Partly offloaded (simulated 4-16 GB): MTP beats DFlash almost everywhere.**
  - The drafter costs 9-20 GPU layers, or 2-9 with `-ngld 0` (~0.4-1.4 GB of VRAM still used).
  - 27B IQ4_XS at 16 GB: MTP 70.6 vs DFlash at best 46.8.
  - Exception: the 27B mostly in RAM (IQ4_XS at 8/12 GB, UD-Q6_K at 8 GB), where DFlash n=7 with
    the drafter in RAM is +8-28%.


## F10. Decode at context depth; the MMVQ patch on b12164 (2026-11-11)

Full report: `docs/depth.md`. Qwen3.8-27B UD-Q6_K fully on the R9700, llama.cpp b12164
(4b77dee05), prompts of 2K-120K tokens of C++ source, two tasks x 256 tokens, t=0.
- **The MMVQ patch still applies and helps on b12164.** Upstream's rework (#30517) made stock
  faster (UD-Q6_K 6-token batch 66.4 -> 56.7 ms); the patch takes it to 48.8 (-14%), 8 tokens
  70.8 -> 54.3 (-23%). Q3_K_M on the RX 9070 XT: -19% at 6. 1 token, pp512, tg128 within 2%.
  With the patch a 6-token batch costs 1.18x one token on UD-Q6_K, 1.06x on Q8_0.
- **At depth the loss is attention time, not acceptance.** MTP keeps 2.9-3.4 tokens per target
  evaluation from 2K to 120K, while the evaluation goes from 60 to 107 ms (q8_0 KV).
- **q8_0 KV is slow to attend over on RDNA4.** Per token at 120K it adds 27.7 ms, 4.2x one read
  of the cache at 640 GB/s (6.6 ms). f16 KV adds 12.5 ms, at its ideal (12.3).
- **f16 KV instead of q8_0:** plain 14.3 -> 18.7 tok/s at 120K (+31%), MTP 29.1 -> 35.5 (+22%),
  36.9 with the patch. Costs 3.3 GiB at 131,072 context; no gain in an empty context.
- A verify step pays for depth 1.7-2.3x what one token does (f16: 28.8 vs 12.5 ms at 120K).
- Prefill falls from ~860 to ~485 tok/s between 2K and 120K, the same for both KV types.


## F11. RDNA4 attention kernel for q8_0 KV (2026-11-11)

Full report: `docs/depth.md` sections 6-7. Patch: `patches/llama.cpp-rdna4-fattn-q8-tile.patch`
(b12164).
- Cause of F10's slow q8_0 KV: 1-2 token batches used the vector kernel, which scans each K/V
  head once per query head (6x on the 27B); 3-8 token batches converted the layer's whole K/V to
  f16 on every call.
- The patch makes the tile kernel dequantize q8_0 while loading tiles (head size 256, 1-8 tokens).
  One layer at 122,624 rows, R9700: 1 token 2073 -> 944 us (f16: 809), 4 tokens 3061 -> 2064.
  Same on the RX 9070 XT. `test-backend-ops -o FLASH_ATTN_EXT` 4072/4072 on both cards.
- 27B UD-Q6_K, q8_0 KV, 120K: plain 14.3 -> 17.8 tok/s (+24%), MTP 30.0 -> 34.1 (+14%; +17% over
  fully stock). No change in VRAM or at 2K. q8_0 is now within 5-9% of f16 KV.
- Still open: in the tile kernel a 4-token batch costs 2.0x one token at depth, for f16 too.
- Verify-batch cost at depth (section 7): the tile kernel is compute-bound (~7.5 TFLOP/s) at 4+
  tokens. Narrower blocks and the WMMA kernel are slower at 1-6 tokens; doubling the tile kernel's
  parallel blocks gives -9% (4 tokens) to -23% (2 tokens) per layer but only -4% per MTP step at
  120K, so it was not added to the patch.


## F12. Patched build on the two-card daily preset: same gains, no quality change (2026-11-11)

Full report: `docs/depth.md` section 8. Data: `experiments/results/adopt/`.
- 27B UD-Q6_K split over both cards, q8_0 KV, stock -> MMVQ + attention patches: plain at 120K
  13.8 -> 17.1 tok/s (+24%); MTP 28.5 -> 32.7 at 120K (+15%), 55.0 -> 57.7 at 2K (+5%). VRAM
  unchanged. f16 KV on stock: 34.9 at 120K for 2.8 GiB more.
- Code-quality suite (50 checks) on the preset: temperature 0 gives 44 (stock) and 41 (patched),
  one fixed answer per task each. Over 12 seeds at the preset sampler: 37.3 +- 4.7 and
  38.0 +- 3.3. No measurable difference; the suite's seed spread is 3-5 points.
- One attention call against the CPU reference (NMSE): q8_0 stock 2.3e-6, q8_0 patched 5.5e-6,
  f16 K/V 1.3e-5 on both builds.

## F13. Attention patch extended to q4_0 KV and head sizes 64 / 128 (2026-11-11)

Full report: `docs/depth.md` section 9. Same patch file as F11.
- One layer at 122,624 rows, R9700, stock -> patched: head 256 q4_0 1 token 4355 -> 964 us,
  2 tokens 9162 -> 1785; head 128 q8_0 1 token 915 -> 453, 4 tokens 3048 -> 1322; head 64 q8_0
  4 tokens 2621 -> 362. RX 9070 XT the same within 6%. 4232/4232 attention tests on both cards.
- 27B with q4_0 KV at 120K: plain 9.1 -> 17.7 tok/s (+94%), MTP 30.0 -> 33.3 (+11%). q4_0 KV now
  runs as fast as q8_0 KV.
- Not covered: end-to-end runs at head sizes 64 / 128 (no such model on disk), the quality cost
  of q4_0 KV, f16 decode at head sizes 64 / 128 (slower than the patched quantized path).

## F14. Lenient draft acceptance: +10-17% for 1-6% non-top tokens (2026-11-11)

Full report: `docs/lenient.md`. Patch: `patches/llama.cpp-spec-lenient.patch` (opt-in by
environment variable).
- Rule: keep a draft token the target did not pick if its target probability is at least r times
  the top token's. 27B UD-Q6_K, MTP draft 3, six domains.
- r=0.3, temperature 0: 54.0 -> 59.6 tok/s (+10%); prose +15%, instructions +18%, math and JSON
  +2-3%. r=0.1 is no faster. Temperature 1.0 (one seed): 49.4 -> 57.9 (+17%); lossless
  probabilistic draft sampling gives 53.2.
- Half of all rejected drafts have under a tenth of the top token's probability, which caps what
  any near-tie rule can recover.
- Code-quality suite on the daily preset, 12 seeds: 39.1 +- 4.3 against 38.0 +- 3.3 exact;
  temperature 0: 40 against 41. No loss measurable; the suite resolves about 3 points.
- Not lossless and only tested on code quality, so it is not suggested for daily use.

## F15. Verify batches at the cost of one token at depth: +32% with MTP at 120K (2026-11-11)

Full report: `docs/depth.md` section 10. Patch: `patches/llama.cpp-rdna4-fattn-q8-tile.patch`.
- The matrix-core attention kernel read each K/V head three times for the 27B (6 Q heads per K/V
  head, grouped in twos) and ran too few blocks on RDNA4. One 8-wide group, twice the blocks, and
  direct q8_0 / q4_0 loading fix it. Rule: RDNA4, head size 256, more than 4 Q heads per K/V
  head, 1-32 tokens.
- One layer at 122,624 rows, q8_0, R9700: 4 tokens 2055 -> 546 us, 1 token 945 -> 561; f16
  4 tokens 1606 -> 851. No measured shape slower (4K-120K rows, 1-32 tokens, both cards).
- 27B UD-Q6_K, MTP, q8_0 KV at 120K: 34.0 -> 44.8 tok/s on the R9700 (92.6 -> 68.5 ms per verify
  step), 32.8 -> 44.0 on both cards; stock is 29.1 / 28.5. Plain decoding +13-15%.
- q8_0 KV is now faster than f16 KV (68.5 against 72.8 ms per step at 120K).
- Tests 4295/4295 on both cards. Code-quality suite on the daily preset, 12 seeds:
  36.2 +- 3.5 against 38.0 +- 3.3 before and 37.3 +- 4.7 stock; temperature 0: 42 (stock 44).
  No difference shown within the suite's ~3-point resolution.

## F16. MTP drafter with a vocabulary shortlist: drafted token 3.13 -> 1.56 ms, output unchanged (2026-11-12)

Full report: `docs/shortlist.md`. Patch: `patches/llama.cpp-mtp-draft-shortlist.patch`.
- Step split, 27B UD-Q6_K, MTP draft 3, 2K context, R9700, patched build: target one token
  40.9 ms, 4-token verify batch +4.4, three drafts 9.4, drafter catch-up 1.0, rest 1.7; 57.4 ms.
- A drafted token costs 3.13 ms at every draft position: the MTP block (335 MiB) plus the whole
  output layer (1,288 MiB, Q8_0) at the card's bandwidth. Sampling is 0.002 ms.
- With the drafter scoring 65,536 tokens (frequency-ranked from 9.5M tokens of local text) a
  drafted token costs 1.56 ms. 340 MiB more VRAM. The target's output layer is untouched.
- Six prompts, 512 tokens, temperature 0 (harmonic mean tok/s): draft 3 52.4 -> 56.3; draft 4
  53.9 -> 58.7; draft 8 with p-min 0.5 60.7 (+16% over today's default; math +36%, JSON +38%,
  prose +5%, instructions +6%).
- Output text identical on 6 of 6 prompts (draft 3 and draft 4); 2075 of 2086 accepted drafts
  kept. Offline coverage: 97.4% of accepted drafts at 65,536 tokens, 90.9% at 32,768.
- At 120K context (two tasks): draft 3 41.0 / 51.2 -> 43.6 / 53.8 tok/s; shortlist with draft 4
  44.7 / 58.1 (+9% / +13% over today's default). The saving per step is the same 4-5 ms.
- Not yet measured: the two-card daily preset. Single runs per cell.

## F17. Prior-work search: every method here existed before (2026-11-12)

Full list with links: `docs/prior_work.md`. Searched after the work was done.
- The RDNA4 attention fix (F15) and the MMVQ rows-per-block fix (F8) were shipped by the fork
  stew675/llama-cpp-rdna-boosts on 2026-09-26 and 2026-09-29, on the same model and cards.
- The drafter shortlist (F16) is FR-Spec / VocabTrim (2025) and llama.cpp PRs #31031 and #29143.
- Lenient acceptance (F14) is in the family of Medusa's typical acceptance and MARS.
- Training-free dense-to-MoE (F3) has CMoE, ExpertWeaver and MLPMoE.
- No measurement was found of training-free activation masks under an MTP verify batch (F5).
- The fork's numbers come from other machines and builds; it has not been run here.

## F18. The RDNA fork is faster than this repo's patches on this machine (2026-11-12)

Full tables: `docs/fork_grid.md`. Two-card preset shape (128K, q8_0 KV, MTP), 27B, two tasks,
256 tokens, one run per cell. Fork release v17-a691b2345-r265.

| Build | UD-Q6_K 2K | UD-Q6_K 120K | UD-Q4_K_XL v3.1 2K | UD-Q4_K_XL v3.1 120K |
|---|---:|---:|---:|---:|
| stock b12164 | 51.1 / 59.5 | 28.1 / 32.0 | 55.5 / 67.0 | 28.9 / 33.8 |
| this repo's patches, draft 3 | 53.5 / 62.0 | 40.3 / 50.1 | 57.3 / 70.2 | 50.7 / 54.1 |
| this repo's patches + shortlist, draft 4 | 59.2 / 75.6 | 43.6 / 56.6 | 69.4 / 85.1 | 52.4 / 58.9 |
| fork, draft 3 | 61.4 / 68.2 | 45.6 / 55.7 | 68.7 / 78.4 | 56.9 / 59.9 |
| fork, adaptive drafter | 62.4 / 81.2 | 41.7 / 51.9 | 74.4 / 92.3 | 51.0 / 54.2 |

- Decode tok/s, explain / code. Stock at the fork's base commit equals stock b12164.
- Same draft length: the fork's step is 10-12% shorter than this repo's build (62.7 against
  69.7 ms at 120K, 52.6 against 58.1 ms at 2K, UD-Q6_K).
- The fork's adaptive drafter wins at 2K and loses 7-10% to its fixed draft 3 at 120K.
- The fork's prefill to 120K is 12-23% slower than stock.
- Code quality on the fork, UD-Q4_K_XL v3.1, 12 seeds: 37.1 ± 4.0 of 50 against 38.4 ± 3.3 on
  stock.

## F19. `-sm tensor`: both cards on every layer, +43-78% on stock, 3x with the fork (2026-11-12)

Full tables: `docs/tensor_split.md`, fork settings in `docs/fork_grid.md`. Two cards, 128K,
q8_0 KV, MTP draft 3, decode tok/s explain / code.

| Build, split, file | 2K | 32K | 120K |
|---|---:|---:|---:|
| stock, layer, UD-Q6_K (today's preset) | 51.1 / 59.5 | | 28.1 / 32.0 |
| stock, tensor, UD-Q6_K | 73.8 / 87.1 | 63.9 / 71.7 | 44.9 / 53.5 |
| stock, tensor, UD-Q4_K_XL v3.1 | 83.4 / 95.8 | 71.7 / 78.5 | 51.3 / 57.7 |
| this repo's patches, tensor, UD-Q4_K_XL v3.1 | 82.5 / 97.6 | 80.5 / 89.9 | 75.7 / 77.3 |
| fork r265, tensor, UD-Q6_K | 87.4 / 108.5 | 84.1 / 97.5 | 73.1 / 90.4 |
| fork r265, tensor, UD-Q4_K_XL v3.1 | 93.0 / 123.7 | 100.1 / 111.0 | 90.9 / 99.0 |

- The mode is in stock llama.cpp (experimental). The integrated GPU has to be hidden
  (`HIP_VISIBLE_DEVICES=0,1`).
- Step at 2K on stock 53.5 -> 37.5 ms; the loss with depth remains on stock and is removed by
  either attention patch.
- Fork prefill with tensor is 22-24% faster than stock with layer.
- Code quality over 12 seeds: 39.2 ± 5.3 (stock tensor, UD-Q6_K), 35.8 ± 4.8 (stock tensor,
  UD-Q4_K_XL), 37.8 ± 4.7 (fork tensor, UD-Q4_K_XL), against 37.3 ± 4.7 for the preset.
- The drafter shortlist patch of F16 does not work under this split (2 of 2,012 drafts
  accepted).
- Fork settings under the layer split: `--spec-draft-mtp-vocab 98304` +5-13% at draft 3; draft
  3 is best at 120K; a larger `-ub` does not help prefill.

## F20. Per-request neuron subsets fail: even hindsight needs ~90% of the FFN (2026-12-09)

Full report: `docs/request_subsets.md`. Qwen3.5-9B BF16, val split, 108 chunks; subset chosen
per layer after a 256-token dense prefill, fixed for the 255 scored tokens; KLD against dense.

| FFN kept | from the prompt (GRIFFIN) | static (one subset) | hindsight (from the answer) |
|---:|---:|---:|---:|
| 50% | 0.525 | 0.726 | 0.161 |
| 75% | 0.172 | 0.279 | 0.053 |
| 87.5% | 0.074 | 0.120 | 0.020 |
| 93.75% | 0.033 | 0.060 | 0.009 |

- A fixed subset would survive speculative decoding (same for every token of a verify batch),
  but no prompt-chosen subset reaches IQ4_XS's 0.018 at any budget tested.
- Hindsight bounds any per-request router with this ranking, a tiny LLM included: ~10% of FFN
  bytes (~6% of decode bytes) at IQ4_XS's quality. Q8_0 -> IQ4_XS removes 46% for +0.017.
- Per-token neuron oracle re-run as anchor: 0.0109 at 50%, 0.0013 at 75% (F5: 0.0103 / 0.0013).


## F21. Chain-tuning Qwen3.8-27B's MTP head: no held-out gain for any kind of text (2026-12-09)

Full report: `docs/mtp_chaintune.md`. 3807 of the 27B's own answers (2.0M tokens, six kinds of
text), BF16 hidden states and top-20 targets from Modal; the GGUF's MTP block (425M params,
97.5% top-1 parity with llama.cpp) trained on chained draft steps 1-5; 236 held-out sequences.
Expected acceptance (P_target of the head's top token) at draft positions 1 and 5:

| Kind | Stock pos. 1 / 5 | Soft targets pos. 1 / 5 | Hard targets pos. 1 / 5 |
|---|---|---|---|
| chat | 0.747 / 0.533 | 0.741 / 0.529 | 0.743 / 0.527 |
| code | 0.917 / 0.809 | 0.915 / 0.788 | 0.913 / 0.782 |
| agent | 0.936 / 0.877 | 0.931 / 0.842 | 0.927 / 0.847 |
| all six | 0.788 / 0.602 | 0.783 / 0.594 | 0.784 / 0.592 |

- Every objective (soft, hard, tau 0.25) lowers held-out CE (position 5: 2.34 -> 1.90) without
  raising acceptance: the gain is calibration, and drafts are argmax.
- At lr 1e-4 the head gains 3-8 points on its own training sequences and loses 1-3 held-out:
  the pipeline learns, and what it learns from 2M tokens does not generalize.
- Qwen trains this head multi-step already (Qwen3-Next post). The Qwen4-35B-A3B chain-tune
  result does not carry over to this dense head.
- In llama.cpp (Q8_0, draft 5), the stock head keeps ~0.93 conditional acceptance on agent
  turns at every position but loses most of the chain on prose, instructions and C++ (at least
  3 accepted: .32-.36 at temperature 0).

## F22. Draft trees from the MTP head: more tokens per step, 0-5% faster on RDNA4 (2026-12-09)

Full report: `docs/mtp_tree.md`. Exact offline acceptance from the rank of the real token in the
stock head's distribution, 6 draft steps teacher-forced, 126,338 held-out answer positions (checked:
chain of 5 on agent text 4.14 accepted per step offline and in llama.cpp). Verify time from
`llama-bench -p N -d 2048`; step = verify(1 + nodes) + depth x 3.6 ms.

| Kind | Chain 5 accepted | Tree d5, 12 nodes accepted | Best chain tok/s | Best tree tok/s |
|---|---|---|---|---|
| chat | 2.15 | 2.54 | 43.2 | 44.7 |
| instruction | 2.26 | 2.70 | 44.7 | 46.4 |
| code | 3.70 | 4.03 | 66.9 | 66.9 |
| agent | 4.14 | 4.38 | 74.9 | 74.9 |

(tok/s: Q8_0 over both cards, stock llama.cpp, predicted.)

- Verify costs about the same up to 8 tokens, then steps up at 9, 17 and 33. A 12-node tree
  adds 12-14% tokens per step on free text and 10-12% verify time.
- Best tree vs best chain: +3-5% on chat and instructions, 0% on agent, code, math and JSON, on
  all four setups (Q8_0 two cards, UD-Q6_K_XL on the R9700; stock and the RDNA fork). Upper
  bound: no tree mask or per-node DeltaNet state included.
- Prior art: TreeFlash (ggml-org/llama.cpp PR 33583, draft) verifies trees on a hybrid
  Nemotron-H target with per-node recurrent snapshots, CPU and CUDA only.

## F23. Sparse attention at long context: exact top-k costs more than a q8_0 KV cache (2026-12-09)

Full report: `docs/sparse_attention.md`.

**Setup.** Qwen3.8-27B in BF16 on a Modal H200. The 16 full-attention layers keep B rows per
query, 16 sinks and the 64 most recent included; the 48 DeltaNet layers are unchanged. Dense
greedy answers are teacher-forced under each config. KLD is against fp32 full attention, the mean
of 5 natural questions per length (code, prose, agent). 60 RULER-style probes were run as well.

| Config | 32K | 64K | 120K |
|---|---|---|---|
| exact top-1,024, one set per layer | 0.0071 | 0.0120 | 0.0154 |
| exact top-4,096, one set per layer | 0.0015 | 0.0031 | 0.0052 |
| exact top-8,192, one set per layer | 0.0006 | 0.0014 | 0.0026 |
| exact top-4,096, one set per KV head | 0.0011 | 0.0023 | 0.0037 |
| Quest, 16-key pages, 4,096 | 0.0295 | 0.0687 | 0.0460 |
| StreamingLLM, 8,192 | 0.7334 | 0.8117 | 0.7186 |
| all keys, bf16 SDPA (floor) | 0.0003 | 0.0003 | 0.0003 |

(Yardsticks, measured in llama.cpp: q8_0 KV cache 0.0007, UD-Q6_K weights 0.0020. Measured in
this harness, q8_0 KV costs 0.0003: F24.)

- **Exact selection gets under the q8_0-KV bar only at about a quarter of the cache,** by
  llama.cpp's figure; by the same-protocol one (F24), at no budget tested.
  - At 120K, 4,096 keys (3.4%) cost 7x the bar (17x the same-protocol q8_0). No question is
    under it at 8,192 keys.
  - The budget needed for a given KLD grows almost in proportion to the context.
- **Needle probes are blind to it.** All 60 answers are identical under exact selection at every
  budget, 256 keys included.
- **Granularity.** One set per KV head is worth about 1.4x the budget of one set per layer, the
  form llama.cpp's CUDA/HIP sparse path takes. One set per query head reads 2.6-2.9x the rows.
- **Kind of text.** Prose costs 3-4x as much as code or agent text.
- **Quest is 9-12x worse than exact selection** at the same budget, and loses needles in code.
  StreamingLLM fails.
- **Per layer, at 120K with one layer at top-512:** each layer alone costs 0.0007-0.0025, and the
  costs add (sum 0.0233, all at once 0.0252). The diffuse early layers are the least sensitive,
  so budgeting by attention concentration is backwards here.
- **Speed bound on the patched build** (MTP, q8_0 KV, R9700):
  - At most +14% at 120K with a free selector, about +6% with exact scoring, which reads all of
    K.
  - At most +3% at 32K.
- **Verdict: not worth building for this model.**

## F24. Estimating the dropped attention tail: 3-4x better than top-k alone, still 3x a q8_0 cache; q4_0 with the top rows exact matches q8_0 (2026-12-09)

Full report: `docs/sparse_attention.md`, run 2 (sections 7-12).

**Setup.** As F23, with the same 75 questions and dense answers. Exact top-B rows, one set per KV
head, plus an estimate of the dropped rows: page sums of the dropped keys and values (pages of
16), samples, or q4_0 copies of K and V. q8_0 and q4_0 KV caches were measured in the same
harness.

| Config, KLD against full attention | Bytes read at 120K, share of f16 | 32K | 64K | 120K |
|---|---:|---:|---:|---:|
| q8_0 KV, every row | 53% | 0.00031 | 0.00030 | 0.00030 |
| q4_0 KV, every row | 28% | 0.00281 | 0.00267 | 0.00242 |
| exact top-4,096, rest dropped | 3% + selector | 0.00113 | 0.00234 | 0.00379 |
| + exact page weights (diagnostic) | 55% | 0.00038 | 0.00055 | 0.00088 |
| + mean-key tail | 10% + selector | 0.00047 | 0.00091 | 0.00128 |
| + 1,024 uniform samples | 4% + selector | 0.00029 | 0.00040 | 0.00050 |
| q4_0-ranked top-4,096 + page tail | 21% | 0.00036 | 0.00056 | 0.00089 |
| q4_0-ranked top-1,024 exact, rest q4_0 | 29% | 0.00031 | 0.00033 | 0.00030 |

- **q8_0 KV costs 0.0003 in this harness,** the same as bf16 attention against fp32, and 2.5x
  below the llama.cpp wikitext figure F23 used. Exact top-4,096 at 120K costs 12.6x it per KV head
  and 17x per layer, not 7x. No exact budget tested gets under it.
- **Page summaries cut exact top-k's KLD 2.7-3.7x** and leave 120K at 3-4x q8_0, with every 120K
  question above it.
  - The page-mean values are the limit: exact page weights still give 2.9x.
  - The mean key gets a third to a half of the tail mass; a per-channel variance term fixes the
    mass but barely the KLD.
  - A Gaussian model of a page's scores overshoots the mass by 10^6-10^9.
- **Sampling gets closer:** 1,024 uniform samples give 1.7x; sampling by the true weight, which
  no real sampler has, gives 1.1x.
- **A q4_0 copy of K selects as well as exact scores** (the same KLD within 1%). Whole 16-key
  pages chosen by their mean keys are 4x worse than exact top-k with no tail.
- **q4_0 for every row except the top 1,024 per KV head, read exactly, matches q8_0** at every
  length and kind, from 55% of q8_0's bytes.
  - It needs the full-precision cache in memory as well: 2.4x q8_0's memory.
  - The speed it can buy is a q4_0 cache's: at most about 6% at 120K on the patched build.
- **The probes stay blind,** and dropping the tail makes later layers' attention more diffuse.
- **Verdict: sparse attention stays closed for this model.** The one scheme at q8_0 quality is a
  precision trick with a small prize. Cost: about $2.20 of Modal credit.
