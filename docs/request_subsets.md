# Per-request FFN neuron subsets: one subset per prompt, fixed for the answer (2026-12-09)

**Bottom line: fail.** Choosing one FFN neuron subset per request from the prompt (GRIFFIN's
method) needs 94% of neurons kept to come within 2x of IQ4_XS's quality (KLD 0.033 against
0.018), and saves under 4% of decode bytes there. Even a subset chosen from the answer itself
(hindsight, the bound for any per-request router, a tiny LLM included) needs ~90% kept to reach
IQ4_XS's KLD. Quantization buys far more bytes for the same quality. This was roadmap candidate 2
and the training-free half of the "tiny router" idea; it closes both.

Script: `scripts/request_subsets.py`. Raw: `experiments/results/request_subsets/val.json`, log
`experiments/logs/request_subsets/val.log`. Prior work:
[GRIFFIN](https://arxiv.org/abs/2404.01365) (Dong, Chen, Chi, 2024) is this method;
[Read-ME](https://arxiv.org/abs/2410.19123) (NeurIPS 2024) is the trained, router-decoupled
version.

## Why this was the one sparse form left to test

Per-token sparsity fails with speculative decoding: a verify batch of ~4 tokens reads the union
of their masks, which covers 89-100% of the FFN (F5). A subset fixed for the whole answer is the
same for every token in the batch, so whatever bytes it saves would survive MTP / DFlash. The
only question was quality.

## Method

- **Model:** Qwen3.5-9B BF16 (revision `c202236`), PyTorch, R9700. All 32 FFNs.
- **Text:** the val split (`scripts/export_corpus.py` settings: 1024-token sequences, 9 per domain,
  seed 7), cut into 108 chunks of 512 tokens, 18 per domain. The val split was rebuilt; its
  code domains come from today's llama.cpp and CPython sources, so it is not byte-identical to
  the October file.
- **Prompt and answer:** in each chunk, positions 0-255 are the prompt, run dense (prefill). The
  255 scored positions (256-510) are the answer, run with the subset. They attend to each other
  as in decoding.
- **Reference:** this script's own dense logits, not the llama.cpp BF16 file (deleted since
  October). The per-token neuron oracle is re-run as an anchor: 0.0109 at 50% and 0.0013 at 75%,
  against 0.0103 / 0.0013 in F5. The two setups agree, so the IQ4_XS bar (0.018) carries over.
- **Subset:** per layer, the top fraction of neurons by a score over a set of positions S,
  with h = act(gate x) * up x:

| Method | Score | S |
|---|---|---|
| griffin | ‖h[S,i] / ‖h_t‖‖₂, GRIFFIN's statistic as published | prompt |
| griffin_wd | same, h_i scaled by ‖W_down[:,i]‖ | prompt |
| mean_contrib | mean \|h_ti\| · ‖W_down[:,i]‖ | prompt |
| tail64 | griffin_wd | last 64 prompt tokens |
| hindsight | griffin_wd | the answer itself (uses the future) |
| static | griffin_wd | 16 calib sequences: one subset for every request |

Zeroed neurons add exactly 0, so the masked FFN equals one built from only the kept rows and
columns (`tests/test_e2e_wrapper.py::test_subset_matches_sliced_ffn_after_prefill`).

## Results

KLD against dense, 108 chunks (27,540 scored tokens). Standard errors are 0.0002-0.007.

| FFN kept | griffin | griffin_wd | mean_contrib | tail64 | static | **hindsight** | per-token oracle |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 50% | 0.525 | 0.532 | 0.577 | 0.619 | 0.726 | **0.161** | 0.0109 |
| 62.5% | 0.320 | 0.323 | 0.342 | 0.375 | 0.473 | **0.096** | |
| 75% | 0.172 | 0.175 | 0.186 | 0.203 | 0.279 | **0.053** | 0.0013 |
| 87.5% | 0.074 | 0.076 | 0.081 | 0.090 | 0.120 | **0.020** | |
| 93.75% | 0.033 | 0.034 | 0.037 | 0.045 | 0.060 | **0.009** | |

Bar: IQ4_XS, KLD 0.018. Same-top agreement for griffin: 76% at 50% kept, 94% at 93.75%.

By domain, griffin (KLD):

| FFN kept | code_cpp | code_python | instruction | math | prose | structured |
|---:|---:|---:|---:|---:|---:|---:|
| 75% | 0.102 | 0.123 | 0.292 | 0.084 | 0.180 | 0.253 |
| 93.75% | 0.019 | 0.025 | 0.055 | 0.018 | 0.031 | 0.049 |

- **No prompt-chosen subset passes at any budget tested.** The best, GRIFFIN's own statistic, is
  at 0.033 with 94% kept. Weighting by W_down, averaging magnitudes or using only the end of the
  prompt are all slightly worse.
- **The prompt does carry information:** griffin beats one static subset at every budget (0.172
  against 0.279 at 75%). Its subsets share 74-96% of neurons with the hindsight subset.
- **The ceiling is low even with perfect knowledge of the answer.** Hindsight reaches the bar
  between 87.5% and 93.75% kept. A router that predicted the answer's neurons perfectly, a tiny
  LLM or anything else, saves ~10% of FFN bytes at IQ4_XS's quality. On the 9B the FFN is ~61%
  of decode bytes, so that is ~6% of a decode step, before the 0.018 of the quant itself is added
  on top.
- **For comparison, quantization:** Q8_0 -> IQ4_XS removes 46% of the bytes (9.10 -> 4.95 GiB) for KLD +0.017.
  Hindsight at 87.5% removes ~8% of decode bytes for 0.020.
- **Worst domains:** instruction and structured, where packed short documents change topic
  inside a chunk, so the prompt says least about the answer. Math and code are best. A real chat
  turn (short question, long answer) would be closer to the bad end.
- GRIFFIN reports "little to no degradation" at 50% on task accuracy (Llama 2, Gemma, Mistral).
  By KLD on Qwen3.5-9B, 50% is 30x the IQ4_XS bar. Task accuracy can hide a large distribution
  shift. The models also differ.

## What this rules out

- **Training-free per-request routing on this model.** The hindsight column bounds any router
  that picks neurons per request with this ranking, including a tiny LLM reading the prompt. A
  better ranking than hindsight's (an exact subset optimum) was not computed. It would have to
  close a 10x gap at 50% kept to matter.
- **Healing request-level masks with training** (the remote-compute follow-up) would start from
  KLD 0.16-0.5 at 50% kept. That is the regime where DSMoE needed 10B tokens. Not recommended.

## Reproduce

```bash
source scripts/env.sh
HF_HUB_CACHE=$PWD/cache/hf .venv/bin/hf download Qwen/Qwen3.5-9B --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a
HF_HUB_CACHE=$PWD/cache/hf .venv/bin/python scripts/request_subsets.py --keeps 0.5,0.625,0.75,0.875,0.9375
```

About 1 h 47 min on the R9700 (61 s per chunk for 32 variants; PyTorch's reference kernels for
the linear-attention layers, no flash-linear-attention).
