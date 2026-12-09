# Draft trees from the MTP head: +12% tokens per step on free text, 0-5% faster (2026-12-09)

**Bottom line: no-go on these cards.** Drafting a tree from Qwen3.8-27B's MTP head instead of one
chain accepts 12-14% more tokens per verify step on chat and instructions with 12 nodes (23-25%
with 32), and 5-7% more on agent turns, code and math. Speed does not follow. On RDNA4 the 27B verifies up to 8 tokens for about
the price of 1, and every token past that costs more. The best tree for each kind of text is
predicted 0-5% faster than the best chain, before the tree mask and per-node DeltaNet state
are paid for. Agent, code, math and JSON text gain nothing.

This followed the chain-tune (F21): if the head cannot be trained to keep long chains on free
text, can it spend width on its second and third choices instead?

Scripts: `scripts/mtp_tree_estimate.py` (acceptance), `scripts/mtp_tree_speed.py` (speed model).
Raw: `experiments/results/mtp_tree/estimate.json`, `speed.json`; verify timings
`experiments/logs/mtp_tree/verify_*.json`. Data: the chain-tune subset (`docs/mtp_chaintune.md`).

Prior work: [TreeFlash](https://github.com/ggml-org/llama.cpp/pull/33583) (draft llama.cpp PR,
opened 2026-12-03) adds tree verification for a hybrid Nemotron-H target: attention masks sibling
branches, Mamba layers read each node's parent state and keep a snapshot per node. CPU and CUDA
only; Qwen3.8's DeltaNet layers would need the same treatment. The RDNA fork has no tree
drafting. Static optimal trees from rank statistics follow Sequoia and EAGLE-2.

## Method

- **Acceptance, offline and exact.** For every answer position s of the 236 held-out answers
  (126,338 positions), the stock head is run teacher-forced down the real answer for 6 draft
  steps, and R_j, the rank of the real token s+j in the head's distribution, is recorded. The
  real token is what the target produced: its argmax in the 25% of answers generated at
  temperature 0, a sample from it in the rest. A tree, as a prefix-closed set of rank paths,
  therefore accepts exactly the length of the longest prefix of (R_1, R_2, ...) it contains, for
  greedy and sampled verification alike. A branch's next head input is its token and its
  parent's output, which is what the teacher-forced chain computes on the real path.
- **Trees.** For a budget of N nodes and depth d, the optimal static tree is the N most frequent
  rank-path prefixes. Trees are chosen on the subset's 360 training answers, scored on held-out.
- **Check against llama.cpp.** Offline, the chain of 5 accepts 4.14 drafts per step on agent
  text; the live agent replay (`docs/mtp_chaintune.md`, Q8_0, draft 5, temperature 0) measured
  4.14.
- **Verify cost.** `llama-bench -p N -n 0 -d 2048 -fa 1`, N = 1-33, three runs: Q8_0 over both
  cards, and UD-Q6_K_XL on the R9700 alone
  (both builds). Stock is the `~/llama.cpp` checkout `eb30917a3`, the fork `eda296682`. `-sm tensor`
  is not available in this fork build, so that preset is not covered.
- **Speed model.** Step time = verify(1 + nodes) + depth x 3.6 ms. The 3.6 ms per MTP draft pass
  (batched over a tree level, overhead included) is from the replayed Q8_0 server run: 73.1 ms
  per step at draft 5 against a 55.1 ms 6-token verify.

## Acceptance

Accepted drafts per verify step (add 1 for tokens per step):

| Kind | Chain 5 | Tree d5, 12 nodes | Chain 6 | Tree d6, 16 nodes | Tree d6, 32 nodes |
|---|---|---|---|---|---|
| chat | 2.15 | 2.54 | 2.29 | 2.77 | 3.04 |
| instruction | 2.26 | 2.70 | 2.42 | 2.95 | 3.27 |
| json | 3.03 | 3.41 | 3.38 | 3.84 | 4.19 |
| code | 3.70 | 4.03 | 4.18 | 4.63 | 4.99 |
| math | 3.84 | 4.15 | 4.35 | 4.78 | 5.13 |
| agent | 4.14 | 4.38 | 4.79 | 5.11 | 5.37 |
| all | 2.52 | 2.90 | 2.74 | 3.20 | 3.51 |

The real token is in the head's top 2 at depth 1 for 87% of chat positions and 98-99% of agent,
code and math positions; its top 1 for 77% and 92-95%. The best 12-node tree at depth 5 is the
chain plus second choices near its root: `1, 11, 111, 1111, 11111, 2, 12, 21, 112, 121, 1112, 211`.

## Verify cost

ms per verify pass at 2K context:

| Tokens | 1 | 6 | 8 | 9 | 13 | 16 | 17 | 25 | 33 |
|---|---|---|---|---|---|---|---|---|---|
| Q8_0, two cards, stock | 54.0 | 55.1 | 56.4 | 60.5 | 61.8 | 62.9 | 65.9 | 68.8 | 76.4 |
| Q8_0, two cards, fork | 55.2 | 54.0 | 55.3 | 59.4 | 60.7 | 62.2 | 68.1 | 71.8 | 79.4 |
| UD-Q6_K_XL, R9700, stock | 51.8 | 50.1 | 51.1 | 54.2 | 55.6 | 56.5 | 70.3 | 73.3 | 89.6 |
| UD-Q6_K_XL, R9700, fork | 45.4 | 50.3 | 48.4 | 54.5 | 55.2 | 56.4 | 65.8 | 66.8 | 76.6 |

Flat to 8 tokens, then steps up at 9, 17 and 33 tokens. A 13-token verify costs 10-12% more than a
6-token one.

## Predicted speed

Best chain against best tree, each over depths 1-6 and sizes up to 32 nodes, tok/s:

| Kind | Q8_0 two cards, stock | Q8_0 two cards, fork | Q6_K_XL R9700, stock | Q6_K_XL R9700, fork |
|---|---|---|---|---|
| chat | 43.2 -> 44.7 (+3.4%) | 43.8 -> 45.4 (+3.6%) | 46.4 -> 48.3 (+4.2%) | 49.0 -> 50.4 (+2.8%) |
| instruction | 44.7 -> 46.4 (+3.8%) | 45.3 -> 47.0 (+3.7%) | 48.0 -> 50.4 (+5.2%) | 50.5 -> 52.1 (+3.1%) |
| json | 56.6 (0%) | 57.4 (0%) | 60.7 -> 61.1 (+0.7%) | 63.1 (0%) |
| code | 66.9 (0%) | 68.0 (0%) | 71.8 (0%) | 74.6 (0%) |
| math | 69.2 (0%) | 70.2 (0%) | 74.2 (0%) | 77.1 (0%) |
| agent | 74.9 (0%) | 76.0 (0%) | 80.3 (0%) | 83.4 (0%) |

The winning trees have 6-12 nodes: small enough to stay at or near 8 verify tokens. A 12-node
tree buys 12-14% more tokens per step on free text and pays 10-12% more verify time for it. For
agent text and code the best tree is the chain itself.

These are upper bounds: the verify timings use a causal batch, not a tree mask, and leave out
the cost of keeping a DeltaNet state per tree node.

## What would change the answer

- **A flatter verify curve.** The step at 9 tokens is likely a kernel switch (the multi-column
  MMVQ path covers up to 8 columns). If a 17-token verify cost what a 6-token one does, a 16-node
  tree would be ~14% faster than the chain on chat (49.2 against 43.2 tok/s on Q8_0, stock).
- **GPUs with more compute per byte.** Where verifying 16-32 tokens costs close to one token, the
  32-node trees' +23-25% tokens per step on chat and instructions would mostly turn into speed.
