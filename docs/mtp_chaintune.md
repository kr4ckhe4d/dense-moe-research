# Chain-tuning a dense model's MTP head: no gain on Qwen3.8-27B (2026-12-09)

**Bottom line: fail, and the reason is likely general for this model line.** Fine-tuning
Qwen3.8-27B's MTP head on chained draft steps (each step reads the head's own previous output, as
in llama.cpp's `draft-mtp`) did not raise held-out draft acceptance for any kind of text or any
draft position. Every run lowered it by 0.1-3 points, with soft targets, hard targets and
sharpened targets alike. The head can fit the sequences it is trained on (+8 points at draft
position 5), so the pipeline learns. What it learns from 2M tokens of the model's own answers
does not carry to new answers. Qwen says it already trains this head multi-step, "maintaining
consistency between training and inference". The chain-tune that helped Qwen4-35B-A3B's head
does not carry over to this one.

The question was research, not a speed-up for one workload: does the cheap chain-tune recipe,
shown on an MoE model's head, also lift a dense model's head, and for which kinds of text?

Scripts: `scripts/modal_mtp_gen.py`, `scripts/modal_mtp_hidden.py`, `scripts/modal_mtp_train.py`,
`scripts/modal_mtp_subset.py`, `scripts/mtp_local_train.py`, `scripts/mtp_gguf_io.py`,
`scripts/mtp_parity.py`, `scripts/mtp_prompts.py`; port and trainer in `src/dense_to_moe/mtp/`;
`tools/mtp_dump.cpp` (llama.cpp side). Raw: `experiments/results/mtp_chaintune/held_out.json`,
logs in `experiments/logs/mtp/`. Acceptance in llama.cpp: `benchmarks/replay_acceptance.py`,
`benchmarks/chat_acceptance.py`, results in `experiments/results/replay/`.

Prior work: [qwen4-mtp-chaintune](https://github.com/zengjiajun0623/qwen4-mtp-chaintune)
(Apache-2.0; model `zjj1993/Qwen4-35B-A3B-MTP-ChainTuned`) chain-tuned Qwen4-35B-A3B's head the
same way. The attention pattern for chained steps and the `mtp_dump` tool are adapted from it.
FastMTP's per-step weight beta^(j-1) is used for the loss. Qwen's
[Qwen3-Next post](https://www.alibabacloud.com/blog/qwen3-next-towards-ultimate-training-%26-inference-efficiency_602580)
states the multi-step MTP training.

## How the stock head does, per kind of text, in llama.cpp

Qwen3.8-27B Q8_0, two cards, `--spec-type draft-mtp --spec-draft-n-max 5`, `/metrics` before and
after each run. "At least j" is the share of verify steps that accepted j or more drafts;
"conditional" is acceptance at position j given position j-1 was accepted.

| Text | Temp | At least 1..5 | Conditional 1..5 |
|---|---|---|---|
| Agent turns (12 replayed sessions, 169 requests) | 0 | .94 .88 .82 .77 .73 | .94 .93 .94 .93 .94 |
| Agent turns | 1 | .86 .75 .67 .61 .56 | .86 .87 .90 .90 .92 |
| JSON | 0 | .96 .93 .88 .81 .80 | .96 .97 .95 .92 .99 |
| Python | 0 | .91 .79 .66 .56 .47 | .91 .88 .84 .84 .85 |
| Math | 0 | .95 .88 .77 .65 .57 | .95 .92 .88 .84 .87 |
| C++ | 0 | .79 .50 .36 .25 .19 | .79 .64 .72 .68 .78 |
| Prose | 0 | .81 .54 .34 .21 .15 | .81 .66 .63 .61 .71 |
| Instruction | 0 | .81 .53 .32 .22 .11 | .81 .66 .59 .70 .50 |
| Prose | 1 | .72 .43 .22 .12 .07 | .72 .60 .52 .51 .57 |

Agent turns at temperature 0 average 5.18 tokens per verify step with a draft of 5. Prose and
instructions lose most of the chain after position 2. That decay is the headroom a chain-tune
would target, so the domains where it could matter are free text, not agent work or code.

## Method

1. **Prompts** (`scripts/mtp_prompts.py`): 4000 prompts in six kinds: chat 1200, instruction 800,
   code 800, math 400, JSON 200, agent 600 (agent contexts from recorded sessions of tasks not
   used in the replay above). 25% at temperature 0, the rest at 1.
2. **Answers** (Modal H200, vLLM 0.34, BF16 `Qwen/Qwen3.8-27B` rev `37561816e66b`): 3807 kept
   (prompts over 8192 tokens dropped), up to 1536 new tokens, 2.0M generated tokens in 13 min.
3. **Target data** (Modal, transformers): for every position of prompt + answer, the target's
   final hidden state after the output norm (what llama.cpp's MTP reads) and its top-20
   next-token distribution. 4.1M positions, 42 GB, 16 min. BF16 hidden states against the local
   Q8_0 ones on the same text: cosine 0.998, top-1 token agreement 97-99%.
4. **Head** (`src/dense_to_moe/mtp/qwen35_mtp.py`): a PyTorch port of llama.cpp's qwen35 MTP block
   (`graph_mtp`), weights read from the GGUF (blk.64, 425M parameters). Against llama.cpp's own
   MTP output on the same text: top-1 agreement 97.5%, llama.cpp's top token always in the port's
   top 5. The block's full context matters: with only a 500-token window, agreement falls to 87%.
   The trained weights write back into a copy of the GGUF in place (`scripts/mtp_gguf_io.py`).
   Re-quantizing the untrained head reproduces all 15 tensors byte for byte.
5. **Training** (`src/dense_to_moe/mtp/train.py`): per sequence, step 1 over the whole sequence;
   steps 2-5 over the answer, step j reading step j-1's output and attending the step-1 context
   plus its own chain. Loss on answer tokens only, step j weighted 0.6^(j-1). fp32 AdamW master
   weights, bf16 forward, 8 sequences per optimizer step, cosine schedule, grad clip 1.
   Held-out: the 236 sequences with id % 16 == 0.
6. **Metric**: expected acceptance at each draft position, P_target(head's top token), with the
   true answer as the prefix. llama.cpp drafts the head's argmax and keeps it if the target
   samples the same token, so this is the acceptance rate the server would see.

## Results

Held-out expected acceptance at draft positions 1..5, before and after training (Modal, all
3571 training sequences):

| Kind | Stock | Soft targets, step 150 | Hard targets, step 100 |
|---|---|---|---|
| chat | .747 .658 .601 .561 .533 | .741 .649 .591 .554 .529 | .743 .650 .593 .554 .527 |
| instruction | .760 .689 .640 .601 .575 | .754 .678 .625 .586 .563 | .755 .679 .624 .586 .561 |
| json | .840 .785 .753 .720 .692 | .839 .781 .746 .713 .685 | .838 .782 .750 .712 .686 |
| code | .917 .885 .855 .830 .809 | .915 .876 .841 .813 .788 | .913 .872 .837 .807 .782 |
| math | .933 .900 .870 .846 .825 | .933 .899 .865 .843 .822 | .932 .899 .866 .840 .821 |
| agent | .936 .917 .903 .890 .877 | .931 .904 .879 .861 .842 | .927 .902 .879 .860 .847 |
| all | .788 .714 .664 .629 .602 | .783 .705 .653 .619 .594 | .784 .706 .654 .618 .592 |

Soft targets: soft CE against the target's top-20 at temperature 1, lr 3e-5, 2 epochs planned
(stopped at step 150 of 892). Hard targets: CE on the target's top token, lr 3e-5, 1 epoch
(stopped at step 100 of 446). Both were stopped once held-out acceptance had fallen on every row.

Local diagnosis on a subset (360 training sequences, 80 held-out, `scripts/mtp_local_train.py`),
held-out acceptance at positions 1 and 5, and soft CE at position 5:

| Run | Step 0 | Step 15 | Step 45 | CE pos. 5, step 0 -> 45 |
|---|---|---|---|---|
| soft, lr 3e-5 | .782 / .598 | .781 / .589 | .781 / .598 | 2.34 -> 1.90 |
| hard, lr 3e-5 | .782 / .598 | .782 / .591 | .781 / .597 | 2.34 -> 1.93 |
| sharpened (tau 0.25), lr 3e-5 | .782 / .598 | .782 / .591 | .781 / .598 | 2.34 -> 1.92 |
| hard, lr 1e-4, 2 epochs (step 90) | .782 / .598 | | .771 / .565 | 2.34 -> 2.32 |

Same run (hard, lr 1e-4), 80 of its own training sequences: stock .822 .761 .717 .686 .660,
trained .853 .826 .798 .770 .740.

## Why it fails

- **The loss falls, acceptance does not move.** Held-out CE at position 5 drops by a fifth in
  45 steps with every target, while acceptance stays within a point of the start. The cheap
  gain is calibration: the stock head is overconfident on deep chained steps, and training
  spreads its probability. A draft is the head's argmax, which calibration does not change.
- **What is left to learn does not generalize from this much data.** At a higher learning rate
  the head gains 3-8 points on the sequences it trains on and loses 1-3 on held-out ones. With
  each sequence seen once (the full Modal runs) it loses too: the updates move a well-tuned head
  in directions 2M tokens cannot pin down.
- **The head is likely already chain-trained.** Qwen trains the MTP path of the Qwen3-Next
  line multi-step, for consistency with inference. The Qwen4-35B-A3B result came from a head
  where that recipe found real headroom. On this head the stock chain decay (.788 -> .602
  averaged over kinds) is what one MTP layer reading its own output can do.
- Agent text loses the most (-3 points at position 5). Its answers are short (137 tokens on
  average), so they are a small share of the training tokens, and their contexts are long.

## What was not tested

- Far more data: Qwen's own training is many orders of magnitude larger than 2M tokens. The
  trainer runs ~1000 positions/s on an H200 (8.4 s per step of 8 sequences), about $1.4 per
  million positions per epoch, so a 100M-token run (~$140 plus generation) is beyond free credit.
- Constrained updates: training only the chained steps with a KL penalty toward the stock head,
  LoRA, or freezing everything but the norms. Given that every run moved down from step 0,
  these could at best hold the stock numbers.
- The trained heads were not exported into llama.cpp. None beat the stock head offline, and the
  offline metric is the acceptance llama.cpp measures, so no server run was needed.

## Cost

Modal: $8.03 of the $30 monthly credit: answers (13 min on an H200), hidden states (16 min),
two stopped training runs (~35 min), and smoke tests and failed image builds. Local: R9700 for parity, diagnosis and the llama.cpp
measurements. The 42 GB target data stays on the `mtp-chaintune` Modal volume.
