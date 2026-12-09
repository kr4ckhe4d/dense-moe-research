"""Per-request FFN neuron subsets (GRIFFIN-style): pick one neuron subset per layer from the
prompt's prefill activations, keep it fixed for the whole answer.

A fixed subset is the same for every token of an MTP / DFlash verify batch, so unlike per-token
masks (Phase 3: the union of 4 tokens covers 89-100% of the FFN) its bytes saved survive
speculative decoding. The question here is quality only.

Protocol: val split sequences (scripts/export_corpus.py settings: 1024 tokens, 9 per domain,
seed 7), concatenated and cut into 512-token chunks as llama-perplexity does. In each chunk the
first 256 tokens are the "prompt" (run dense, as prefill would be) and the scored 255 positions
(256..510) the "answer", run with the subset. KLD is against this script's own dense logits
(torch vs llama.cpp BF16 differ by 0.0004, F3), so the per-token neuron oracle rows are re-run as
anchors for the earlier numbers (0.00133 at 75%, 0.0103 at 50%, vs llama.cpp BF16).

Selection statistics, per layer, over a set of token positions S (h = act(gate x) * up x):
  griffin       || h[S, i] / ||h_t|| ||_2           (GRIFFIN's flocking statistic, as published)
  griffin_wd    same with h_i scaled by ||W_down[:, i]|| (contribution to the FFN output)
  mean_contrib  mean_t |h_ti| * ||W_down[:, i]||
with S = the prompt (0..255), or for
  tail64        griffin_wd over the last 64 prompt tokens only
  hindsight     griffin_wd over the answer positions themselves: uses the future, so it bounds
                any per-request router (a tiny LLM included) that ranks neurons this way
  static        griffin_wd over calib-split sequences: one subset for every request

source scripts/env.sh && .venv/bin/python scripts/request_subsets.py
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from dense_to_moe.calibration.data import build_sequences, load_documents
from dense_to_moe.evaluation.e2e import Mode, set_mode, wrap_model
from dense_to_moe.utils.env import environment

log = logging.getLogger(__name__)
REPO, REV = "Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
N_CTX, FIRST = 512, 256
METHODS = ["griffin", "griffin_wd", "mean_contrib", "tail64", "hindsight", "static"]


def stat(h: torch.Tensor, wd_norm: torch.Tensor, kind: str) -> torch.Tensor:
    """h: [T, I] -> per-neuron score [I] (fp32)."""
    h = h.float()
    if kind == "mean_contrib":
        return (h.abs() * wd_norm).mean(0)
    if kind == "griffin_wd":
        h = h * wd_norm
    z = h / h.norm(dim=1, keepdim=True).clamp_min(1e-12)
    return z.norm(dim=0)


def top_mask(score: torch.Tensor, keep: float) -> torch.Tensor:
    n = int(round(keep * score.numel()))
    m = torch.zeros_like(score, dtype=torch.bool)
    m[score.topk(n).indices] = True
    return m


@torch.no_grad()
def kld(ref_logits: torch.Tensor, logits: torch.Tensor, targets: torch.Tensor) -> dict:
    lp_r = F.log_softmax(ref_logits.float(), -1)
    lp = F.log_softmax(logits.float(), -1)
    kl = (lp_r.exp() * (lp_r - lp)).sum(-1)
    nll = -lp.gather(1, targets.view(-1, 1)).squeeze(1)
    return {"n": kl.numel(), "kl_sum": kl.sum().item(), "kl2_sum": kl.pow(2).sum().item(),
            "nll_sum": nll.sum().item(),
            "same_top": (lp.argmax(-1) == lp_r.argmax(-1)).sum().item(), "kl": kl.cpu()}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--chunks", type=int, default=108, help="108 = all, 18 per domain")
    ap.add_argument("--keeps", default="0.5,0.625,0.75,0.875")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--anchors", default="0.5,0.75", help="per-token neuron oracle keeps")
    ap.add_argument("--static-seqs", type=int, default=16, help="calib sequences for `static`")
    ap.add_argument("--out", default="experiments/results/request_subsets/val.json")
    args = ap.parse_args()
    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    keeps = [float(k) for k in args.keeps.split(",")]
    methods = args.methods.split(",")
    anchors = [float(k) for k in args.anchors.split(",") if k]

    tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
    docs = load_documents(tok)
    val = build_sequences(tok, docs, "val", 1024, 9, 7)
    ids = [t for _, ids in val for t in ids]
    dom = [d for d, ids in val for _ in ids]
    n_chunk = min(args.chunks, len(ids) // N_CTX)
    log.info("val: %d sequences, %d chunks", len(val), n_chunk)

    model = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.bfloat16,
                                                 device_map=args.device).eval()
    wrappers = wrap_model(model)
    wd_norm = [w.mlp.down_proj.weight.float().norm(dim=0) for w in wrappers]

    static: list[torch.Tensor] = []
    if "static" in methods:
        calib = build_sequences(tok, docs, "calib", 1024, 4, 0)[: args.static_seqs]
        acc = [torch.zeros_like(n) for n in wd_norm]
        for w in wrappers:
            w.capture = True
        with torch.no_grad():
            for _, s in calib:
                model(torch.tensor([s], device=dev), use_cache=False)
                for i, w in enumerate(wrappers):
                    acc[i] += stat(w.captured, wd_norm[i], "griffin_wd").pow(2)
        static = [a.sqrt() for a in acc]  # pooled over all calib tokens, as one long prompt
        log.info("static subsets from %d calib sequences", len(calib))

    variants = [("neuron", k) for k in anchors] + [(m, k) for m in methods for k in keeps]
    totals = {f"{m}@{k}": {"n": 0, "kl_sum": 0.0, "kl2_sum": 0.0, "nll_sum": 0.0,
                           "same_top": 0, "kl": [], "by_domain": {}} for m, k in variants}
    overlap = {f"{m}@{k}": [] for m, k in variants if m not in ("neuron", "hindsight")}
    t0 = time.time()
    with torch.no_grad():
        for c in range(n_chunk):
            x = torch.tensor([ids[c * N_CTX:(c + 1) * N_CTX]], device=dev)
            targets = x[0, FIRST + 1:]
            d = dom[c * N_CTX + FIRST]
            for w in wrappers:
                w.capture = True
            set_mode(wrappers, Mode())
            ref = model(x, use_cache=False).logits[0, FIRST:N_CTX - 1]
            hs = [w.captured for w in wrappers]
            for w in wrappers:
                w.capture = False
                w.captured = None
                w.subset_from = FIRST
            scores = {}
            for m in methods:
                if m == "static":
                    scores[m] = static
                elif m == "hindsight":
                    scores[m] = [stat(h[FIRST:], n, "griffin_wd") for h, n in zip(hs, wd_norm)]
                elif m == "tail64":
                    scores[m] = [stat(h[FIRST - 64:FIRST], n, "griffin_wd")
                                 for h, n in zip(hs, wd_norm)]
                else:
                    scores[m] = [stat(h[:FIRST], n, m) for h, n in zip(hs, wd_norm)]
            del hs
            for m, k in variants:
                key = f"{m}@{k}"
                if m == "neuron":
                    set_mode(wrappers, Mode("neuron", keep=k))
                else:
                    masks = [top_mask(s, k) for s in scores[m]]
                    for w, mk in zip(wrappers, masks):
                        w.subset = mk
                    set_mode(wrappers, Mode("subset"))
                    if key in overlap:  # agreement with the hindsight subset (same keep)
                        hind = [top_mask(s, k) for s in scores["hindsight"]] if "hindsight" in scores else None
                        if hind:
                            overlap[key].append(float(np.mean(
                                [(a & b).sum().item() / a.sum().item() for a, b in zip(masks, hind)])))
                logits = model(x, use_cache=False).logits[0, FIRST:N_CTX - 1]
                r = kld(ref, logits, targets)
                t = totals[key]
                for f in ("n", "kl_sum", "kl2_sum", "nll_sum", "same_top"):
                    t[f] += r[f]
                t["kl"].append(r["kl"])
                bd = t["by_domain"].setdefault(d, {"n": 0, "kl_sum": 0.0})
                bd["n"] += r["n"]
                bd["kl_sum"] += r["kl_sum"]
            set_mode(wrappers, Mode())
            el = time.time() - t0
            log.info("chunk %d/%d (%s)  %.0f s, eta %.0f min", c + 1, n_chunk, d, el,
                     el / (c + 1) * (n_chunk - c - 1) / 60)

    results = {}
    for key, t in totals.items():
        kl = torch.cat(t["kl"])
        mean = t["kl_sum"] / t["n"]
        sd = (t["kl2_sum"] / t["n"] - mean**2) ** 0.5
        r = {"mean_kld": mean, "kld_stderr": sd / (t["n"] - 1) ** 0.5,
             "kld_p99": kl.quantile(0.99).item(), "kld_median": kl.median().item(),
             "ppl": float(np.exp(t["nll_sum"] / t["n"])), "same_top": t["same_top"] / t["n"],
             "tokens": t["n"],
             "by_domain": {d: v["kl_sum"] / v["n"] for d, v in sorted(t["by_domain"].items())}}
        if overlap.get(key):
            r["overlap_with_hindsight"] = float(np.mean(overlap[key]))
        results[key] = r
        log.info("%-20s KLD %.5f ± %.5f  p99 %.4f  same-top %.4f%s", key, mean, r["kld_stderr"],
                 r["kld_p99"], r["same_top"],
                 f"  overlap {r['overlap_with_hindsight']:.3f}" if "overlap_with_hindsight" in r else "")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"env": environment(), "args": vars(args), "n_chunk": n_chunk,
                               "results": results}, indent=1))
    log.info("wrote %s", out)


if __name__ == "__main__":
    main()
