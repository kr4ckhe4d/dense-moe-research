"""How many more tokens per verify step would a draft tree from Qwen3.8-27B's MTP head accept than
the chain llama.cpp drafts today? Offline, per kind of text, from the chain-tune data
(cache/mtp/seqs_sub.bin, scripts/modal_mtp_subset.py).

For every answer position s (the last accepted token), the stock head is run teacher-forced down
the real answer for D steps (dense_to_moe.mtp.train.chain_forward), and R_j, the rank of the real
token s+j in the head's distribution at depth j, is recorded. The real token is what the target
produced: its argmax for temperature-0 answers, a sample from it for temperature-1 answers. So a
draft tree (a prefix-closed set of rank paths) accepts exactly as many tokens as the length of the
longest prefix of (R_1, R_2, ...) it contains, for both kinds of verification. The step-j head
input along a tree branch is that branch's token and its parent's output, which is what the
teacher-forced chain computes on the real path.

Trees are chosen on the subset's training sequences (top-N rank paths by frequency, the optimal
static tree of N nodes) and scored on the held-out ones (id % 16 == 0).

    source scripts/env.sh && .venv/bin/python scripts/mtp_tree_estimate.py
"""

from __future__ import annotations

import collections
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from dense_to_moe.mtp import train as T
from dense_to_moe.mtp.qwen35_mtp import MTP, SHARED, load_gguf_tensors

ROOT = Path(__file__).resolve().parent.parent
D = 6          # draft depth examined
RMAX = 4       # ranks above this never appear in a tree
SIZES = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32]


@torch.no_grad()
def ranks_for(model, mm, s: T.Seq, dev) -> np.ndarray:
    """[n_starts, D] rank of the real token at each depth (RMAX+1 = worse), starts = answer positions
    with D tokens of lookahead."""
    tok, hb, _, _ = T.load_seq(mm, s, dev)
    outs = T.chain_forward(model, tok, hb, s.n_prompt, D, ckpt=False)
    g = max(1, s.n_prompt - 1)
    starts = np.arange(g, s.n - D)
    if len(starts) == 0 or len(outs) < D:
        return np.zeros((0, D), np.int8)
    R = np.full((len(starts), D), RMAX + 1, np.int8)
    for j, (h, first) in enumerate(outs, 1):
        q = torch.as_tensor(starts + j - 1, device=dev)      # entry position at depth j
        rows = q - first
        for c in range(0, len(q), 1024):
            lg = model.logits(h[rows[c:c + 1024]]).float()
            tgt = tok[q[c:c + 1024] + 1]
            lt = lg.gather(1, tgt[:, None])
            r = (lg > lt).sum(-1) + 1
            R[c:c + 1024, j - 1] = r.clamp_max(RMAX + 1).cpu().numpy()
    return R


def path_counts(R: np.ndarray) -> collections.Counter:
    c = collections.Counter()
    for row in R:
        p = []
        for r in row:
            if r > RMAX:
                break
            p.append(int(r))
            c[tuple(p)] += 1
    return c


def best_tree(counts: collections.Counter, n: int, max_depth: int = D) -> list[tuple]:
    cand = sorted((k for k in counts if len(k) <= max_depth), key=lambda k: (-counts[k], len(k), k))
    tree, have = [], set()
    for k in cand:                      # keep it prefix-closed (ties can break the order)
        if k[:-1] and k[:-1] not in have:
            continue
        tree.append(k)
        have.add(k)
        if len(tree) == n:
            break
    return tree


def accepted(R: np.ndarray, tree: list[tuple]) -> float:
    tset, tot = set(tree), 0
    for row in R:
        p = ()
        for r in row:
            p = p + (int(r),)
            if p not in tset:
                break
            tot += 1
    return tot / max(1, len(R))


def main() -> None:
    dev = torch.device("cuda:1")
    torch.cuda.set_device(dev)
    mm = np.memmap(ROOT / "cache/mtp/seqs_sub.bin", dtype=np.uint8, mode="r")
    seqs = T.index_seqs(mm)
    temp = {json.loads(l)["id"]: json.loads(l)["temperature"] for l in open(ROOT / "cache/mtp/gen.jsonl")}
    init = load_file(ROOT / "cache/mtp/mtp_init.safetensors")
    W = dict(init)
    W.update(load_gguf_tensors(os.path.expanduser("~/llama.cpp/models/Qwen3.8-27B-Q8_0.gguf"), SHARED))
    model = MTP(W, torch.bfloat16).to(dev).eval()
    del W

    t0 = time.time()
    per = []  # (split, kind, temp, R)
    for i, s in enumerate(seqs):
        R = ranks_for(model, mm, s, dev)
        per.append(("held" if s.sid % 16 == 0 else "train", s.kind, temp[s.sid], R))
        if i % 100 == 0:
            print(f"{i}/{len(seqs)} {time.time() - t0:.0f}s", flush=True)

    def cat(split, kind=None, t=None):
        rs = [R for sp, k, tt, R in per if sp == split and (kind is None or k == kind) and (t is None or tt == t)]
        return np.concatenate(rs) if rs else np.zeros((0, D), np.int8)

    kinds = ["all"] + sorted({k for _, k, _, _ in per})
    out = {"depth": D, "rmax": RMAX, "starts_train": len(cat("train")), "starts_held": len(cat("held")),
           "groups": {}}
    for kind in kinds:
        for t in (None, 0.0, 1.0):
            k = None if kind == "all" else kind
            Rtr, Rh = cat("train", k, t), cat("held", k, t)
            if len(Rh) < 200:
                continue
            # trees chosen on all training starts of this kind (both temperatures): more data
            cnt = path_counts(cat("train", k))
            chain = {d: accepted(Rh, [(1,) * i for i in range(1, d + 1)]) for d in range(1, D + 1)}
            trees = {}
            for md in (3, 4, 5, 6):
                for n in SIZES:
                    tr = best_tree(cnt, n, md)
                    if len(tr) < n:
                        continue
                    trees[f"d{md}_n{n}"] = {"accepted": round(accepted(Rh, tr), 4),
                                            "depth": max(len(x) for x in tr), "nodes": len(tr)}
            rank1 = (Rh == 1).mean(0)
            topk = {kk: (Rh <= kk).mean(0).round(4).tolist() for kk in (1, 2, 3, 4)}
            name = f"{kind}|{'both' if t is None else f't{t:g}'}"
            out["groups"][name] = {"starts": len(Rh), "chain": {d: round(v, 4) for d, v in chain.items()},
                                   "trees": trees, "true_in_topk_by_depth": topk,
                                   "example_tree_d5_n12": [list(x) for x in best_tree(cnt, 12, 5)]}
            print(name, len(Rh), "chain", [round(chain[d], 2) for d in (3, 5)],
                  "tree d5 n12", trees.get("d5_n12", {}).get("accepted"), "rank<=2 at depth1",
                  round(topk[2][0], 3), flush=True)
    dst = ROOT / "experiments/results/mtp_tree/estimate.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1))
    print("->", dst, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
