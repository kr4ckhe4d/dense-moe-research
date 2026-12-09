"""Check the PyTorch qwen35 MTP port against llama.cpp, and report expected acceptance per chained
draft step, on a tools/mtp_dump file.

Parity: the port's step-1 top token against llama.cpp's MTP top token at every position (the dump
records llama.cpp's MTP top-20 for the same target h).
Expected acceptance of step j = P_target(the step-j draft) on the recorded text, with the earlier
drafts taken as the true tokens (what greedy verification sees once they were accepted).

source scripts/env.sh && .venv/bin/python scripts/mtp_parity.py DUMP [--gguf ...] [--steps 5]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from dense_to_moe.mtp.qwen35_mtp import (BLK, MTP, SHARED, TRAINABLE, bf16_to_f32, chain_heads,
                                         load_gguf_tensors, read_dump)

GGUF = str(Path.home() / "llama.cpp/models/Qwen3.8-27B-Q8_0.gguf")


@torch.no_grad()
def evaluate(model: MTP, recs, steps: int, dev, start_frac: float = 0.0) -> dict:
    """Expected acceptance per step; positions before start_frac * n (e.g. the prompt) skipped."""
    acc = np.zeros(steps)
    cnt = np.zeros(steps)
    for start, toks, hraw, tid, tp, *_ in recs:
        n = len(toks)
        tok = torch.from_numpy(toks[1:].astype(np.int64)).to(dev)
        hb = bf16_to_f32(hraw[:-1]).to(dev)
        pos = torch.arange(start + 1, start + n, device=dev)
        ti = torch.from_numpy(tid[1:].astype(np.int64)).to(dev)
        tpp = torch.from_numpy(tp[1:].astype(np.float32)).to(dev)
        g0 = int(start_frac * n)
        for j, (h, off) in enumerate(chain_heads(model, tok, hb, pos, steps)):
            am = model.logits(h).argmax(-1, keepdim=True)
            p = ((ti[off:] == am).float() * tpp[off:]).sum(-1)
            p = p[max(0, g0 - off):]
            acc[j] += p.sum().item()
            cnt[j] += p.numel()
    return {"expected_accept": (acc / np.maximum(cnt, 1)).tolist(), "positions": cnt.tolist()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--gguf", default=GGUF)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    dev = torch.device(a.device)
    t0 = time.time()
    W = load_gguf_tensors(a.gguf, [BLK + n for n in TRAINABLE] + SHARED)
    model = MTP(W, torch.bfloat16).to(dev).eval()
    del W
    print(f"loaded in {time.time() - t0:.0f} s")
    recs = read_dump(a.dump)
    agree = agree5 = total = 0
    with torch.no_grad():
        for start, toks, hraw, tid, tp, mid, mp in recs:
            n = len(toks)
            tok = torch.from_numpy(toks[1:].astype(np.int64)).to(dev)
            hb = bf16_to_f32(hraw[:-1]).to(dev)
            h, _ = model(tok, hb, torch.arange(start + 1, start + n, device=dev))
            top = model.logits(h).float().topk(5, -1).indices.cpu().numpy()
            ref = mid[1:, 0]
            agree += int((top[:, 0] == ref).sum())
            agree5 += int((top == ref[:, None]).any(1).sum())
            total += len(ref)
    res = {"top1_agree_llamacpp": agree / total, "llamacpp_top1_in_port_top5": agree5 / total,
           "positions": total, **evaluate(model, recs, a.steps, dev)}
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
