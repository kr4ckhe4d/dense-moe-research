"""Summarize run 2 of the sparse-attention check: the tail estimates (runner.tail_configs).

Reads run 2's results.jsonl and run 1's (same prompts, same dense answers), prints the tables for
docs/sparse_attention.md and writes summary_tail.json next to run 2's results:
  natural   mean KLD against full attention per config and length over the natural questions
            (each question weighted equally), top-1 agreement, by kind, rows read per KV head,
            and the estimated / true tail mass (mean over the 16 attention layers)
  probes    share of probe answers unchanged (all teacher-forced argmaxes equal)
  run1      exact top-k alone from run 1 at every budget, for the comparison curves
  check     configs in both runs (exact top-k): run 1 against run 2, which must agree
  read      bytes each query reads per attention layer, as a share of an f16 cache, at each length,
            and which selector the config assumes (see read_frac)

    .venv/bin/python scripts/longctx_tail_analyze.py experiments/results/longctx_sparse/results_tail.jsonl \
        experiments/results/longctx_sparse/results.jsonl
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

KINDS = ["code", "prose", "agent"]
Q8, Q4 = 34 / 64, 18 / 64  # bytes per value of q8_0 and q4_0 (34 and 18 per 32 values) over f16's 2


def read_frac(name: str, n: int) -> tuple[float | None, str]:
    """Share of an f16 KV cache's bytes one query reads in one attention layer, and the selector the
    config needs. "free" means the selection is taken as given (exact top-k from the true scores), so
    its own cost is not counted; "diagnostic" configs use exact quantities no real scheme has."""
    parts = name.split("-")
    b = int(parts[2]) if len(parts) > 2 else 0
    m = int(parts[3]) if len(parts) > 3 else 0
    page = int("".join(ch for ch in parts[0] if ch.isdigit()) or 0)
    kind = parts[0].rstrip("0123456789")
    if kind == "mixq":  # q4_0 copies of K and V for the rows not kept (name mixq4-...)
        return Q4 + b / n, "q4_0 K"
    if name == "kvq8":
        return Q8, "none"
    if name == "kvq4":
        return Q4, "none"
    if kind == "oracle":
        return b / n, "free"
    if kind == "tailx":  # exact scores read all of K; V of the kept rows and V page sums
        return 0.5 + 0.5 * b / n + 0.5 / page, "exact scores"
    if kind == "tailc":  # K and V page sums
        return b / n + 1 / page, "free"
    if kind == "tailv":  # plus a per-channel K variance per page
        return b / n + 1.5 / page, "free"
    if kind == "tailg":
        return None, "diagnostic"
    if kind == "q4sel":  # a q4_0 copy of K scores every row
        return 0.5 * Q4 + b / n, "q4_0 K"
    if kind == "tailq":
        return 0.5 * Q4 + b / n + 0.5 / page, "q4_0 K"
    if kind == "sampu":
        return (b + m) / n, "free"
    if kind == "sampp":
        return (b + m) / n, "diagnostic"
    if kind == "pageo":
        return b / n + 1 / page, "diagnostic"
    if kind == "pagec":  # page mean keys choose the pages; K and V page sums
        return b / n + 1 / page, "page means"
    return None, "?"


def mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def load(path):
    return [r for r in (json.loads(line) for line in open(path)) if r.get("configs")]


def natural(rows, name, L):
    rs = [r for r in rows if r["qkind"] == "task" and r["target_len"] == L and name in r["configs"]]
    if not rs:
        return None
    lay = lambda r, k: mean(v.get(k) for v in r["configs"][name]["layers"].values())
    return {"kld": mean(r["configs"][name]["kld"] for r in rs), "top1": mean(r["configs"][name]["top1"] for r in rs),
            "n": len(rs), "rows": mean(lay(r, "rows") for r in rs), "tail_ratio": mean(lay(r, "tail_ratio") for r in rs),
            "by_kind": {k: mean(r["configs"][name]["kld"] for r in rs if r["kind"] == k) for k in KINDS}}


def main(path2: str, path1: str) -> None:
    r2, r1 = load(path2), load(path1)
    lengths = sorted({r["target_len"] for r in r2})
    names = list(dict.fromkeys(k for r in r2 for k in r["configs"]))
    out = {"lengths": lengths, "configs": names, "natural": {}, "probes": {}, "run1": {}, "check": {}, "read": {}}
    ctx = {}
    for r in r2:
        ctx.setdefault(r["target_len"], []).append(r["ctx_len"])
    for name in names:
        out["natural"][name] = {str(L): natural(r2, name, L) for L in lengths}
        prb = {}
        for L in lengths:
            rs = [r for r in r2 if r["qkind"] != "task" and r["target_len"] == L and name in r["configs"]]
            prb[str(L)] = mean(float(r["configs"][name]["identical"]) for r in rs)
        out["probes"][name] = prb
        out["read"][name] = {"selector": read_frac(name, 1)[1],
                             **{str(L): read_frac(name, float(np.mean(ctx[L])))[0] for L in lengths}}
    for name in dict.fromkeys(k for r in r1 for k in r["configs"]):
        if name.startswith("oracle-"):
            out["run1"][name] = {str(L): (natural(r1, name, L) or {}).get("kld") for L in lengths}
            if name in names:
                out["check"][name] = {str(L): [out["run1"][name][str(L)], out["natural"][name][str(L)]["kld"]]
                                      for L in lengths}

    print(f"## Run 2: tail estimates, mean KLD vs full attention (top-1), {len([r for r in r2 if r['qkind'] == 'task'])} "
          f"natural answers, {len([r for r in r2 if r['qkind'] != 'task'])} probes")
    print("| config | " + " | ".join(f"{L // 1000}K" for L in lengths)
          + " | bytes read at top length | selector | est/true tail | probes same |")
    print("|---|" + "---:|" * (len(lengths) + 1) + "---|---:|---:|")
    top = str(max(lengths))
    for name in names:
        d = out["natural"][name]
        cells = [f"{d[str(L)]['kld']:.5f} ({d[str(L)]['top1']:.3f})" if d[str(L)] else "" for L in lengths]
        t = d[top] or {}
        ratio = f"{t['tail_ratio']:.2f}" if t.get("tail_ratio") is not None else ""
        prb = " / ".join(f"{out['probes'][name][str(L)]:.2f}" for L in lengths if out["probes"][name][str(L)] is not None)
        rd = out["read"][name]
        frac = f"{rd[top]:.3f}" if rd[top] is not None else ""
        print(f"| {name} | " + " | ".join(cells) + f" | {frac} | {rd['selector']} | {ratio} | {prb} |")
    print(f"\n### By kind at {int(top) // 1000}K")
    print("| config | " + " | ".join(KINDS) + " |")
    print("|---|" + "---:|" * len(KINDS))
    for name in names:
        bk = (out["natural"][name][top] or {}).get("by_kind", {})
        print(f"| {name} | " + " | ".join(f"{bk[k]:.5f}" if bk.get(k) is not None else "" for k in KINDS) + " |")
    print("\n### Exact top-k in both runs (run 1 / run 2)")
    for name, d in out["check"].items():
        print(f"- {name}: " + ", ".join(f"{int(L) // 1000}K {a:.5f} / {b:.5f}" for L, (a, b) in d.items()
                                        if a is not None and b is not None))
    dst = Path(path2).with_name("summary_tail.json")
    dst.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {dst}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
