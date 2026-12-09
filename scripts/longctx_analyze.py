"""Summarize the sparse-attention quality check (scripts/modal_longctx_sparse.py).

Reads results.jsonl (one line per question) and writes summary.json next to it, printing the
tables for docs/sparse_attention.md:
  natural  mean KLD and top-1 agreement per config and length, over the code, prose and agent
           questions (and per kind)
  probes   dense accuracy per probe type and length; per config, how often the answer would be
           identical to the dense one (all teacher-forced argmaxes equal)
  layers   at 120K, KLD with only one attention layer sparse (exact top-512 per query)
  profile  share of each attention layer's mass in its top-B keys (full attention)

    .venv/bin/python scripts/longctx_analyze.py experiments/results/longctx_sparse/results.jsonl
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

KINDS = ["code", "prose", "agent"]
PROBES = ["niah", "mv", "vt"]


def mean(xs):
    xs = list(xs)
    return float(np.mean(xs)) if xs else float("nan")


def main(path: str) -> None:
    rows = [json.loads(line) for line in open(path)]
    rows = [r for r in rows if r.get("configs")]
    lengths = sorted({r["target_len"] for r in rows})
    names = list(dict.fromkeys(k for r in rows for k in r["configs"] if not k.startswith("only")))
    nat = [r for r in rows if r["qkind"] == "task"]
    prb = [r for r in rows if r["qkind"] in PROBES]
    out = {"lengths": lengths, "configs": names, "n_natural": len(nat), "n_probes": len(prb)}

    # natural text
    out["natural"] = {}
    for name in names:
        d = {}
        for L in lengths:
            rs = [r for r in nat if r["target_len"] == L and name in r["configs"]]
            d[str(L)] = {"kld": mean(r["configs"][name]["kld"] for r in rs),
                         "top1": mean(r["configs"][name]["top1"] for r in rs),
                         "first_div": mean(r["configs"][name]["first_div"] for r in rs),
                         "n": len(rs),
                         "by_kind": {k: mean(r["configs"][name]["kld"] for r in rs if r["kind"] == k) for k in KINDS}}
        out["natural"][name] = d
    print(f"\n## Natural text: mean KLD vs full attention (top-1 agreement), {len(nat)} answers")
    print("| config | " + " | ".join(f"{L // 1000}K" for L in lengths) + " |")
    print("|---|" + "---:|" * len(lengths))
    for name in names:
        cells = [f"{out['natural'][name][str(L)]['kld']:.4f} ({out['natural'][name][str(L)]['top1']:.3f})"
                 for L in lengths]
        print(f"| {name} | " + " | ".join(cells) + " |")
    L = max(lengths)
    print(f"\n### By kind at {L // 1000}K (mean KLD)")
    print("| config | " + " | ".join(KINDS) + " |")
    print("|---|" + "---:|" * len(KINDS))
    for name in names:
        bk = out["natural"][name][str(L)]["by_kind"]
        print(f"| {name} | " + " | ".join(f"{bk[k]:.4f}" for k in KINDS) + " |")

    # probes
    out["probes"] = {"dense_accuracy": {}, "identical": {}}
    print(f"\n## Probes: dense accuracy, {len(prb)} questions")
    for L in lengths:
        acc = {p: mean(r["correct"] for r in prb if r["target_len"] == L and r["qkind"] == p) for p in PROBES}
        out["probes"]["dense_accuracy"][str(L)] = acc
        print(f"- {L // 1000}K: " + ", ".join(f"{p} {acc[p]:.2f}" for p in PROBES))
    print("\n## Probes: share of answers identical to dense (all probes / probes dense got right)")
    print("| config | " + " | ".join(f"{L // 1000}K" for L in lengths) + " |")
    print("|---|" + "---:|" * len(lengths))
    for name in names:
        d, cells = {}, []
        for L in lengths:
            rs = [r for r in prb if r["target_len"] == L and name in r["configs"]]
            ok = [r for r in rs if r["correct"]]
            d[str(L)] = {"all": mean(r["configs"][name]["identical"] for r in rs),
                         "correct": mean(r["configs"][name]["identical"] for r in ok),
                         "by_type": {p: mean(r["configs"][name]["identical"] for r in rs if r["qkind"] == p)
                                     for p in PROBES}}
            cells.append(f"{d[str(L)]['all']:.2f} / {d[str(L)]['correct']:.2f}")
        out["probes"]["identical"][name] = d
        print(f"| {name} | " + " | ".join(cells) + " |")

    # per-layer sweep
    sweep = defaultdict(list)
    for r in nat:
        for k, c in r["configs"].items():
            if k.startswith("only"):
                sweep[int(k[4:k.index("-")])].append((r["kind"], c["kld"]))
    if sweep:
        out["layers"] = {str(li): {"kld": mean(x for _, x in v),
                                   "by_kind": {k: mean(x for kk, x in v if kk == k) for k in KINDS}}
                         for li, v in sorted(sweep.items())}
        print("\n## Per-layer sweep at 120K: KLD with only this layer at exact top-512 per query")
        print("| layer | mean | " + " | ".join(KINDS) + " |")
        print("|---:|---:|" + "---:|" * len(KINDS))
        for li, d in out["layers"].items():
            print(f"| {li} | {d['kld']:.4f} | " + " | ".join(f"{d['by_kind'][k]:.4f}" for k in KINDS) + " |")

    # attention mass profile (full attention, natural text)
    out["profile"] = {}
    for L in lengths:
        acc = defaultdict(list)
        for r in nat:
            if r["target_len"] != L:
                continue
            for li, d in r["profile"].items():
                for k, v in d.items():
                    if k.startswith("top_"):
                        acc[(li, k)].append(v)
        prof = defaultdict(dict)
        for (li, k), v in acc.items():
            prof[li][k] = mean(v)
        out["profile"][str(L)] = prof
    if out["profile"].get(str(L)):
        prof = out["profile"][str(L)]
        print(f"\n## Mass in the top-B keys at {L // 1000}K (full attention, natural text)")
        print("| layer | head 256 | head 1024 | layer 1024 | layer 4096 |")
        print("|---:|---:|---:|---:|---:|")
        for li in sorted(prof, key=int):
            p = prof[li]
            print(f"| {li} | {p['top_head_256']:.3f} | {p['top_head_1024']:.3f} | {p['top_layer_1024']:.3f} | "
                  f"{p['top_layer_4096']:.3f} |")

    # mass kept and rows read per config, natural text at the longest length
    out["kept"] = {}
    for name in names:
        ms, rw = [], []
        for r in nat:
            if r["target_len"] == L and name in r["configs"]:
                for d in r["configs"][name]["layers"].values():
                    if "mass" in d:
                        ms.append(d["mass"])
                        rw.append(d["rows"])
        out["kept"][name] = {"mass": mean(ms), "rows": mean(rw)}
    out["sdpa_floor"] = {str(L): out["natural"].get("sdpa", {}).get(str(L), {}).get("kld") for L in lengths}
    dst = Path(path).with_name("summary.json")
    dst.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {dst}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "experiments/results/longctx_sparse/results.jsonl")
