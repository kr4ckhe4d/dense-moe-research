"""Predicted decode speed of draft trees against the chain, from the offline acceptance estimate
(scripts/mtp_tree_estimate.py) and measured verify times (llama-bench -p N -n 0 -d 2048).

Step time = verify(1 + nodes) + depth * t_draft. t_draft (one MTP pass, batched over a tree level,
overhead included) comes from a replayed Q8_0 server run: 73.1 ms per step at draft 5 against a
55.1 ms 6-token verify, so (73.1 - 55.1) / 5 = 3.6 ms. Tree verify is timed with a causal batch;
the tree mask and per-node DeltaNet state are not included.

    python3 scripts/mtp_tree_speed.py
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
T_DRAFT = 3.6
est = json.loads((ROOT / "experiments/results/mtp_tree/estimate.json").read_text())


def verify_curve(name):
    d = json.loads((ROOT / f"experiments/logs/mtp_tree/verify_{name}.json").read_text())
    pts = sorted((r["n_prompt"], 1000 * r["n_prompt"] / r["avg_ts"]) for r in d)
    xs, ys = zip(*pts)
    return lambda n: float(np.interp(n, xs, ys))


setups = ["q8-2card-stock", "q8-2card-fork", "q6-r9700-stock", "q6-r9700-fork"]
out = {"t_draft_ms": T_DRAFT, "setups": {}}
for su in setups:
    V = verify_curve(su)
    res = {}
    for name, g in est["groups"].items():
        if not name.endswith("|both"):
            continue
        kind = name.split("|")[0]
        opts = []
        for d, acc in g["chain"].items():
            d = int(d)
            ms = V(1 + d) + d * T_DRAFT
            opts.append(("chain", d, d, acc, ms))
        for key, t in g["trees"].items():
            ms = V(1 + t["nodes"]) + t["depth"] * T_DRAFT
            opts.append(("tree", t["depth"], t["nodes"], t["accepted"], ms))
        score = lambda o: (1 + o[3]) / o[4] * 1000
        bc = max((o for o in opts if o[0] == "chain"), key=score)
        bt = max((o for o in opts if o[0] == "tree"), key=score)
        res[kind] = {"best_chain": {"depth": bc[1], "tok_s": round(score(bc), 1), "tok_step": round(1 + bc[3], 2), "ms": round(bc[4], 1)},
                     "best_tree": {"depth": bt[1], "nodes": bt[2], "tok_s": round(score(bt), 1), "tok_step": round(1 + bt[3], 2), "ms": round(bt[4], 1)},
                     "gain": round(score(bt) / score(bc) - 1, 3)}
    out["setups"][su] = res
    print(f"== {su}")
    for k, r in res.items():
        c, t = r["best_chain"], r["best_tree"]
        print(f"  {k:12s} chain d{c['depth']} {c['tok_step']:.2f} tok/step {c['ms']:.1f} ms -> {c['tok_s']:.1f} | "
              f"tree d{t['depth']} n{t['nodes']} {t['tok_step']:.2f} tok/step {t['ms']:.1f} ms -> {t['tok_s']:.1f} | {100 * r['gain']:+.1f}%")
(ROOT / "experiments/results/mtp_tree/speed.json").write_text(json.dumps(out, indent=1))
