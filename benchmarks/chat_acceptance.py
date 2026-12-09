#!/usr/bin/env python3
"""Draft acceptance per draft position on the six domain prompts of mtp_tune.py, the general-chat
counterpart of replay_acceptance.py (same server, same /metrics counters).

    benchmarks/chat_acceptance.py --label q8-mtp5-chat-t0 --temperature 0
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from mtp_tune import PROMPTS  # noqa: E402
from replay_acceptance import OUT, metrics, post  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="http://127.0.0.1:8099")
    ap.add_argument("--label", required=True)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seeds", type=int, default=1, help="repeats per prompt (temperature > 0)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    per_domain = {}
    with open(OUT / f"{a.label}.jsonl", "w") as fh:
        for dom, prompt in PROMPTS.items():
            before = metrics(a.host)
            for s in range(a.seeds):
                body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": a.max_tokens,
                        "temperature": a.temperature, "seed": s + 1,
                        "chat_template_kwargs": {"enable_thinking": False}}
                if a.temperature > 0:
                    body.update({"top_p": 0.95, "top_k": 20, "min_p": 0.0})
                tm = post(a.host, "/v1/chat/completions", body).get("timings") or {}
                fh.write(json.dumps({"domain": dom, "seed": s + 1, **{k: tm.get(k) for k in (
                    "predicted_n", "predicted_per_second", "draft_n", "draft_n_accepted")}}) + "\n")
            after = metrics(a.host)
            steps = after["spec_decode_num_drafts_total"] - before.get("spec_decode_num_drafts_total", 0)
            ge = [(after["per_pos"][k] - before["per_pos"].get(k, 0)) / steps for k in sorted(after["per_pos"])]
            cond = [ge[0]] + [ge[k] / ge[k - 1] if ge[k - 1] else 0.0 for k in range(1, len(ge))]
            per_domain[dom] = {"verify_steps": steps, "p_accept_at_least": ge, "p_accept_conditional": cond}
            print(f"{dom:12s} P(>=k) " + " ".join(f"{x:.3f}" for x in ge)
                  + "  | step|prev " + " ".join(f"{x:.3f}" for x in cond), flush=True)
    (OUT / f"{a.label}.summary.json").write_text(json.dumps({"args": vars(a), "per_domain": per_domain}, indent=1))


if __name__ == "__main__":
    main()
