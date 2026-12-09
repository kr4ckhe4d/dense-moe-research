#!/usr/bin/env python3
"""Draft acceptance per draft position on real agent sessions, replayed through llama-server.

The sessions are agent-eval transcripts written by Qwen3.8-27B itself
(~/code/local-llm-benchmarks/benchmarks/agent-eval/results/<label>/runs/*.json). Each one is rebuilt
turn by turn (system prompt, task, the model's own tool calls, tool results as logged, cut at
4,000 characters). At every assistant turn the server regenerates that turn with speculative
decoding on; the original turn, not the regenerated one, is then appended so the context follows
the recorded session.

Acceptance per draft position comes from the server's /metrics counters
(`spec_decode_num_accepted_tokens_per_pos_total{position=i}` = verify steps that accepted at
least i+1 drafts; `spec_decode_num_drafts_total` = verify steps), so one run at draft length N
gives the whole curve. The server must run with --metrics and -np 1.

    benchmarks/replay_acceptance.py --host http://127.0.0.1:8099 --label q8-mtp5-t0 --temperature 0
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
import urllib.request
from pathlib import Path

AE = Path.home() / "code/local-llm-benchmarks/benchmarks/agent-eval"
sys.path.insert(0, str(AE))
import agent_eval  # noqa: E402  (SYSTEM, TOOLS, load_task)

OUT = Path(__file__).resolve().parent.parent / "experiments/results/replay"


def post(host: str, path: str, body: dict, timeout: int = 1800) -> dict:
    req = urllib.request.Request(host + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def metrics(host: str) -> dict:
    with urllib.request.urlopen(host + "/metrics", timeout=30) as r:
        text = r.read().decode()
    out = {"per_pos": {}}
    for line in text.splitlines():
        m = re.match(r'llamacpp:spec_decode_num_accepted_tokens_per_pos_total\{position="(\d+)"\} (\S+)', line)
        if m:
            out["per_pos"][int(m.group(1))] = float(m.group(2))
            continue
        m = re.match(r"llamacpp:(spec_decode_\w+|tokens_predicted_total|prompt_tokens_total) (\S+)", line)
        if m:
            out[m.group(1)] = float(m.group(2))
    return out


def sessions(label: str, n: int, seed: int) -> list[Path]:
    files = sorted((AE / "results" / label / "runs").glob("*-r1.json"))
    random.Random(seed).shuffle(files)
    return sorted(files[:n])


def replay(host: str, path: Path, args, fh) -> None:
    run = json.loads(path.read_text())
    task = agent_eval.load_task(run["metrics"]["task"])
    msgs = [{"role": "system", "content": agent_eval.SYSTEM},
            {"role": "user", "content": task["prompt"].strip()}]
    log = run["log"]
    i = turns = 0
    while i < len(log) and turns < args.max_turns:
        e = log[i]
        if "turn" not in e:
            i += 1
            continue
        body = {"messages": msgs, "tools": agent_eval.TOOLS, "tool_choice": "auto",
                "max_tokens": args.max_tokens, "temperature": args.temperature,
                "chat_template_kwargs": {"enable_thinking": False}, "seed": args.seed}
        if args.temperature > 0:
            body.update({"top_p": 0.95, "top_k": 20, "min_p": 0.0})
        t0 = time.time()
        r = post(host, "/v1/chat/completions", body)
        tm = r.get("timings") or {}
        fh.write(json.dumps({"session": path.stem, "turn": e["turn"], "wall": time.time() - t0,
                             "prompt_n": tm.get("prompt_n"), "predicted_n": tm.get("predicted_n"),
                             "predicted_per_second": tm.get("predicted_per_second"),
                             "draft_n": tm.get("draft_n"), "draft_n_accepted": tm.get("draft_n_accepted"),
                             "finish": r["choices"][0].get("finish_reason")}) + "\n")
        fh.flush()
        turns += 1
        # follow the recorded session
        calls = e.get("tool_calls") or []
        if not calls:
            msgs.append({"role": "assistant", "content": e.get("content") or ""})
            msgs.append({"role": "user", "content": "Continue working with the tools. When you are done, call finish."})
            i += 1
            continue
        msgs.append({"role": "assistant", "content": e.get("content") or "", "tool_calls": calls})
        i += 1
        for c in calls:
            res = log[i]["result"] if i < len(log) and "tool" in log[i] else ""
            if i < len(log) and "tool" in log[i]:
                i += 1
            msgs.append({"role": "tool", "tool_call_id": c.get("id", ""), "name": c["function"]["name"],
                         "content": res})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="http://127.0.0.1:8099")
    ap.add_argument("--label", required=True, help="output name")
    ap.add_argument("--source", default="qwen3.8-27B-q6", help="agent-eval results label")
    ap.add_argument("--sessions", type=int, default=12)
    ap.add_argument("--max-turns", type=int, default=20)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    before = metrics(a.host)
    with open(OUT / f"{a.label}.jsonl", "w") as fh:
        for p in sessions(a.source, a.sessions, a.seed):
            print(f"{p.stem}", flush=True)
            replay(a.host, p, a, fh)
    after = metrics(a.host)
    steps = after["spec_decode_num_drafts_total"] - before.get("spec_decode_num_drafts_total", 0)
    pos = sorted(after["per_pos"])
    ge = [(after["per_pos"][k] - before["per_pos"].get(k, 0)) / steps for k in pos]
    cond = [ge[0]] + [ge[k] / ge[k - 1] if ge[k - 1] else 0.0 for k in range(1, len(ge))]
    drafted = after["spec_decode_num_draft_tokens_total"] - before.get("spec_decode_num_draft_tokens_total", 0)
    accepted = after["spec_decode_num_accepted_tokens_total"] - before.get(
        "spec_decode_num_accepted_tokens_total", 0)
    rows = [json.loads(line) for line in open(OUT / f"{a.label}.jsonl")]
    gen = sum(r["predicted_n"] or 0 for r in rows)
    tps = gen / sum(r["predicted_n"] / r["predicted_per_second"] for r in rows if r["predicted_per_second"])
    summ = {"label": a.label, "args": vars(a), "requests": len(rows), "generated": gen,
            "verify_steps": steps, "drafted": drafted, "accepted": accepted,
            "acceptance": accepted / drafted if drafted else None,
            "tokens_per_step": gen / steps if steps else None,
            "p_accept_at_least": ge, "p_accept_conditional": cond, "decode_tok_s": tps}
    (OUT / f"{a.label}.summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: summ[k] for k in ("requests", "generated", "acceptance", "tokens_per_step",
                                            "decode_tok_s")}))
    print("P(>= k accepted):", " ".join(f"{x:.3f}" for x in ge))
    print("per step given previous:", " ".join(f"{x:.3f}" for x in cond))


if __name__ == "__main__":
    main()
