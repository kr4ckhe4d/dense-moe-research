"""Prompt set for the MTP chain-tune data: the 27B answers these (scripts/modal_mtp_gen.py), the
answers become training text for its own MTP head.

Kinds and sources (none overlaps the evaluation sets: the six mtp_tune.py prompts, the agent-eval
tasks replayed by benchmarks/replay_acceptance.py):
  chat         OpenAssistant/oasst2, first user turns                         Apache-2.0
  instruction  databricks/databricks-dolly-15k                                 CC BY-SA 3.0
  json         dolly records, asked for as JSON                                CC BY-SA 3.0
  code         bigcode/self-oss-instruct-sc2-exec-filter-50k, instructions     ODC-BY
  math         openai/gsm8k, train questions                                   MIT
  agent        agent-eval sessions (~/code/local-llm-benchmarks), contexts up to the k-th assistant
               turn, from tasks that the replay evaluation does not use

Every prompt gets a temperature: 1.0 (top-p 0.95, top-k 20, the serving presets) for 3 in 4,
greedy for the rest. Thinking off.

source scripts/env.sh && .venv/bin/python scripts/mtp_prompts.py   # -> cache/mtp/prompts.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))
import replay_acceptance as ra  # noqa: E402

COUNTS = {"chat": 1200, "instruction": 800, "json": 200, "code": 800, "math": 400, "agent": 600}


def chat(n, rng):
    ds = load_dataset("OpenAssistant/oasst2", split="train")
    roots = [r["text"] for r in ds if r["parent_id"] is None and r["role"] == "prompter"
             and 20 < len(r["text"]) < 4000]
    rng.shuffle(roots)
    return [[{"role": "user", "content": t}] for t in roots[:n]]


def dolly(n_instr, n_json, rng):
    rows = list(load_dataset("databricks/databricks-dolly-15k", split="train"))
    rng.shuffle(rows)
    out_i, out_j = [], []
    for r in rows:
        user = r["instruction"] + (f"\n\n{r['context']}" if r["context"] else "")
        if len(out_i) < n_instr:
            out_i.append([{"role": "user", "content": user}])
        elif len(out_j) < n_json:
            out_j.append([{"role": "user", "content":
                           user + "\n\nAnswer as a JSON object with the fields \"answer\" (string), "
                           "\"key_points\" (array of strings) and \"confidence\" (number 0-1). "
                           "Output only JSON."}])
        else:
            break
    return out_i, out_j


def code(n, rng):
    ds = load_dataset("bigcode/self-oss-instruct-sc2-exec-filter-50k", split="train")
    idx = rng.sample(range(len(ds)), n)
    return [[{"role": "user", "content": ds[i]["instruction"]}] for i in idx]


def math(n, rng):
    ds = load_dataset("openai/gsm8k", "main", split="train")
    idx = rng.sample(range(len(ds)), n)
    return [[{"role": "user", "content": ds[i]["question"] + "\nSolve it step by step."}] for i in idx]


def agent(n, rng):
    """Contexts cut before an assistant turn of a recorded session; the 27B writes that turn."""
    import agent_eval  # on sys.path via replay_acceptance
    held_out = {json.loads(p.read_text())["metrics"]["task"] for p in ra.sessions("qwen3.8-27B-q6", 12, 1)}
    runs = sorted((ra.AE / "results").glob("*/runs/*.json"))
    ctxs = []
    for p in runs:
        run = json.loads(p.read_text())
        task_id = run["metrics"]["task"]
        if task_id in held_out:
            continue
        task = agent_eval.load_task(task_id)
        msgs = [{"role": "system", "content": agent_eval.SYSTEM},
                {"role": "user", "content": task["prompt"].strip()}]
        log, i, chars = run["log"], 0, 0
        while i < len(log):
            e = log[i]
            if "turn" in e:
                ctxs.append((task_id, [dict(m) for m in msgs], chars))
                calls = e.get("tool_calls") or []
                for c in calls:  # the Qwen template iterates arguments as a mapping
                    if isinstance(c["function"].get("arguments"), str):
                        try:
                            c["function"]["arguments"] = json.loads(c["function"]["arguments"] or "{}")
                        except json.JSONDecodeError:
                            c["function"]["arguments"] = {"raw": c["function"]["arguments"]}
                msgs.append({"role": "assistant", "content": e.get("content") or "",
                             **({"tool_calls": calls} if calls else {})})
                if not calls:
                    msgs.append({"role": "user", "content": "Continue working with the tools. When you are done, call finish."})
                i += 1
                for c in calls:
                    res = log[i]["result"] if i < len(log) and "tool" in log[i] else ""
                    if i < len(log) and "tool" in log[i]:
                        i += 1
                    msgs.append({"role": "tool", "tool_call_id": c.get("id", ""),
                                 "name": c["function"]["name"], "content": res})
                    chars += len(res)
            else:
                i += 1
    ctxs = [c for c in ctxs if c[2] < 24000]  # ~6-7K tokens of context at most
    rng.shuffle(ctxs)
    return [m for _, m, _ in ctxs[:n]], sorted(held_out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="cache/mtp/prompts.jsonl")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    sets = {"chat": chat(COUNTS["chat"], rng)}
    sets["instruction"], sets["json"] = dolly(COUNTS["instruction"], COUNTS["json"], rng)
    sets["code"] = code(COUNTS["code"], rng)
    sets["math"] = math(COUNTS["math"], rng)
    sets["agent"], held_out = agent(COUNTS["agent"], rng)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out, "w") as fh:
        for kind, items in sets.items():
            for m in items:
                fh.write(json.dumps({"id": n, "kind": kind, "messages": m, "tools": kind == "agent",
                                     "temperature": 0.0 if rng.random() < 0.25 else 1.0}) + "\n")
                n += 1
    meta = {"counts": dict(Counter(k for k, v in sets.items() for _ in v)), "seed": a.seed,
            "agent_tasks_held_out": held_out}
    (out.parent / "prompts.meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
