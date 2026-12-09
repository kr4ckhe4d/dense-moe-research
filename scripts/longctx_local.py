"""Local dry run of the sparse-attention check on a smaller Qwen3.5 model (same tokenizer as
Qwen3.8-27B), on one local GPU. The full run is scripts/modal_longctx_sparse.py.

    .venv/bin/python scripts/longctx_local.py --items code-32k,probe-code-32k --configs all \
        --out experiments/results/longctx_sparse/local_9b.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "src"))

from dense_to_moe.longctx.runner import Runner, default_configs, layer_configs, run_items, tail_configs  # noqa: E402
from dense_to_moe.longctx.sparse_attn import register  # noqa: E402

MODEL_9B = HERE / "cache/hf/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(MODEL_9B))
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--items", default="code-32k")
    ap.add_argument("--questions", default="", help="comma list of qids to keep (default all)")
    ap.add_argument("--configs", default="all", help="all, or a comma list of config names")
    ap.add_argument("--suite", default="run1", choices=["run1", "tail"], help="run1: selections; tail: tail estimates")
    ap.add_argument("--layer-sweep", action="store_true")
    ap.add_argument("--prefill-chunk", type=int, default=2048)
    ap.add_argument("--out", default=str(HERE / "experiments/results/longctx_sparse/local_9b.jsonl"))
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    register()
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map=args.device,
                                                 attn_implementation="topk").eval()
    print(f"loaded {type(model).__name__} in {time.time() - t0:.0f}s", flush=True)
    eos = tok.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"])
    R = Runner(model, eos, prefill_chunk=args.prefill_chunk)
    text_cfg = model.config.get_text_config()
    attn_layers = [i for i, t in enumerate(text_cfg.layer_types) if t == "full_attention"]
    cfgs = default_configs() if args.suite == "run1" else tail_configs()
    if args.configs != "all":
        keep = set(args.configs.split(","))
        cfgs = [c for c in cfgs if c.name in keep]
    lcfgs = layer_configs(attn_layers) if args.suite == "run1" else []
    want = set(args.items.split(","))
    items = [it for it in json.load(open(HERE / "cache/longctx/prompts.json")) if it["id"] in want]
    for it in items:
        if args.questions:
            it["questions"] = [q for q in it["questions"] if q["qid"] in args.questions.split(",")]
        for q in it["questions"]:
            q["layer_sweep"] = q["layer_sweep"] and args.layer_sweep
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    run_items(R, items, cfgs, lcfgs, args.out, decode=lambda ids: tok.decode(ids, skip_special_tokens=True),
              log=lambda s: print(s, flush=True), profile=args.suite == "run1")
    print(f"peak {torch.cuda.max_memory_allocated(args.device) / 2**30:.1f} GiB, total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
