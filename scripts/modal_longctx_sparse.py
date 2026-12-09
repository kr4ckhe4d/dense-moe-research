"""Sparse-attention quality check for Qwen3.8-27B on Modal (H200, BF16 in transformers).

For every long prompt in cache/longctx/prompts.json (scripts/longctx_prompts.py): a dense
prefill, a dense greedy answer, then the answer teacher-forced under each attention config of
dense_to_moe.longctx.runner: exact top-k at three granularities, Quest pages, StreamingLLM, and
the per-layer sweep on the 120K natural prompts. One JSON line per question goes to
/data/<run>/results.jsonl on the `longctx-sparse` volume. The volume is committed after every
prompt, so a rerun resumes where the last one stopped.

--suite tail runs the tail estimates instead (runner.tail_configs), with no per-layer sweep or
mass profile; --answers-from run1 feeds that run's dense answers instead of decoding them again.

    modal volume put longctx-sparse cache/longctx/prompts.json prompts.json
    modal run --detach scripts/modal_longctx_sparse.py [--run run1] [--items id,id] [--configs a,b]
    modal run --detach scripts/modal_longctx_sparse.py --run run2 --suite tail --answers-from run1
    modal volume get longctx-sparse run1/results.jsonl experiments/results/longctx_sparse/
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import modal

MODEL, REV = "Qwen/Qwen3.8-27B", "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
ROOT = Path(__file__).resolve().parent.parent

image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.14.1", "transformers==5.20.2", "flash-linear-attention==0.6.0",
                      "accelerate", "numpy")
         .env({"HF_XET_HIGH_PERFORMANCE": "1", "PYTHONPATH": "/root/src"})
         .add_local_dir(ROOT / "src/dense_to_moe", "/root/src/dense_to_moe"))
vol = modal.Volume.from_name("longctx-sparse", create_if_missing=True)
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
app = modal.App("longctx-sparse", image=image)


@app.function(gpu="H200", volumes={"/data": vol, "/root/.cache/huggingface": hf_cache},
              timeout=3 * 3600, memory=65536)
def check(run: str, items: str, questions: str, configs: str, layer_sweep: bool, prefill_chunk: int,
          suite: str = "run1", answers_from: str = "") -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from dense_to_moe.longctx.runner import Runner, default_configs, layer_configs, run_items, tail_configs
    from dense_to_moe.longctx.sparse_attn import register

    out_dir = Path(f"/data/{run}")
    out_dir.mkdir(parents=True, exist_ok=True)
    logf = open(out_dir / "run.log", "a")

    def log(s: str) -> None:
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    t0 = time.time()
    register()
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, dtype=torch.bfloat16, device_map="cuda",
                                                 attn_implementation="topk").eval()
    log(f"loaded {type(model).__name__} in {time.time() - t0:.0f}s, "
        f"{torch.cuda.memory_allocated() / 2**30:.1f} GiB")
    eos = tok.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"])
    R = Runner(model, eos, prefill_chunk=prefill_chunk)
    text_cfg = model.config.get_text_config()
    attn_layers = [i for i, t in enumerate(text_cfg.layer_types) if t == "full_attention"]
    cfgs = default_configs() if suite == "run1" else tail_configs()
    if configs != "all":
        cfgs = [c for c in cfgs if c.name in set(configs.split(","))]
    lcfgs = layer_configs(attn_layers) if suite == "run1" else []
    answers = {}
    if answers_from:
        for line in open(f"/data/{answers_from}/results.jsonl"):
            r = json.loads(line)
            answers[(r["item"], r["qid"])] = r["answer_ids"]
    all_items = json.load(open("/data/prompts.json"))
    if items:
        all_items = [it for it in all_items if it["id"] in set(items.split(","))]
    for it in all_items:
        if questions:
            it["questions"] = [q for q in it["questions"] if q["qid"] in set(questions.split(","))]
        for q in it["questions"]:
            q["layer_sweep"] = q["layer_sweep"] and layer_sweep
            if (it["id"], q["qid"]) in answers:
                q["answer_ids"] = answers[(it["id"], q["qid"])]
    # natural text first (longest first: the layer sweep and the hardest case), then the probes
    all_items.sort(key=lambda it: (it["kind"].startswith("probe"), -it["target_len"]))
    log(f"{len(all_items)} prompts, {sum(len(it['questions']) for it in all_items)} questions, "
        f"{len(cfgs)} configs + {len(lcfgs)} per-layer, attention layers {attn_layers}, "
        f"{len(answers)} answers from {answers_from or 'none'}")
    run_items(R, all_items, cfgs, lcfgs, str(out_dir / "results.jsonl"),
              decode=lambda ids: tok.decode(ids, skip_special_tokens=True), log=log, on_item=vol.commit,
              profile=suite == "run1")
    log(f"done in {time.time() - t0:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    logf.close()
    vol.commit()
    return {"seconds": time.time() - t0, "peak_gib": torch.cuda.max_memory_allocated() / 2**30}


@app.local_entrypoint()
def main(run: str = "run1", items: str = "", questions: str = "", configs: str = "all",
         layer_sweep: bool = True, prefill_chunk: int = 16384, suite: str = "run1", answers_from: str = ""):
    print(check.remote(run, items, questions, configs, layer_sweep, prefill_chunk, suite, answers_from))
