"""Generate the MTP chain-tune training text on Modal: Qwen3.8-27B (BF16, vLLM) answers
cache/mtp/prompts.jsonl, thinking off, with the token ids kept exactly.

Output (Modal volume `mtp-chaintune`, then copied to cache/mtp/gen.jsonl): one line per prompt,
{id, kind, temperature, prompt_ids, output_ids, finish}. The ids are what tools/mtp_dump reads.

    modal run scripts/modal_mtp_gen.py                     # all prompts
    modal run scripts/modal_mtp_gen.py --limit 40          # smoke test
    modal volume get mtp-chaintune gen.jsonl cache/mtp/gen.jsonl
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import modal

MODEL, REV = "Qwen/Qwen3.8-27B", "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
MAX_PROMPT, MAX_NEW = 8192, 1536

# The slim image has no CUDA compiler: take vLLM's prebuilt FlashInfer kernels, and keep the two
# FlashInfer paths that JIT-compile at startup (sampler, GDN prefill) off.
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("vllm==0.34.0")
         .run_commands("vllm download-kernels || true")
         .env({"HF_XET_HIGH_PERFORMANCE": "1", "VLLM_USE_FLASHINFER_SAMPLER": "0"}))
vol = modal.Volume.from_name("mtp-chaintune", create_if_missing=True)
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
app = modal.App("mtp-chaintune-gen", image=image)

# the agent-eval tool schema (same as ~/code/local-llm-benchmarks/benchmarks/agent-eval/agent_eval.py)
TOOLS_PATH = Path(__file__).resolve().parent.parent / "cache/mtp/tools.json"


@app.function(gpu="H200", volumes={"/data": vol, "/root/.cache/huggingface": hf_cache}, timeout=3 * 3600)
def generate(prompts: list[dict], tools: list[dict], out_name: str) -> dict:
    from vllm import LLM, SamplingParams

    t0 = time.time()
    llm = LLM(model=MODEL, revision=REV, dtype="bfloat16", max_model_len=MAX_PROMPT + MAX_NEW,
              gpu_memory_utilization=0.92, enable_prefix_caching=True, seed=0,
              limit_mm_per_prompt={"image": 0, "video": 0}, gdn_prefill_backend="triton")
    hf_cache.commit()
    tok = llm.get_tokenizer()
    t_load = time.time() - t0
    # render with the model's own template, drop over-long prompts, keep ids exact
    jobs = []
    for p in prompts:
        text = tok.apply_chat_template(p["messages"], tools=tools if p["tools"] else None,
                                       add_generation_prompt=True, enable_thinking=False, tokenize=False)
        ids = tok(text, add_special_tokens=False)["input_ids"]
        if len(ids) <= MAX_PROMPT:
            jobs.append((p, ids))
    out, n_gen = [], 0
    for temp in (0.0, 1.0):
        group = [(p, ids) for p, ids in jobs if p["temperature"] == temp]
        if not group:
            continue
        sp = [SamplingParams(temperature=temp, top_p=0.95 if temp else 1.0, top_k=20 if temp else -1,
                             max_tokens=MAX_NEW, seed=p["id"]) for p, _ in group]
        res = llm.generate([{"prompt_token_ids": ids} for _, ids in group], sp)
        for (p, ids), r in zip(group, res):
            o = r.outputs[0]
            out.append({"id": p["id"], "kind": p["kind"], "temperature": temp, "prompt_ids": ids,
                        "output_ids": list(o.token_ids), "finish": o.finish_reason})
            n_gen += len(o.token_ids)
    out.sort(key=lambda r: r["id"])
    with open(f"/data/{out_name}", "w") as fh:
        for r in out:
            fh.write(json.dumps(r) + "\n")
    vol.commit()
    return {"prompts": len(prompts), "kept": len(jobs), "generated_tokens": n_gen,
            "load_s": round(t_load), "total_s": round(time.time() - t0)}


@app.local_entrypoint()
def main(limit: int = 0, out_name: str = "gen.jsonl"):
    root = Path(__file__).resolve().parent.parent
    prompts = [json.loads(line) for line in open(root / "cache/mtp/prompts.jsonl")]
    if limit:
        prompts = prompts[::max(1, len(prompts) // limit)][:limit]
    tools = json.loads(TOOLS_PATH.read_text())
    print(generate.remote(prompts, tools, out_name))
