"""Target data for the MTP chain-tune, on Modal: for every generated sequence (cache/mtp/gen.jsonl on
the `mtp-chaintune` volume), run Qwen3.8-27B BF16 in transformers and store, per position k,
  h[k]   the final hidden state after the output norm (what llama.cpp's qwen35 MTP reads as h_nextn)
  top-20 next-token ids and probabilities of the target at k (temperature 1)
for the whole sequence, prompt included, so the MTP head can be trained with its full context.

Record format (volume file seqs.bin, read by dense_to_moe.mtp.data.read_seqs):
  int32 n, int32 n_prompt, int32 id, int32 kind_code,
  int32 tokens[n], bf16 h[n][5120], int32 top_id[n][20], f16 top_p[n][20]

    modal run scripts/modal_mtp_hidden.py [--limit N]
"""

from __future__ import annotations

import json
import time

import modal

MODEL, REV = "Qwen/Qwen3.8-27B", "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
KINDS = ["chat", "instruction", "json", "code", "math", "agent"]
K = 20

image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.14.1", "transformers==5.20.2", "flash-linear-attention==0.6.0",
                      "accelerate", "numpy")
         .env({"HF_XET_HIGH_PERFORMANCE": "1"}))
vol = modal.Volume.from_name("mtp-chaintune", create_if_missing=True)
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
app = modal.App("mtp-chaintune-hidden", image=image)


@app.function(gpu="H200", volumes={"/data": vol, "/root/.cache/huggingface": hf_cache},
              timeout=4 * 3600, memory=65536)
def hidden(gen_name: str, out_name: str, limit: int, check_ids: list[list[int]]) -> dict:
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM

    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, dtype=torch.bfloat16,
                                                 device_map="cuda").eval()
    lm = model.get_output_embeddings()
    base = model.get_decoder() if hasattr(model, "get_decoder") else model.model
    t_load = time.time() - t0

    @torch.no_grad()
    def run(ids: list[int]):
        x = torch.tensor([ids], device="cuda")
        h = base(input_ids=x, use_cache=False).last_hidden_state[0]  # after the final norm
        tid = torch.empty(len(ids), K, dtype=torch.int32)
        tp = torch.empty(len(ids), K, dtype=torch.float16)
        for s in range(0, len(ids), 1024):
            lg = lm(h[s:s + 1024]).float()
            p, i = lg.softmax(-1).topk(K, -1)
            tid[s:s + 1024], tp[s:s + 1024] = i.int().cpu(), p.half().cpu()
        return h, tid, tp

    # parity material: the same sequences tools/mtp_dump ran locally (Q8_0), h returned for comparison
    checks = []
    for ids in check_ids:
        h, tid, tp = run(ids)
        checks.append({"h": h.float().cpu().numpy().astype(np.float16).tobytes(), "top1": tid[:, 0].tolist()})

    rows = [json.loads(line) for line in open(f"/data/{gen_name}")]
    if limit:
        rows = rows[:limit]
    n_tok = 0
    with open(f"/data/{out_name}", "wb") as fh:
        for i, r in enumerate(rows):
            ids = r["prompt_ids"] + r["output_ids"]
            h, tid, tp = run(ids)
            hb = h.contiguous().view(torch.int16).cpu().numpy()  # bf16 bits
            fh.write(np.array([len(ids), len(r["prompt_ids"]), r["id"], KINDS.index(r["kind"])],
                              np.int32).tobytes())
            fh.write(np.asarray(ids, np.int32).tobytes())
            fh.write(hb.tobytes())
            fh.write(tid.numpy().tobytes())
            fh.write(tp.numpy().tobytes())
            n_tok += len(ids)
            if i % 200 == 0:
                print(f"{i}/{len(rows)} seqs, {n_tok} tokens, {time.time() - t0:.0f} s", flush=True)
    vol.commit()
    hf_cache.commit()
    return {"seqs": len(rows), "tokens": n_tok, "load_s": round(t_load),
            "total_s": round(time.time() - t0), "checks": checks}


@app.local_entrypoint()
def main(gen_name: str = "gen.jsonl", out_name: str = "seqs.bin", limit: int = 0,
         check_file: str = ""):
    import pickle
    from pathlib import Path

    check_ids = []
    if check_file:  # token-id lines, as given to tools/mtp_dump
        check_ids = [[int(t) for t in line.split()] for line in open(check_file) if line.strip()]
    res = hidden.remote(gen_name, out_name, limit, check_ids)
    out = Path(__file__).resolve().parent.parent / "cache/mtp" / f"{out_name}.checks.pkl"
    out.write_bytes(pickle.dumps(res.pop("checks")))
    print(res, "checks ->", out)
