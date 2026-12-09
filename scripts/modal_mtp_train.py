"""Chain-tune Qwen3.8-27B's MTP head on Modal (H200), from the volume's seqs.bin
(scripts/modal_mtp_hidden.py) and mtp_init.safetensors (scripts/mtp_gguf_io.py extract).

The trainable block starts from the GGUF's own weights; the shared embedding and output head
(frozen) are the BF16 checkpoint's. Held-out: sequences with id % 16 == 0 (~6%), never trained on.
Writes /data/<run>/mtp_trained.safetensors (fp32, GGUF names), history.json and train.log.

    modal volume put mtp-chaintune cache/mtp/mtp_init.safetensors mtp_init.safetensors
    modal run scripts/modal_mtp_train.py --run run1 [--steps 5 --beta 0.6 --epochs 2 --lr 3e-5]
    modal volume get mtp-chaintune run1 cache/mtp/
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import modal

MODEL, REV = "Qwen/Qwen3.8-27B", "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
ROOT = Path(__file__).resolve().parent.parent

image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.14.1", "numpy", "safetensors", "huggingface_hub")
         .env({"PYTHONPATH": "/root/src"})
         .add_local_dir(ROOT / "src/dense_to_moe", "/root/src/dense_to_moe"))
vol = modal.Volume.from_name("mtp-chaintune", create_if_missing=True)
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
app = modal.App("mtp-chaintune-train", image=image)


@app.function(gpu="H200", volumes={"/data": vol, "/root/.cache/huggingface": hf_cache},
              timeout=6 * 3600, memory=65536)
def train_mtp(run: str, cfg: dict) -> dict:
    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    from dense_to_moe.mtp import train as T
    from dense_to_moe.mtp.qwen35_mtp import MTP

    out = Path("/data") / run
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "train.log", "a")

    def log(*x):
        s = " ".join(map(str, x))
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    t0 = time.time()
    init = load_file("/data/mtp_init.safetensors")
    W = dict(init)
    for gname, hname, shard in (("token_embd.weight", "model.language_model.embed_tokens.weight",
                                 "model-00003-of-00018.safetensors"),
                                ("output.weight", "lm_head.weight", "model-00018-of-00018.safetensors")):
        with safe_open(hf_hub_download(MODEL, shard, revision=REV), "pt") as f:
            W[gname] = f.get_tensor(hname)
    dev = torch.device("cuda")
    model = MTP(W, torch.bfloat16).to(dev)
    del W
    mm = np.memmap(f"/data/{cfg.get('data', 'seqs.bin')}", dtype=np.uint8, mode="r")
    seqs = T.index_seqs(mm)
    hold = [s for s in seqs if s.sid % 16 == 0]
    tr = [s for s in seqs if s.sid % 16 != 0]
    if cfg.get("limit"):
        tr = tr[:cfg["limit"]]
    log(f"cfg {cfg}; train {len(tr)} seqs, held-out {len(hold)}; setup {time.time() - t0:.0f} s")
    hist, trained = T.train(model, mm, tr, hold, steps=cfg["steps"], beta=cfg["beta"],
                            epochs=cfg["epochs"], lr=cfg["lr"], accum=cfg["accum"], dev=dev, log=log,
                            eval_every=cfg["eval_every"], max_opt_steps=cfg.get("max_opt_steps", 0),
                            init_fp32={k: v.float() for k, v in init.items()}, tau=cfg.get("tau", 1.0))
    save_file({k: v.contiguous() for k, v in trained.items()}, str(out / "mtp_trained.safetensors"))
    (out / "history.json").write_text(json.dumps({"cfg": cfg, "history": hist,
                                                  "seconds": round(time.time() - t0)}, indent=1))
    vol.commit()
    log(f"done in {time.time() - t0:.0f} s")
    return {"final": hist[list(hist)[-1]], "init": hist["init"], "seconds": round(time.time() - t0)}


@app.local_entrypoint()
def main(run: str = "run1", steps: int = 5, beta: float = 0.6, epochs: float = 2.0, lr: float = 3e-5,
         accum: int = 8, eval_every: int = 250, max_opt_steps: int = 0, limit: int = 0,
         data: str = "seqs.bin", tau: float = 1.0):
    cfg = dict(steps=steps, beta=beta, epochs=epochs, lr=lr, accum=accum, eval_every=eval_every,
               max_opt_steps=max_opt_steps, limit=limit, data=data, tau=tau)
    print(json.dumps(train_mtp.remote(run, cfg), indent=1))
