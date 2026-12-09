"""Local chain-tune diagnostics on a subset (scripts/modal_mtp_subset.py): same trainer as Modal,
held-out sequences scored per step (acceptance and CE). Usage:
    source scripts/env.sh && .venv/bin/python scripts/mtp_local_train.py '{"steps":5,"beta":0.6,"epochs":1,"lr":3e-5,"accum":8,"eval_every":15,"hold_n":80,"tau":0}'
"""
import sys, os, json, time, numpy as np, torch
from safetensors.torch import load_file
from dense_to_moe.mtp.qwen35_mtp import load_gguf_tensors, MTP, SHARED
from dense_to_moe.mtp import train as T
cfg = json.loads(sys.argv[1])
mm = np.memmap("cache/mtp/seqs_sub.bin", dtype=np.uint8, mode="r")
seqs = T.index_seqs(mm)
hold = [s for s in seqs if s.sid % 16 == 0]
tr = [s for s in seqs if s.sid % 16 != 0]
if cfg.get("hold_n"): 
    import random; random.Random(1).shuffle(hold); hold = sorted(hold[:cfg["hold_n"]], key=lambda s: s.sid)
dev = torch.device("cuda:1"); torch.cuda.set_device(dev)
init = load_file("cache/mtp/mtp_init.safetensors")
W = dict(init); W.update(load_gguf_tensors(os.path.expanduser("~/llama.cpp/models/Qwen3.8-27B-Q8_0.gguf"), SHARED))
model = MTP(W, torch.bfloat16).to(dev); del W
kw = {k: v for k, v in cfg.items() if k in ("steps", "beta", "epochs", "lr", "accum", "eval_every", "max_opt_steps", "tau")}
t0 = time.time()
hist, trained = T.train(model, mm, tr, hold, dev=dev, init_fp32={k: v.float() for k, v in init.items()}, **kw)
print("time", round(time.time() - t0), "peak GB", round(torch.cuda.max_memory_allocated() / 2**30, 1))
if cfg.get("train_eval"):
    import random
    sample = tr[:]; random.Random(2).shuffle(sample); sample = sample[:80]
    print("[train-set eval, trained]", T.evaluate(model, mm, sample, kw["steps"], dev))
    model2 = MTP({**init, **load_gguf_tensors(os.path.expanduser("~/llama.cpp/models/Qwen3.8-27B-Q8_0.gguf"), SHARED)}, torch.bfloat16).to(dev)
    del model; torch.cuda.empty_cache()
    print("[train-set eval, stock]", T.evaluate(model2, mm, sample, kw["steps"], dev))
