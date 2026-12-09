"""Move the qwen35 MTP block between the GGUF and safetensors.

  extract: blk.64 tensors of the GGUF, dequantized, as bf16 safetensors (the chain-tune's start
           point, so it trains from exactly the weights llama.cpp runs)
  insert:  write trained tensors into a copy of the GGUF, in place, same type and size (matrices
           re-quantized to the original type, Q8_0 here; norms stay F32). Every other byte of the
           copy is the original file.

source scripts/env.sh
.venv/bin/python scripts/mtp_gguf_io.py extract ~/llama.cpp/models/Qwen3.8-27B-Q8_0.gguf cache/mtp/mtp_init.safetensors
.venv/bin/python scripts/mtp_gguf_io.py insert  ~/llama.cpp/models/Qwen3.8-27B-Q8_0.gguf cache/mtp/run1/mtp_trained.safetensors \
    ~/llama.cpp/models/Qwen3.8-27B-Q8_0-mtp-chain.gguf
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys

import numpy as np
import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, os.environ.get("GGUF_PY", os.path.expanduser("~/llama.cpp/gguf-py")))
import gguf  # noqa: E402
from gguf.quants import quantize  # noqa: E402

from dense_to_moe.mtp.qwen35_mtp import BLK, TRAINABLE, load_gguf_tensors  # noqa: E402


def extract(src: str, out: str) -> None:
    W = load_gguf_tensors(src, [BLK + n for n in TRAINABLE])
    # matrices as bf16 (Q8_0 values are exact in neither, but re-quantize to the same bytes);
    # 1-D norm weights stay fp32, as stored in the GGUF
    save_file({k: (v if v.dim() == 1 else v.to(torch.bfloat16)).contiguous() for k, v in W.items()}, out)
    print(f"{len(W)} tensors, {sum(v.numel() for v in W.values()) / 1e6:.1f}M params -> {out}")


def insert(src: str, trained: str, dst: str) -> None:
    T = load_file(trained)
    r = gguf.GGUFReader(src)
    todo = {t.name: t for t in r.tensors if t.name in T}
    missing = set(T) - set(todo)
    assert not missing, missing
    if not os.path.exists(dst):
        print(f"copying {src} -> {dst}")
        shutil.copyfile(src, dst)
    mm = np.memmap(dst, dtype=np.uint8, mode="r+")
    for name, t in todo.items():
        w = T[name].float().numpy()
        shape = [int(x) for x in reversed(t.shape)]
        assert list(w.shape) == shape, (name, w.shape, shape)
        if t.tensor_type == gguf.GGMLQuantizationType.F32:
            data = w.astype(np.float32).tobytes()
        else:
            data = quantize(w, t.tensor_type).tobytes()
        assert len(data) == t.n_bytes, (name, len(data), t.n_bytes)
        mm[t.data_offset:t.data_offset + t.n_bytes] = np.frombuffer(data, np.uint8)
        print(f"  {name:40s} {t.tensor_type.name}")
    mm.flush()
    print(f"wrote {len(todo)} tensors into {dst}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("src")
    e.add_argument("out")
    i = sub.add_parser("insert")
    i.add_argument("src")
    i.add_argument("trained")
    i.add_argument("dst")
    a = ap.parse_args()
    extract(a.src, a.out) if a.cmd == "extract" else insert(a.src, a.trained, a.dst)


if __name__ == "__main__":
    main()
