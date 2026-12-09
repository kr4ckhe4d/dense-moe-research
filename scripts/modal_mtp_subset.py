"""Cut a subset of the volume's seqs.bin for local experiments: the held-out sequences (id % 16 == 0)
and the first N training sequences of each kind.

    modal run scripts/modal_mtp_subset.py --per-kind 60
    modal volume get mtp-chaintune seqs_sub.bin cache/mtp/seqs_sub.bin
"""

import modal

image = (modal.Image.debian_slim(python_version="3.12").pip_install("numpy", "torch==2.14.1")
         .env({"PYTHONPATH": "/root/src"})
         .add_local_dir(__import__("pathlib").Path(__file__).resolve().parent.parent / "src/dense_to_moe",
                        "/root/src/dense_to_moe"))
vol = modal.Volume.from_name("mtp-chaintune")
app = modal.App("mtp-chaintune-subset", image=image)


@app.function(volumes={"/data": vol}, timeout=3600, memory=8192)
def subset(per_kind: int, out_name: str) -> dict:
    import numpy as np
    from dense_to_moe.mtp.train import index_seqs, K, N_EMBD

    mm = np.memmap("/data/seqs.bin", dtype=np.uint8, mode="r")
    seqs = index_seqs(mm)
    taken, keep = {}, []
    for s in seqs:
        if s.sid % 16 == 0:
            keep.append(s)
        elif taken.get(s.kind, 0) < per_kind:
            taken[s.kind] = taken.get(s.kind, 0) + 1
            keep.append(s)
    nb = 0
    with open(f"/data/{out_name}", "wb") as fh:
        for s in keep:
            size = 16 + 4 * s.n + 2 * s.n * N_EMBD + 6 * s.n * K
            fh.write(mm[s.off - 16:s.off - 16 + size].tobytes())
            nb += size
    vol.commit()
    return {"seqs": len(keep), "held": sum(s.sid % 16 == 0 for s in keep), "GB": round(nb / 1e9, 2)}


@app.local_entrypoint()
def main(per_kind: int = 60, out_name: str = "seqs_sub.bin"):
    print(subset.remote(per_kind, out_name))
