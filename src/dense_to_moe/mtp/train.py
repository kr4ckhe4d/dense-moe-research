"""Chain-tune the qwen35 MTP head on target data (scripts/modal_mtp_hidden.py records).

Per sequence (prompt + the 27B's own answer):
- Step 1 runs over the whole sequence, so the head attends its full context as in llama.cpp's MTP
  KV cache (a window changes its output: 87% top-1 agreement at 500 rows against 97.5% in full).
- Steps 2..S run only for answer positions. Step j's entry at position q reads token q and the
  step-(j-1) output at q-1, and attends the step-1 entries at positions <= q-j+1, the step-i
  entries (1 < i < j) at q-j+i, and itself (the pattern of qwen35_mtp.chain_heads).
- Loss: soft cross-entropy against the target's top-20 distribution at the same position, on
  answer tokens only, step j weighted beta^(j-1) (FastMTP; beta 0.6 as in the Qwen4 chain-tune).
- Metric: expected acceptance = P_target(the head's top token), per step and per kind of text.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint

from dense_to_moe.mtp.qwen35_mtp import HEAD, MTP, N_EMBD, N_HEAD, rms

KINDS = ["chat", "instruction", "json", "code", "math", "agent"]
K = 20


@dataclass
class Seq:
    n: int
    n_prompt: int
    sid: int
    kind: str
    off: int  # byte offset of the tokens array


def index_seqs(mm: np.memmap) -> list[Seq]:
    off, out = 0, []
    while off < len(mm):
        n, n_prompt, sid, kind = (int(x) for x in np.frombuffer(mm[off:off + 16], np.int32))
        out.append(Seq(n, n_prompt, sid, KINDS[kind], off + 16))
        off += 16 + 4 * n + 2 * n * N_EMBD + 4 * n * K + 2 * n * K
    return out


def load_seq(mm: np.memmap, s: Seq, dev):
    p = s.off
    toks = np.frombuffer(mm[p:p + 4 * s.n], np.int32); p += 4 * s.n
    h = np.frombuffer(mm[p:p + 2 * s.n * N_EMBD], np.uint16).reshape(s.n, N_EMBD); p += 2 * s.n * N_EMBD
    tid = np.frombuffer(mm[p:p + 4 * s.n * K], np.int32).reshape(s.n, K); p += 4 * s.n * K
    tp = np.frombuffer(mm[p:p + 2 * s.n * K], np.float16).reshape(s.n, K)
    tok = torch.from_numpy(toks.astype(np.int64)).to(dev)
    hb = torch.from_numpy(h.view(np.int16).copy()).to(dev).view(torch.bfloat16)
    return tok, hb, torch.from_numpy(tid.astype(np.int64)).to(dev), torch.from_numpy(tp.astype(np.float32)).to(dev)


def chain_attn(model: MTP, x, pos, keys, masks):
    """Attention for a chained step: queries x at pos attend the given keys under the bool masks
    (one [T, n_keys_i] mask per key set) plus their own key."""
    T = x.shape[0]
    qf = (x @ model.w("attn_q.weight").t()).view(T, N_HEAD, 2 * HEAD)
    q, gate = qf[..., :HEAD], qf[..., HEAD:].reshape(T, N_HEAD * HEAD)
    q = rms(q, model.w("attn_q_norm.weight"))
    k = rms((x @ model.w("attn_k.weight").t()).view(T, -1, HEAD), model.w("attn_k_norm.weight"))
    v = (x @ model.w("attn_v.weight").t()).view(T, -1, HEAD)
    q, k = model.rope(q, pos), model.rope(k, pos)
    kk = torch.cat([kc for kc, _ in keys] + [k], 0)
    vv = torch.cat([vc for _, vc in keys] + [v], 0)
    mask = torch.cat(masks + [torch.eye(T, dtype=torch.bool, device=x.device)], 1)
    o = F.scaled_dot_product_attention(q.transpose(0, 1)[None], kk.transpose(0, 1)[None],
                                       vv.transpose(0, 1)[None], attn_mask=mask[None, None],
                                       scale=1.0 / math.sqrt(HEAD), enable_gqa=True)
    o = o[0].transpose(0, 1).reshape(T, N_HEAD * HEAD) * torch.sigmoid(gate)
    return o @ model.w("attn_output.weight").t(), (k, v)


def block(model: MTP, tokens, h_prev, pos, attn_fn):
    e = rms(model.embd[tokens], model.w("nextn.enorm.weight"))
    hn = rms(h_prev.to(e.dtype), model.w("nextn.hnorm.weight"))
    r = torch.cat([e, hn], -1) @ model.w("nextn.eh_proj.weight").t()
    a, kv = attn_fn(rms(r, model.w("attn_norm.weight")))
    r = r + a
    x = rms(r, model.w("post_attention_norm.weight"))
    r = r + (F.silu(x @ model.w("ffn_gate.weight").t()) * (x @ model.w("ffn_up.weight").t())) \
        @ model.w("ffn_down.weight").t()
    return rms(r, model.w("nextn.shared_head_norm.weight")), kv


def chain_forward(model: MTP, tok, hb, n_prompt: int, steps: int, ckpt: bool):
    """Returns [(h_j, first_pos_j)] : h_j row r is the step-j entry at position first_pos_j + r,
    predicting the token at first_pos_j + r + 1. Positions index the sequence (0-based)."""
    n = tok.shape[0]
    dev = tok.device
    # step 1: entries at positions 1..n-1 (token k, target h at k-1), full causal context
    pos1 = torch.arange(1, n, device=dev)
    h1, (k1, v1, _) = (torch.utils.checkpoint.checkpoint(model, tok[1:], hb[:-1], pos1, use_reentrant=False)
                       if ckpt else model(tok[1:], hb[:-1], pos1))
    out = [(h1, 1)]
    g = max(1, n_prompt - 1)  # first entry whose prediction is an answer token (pos >= n_prompt-1)
    keys = [((k1, v1), pos1)]
    h_prev, first_prev = h1, 1
    for j in range(2, steps + 1):
        first = g + j - 1
        if first >= n:
            break
        q = torch.arange(first, n, device=dev)
        hp = h_prev[(first - 1) - first_prev:(n - 1) - first_prev]  # step j-1 output at q-1
        masks = [keys[0][1][None, :] <= (q - j + 1)[:, None]]
        for i in range(2, j):
            masks.append(keys[i - 1][1][None, :] == (q - j + i)[:, None])
        kvs = [kv for kv, _ in keys]

        def run(tk, hh, qq, kvs=kvs, masks=masks):
            return block(model, tk, hh, qq, lambda x: chain_attn(model, x, qq, kvs, masks))

        hj, (kj, vj) = (torch.utils.checkpoint.checkpoint(run, tok[first:], hp, q, use_reentrant=False)
                        if ckpt else run(tok[first:], hp, q))
        out.append((hj, first))
        keys.append(((kj, vj), q))
        h_prev, first_prev = hj, first
    return out


def ce_and_accept(model: MTP, h, tid, tp, grad: bool, chunk: int = 1024, tau: float = 1.0):
    """CE against the target top-K (renormalised, sharpened to temperature tau; tau 0 = one-hot on the
    target's top token) and expected acceptance, summed over rows. The draft is the head's argmax,
    accepted with probability P_target(draft), so the head must find the target's mode: soft
    targets (tau 1) mostly teach calibration, which acceptance does not reward."""
    tot = h.new_zeros((), dtype=torch.float32)
    acc = 0.0

    def f(hc, ti, tpc):
        lg = model.logits(hc).float()
        lq = lg.gather(1, ti) - torch.logsumexp(lg, -1, keepdim=True)
        if tau == 0:
            tt = torch.zeros_like(tpc)
            tt[:, 0] = 1.0
        else:
            tt = tpc.clamp_min(1e-8) ** (1.0 / tau)
            tt = tt / tt.sum(-1, keepdim=True)
        return -(tt * lq).sum()

    for s in range(0, h.shape[0], chunk):
        hc, ti, tpc = h[s:s + chunk], tid[s:s + chunk], tp[s:s + chunk]
        if grad:
            tot = tot + torch.utils.checkpoint.checkpoint(f, hc, ti, tpc, use_reentrant=False)
        else:
            lg = model.logits(hc).float()
            tot = tot + f(hc, ti, tpc)
            am = lg.argmax(-1, keepdim=True)
            acc += ((ti == am).float() * tpc).sum().item()
    return tot, acc


def seq_loss(model: MTP, mm, s: Seq, steps: int, beta: float, dev, grad: bool, tau: float = 1.0):
    tok, hb, tid, tp = load_seq(mm, s, dev)
    outs = chain_forward(model, tok, hb, s.n_prompt, steps, ckpt=grad)
    loss, wsum, per_step = 0.0, 0.0, []
    for j, (h, first) in enumerate(outs, 1):
        # entry at position p predicts token p+1: target row p. Keep answer predictions only.
        lo = max(first, s.n_prompt - 1)
        rows = slice(lo - first, s.n - 1 - first)
        hh = h[rows]
        if hh.shape[0] == 0:
            per_step.append((0.0, 0, 0.0))
            continue
        ce, acc = ce_and_accept(model, hh, tid[lo:s.n - 1], tp[lo:s.n - 1], grad, tau=tau)
        w = beta ** (j - 1)
        loss = loss + w * ce
        wsum += w * hh.shape[0]
        per_step.append((acc, hh.shape[0], float(ce)))
    return loss, wsum, per_step


@torch.no_grad()
def evaluate(model: MTP, mm, seqs: list[Seq], steps: int, dev) -> dict:
    model.eval()
    by: dict[str, np.ndarray] = {}
    for s in seqs:
        _, _, per = seq_loss(model, mm, s, steps, 1.0, dev, grad=False)
        a = by.setdefault(s.kind, np.zeros((steps, 3)))
        for j, (acc, n, ce) in enumerate(per):
            a[j] += (acc, n, ce)
    model.train()
    res = {k: (v[:, 0] / np.maximum(v[:, 1], 1)).round(4).tolist() for k, v in by.items()}
    tot = sum(by.values())
    res["all"] = (tot[:, 0] / np.maximum(tot[:, 1], 1)).round(4).tolist()
    res["ce_all"] = (tot[:, 2] / np.maximum(tot[:, 1], 1)).round(4).tolist()
    return res


def train(model: MTP, mm, train_seqs, hold_seqs, *, steps=5, beta=0.6, epochs=2.0, lr=3e-5,
          accum=8, dev="cuda", log=print, eval_every=250, max_opt_steps=0,
          init_fp32: dict | None = None, tau: float = 1.0):
    """Returns (history, {GGUF tensor name: trained fp32 weight}). init_fp32 (GGUF names) seeds the
    fp32 master weights, so an untrained head exports to the original bytes."""
    from dense_to_moe.mtp.qwen35_mtp import BLK, TRAINABLE
    names = [BLK + n for n in TRAINABLE]
    params = [model.p[n.replace(".", "_")] for n in TRAINABLE]
    for p in params:
        p.requires_grad_(True)
    master = [(init_fp32[g].float().to(p.device).clone() if init_fp32 and g in init_fp32
               else p.detach().float().clone()) for g, p in zip(names, params)]
    opt = torch.optim.AdamW(master, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    n_opt = int(len(train_seqs) * epochs / accum)
    if max_opt_steps:
        n_opt = min(n_opt, max_opt_steps)
    order = []
    rng = random.Random(0)
    while len(order) < n_opt * accum:
        o = train_seqs[:]
        rng.shuffle(o)
        order += o
    order = order[:n_opt * accum]
    history = {"init": evaluate(model, mm, hold_seqs, steps, dev)}
    log(f"[eval init] {history['init']}")
    t0, run_l, run_n, step = time.time(), 0.0, 0, 0
    for it, s in enumerate(order):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, wsum, _ = seq_loss(model, mm, s, steps, beta, dev, grad=True, tau=tau)
        if wsum == 0:
            continue
        (loss / (wsum * accum)).backward()
        run_l += loss.item() / wsum
        run_n += 1
        if (it + 1) % accum == 0:
            cur = lr * min(1.0, (step + 1) / 20) * 0.5 * (1 + math.cos(math.pi * step / max(1, n_opt)))
            for gr in opt.param_groups:
                gr["lr"] = cur
            for p, mp in zip(params, master):
                mp.grad = p.grad.float() if p.grad is not None else torch.zeros_like(mp)
                p.grad = None
            torch.nn.utils.clip_grad_norm_(master, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                for p, mp in zip(params, master):
                    p.copy_(mp.to(p.dtype))
            step += 1
            if step % 25 == 0:
                log(f"step {step}/{n_opt} loss {run_l / max(1, run_n):.4f} lr {cur:.2e} {time.time() - t0:.0f}s")
                run_l, run_n = 0.0, 0
            if step % eval_every == 0 or step == n_opt:
                history[f"step{step}"] = evaluate(model, mm, hold_seqs, steps, dev)
                log(f"[eval step {step}] {history[f'step{step}']}")
    return history, {g: mp.detach().cpu() for g, mp in zip(names, master)}
