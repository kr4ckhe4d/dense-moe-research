"""Top-k attention for the full-attention layers of Qwen3.5/3.8 hybrid models in transformers.

It measures what reading only part of the KV cache during decode costs in quality. It is
registered as attention implementation "topk". With no config set, or for a pass whose queries
are the whole sequence (a fresh prompt), it is SDPA unchanged. With a config set, each query gets
exact fp32 attention over a selected subset of the keys it can see.

The budget B is the number of KV rows a query reads, the forced sink and recent rows included.
Methods:
  full    every visible key, in the same fp32 path as the selections (the reference)
  oracle  the B keys with the highest exact attention probability, chosen per
            head   query head
            group  KV head, by the sum of its query heads' probabilities
            layer  query, one set for all heads, by the sum over all heads. llama.cpp's sparse
                   flash attention takes one index list per query (mask->ne[2] == 1).
  quest   whole pages of P keys, ranked by each page's Quest upper bound q+.kmax + q-.kmin
          (softmax over pages per query head, then summed as for oracle's granularity)
  stream  the first SINK keys and the latest B - SINK keys (StreamingLLM)
  sdpa    dense SDPA in the model's dtype (measures the numerical floor against full)
oracle and quest always keep each query's first SINK keys and last RECENT keys.
"""

from __future__ import annotations

import copy
from collections import defaultdict
from dataclasses import dataclass

import torch
import torch.nn.functional as F

SINK, RECENT, QCHUNK = 16, 64, 64
PROFILE_B = (256, 512, 1024, 2048, 4096, 8192)
NEG = float("-inf")


@dataclass(frozen=True)
class Cfg:
    name: str
    method: str              # full | oracle | quest | stream | sdpa
    budget: int = 0
    gran: str = "layer"      # head | group | layer
    page: int = 16
    only: int | None = None  # sparse in this model layer only, full elsewhere


FULL = Cfg("full", "full")


class _State:
    cfg: Cfg | None = None
    stats: dict | None = None  # model layer index -> accumulators, filled during a pass
    profile: bool = False      # in a full pass, record how much mass the top-B keys hold


STATE = _State()


def register(name: str = "topk") -> None:
    """Batch 1 without padding only: masks are never built (the attention is causal with the
    queries at the end of the keys), which keeps long chunked prefills from materializing them."""
    from transformers import AttentionInterface, AttentionMaskInterface
    AttentionInterface.register(name, topk_attention)
    AttentionMaskInterface.register(name, lambda *args, **kwargs: None)


def topk_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    assert query.shape[0] == 1, "batch 1 only"
    scaling = scaling if scaling is not None else query.shape[-1] ** -0.5
    cfg = STATE.cfg
    if cfg is None or cfg.method == "sdpa" or query.shape[2] == key.shape[2]:
        return _dense(query, key, value, scaling)
    return _attend(module, query, key, value, scaling, cfg)


def _dense(q, k, v, scaling: float):
    """SDPA in the model's dtype, causal with the queries at the end of the keys, through the
    flash / memory-efficient kernels (no mask tensor at any length)."""
    from torch.nn.attention.bias import causal_lower_right
    lq, lk = q.shape[2], k.shape[2]
    g = q.shape[1] // k.shape[1]
    if lq == 1:
        o = F.scaled_dot_product_attention(q, k, v, scale=scaling, enable_gqa=g > 1)
    else:
        if g > 1:
            k, v = k.repeat_interleave(g, 1), v.repeat_interleave(g, 1)
        if lq == lk:
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scaling)
        else:
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=causal_lower_right(lq, lk), scale=scaling)
    return o.transpose(1, 2).contiguous(), None


def _reduce(x: torch.Tensor, gran: str) -> torch.Tensor:
    """[hkv, g, c, n] scores -> the granularity's shared score (keepdim)."""
    if gran == "head":
        return x
    if gran == "group":
        return x.sum(1, keepdim=True)
    if gran == "layer":
        return x.sum((0, 1), keepdim=True)
    raise ValueError(gran)


def _page_bounds(kf: torch.Tensor, page: int) -> tuple[torch.Tensor, torch.Tensor]:
    hkv, lk, d = kf.shape
    npg = -(-lk // page)
    pad = npg * page - lk
    kmin = F.pad(kf, (0, 0, 0, pad), value=float("inf")).view(hkv, npg, page, d).amin(2)
    kmax = F.pad(kf, (0, 0, 0, pad), value=NEG).view(hkv, npg, page, d).amax(2)
    return kmin, kmax


def _select(method, cfg, s, p_full, qg, bounds, pos, ar, vis, scaling) -> torch.Tensor:
    """Boolean keep mask, broadcastable to s [hkv, g, c, lk]."""
    b = cfg.budget
    if method == "stream":
        return vis & ((ar[None, :] < SINK) | (ar[None, :] > pos[:, None] - (b - SINK)))
    forced = vis & ((ar[None, :] < SINK) | (ar[None, :] > pos[:, None] - RECENT))
    if method == "oracle":
        score = _reduce(p_full, cfg.gran).masked_fill(forced, float("inf"))
        idx = score.topk(min(b, score.shape[-1]), dim=-1).indices
        return torch.zeros_like(score, dtype=torch.bool).scatter_(-1, idx, True) & vis
    if method == "quest":
        kmin, kmax = bounds
        page, npg = cfg.page, kmin.shape[1]
        u = (torch.einsum("hgcd,hpd->hgcp", qg.clamp(min=0), kmax)
             + torch.einsum("hgcd,hpd->hgcp", qg.clamp(max=0), kmin)) * scaling
        last = (torch.arange(npg, device=u.device) + 1) * page - 1
        cand = last[None, :] <= pos[:, None]  # [c, npg] pages complete for this query
        score = _reduce(u.masked_fill(~cand, NEG).softmax(-1).nan_to_num(0.0), cfg.gran)
        nsel = max(0, (b - SINK - RECENT) // page)
        idx = score.topk(min(nsel, npg), dim=-1).indices
        pages = torch.zeros_like(score, dtype=torch.bool).scatter_(-1, idx, True) & cand
        keep = pages.repeat_interleave(page, dim=-1)[..., :s.shape[-1]]
        return (keep | forced) & vis
    raise ValueError(method)


def _profile(st: dict, p: torch.Tensor) -> None:
    """Mass the top-B keys hold in the full distribution, per granularity, for B in PROFILE_B."""
    hkv, g, c, lk = p.shape
    kmax = min(max(PROFILE_B), lk)
    st["prof_n"] += hkv * g * c
    top = p.topk(kmax, -1).values.cumsum(-1)  # [hkv, g, c, kmax]
    cums = {"head": top}
    for gran in ("group", "layer"):
        idx = _reduce(p, gran).topk(kmax, -1).indices
        cums[gran] = p.gather(-1, idx.expand(hkv, g, c, kmax)).cumsum(-1)
    for gran, cum in cums.items():
        for b in PROFILE_B:
            st[f"top_{gran}_{b}"] += cum[..., min(b, kmax) - 1].sum().item()
    # per query head (hkv * g, in the model's head order), at B = 1024 and 4096, head granularity
    for b in (1024, 4096):
        st[f"perhead_{b}"] = st[f"perhead_{b}"] + top[..., min(b, kmax) - 1].sum(-1).flatten().cpu()


@torch.no_grad()
def _attend(module, q, k, v, scaling: float, cfg: Cfg):
    _, h, lq, d = q.shape
    hkv, lk = k.shape[1], k.shape[2]
    g = h // hkv
    dev = q.device
    method = cfg.method if (cfg.only is None or module.layer_idx == cfg.only) else "full"
    kf, vf = k[0].float(), v[0].float()
    ar = torch.arange(lk, device=dev)
    bounds = _page_bounds(kf, cfg.page) if method == "quest" else None
    st = STATE.stats.setdefault(module.layer_idx, defaultdict(float)) if STATE.stats is not None else None
    out = torch.empty(lq, h, d, dtype=q.dtype, device=dev)
    for c0 in range(0, lq, QCHUNK):
        qg = q[0, :, c0:c0 + QCHUNK].float()
        c = qg.shape[1]
        qg = qg.reshape(hkv, g, c, d)
        pos = lk - lq + c0 + torch.arange(c, device=dev)  # absolute positions of these queries
        vis = ar[None, :] <= pos[:, None]
        s = torch.einsum("hgcd,hkd->hgck", qg, kf).mul_(scaling).masked_fill_(~vis, NEG)
        p_full = s.softmax(-1)
        if method == "full":
            p = p_full
            if STATE.profile and st is not None:
                _profile(st, p_full)
        else:
            keep = _select(method, cfg, s, p_full, qg, bounds, pos, ar, vis, scaling)
            p = s.masked_fill(~keep, NEG).softmax(-1)
            if st is not None:
                kept = (p_full * keep).sum(-1)  # [hkv, g, c] full-attention mass inside the selection
                st["n"] += kept.numel()
                st["mass"] += kept.sum().item()
                st["lt90"] += (kept < 0.9).sum().item()
                st["lt50"] += (kept < 0.5).sum().item()
                rows = keep.expand(hkv, g, c, lk).any(1).sum(-1)  # rows each KV head reads, per query
                st["rows"] += rows.float().sum().item()
                st["rows_n"] += rows.numel()
        o = torch.einsum("hgck,hkd->hgcd", p, vf)
        out[c0:c0 + c] = o.reshape(h, c, d).transpose(0, 1).to(q.dtype)
    return out.unsqueeze(0), None


def clone_cache(cache):
    """Copy of a hybrid DynamicCache that later passes can extend without touching the original.
    Attention layers share their tensors (DynamicLayer.update replaces them by torch.cat, never
    writes in place); linear-attention conv/recurrent states, updated in place, are cloned."""
    new = copy.copy(cache)
    new.layers = [_clone_layer(layer) for layer in cache.layers]
    return new


def _clone_layer(layer):
    m = copy.copy(layer)
    if type(layer).__name__ == "DynamicLayer":
        return m
    for k, v in vars(layer).items():
        if torch.is_tensor(v):
            setattr(m, k, v.clone())
        elif isinstance(v, dict):
            setattr(m, k, {i: (t.clone() if torch.is_tensor(t) else t) for i, t in v.items()})
    return m


def compare(ref: torch.Tensor, test: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-position KLD(ref || test) and top-1 agreement, from [n, V] logits."""
    lr, lt = ref.float().log_softmax(-1), test.float().log_softmax(-1)
    return (lr.exp() * (lr - lt)).sum(-1), ref.argmax(-1) == test.argmax(-1)
