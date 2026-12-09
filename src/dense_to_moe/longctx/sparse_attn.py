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
  pages   whole pages of P keys, ranked by exact page mass (psel "oracle") or by the page's mean
          key (psel "mean"); with a tail estimate for the pages left out
oracle and quest always keep each query's first SINK keys and last RECENT keys.

Tail estimates (cfg.tail) add the keys a selection leaves out instead of dropping them, from
pages of P keys (complete pages below the recent block; the rows between are kept exactly):
  exact   each page's exact tail mass, with the mean value of its tail rows (a diagnostic: how
          good page-mean values are when the weights are right)
  mean    weight n * exp(q . mean key of the page's tail rows), mean value of those rows
  var     as mean, times exp(q^2 . per-channel key variance of the page / 2) (lognormal, diagonal)
  gauss   as mean, times exp(exact variance of the tail rows' scores / 2) (a diagnostic)
  unif    m tail rows sampled uniformly, each weighted by 1 / its sampling probability
  prop    m tail rows sampled in proportion to their exact probability (the best-case sampler)
  rows    every tail row, its score and value from copies of K and V quantized as cfg.score
The mean key and value of a page's tail rows come from page sums minus the kept rows, so they
need only stored page sums and the rows that were read.

cfg.score = "q4_0" or "q8_0" ranks the rows and weights the tail with scores from a copy of K
quantized like llama.cpp's cache types; the kept rows still use exact K and V.
Method "quant" is full attention over K and V quantized that way (a same-protocol yardstick).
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
    tail: str = ""           # exact | mean | var | gauss | unif | prop (see the module docstring)
    samples: int = 0         # tail rows to sample (unif, prop)
    psel: str = ""           # pages: oracle | mean
    score: str = ""          # q4_0 | q8_0: rank rows and weight the tail from a quantized copy of K
    kv: str = ""             # quant: q4_0 | q8_0 for K and V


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


def _quant(x: torch.Tensor, kind: str) -> torch.Tensor:
    """Round trip through llama.cpp's q8_0 / q4_0 blocks (32 values along the last dim, fp16 scale)."""
    xb = x.unflatten(-1, (-1, 32))
    if kind == "q8_0":
        d = xb.abs().amax(-1, keepdim=True) / 127
        q = (xb / d.clamp(min=1e-30)).round()
    elif kind == "q4_0":
        mx = xb.gather(-1, xb.abs().argmax(-1, keepdim=True))  # signed value of largest magnitude
        d = mx / -8
        q = torch.where(d != 0, (xb / d + 8.5).floor().clamp(0, 15), torch.full_like(xb, 8.0)) - 8
    else:
        raise ValueError(kind)
    return (q * d.half().float()).flatten(-2)


def _pages(kf: torch.Tensor, vf: torch.Tensor, page: int) -> dict:
    """K/V padded to whole pages (the padding is never visible) and per-page sums for the tail."""
    hkv, lk, d = kf.shape
    npg = -(-lk // page)
    pad = npg * page - lk
    kf, vf = F.pad(kf, (0, 0, 0, pad)), F.pad(vf, (0, 0, 0, pad))
    cnt = torch.full((npg,), float(page), device=kf.device)
    cnt[-1] = page - pad
    ksum = kf.view(hkv, npg, page, d).sum(2)
    kvar = (kf.square().view(hkv, npg, page, d).sum(2) / cnt[:, None] - (ksum / cnt[:, None]).square()).clamp_(min=0)
    return {"kf": kf, "vf": vf, "page": page, "npg": npg, "cnt": cnt, "ksum": ksum,
            "vsum": vf.view(hkv, npg, page, d).sum(2), "kvar": kvar}


def _select(method, cfg, s, p_full, qg, bounds, pos, ar, vis, forced, scaling, pg=None, edge=None) -> torch.Tensor:
    """Boolean keep mask, broadcastable to s [hkv, g, c, lk]."""
    b = cfg.budget
    if method == "stream":
        return vis & ((ar[None, :] < SINK) | (ar[None, :] > pos[:, None] - (b - SINK)))
    if method == "pages":
        page, npg = pg["page"], pg["npg"]
        j = torch.arange(npg, device=s.device)
        cand = ((j[None, :] + 1) * page > SINK) & (j[None, :] < (edge // page)[:, None])  # [c, npg]
        if cfg.psel == "oracle":
            score = _reduce(p_full, cfg.gran).unflatten(-1, (npg, page)).sum(-1)
        else:
            u = torch.einsum("hgcd,hpd->hgcp", qg, pg["ksum"] / pg["cnt"][:, None]) * scaling + pg["cnt"].log()
            score = _reduce(u.masked_fill(~cand, NEG).softmax(-1).nan_to_num(0.0), cfg.gran)
        score = score.masked_fill(~cand, NEG)
        nsel = max(0, (b - SINK - RECENT) // page)
        idx = score.topk(min(nsel, npg), dim=-1).indices
        pages = torch.zeros_like(score, dtype=torch.bool).scatter_(-1, idx, True) & cand
        return (pages.repeat_interleave(page, dim=-1) | forced) & vis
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


def _tail_pages(tail, s, p_full, keep, vis, qg, pg, scaling, s_tail=None):
    """Weights for the kept rows and for each page's tail rows, in units of the full softmax
    (exp(s - logsumexp s), which cancel in the ratio). Returns row weights [hkv, g, c, lk], weights
    per tail row of each page [hkv, g, c, npg] (they multiply the page's value sum; the kept rows'
    values are taken back out through the row weights), the denominator and the tail mass estimate
    [hkv, g, c]."""
    page, npg = pg["page"], pg["npg"]
    tl = vis & ~keep
    nt = tl.unflatten(-1, (npg, page)).sum(-1).float()  # tail rows per page, keep's leading dims
    if tail == "exact" and s_tail is None:
        w = (p_full * tl).unflatten(-1, (npg, page)).sum(-1)
    elif tail == "exact":  # per-row weights from the scorer's scores
        w = ((s_tail - s.logsumexp(-1, keepdim=True)).exp() * tl).unflatten(-1, (npg, page)).sum(-1)
    else:
        kept_s = torch.where(keep & vis, s, 0.0).unflatten(-1, (npg, page)).sum(-1)
        mu = (torch.einsum("hgcd,hpd->hgcp", qg, pg["ksum"]) * scaling - kept_s) / nt.clamp(min=1)
        logw = mu
        if tail == "var":
            logw = logw + 0.5 * scaling ** 2 * torch.einsum("hgcd,hpd->hgcp", qg.square(), pg["kvar"])
        elif tail == "gauss":
            s2 = torch.where(tl, s, 0.0).square().unflatten(-1, (npg, page)).sum(-1) / nt.clamp(min=1)
            logw = logw + 0.5 * (s2 - mu.square()).clamp(min=0)
        elif tail != "mean":
            raise ValueError(tail)
        lse = s.logsumexp(-1, keepdim=True)
        w = torch.where(nt > 0, nt * (logw - lse).exp(), 0.0)
    r = torch.where(nt > 0, w / nt.clamp(min=1), 0.0)
    wrow = torch.where(keep & vis, p_full - r.repeat_interleave(page, dim=-1), 0.0)
    return wrow, r, (p_full * keep).sum(-1) + w.sum(-1), w.sum(-1)


def _sample(cfg, p_full, keep, vis, gen):
    """Kept rows plus tail rows sampled at random, each weighted by 1 / its sampling probability.
    Returns row weights [hkv, g, c, lk], the rows read and the tail mass estimate [hkv, g, c]."""
    tl = vis & ~keep
    if cfg.tail == "unif":
        pi = (cfg.samples / tl.sum(-1, keepdim=True).clamp(min=1)).clamp(max=1.0).float().expand(tl.shape)
    elif cfg.tail == "prop":
        qp = _reduce(p_full, cfg.gran) * tl
        pi = (cfg.samples * qp / qp.sum(-1, keepdim=True).clamp(min=1e-30)).clamp(max=1.0)
    else:
        raise ValueError(cfg.tail)
    pick = tl & (torch.rand(tl.shape, generator=gen, device=tl.device) < pi)
    wt = torch.where(pick, p_full / pi.clamp(min=1e-30), 0.0)
    return torch.where(keep & vis, p_full, 0.0) + wt, keep | pick, wt.sum(-1)


@torch.no_grad()
def _attend(module, q, k, v, scaling: float, cfg: Cfg):
    _, h, lq, d = q.shape
    hkv, lk = k.shape[1], k.shape[2]
    g = h // hkv
    dev = q.device
    sparse = cfg.only is None or module.layer_idx == cfg.only
    method = cfg.method if sparse else "full"
    tail = cfg.tail if sparse else ""
    kf, vf = k[0].float(), v[0].float()
    if method == "quant":
        kf, vf, method = _quant(kf, cfg.kv), _quant(vf, cfg.kv), "full"
    pg = None
    if method == "pages" or tail in ("exact", "mean", "var", "gauss"):
        pg = _pages(kf, vf, cfg.page)
        kf, vf = pg["kf"], pg["vf"]
    ar = torch.arange(kf.shape[1], device=dev)
    bounds = _page_bounds(kf, cfg.page) if method == "quest" else None
    kq = _quant(kf, cfg.score) if (sparse and cfg.score) else None
    if tail == "rows" and kq is None:
        raise ValueError("tail 'rows' needs cfg.score")
    vq = _quant(vf, cfg.score) if (sparse and tail == "rows") else None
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
            if STATE.profile and st is not None:
                _profile(st, p_full)
            o = torch.einsum("hgck,hkd->hgcd", p_full, vf)
        else:
            edge = None
            if pg is not None:  # the forced recent block starts on a page boundary
                edge = (pos - RECENT + 1).div(pg["page"], rounding_mode="floor") * pg["page"]
                forced = vis & ((ar[None, :] < SINK) | (ar[None, :] >= edge[:, None]))
            else:
                forced = vis & ((ar[None, :] < SINK) | (ar[None, :] > pos[:, None] - RECENT))
            s_sc = p_sc = None
            if kq is not None:  # the scorer: every row's score from the quantized copy of K
                s_sc = torch.einsum("hgcd,hkd->hgck", qg, kq).mul_(scaling).masked_fill_(~vis, NEG)
                p_sc = s_sc.softmax(-1)
            keep = _select(method, cfg, s, p_full if p_sc is None else p_sc, qg, bounds, pos, ar, vis, forced,
                           scaling, pg, edge)
            read, est = keep, None
            if tail in ("unif", "prop"):
                gen = torch.Generator(device=dev).manual_seed(1_000_003 * module.layer_idx + c0)
                wt, read, est = _sample(cfg, p_full, keep, vis, gen)
                o = torch.einsum("hgck,hkd->hgcd", wt, vf) / wt.sum(-1, keepdim=True)
            elif tail == "rows":  # kept rows exact, the rest from the quantized copies
                wk = torch.where(keep & vis, p_full, 0.0)
                wq = torch.where(vis & ~keep, (s_sc - s.logsumexp(-1, keepdim=True)).exp(), 0.0)
                o = (torch.einsum("hgck,hkd->hgcd", wk, vf) + torch.einsum("hgck,hkd->hgcd", wq, vq)) / (
                    wk.sum(-1) + wq.sum(-1))[..., None]
                est = wq.sum(-1)
            elif tail:
                wrow, r, den, est = _tail_pages(tail, s, p_full, keep, vis, qg, pg, scaling, s_sc)
                o = (torch.einsum("hgck,hkd->hgcd", wrow, vf)
                     + torch.einsum("hgcp,hpd->hgcd", r, pg["vsum"])) / den[..., None]
            else:
                o = torch.einsum("hgck,hkd->hgcd", s.masked_fill(~keep, NEG).softmax(-1), vf)
            if st is not None:
                kept = (p_full * keep).sum(-1)  # [hkv, g, c] full-attention mass inside the selection
                st["n"] += kept.numel()
                st["mass"] += kept.sum().item()
                st["lt90"] += (kept < 0.9).sum().item()
                st["lt50"] += (kept < 0.5).sum().item()
                rows = read.expand(hkv, g, c, s.shape[-1]).any(1).sum(-1)  # rows each KV head reads, per query
                st["rows"] += rows.float().sum().item()
                st["rows_n"] += rows.numel()
                if est is not None:  # estimated against true mass outside the selection
                    st["tail_true"] += (1 - kept).sum().item()
                    st["tail_est"] += est.sum().item()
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
