"""PyTorch port of llama.cpp's qwen35 MTP block (src/models/qwen35.cpp, graph_mtp), for fine-tuning.

Qwen3.8-27B: one MTP block (blk.64), dense gated attention + SwiGLU FFN, sharing token_embd and
output with the target. Weights are read from the GGUF with llama.cpp's names and conventions
(RMSNorm weights as stored, i.e. already the multipliers llama.cpp uses), so a trained block is
written back into the same GGUF without any HF <-> GGUF mapping.

What the block computes for an entry at position k (llama.cpp's MTP context):
  in:  token x_k, and h = the target's h_nextn at k-1 (final hidden state after output_norm)
  e  = rms(embd[x_k]) * enorm ;  hn = rms(h) * hnorm
  r  = eh_proj([e ; hn])                                   (concat order: e first)
  a  = gated attention(rms(r) * attn_norm), q/k RMS-normed per head, NeoX rope on 64 of 256 dims
  r += a ;  r += ffn(rms(r) * post_attention_norm)
  h' = rms(r) * shared_head_norm  -> logits = output(h'), predicts x_{k+1}
A chained draft step feeds h' back in as the next entry's h (common/speculative.cpp, draft-mtp).

The chained-step attention pattern follows train/train.py `chain_heads` of
github.com/zengjiajun0623/qwen4-mtp-chaintune (Apache-2.0), which trained the Qwen4-35B-A3B head the
same way: step j at position q attends the step-1 entries at positions <= q-j+1, its own chain, and
itself.
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


N_EMBD, N_HEAD, N_KV, HEAD, N_ROT, N_FF = 5120, 24, 4, 256, 64, 17408
EPS, ROPE_BASE = 1e-6, 1e7
BLK = "blk.64."
TRAINABLE = [
    "nextn.enorm.weight", "nextn.hnorm.weight", "nextn.eh_proj.weight",
    "attn_norm.weight", "attn_q.weight", "attn_q_norm.weight", "attn_k.weight", "attn_k_norm.weight",
    "attn_v.weight", "attn_output.weight", "post_attention_norm.weight",
    "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight", "nextn.shared_head_norm.weight",
]
SHARED = ["token_embd.weight", "output.weight"]


def load_gguf_tensors(path: str, names: list[str]) -> dict[str, torch.Tensor]:
    """Dequantized fp32 tensors, torch layout ([out, in] for matrices)."""
    sys.path.insert(0, os.environ.get("GGUF_PY", os.path.expanduser("~/llama.cpp/gguf-py")))
    import gguf
    from gguf.quants import dequantize

    r = gguf.GGUFReader(path)
    want, out = set(names), {}
    for t in r.tensors:
        if t.name in want:
            a = dequantize(t.data, t.tensor_type).astype(np.float32)
            out[t.name] = torch.from_numpy(a.reshape([int(x) for x in reversed(t.shape)]))
    missing = [n for n in names if n not in out]
    assert not missing, missing
    return out


def rms(x: torch.Tensor, w: torch.Tensor | None = None) -> torch.Tensor:
    y = x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + EPS).to(x.dtype)
    return y if w is None else y * w


class MTP(nn.Module):
    def __init__(self, weights: dict[str, torch.Tensor], dtype=torch.bfloat16) -> None:
        super().__init__()
        self.p = nn.ParameterDict({n.replace(".", "_"): nn.Parameter(weights[BLK + n].to(dtype))
                                   for n in TRAINABLE})
        self.register_buffer("embd", weights["token_embd.weight"].to(dtype), persistent=False)
        self.register_buffer("out", weights["output.weight"].to(dtype), persistent=False)
        j = torch.arange(N_ROT // 2, dtype=torch.float64)
        self.register_buffer("inv_freq", (ROPE_BASE ** (-2 * j / N_ROT)).float(), persistent=False)

    def w(self, n: str) -> torch.Tensor:
        return self.p[n.replace(".", "_")]

    def rope(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """x [T, H, HEAD]. Text positions are equal in every imrope section, so this is NeoX rope on
        the first N_ROT dims (pairs i, i + N_ROT/2)."""
        ang = pos[:, None].float() * self.inv_freq[None, :]
        c, s = ang.cos()[:, None, :].to(x.dtype), ang.sin()[:, None, :].to(x.dtype)
        x1, x2, rest = x[..., :N_ROT // 2], x[..., N_ROT // 2:N_ROT], x[..., N_ROT:]
        return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s, rest], -1)

    def attn(self, x, pos, ctx=None):
        """ctx = (k_ctx, v_ctx, mask [T, n_ctx]) of earlier entries a chained step may attend."""
        T = x.shape[0]
        qf = (x @ self.w("attn_q.weight").t()).view(T, N_HEAD, 2 * HEAD)
        q, gate = qf[..., :HEAD], qf[..., HEAD:].reshape(T, N_HEAD * HEAD)
        q = rms(q, self.w("attn_q_norm.weight"))
        k = rms((x @ self.w("attn_k.weight").t()).view(T, N_KV, HEAD), self.w("attn_k_norm.weight"))
        v = (x @ self.w("attn_v.weight").t()).view(T, N_KV, HEAD)
        q, k = self.rope(q, pos), self.rope(k, pos)
        kv = (k, v)
        scale = 1.0 / math.sqrt(HEAD)
        if ctx is None:
            o = F.scaled_dot_product_attention(q.transpose(0, 1)[None], k.transpose(0, 1)[None],
                                               v.transpose(0, 1)[None], is_causal=True, scale=scale,
                                               enable_gqa=True)
        else:
            kc, vc, cmask = ctx
            kk, vv = torch.cat([kc, k], 0), torch.cat([vc, v], 0)
            mask = torch.cat([cmask, torch.eye(T, dtype=torch.bool, device=x.device)], 1)
            o = F.scaled_dot_product_attention(q.transpose(0, 1)[None], kk.transpose(0, 1)[None],
                                               vv.transpose(0, 1)[None], attn_mask=mask[None, None],
                                               scale=scale, enable_gqa=True)
        o = o[0].transpose(0, 1).reshape(T, N_HEAD * HEAD) * torch.sigmoid(gate)
        return o @ self.w("attn_output.weight").t(), kv

    def forward(self, tokens, h_prev, pos, ctx=None):
        """tokens [T] (x_k), h_prev [T, N_EMBD] (h at k-1), pos [T] (k).
        Returns (h' [T, N_EMBD] = the normed output a chained step reads, (k, v, pos))."""
        e = rms(self.embd[tokens], self.w("nextn.enorm.weight"))
        hn = rms(h_prev.to(e.dtype), self.w("nextn.hnorm.weight"))
        r = torch.cat([e, hn], -1) @ self.w("nextn.eh_proj.weight").t()
        a, (k, v) = self.attn(rms(r, self.w("attn_norm.weight")), pos, ctx)
        r = r + a
        x = rms(r, self.w("post_attention_norm.weight"))
        r = r + (F.silu(x @ self.w("ffn_gate.weight").t()) * (x @ self.w("ffn_up.weight").t())) \
            @ self.w("ffn_down.weight").t()
        return rms(r, self.w("nextn.shared_head_norm.weight")), (k, v, pos)

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        return h @ self.out.t()


def chain_heads(model: MTP, tok, hb, pos, n_steps: int):
    """Run n_steps chained draft steps over one sequence.

    tok [T] = x_1..x_T, hb [T] = target h at 0..T-1, pos [T] = 1..T. Step 1 is the ordinary MTP
    pass. Step j's entry at position q reads token q and the step-(j-1) output at q-1, and attends
    the step-1 entries at positions <= q-j+1 (the accepted context), the step-i entries (1 < i < j)
    at position q-j+i (its own chain) and itself. Returns [(h_j, offset)], offset = j-1 rows
    dropped from the front; h_j row r predicts the token after position pos[offset + r].
    """
    h, (k1, v1, p1) = model(tok, hb, pos)
    out, keys = [(h, 0)], [(k1, v1, p1)]
    for j in range(2, n_steps + 1):
        T = tok.shape[0] - (j - 1)
        if T <= 0:
            break
        q = pos[j - 1:]
        masks = [keys[0][2][None, :] <= (q - j + 1)[:, None]]
        for i in range(2, j):
            masks.append(keys[i - 1][2][None, :] == (q - j + i)[:, None])
        kc = torch.cat([kk for kk, _, _ in keys], 0)
        vc = torch.cat([vv for _, vv, _ in keys], 0)
        h, (kj, vj, pj) = model(tok[j - 1:], h[:-1], q, ctx=(kc, vc, torch.cat(masks, 1)))
        out.append((h, j - 1))
        keys.append((kj, vj, pj))
    return out


def read_dump(path: str, d: int = N_EMBD, k: int = 20):
    """Records of tools/mtp_dump: (start, tokens, h bf16 raw, tgt ids, tgt p, mtp ids, mtp p).
    Row r is sequence position start + r (start > 0 when the dump wrote only a window, -w)."""
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    off, recs = 0, []
    while off < len(mm):
        n, start = (int(x) for x in np.frombuffer(mm[off:off + 8], np.int32))
        p = off + 8
        toks = np.frombuffer(mm[p:p + 4 * n], np.int32); p += 4 * n
        hraw = np.frombuffer(mm[p:p + 2 * n * d], np.uint16).reshape(n, d); p += 2 * n * d
        tid = np.frombuffer(mm[p:p + 4 * n * k], np.int32).reshape(n, k); p += 4 * n * k
        tp = np.frombuffer(mm[p:p + 2 * n * k], np.float16).reshape(n, k); p += 2 * n * k
        mid = np.frombuffer(mm[p:p + 4 * n * k], np.int32).reshape(n, k); p += 4 * n * k
        mp = np.frombuffer(mm[p:p + 2 * n * k], np.float16).reshape(n, k); p += 2 * n * k
        recs.append((start, toks, hraw, tid, tp, mid, mp))
        off = p
    return recs


def bf16_to_f32(hraw: np.ndarray) -> torch.Tensor:
    return torch.from_numpy((hraw.astype(np.uint32) << 16).view(np.float32))
