"""Prefill, greedy decode and teacher-forced passes for the sparse-attention check.

For each long prompt: a dense prefill of the shared context, then per question a dense prefill of
its suffix and a dense greedy answer (SDPA, step by step, as a server would decode). Then the
answer is fed back in one teacher-forced pass per attention config. The prompt KV stays dense; the
answer's own KV entries are written under the config, as in sparse decoding. The reference is the
full config (fp32 attention over every key) in the same pass, so each config's KLD is the cost of
its selection alone.
"""

from __future__ import annotations

import json
import time

import torch

from .sparse_attn import FULL, PROFILE_B, STATE, Cfg, clone_cache, compare


def default_configs() -> list[Cfg]:
    cs = [Cfg("sdpa", "sdpa")]
    for gran in ("layer", "group"):
        cs += [Cfg(f"oracle-{gran}-{b}", "oracle", b, gran) for b in PROFILE_B]
    cs += [Cfg(f"oracle-head-{b}", "oracle", b, "head") for b in (512, 2048, 8192)]
    for gran in ("layer", "group"):
        cs += [Cfg(f"quest16-{gran}-{b}", "quest", b, gran, 16) for b in (512, 1024, 2048, 4096)]
    cs += [Cfg(f"quest64-layer-{b}", "quest", b, "layer", 64) for b in (1024, 4096)]
    cs += [Cfg(f"stream-{b}", "stream", b) for b in (2048, 8192)]
    return cs


def tail_configs() -> list[Cfg]:
    """Run 2: exact top-k with the tail estimated instead of dropped, against exact top-k alone."""
    cs = [Cfg("oracle-group-1024", "oracle", 1024, "group"), Cfg("oracle-group-4096", "oracle", 4096, "group"),
          Cfg("oracle-layer-4096", "oracle", 4096, "layer"),
          Cfg("kvq8", "quant", kv="q8_0"), Cfg("kvq4", "quant", kv="q4_0")]
    for tail, x in (("exact", "x"), ("mean", "c"), ("var", "v")):
        cs += [Cfg(f"tail{x}16-group-{b}", "oracle", b, "group", 16, tail=tail) for b in (1024, 4096)]
    cs += [Cfg("tailx16-group-8192", "oracle", 8192, "group", 16, tail="exact"),
           Cfg("tailc16-group-8192", "oracle", 8192, "group", 16, tail="mean"),
           Cfg("tailg16-group-4096", "oracle", 4096, "group", 16, tail="gauss"),
           Cfg("q4sel-group-4096", "oracle", 4096, "group", score="q4_0"),
           Cfg("tailq16-group-1024", "oracle", 1024, "group", 16, tail="exact", score="q4_0"),
           Cfg("tailq16-group-4096", "oracle", 4096, "group", 16, tail="exact", score="q4_0"),
           Cfg("mixq4-group-1024", "oracle", 1024, "group", tail="rows", score="q4_0"),
           Cfg("mixq4-group-4096", "oracle", 4096, "group", tail="rows", score="q4_0"),
           Cfg("tailx64-group-4096", "oracle", 4096, "group", 64, tail="exact"),
           Cfg("tailc64-group-4096", "oracle", 4096, "group", 64, tail="mean"),
           Cfg("tailc16-layer-4096", "oracle", 4096, "layer", 16, tail="mean")]
    for tail, x in (("unif", "u"), ("prop", "p")):
        cs += [Cfg(f"samp{x}-group-{b}-1024", "oracle", b, "group", tail=tail, samples=1024) for b in (1024, 4096)]
    cs += [Cfg("pageo16-group-4096", "pages", 4096, "group", 16, tail="mean", psel="oracle"),
           Cfg("pagec16-group-1024", "pages", 1024, "group", 16, tail="mean", psel="mean"),
           Cfg("pagec16-group-4096", "pages", 4096, "group", 16, tail="mean", psel="mean"),
           Cfg("pagec64-group-4096", "pages", 4096, "group", 64, tail="mean", psel="mean")]
    return cs


def layer_configs(attn_layers: list[int], budget: int = 512) -> list[Cfg]:
    return [Cfg(f"only{li}-oracle-layer-{budget}", "oracle", budget, "layer", only=li) for li in attn_layers]


class Runner:
    def __init__(self, model, eos_ids, prefill_chunk: int = 0):
        self.model = model
        self.base = model.get_decoder()
        self.lm = model.get_output_embeddings()
        self.dev = self.lm.weight.device
        self.eos = set(eos_ids)
        self.prefill_chunk = prefill_chunk

    @torch.no_grad()
    def _run(self, ids, start, cache):
        x = torch.tensor([ids], device=self.dev)
        pos = torch.arange(start, start + len(ids), device=self.dev)[None]
        out = self.base(input_ids=x, position_ids=pos, past_key_values=cache, use_cache=True)
        return out.last_hidden_state[0], out.past_key_values

    @torch.no_grad()
    def prefill(self, ids, cache=None, start: int = 0):
        """Dense pass over ids, appended to cache at position start. Returns the cache and the fp32
        logits at the last position."""
        STATE.cfg = None
        step = self.prefill_chunk or len(ids)
        h = None
        for s in range(0, len(ids), step):
            h, cache = self._run(ids[s:s + step], start + s, cache)
        return cache, self.lm(h[-1:]).float()[0]

    @torch.no_grad()
    def greedy(self, cache, first_logits, start: int, max_new: int) -> list[int]:
        STATE.cfg = None
        toks = [int(first_logits.argmax())]
        while len(toks) < max_new and toks[-1] not in self.eos:
            h, cache = self._run(toks[-1:], start + len(toks) - 1, cache)
            toks.append(int(self.lm(h[-1:]).float().argmax()))
        return toks

    @torch.no_grad()
    def teacher(self, cache, toks, start: int, cfg: Cfg, stats: bool = True):
        STATE.cfg, STATE.stats = cfg, ({} if stats else None)
        try:
            h, _ = self._run(toks, start, cache)
        finally:
            STATE.cfg = None
        st, STATE.stats = STATE.stats, None
        return self.lm(h).float(), st


def layer_summary(stats: dict) -> dict:
    out = {}
    for li, st in sorted(stats.items()):
        d = {}
        if st.get("n"):
            d.update(mass=st["mass"] / st["n"], lt90=st["lt90"] / st["n"], lt50=st["lt50"] / st["n"],
                     rows=st["rows"] / st["rows_n"])
        if st.get("tail_true"):
            d["tail_ratio"] = st["tail_est"] / st["tail_true"]
        if st.get("prof_n"):
            d.update({k: v / st["prof_n"] for k, v in st.items() if k.startswith("top_")})
            nq = st["prof_n"] / len(st["perhead_1024"])  # queries seen, per head
            d.update({k: (v / nq).tolist() for k, v in st.items() if k.startswith("perhead_")})
        out[str(li)] = d
    return out


def run_question(R: Runner, cache0, ctx_len: int, q: dict, configs: list[Cfg], profile: bool = True) -> dict:
    """q["answer_ids"], when present (an earlier run's dense answer), is fed instead of decoding again."""
    t0 = time.time()
    cq, first = R.prefill(q["suffix_ids"], cache=clone_cache(cache0), start=ctx_len)
    start = ctx_len + len(q["suffix_ids"])
    ans = q.get("answer_ids") or R.greedy(clone_cache(cq), first, start, q["max_new"])
    t_gen = time.time() - t0
    n = len(ans) - (1 if ans[-1] in R.eos else 0)
    res = {"answer_ids": ans, "n_cmp": n, "t_gen": t_gen, "first_match": int(first.argmax()) == ans[0]}
    if n < 1:
        return res
    feed, targets = ans[:n], ans[1:]
    t0 = time.time()
    STATE.profile = profile
    ref, st = R.teacher(clone_cache(cq), feed, start, FULL)
    STATE.profile = False
    tgt = torch.tensor(targets, device=ref.device)
    res["greedy_match"] = (ref[:len(targets)].argmax(-1) == tgt).float().mean().item() if targets else 1.0
    res["profile"] = layer_summary(st)
    res["configs"] = {}
    for cfg in configs:
        lg, st = R.teacher(clone_cache(cq), feed, start, cfg)
        kld, same = compare(ref, lg)
        div = (~same).nonzero()
        res["configs"][cfg.name] = {
            "kld": kld.mean().item(), "kld_p95": kld.quantile(0.95).item(), "kld_max": kld.max().item(),
            "top1": same.float().mean().item(), "first_div": int(div[0, 0]) if len(div) else n,
            "identical": bool(same.all()), "layers": layer_summary(st)}
        del lg
    res["t_cfg"] = time.time() - t0
    return res


def run_items(R: Runner, items: list[dict], configs: list[Cfg], layer_cfgs: list[Cfg], out_path: str,
              decode=None, log=print, on_item=None, profile: bool = True) -> None:
    done = set()
    try:
        for line in open(out_path):
            r = json.loads(line)
            done.add((r["item"], r["qid"]))
    except FileNotFoundError:
        pass
    for it in items:
        todo = [q for q in it["questions"] if (it["id"], q["qid"]) not in done]
        if not todo:
            continue
        ctx = it["context_ids"]
        t0 = time.time()
        cache0, _ = R.prefill(ctx)
        t_pre = time.time() - t0
        log(f"{it['id']}: prefill {len(ctx)} tokens in {t_pre:.1f}s")
        for q in todo:
            cfgs = configs + (layer_cfgs if q.get("layer_sweep") else [])
            res = run_question(R, cache0, len(ctx), q, cfgs, profile)
            res.update(item=it["id"], kind=it["kind"], target_len=it["target_len"], ctx_len=len(ctx),
                       qid=q["qid"], qkind=q["qkind"], expect=q.get("expect"), t_prefill=t_pre)
            if decode is not None:
                res["answer"] = decode(res["answer_ids"])
                if q.get("expect"):
                    res["correct"] = all(e in res["answer"] for e in q["expect"])
            with open(out_path, "a") as fh:
                fh.write(json.dumps(res) + "\n")
            c = res.get("configs", {})
            brief = " ".join(f"{k}={c[k]['kld']:.4f}" for k in (
                "sdpa", "oracle-layer-1024", "oracle-layer-4096", "quest16-layer-2048", "oracle-group-4096",
                "tailx16-group-4096", "tailc16-group-4096", "sampp-group-4096-1024", "pagec16-group-4096") if k in c)
            log(f"  {q['qid']}: {res['n_cmp']} tok, match {res.get('greedy_match', 0):.3f}, "
                f"gen {res['t_gen']:.0f}s cfg {res.get('t_cfg', 0):.0f}s | {brief}"
                + (f" | correct={res['correct']}" if "correct" in res else ""))
        del cache0
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if on_item is not None:
            on_item()
