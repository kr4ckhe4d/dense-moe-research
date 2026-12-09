"""Plumbing checks for the sparse-attention runner on a tiny random Qwen3.5 hybrid (CPU, fp32)."""

import pytest
import torch

transformers = pytest.importorskip("transformers")

from dense_to_moe.longctx.runner import Runner  # noqa: E402
from dense_to_moe.longctx.sparse_attn import FULL, Cfg, clone_cache, compare, register  # noqa: E402


@pytest.fixture(scope="module")
def runner():
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
    torch.manual_seed(0)
    register()
    cfg = Qwen3_5TextConfig(vocab_size=512, hidden_size=128, intermediate_size=256, num_hidden_layers=8,
                            num_attention_heads=4, num_key_value_heads=2, head_dim=256,
                            linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=32,
                            linear_value_head_dim=32, attn_implementation="topk")
    model = Qwen3_5ForCausalLM(cfg).float().eval()
    return Runner(model, eos_ids=[], prefill_chunk=0)


def full_logits(R, ids):
    with torch.no_grad():
        h = R.base(input_ids=torch.tensor([ids]), use_cache=False).last_hidden_state[0]
    return R.lm(h).float()


def test_teacher_full_matches_single_forward(runner):
    g = torch.Generator().manual_seed(1)
    prompt = torch.randint(0, 512, (600,), generator=g).tolist()
    ans = torch.randint(0, 512, (100,), generator=g).tolist()
    cache, last = runner.prefill(prompt)
    ref = full_logits(runner, prompt + ans)
    assert torch.allclose(last, ref[len(prompt) - 1], atol=1e-4)
    lg, _ = runner.teacher(clone_cache(cache), ans, len(prompt), FULL)
    assert (lg - ref[len(prompt):]).abs().max() < 1e-3
    # sdpa and keep-everything selections match the fp32 reference
    for cfg in (Cfg("sdpa", "sdpa"), Cfg("o", "oracle", 4096, "head"), Cfg("q", "quest", 4096, "layer", 16)):
        lg2, _ = runner.teacher(clone_cache(cache), ans, len(prompt), cfg)
        kld, same = compare(lg, lg2)
        assert kld.max() < 1e-6 and same.all(), cfg
    # the cache is untouched by the passes above
    lg3, _ = runner.teacher(clone_cache(cache), ans, len(prompt), FULL)
    assert torch.equal(lg, lg3)


def test_chunked_prefill_and_greedy(runner):
    g = torch.Generator().manual_seed(2)
    prompt = torch.randint(0, 512, (300,), generator=g).tolist()
    cache, last = runner.prefill(prompt)
    runner.prefill_chunk = 64
    cache_c, last_c = runner.prefill(prompt)
    runner.prefill_chunk = 0
    assert (last - last_c).abs().max() < 1e-3
    ans = runner.greedy(clone_cache(cache), last, len(prompt), 20)
    ref = full_logits(runner, prompt + ans)
    assert ref[len(prompt) - 1:-1].argmax(-1).tolist() == ans


def test_sparse_configs_run(runner):
    g = torch.Generator().manual_seed(3)
    prompt = torch.randint(0, 512, (700,), generator=g).tolist()
    ans = torch.randint(0, 512, (90,), generator=g).tolist()
    cache, _ = runner.prefill(prompt)
    ref, st = runner.teacher(clone_cache(cache), ans, len(prompt), FULL)
    for cfg in (Cfg("a", "oracle", 128, "layer"), Cfg("b", "oracle", 128, "group"), Cfg("c", "oracle", 128, "head"),
                Cfg("d", "quest", 256, "layer", 16), Cfg("e", "quest", 256, "group", 64), Cfg("f", "stream", 128),
                Cfg("g", "oracle", 128, "layer", only=3)):
        lg, st = runner.teacher(clone_cache(cache), ans, len(prompt), cfg)
        kld, _ = compare(ref, lg)
        assert torch.isfinite(lg).all() and kld.mean() > 0, cfg
        layers = [li for li, s in st.items() if s.get("n")]
        assert layers == ([3] if cfg.only == 3 else [3, 7]), (cfg, layers)
        for li in layers:
            rows = st[li]["rows"] / st[li]["rows_n"]
            if cfg.method == "oracle" and cfg.gran != "head":
                assert rows == pytest.approx(cfg.budget)
            assert 0 < st[li]["mass"] / st[li]["n"] < 1


def test_tail_estimates_exact_in_the_limit(runner):
    """Pages of one key make every page estimate exact, and sampling every tail row is exact."""
    g = torch.Generator().manual_seed(4)
    prompt = torch.randint(0, 512, (700,), generator=g).tolist()
    ans = torch.randint(0, 512, (90,), generator=g).tolist()
    cache, _ = runner.prefill(prompt)
    ref, _ = runner.teacher(clone_cache(cache), ans, len(prompt), FULL)
    for cfg in (Cfg("x", "oracle", 128, "group", 1, tail="exact"), Cfg("m", "oracle", 128, "group", 1, tail="mean"),
                Cfg("v", "oracle", 128, "layer", 1, tail="var"), Cfg("g", "oracle", 128, "group", 1, tail="gauss"),
                Cfg("u", "oracle", 128, "group", tail="unif", samples=10**9),
                Cfg("p", "oracle", 128, "layer", tail="prop", samples=10**9),
                Cfg("po", "pages", 128, "group", 1, tail="mean", psel="oracle"),
                Cfg("pc", "pages", 128, "group", 1, tail="mean", psel="mean")):
        lg, st = runner.teacher(clone_cache(cache), ans, len(prompt), cfg)
        kld, same = compare(ref, lg)
        assert kld.max() < 1e-5 and same.all(), (cfg.name, kld.max())
        for li in (3, 7):
            assert st[li]["tail_est"] == pytest.approx(st[li]["tail_true"], rel=1e-3), cfg.name


def test_tail_estimates_run(runner):
    g = torch.Generator().manual_seed(5)
    prompt = torch.randint(0, 512, (700,), generator=g).tolist()
    ans = torch.randint(0, 512, (90,), generator=g).tolist()
    cache, _ = runner.prefill(prompt)
    ref, _ = runner.teacher(clone_cache(cache), ans, len(prompt), FULL)
    base, _ = runner.teacher(clone_cache(cache), ans, len(prompt), Cfg("o", "oracle", 128, "group"))
    kb = compare(ref, base)[0].mean()
    for cfg in (Cfg("x", "oracle", 128, "group", 16, tail="exact"), Cfg("m", "oracle", 128, "group", 16, tail="mean"),
                Cfg("v", "oracle", 128, "group", 64, tail="var"), Cfg("g", "oracle", 128, "layer", 16, tail="gauss"),
                Cfg("u", "oracle", 128, "group", tail="unif", samples=64),
                Cfg("p", "oracle", 128, "group", tail="prop", samples=64),
                Cfg("pc", "pages", 128, "group", 16, tail="mean", psel="mean")):
        lg, st = runner.teacher(clone_cache(cache), ans, len(prompt), cfg)
        kld = compare(ref, lg)[0].mean()
        assert torch.isfinite(lg).all() and kld > 0, cfg.name
        for li in (3, 7):
            rows = st[li]["rows"] / st[li]["rows_n"]
            if cfg.method == "oracle" and cfg.tail in ("exact", "mean", "var", "gauss"):
                assert rows == pytest.approx(cfg.budget)  # the forced block is inside the budget
            if cfg.tail in ("unif", "prop"):
                assert cfg.budget < rows <= cfg.budget + 2 * cfg.samples
            if cfg.tail == "exact":
                assert st[li]["tail_est"] == pytest.approx(st[li]["tail_true"], rel=1e-4)
        if cfg.tail == "exact":  # right weights with page-mean values beat dropping the tail
            assert kld < kb, (kld, kb)


def test_quantized_kv_and_scorer(runner):
    from dense_to_moe.longctx.sparse_attn import _quant
    x = torch.randn(2, 50, 256, generator=torch.Generator().manual_seed(6))
    e8, e4 = (_quant(x, "q8_0") - x).abs().max(), (_quant(x, "q4_0") - x).abs().max()
    assert 0 < e8 < e4 < 0.5 and torch.equal(_quant(_quant(x, "q8_0"), "q8_0"), _quant(x, "q8_0"))
    g = torch.Generator().manual_seed(7)
    prompt = torch.randint(0, 512, (700,), generator=g).tolist()
    ans = torch.randint(0, 512, (90,), generator=g).tolist()
    cache, _ = runner.prefill(prompt)
    ref, _ = runner.teacher(clone_cache(cache), ans, len(prompt), FULL)
    k8 = compare(ref, runner.teacher(clone_cache(cache), ans, len(prompt), Cfg("q8", "quant", kv="q8_0"))[0])[0].mean()
    k4 = compare(ref, runner.teacher(clone_cache(cache), ans, len(prompt), Cfg("q4", "quant", kv="q4_0"))[0])[0].mean()
    assert 0 < k8 < k4
    # a scorer that keeps every row reads the exact rows only: exact attention
    lg, st = runner.teacher(clone_cache(cache), ans, len(prompt), Cfg("a", "oracle", 4096, "group", 16, tail="exact",
                                                                      score="q4_0"))
    assert compare(ref, lg)[0].max() < 1e-6
    lg, st = runner.teacher(clone_cache(cache), ans, len(prompt), Cfg("b", "oracle", 128, "group", 16, tail="exact",
                                                                      score="q4_0"))
    assert torch.isfinite(lg).all() and st[3]["rows"] / st[3]["rows_n"] == pytest.approx(128)
    # q4_0 copies for the rows left out: exact when nothing is left out, better than q4_0 everywhere
    lg, _ = runner.teacher(clone_cache(cache), ans, len(prompt), Cfg("c", "oracle", 4096, "group", tail="rows",
                                                                    score="q4_0"))
    assert compare(ref, lg)[0].max() < 1e-6
    lg, st = runner.teacher(clone_cache(cache), ans, len(prompt), Cfg("d", "oracle", 128, "group", tail="rows",
                                                                     score="q4_0"))
    km = compare(ref, lg)[0].mean()
    assert 0 < km < k4 and st[3]["tail_est"] / st[3]["tail_true"] == pytest.approx(1, abs=0.05), (km, k4)
