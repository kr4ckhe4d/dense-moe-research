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
