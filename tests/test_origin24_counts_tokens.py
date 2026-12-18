"""No downloads. Compare short Qwen3 continuation logits to one-token-at-a-time causality checks."""

from types import SimpleNamespace

import pytest

from turingbench.origin import counts as c
from turingbench.origin import counts_tokens as tt


class TestVocabulary:
    __test__ = False
    pad_token_id = 0
    eos_token_id = 2

    def encode(self, s, **kw):
        return [4 + c.CHOICES.index(s)]

    def decode(self, codes, **kw):
        return "".join({4: "人类", 5: "模型", 6: "\n来源判断　", 7: "测量"}.get(i, "x") for i in codes)

    def __call__(self, examples, **kw):
        return dict(input_ids=examples)


def test_responses_never_include_reserved_tokens():
    tool = tt.Chinese(TestVocabulary())
    assert tool.ids == (4, 5)
    assert tool.encode([([1, 3], [6])]) == [([1, 3], [6])]
    for x, y in (([], [6]), ([1], []), ([0, 1], [6]), ([1], [2]), ([1] * 511, [6])):
        with pytest.raises(ValueError):
            tool.encode([(x, y)])


def small(torch):
    tr = pytest.importorskip("transformers")
    if not hasattr(tr, "Qwen3ForCausalLM"):
        pytest.skip("Qwen3 implementation is unavailable")
    cfg = tr.Qwen3Config(
        vocab_size=32,
        hidden_size=32,
        head_dim=8,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=48,
        max_position_embeddings=512,
        pad_token_id=0,
        eos_token_id=2,
        bos_token_id=1,
        attention_dropout=0.0,
        attn_implementation="sdpa",
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(71284)
        return tr.Qwen3ForCausalLM(cfg).eval()


TEST = [([1, 12, 8], [7, 6]), ([1, 20, 3, 12, 9], [7, 11, 15, 6]), ([1, 24, 2, 20], [6])]


def test_equal_weight_sft_loss_only_predicts_the_response_and_stop():
    torch = pytest.importorskip("torch")
    from turingbench.origin import counts_train as train

    codec = tt.Chinese(TestVocabulary())
    model = small(torch)
    batch = [(x, y + [4 + i % 2]) for i, (x, y) in enumerate(TEST)]
    loss = train.language_loss(model, batch, codec, "cpu")
    with torch.no_grad():
        parts = []
        for x, y in batch:
            logits = model(input_ids=torch.tensor([x + y]), use_cache=False).logits[0, len(x) - 1 :, :]
            ce = torch.nn.functional.cross_entropy(logits, torch.tensor(y + [2]), reduction="none")
            parts.append((ce[:-2].mean() + ce[-2] + ce[-1] * train.EOS_WEIGHT) / (2 + train.EOS_WEIGHT))
        assert loss.item() == pytest.approx(torch.stack(parts).mean().item(), rel=1e-5)
    loss.backward()
    assert torch.isfinite(model.lm_head.weight.grad).all()
    with pytest.raises(ValueError):
        train.language_loss(model, TEST, codec, "cpu")


@pytest.mark.parametrize("with_lora", [False, True])
def test_each_argmax_uses_only_earlier_verified_tokens(with_lora):
    torch = pytest.importorskip("torch")
    codec = tt.Chinese(TestVocabulary())
    model = small(torch)
    if with_lora:
        peft = pytest.importorskip("peft")
        params = peft.LoraConfig(
            r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"
        )
        model = peft.get_peft_model(model, params).eval()
        with torch.no_grad():
            for name, x in model.named_parameters():
                if "lora_B" in name:
                    x.fill_(0.15)
    rows = tt.predictions(model, codec, TEST, "cpu")
    mixed = tt.predictions(model, codec, TEST, "cpu", audit=[False, True, False])
    with torch.no_grad():
        for i, ((x, y), row) in enumerate(zip(TEST, rows, strict=True)):
            errors = 0
            for j in range(len(y) + 1):
                logits = model(input_ids=torch.tensor([x + y[:j]]), use_cache=False, logits_to_keep=1).logits[
                    0, -1
                ]
                if j < len(y):
                    errors += int(int(logits.argmax()) != y[j])
            assert row["margin"] == pytest.approx(float(logits[5] - logits[4]), abs=1e-6)
            assert row["corrections"] == errors
            assert row["tokens"] == len(y)
            assert row["margin"] == mixed[i]["margin"]
            assert mixed[i]["corrections"] == (errors if i == 1 else None)
    if with_lora:
        plain = model.merge_and_unload().eval()
        result = tt.predictions(plain, codec, TEST, "cpu")
        for x, y in zip(rows, result, strict=True):
            assert x["margin"] == pytest.approx(y["margin"], abs=1e-5)


def test_greedy_records_wrong_explanation_even_when_label_is_parseable():
    torch = pytest.importorskip("torch")
    codec = tt.Chinese(TestVocabulary())

    class Scripted:
        def __call__(self, input_ids, attention_mask, position_ids, past_key_values, **kw):
            idx = past_key_values or 0
            assert position_ids.shape == input_ids.shape
            assert input_ids.size(1) == (1 if idx else 2)
            assert attention_mask.size(1) == 2 + idx
            out = torch.zeros((3, 1, 10))
            for j, tokens in enumerate(([7, 6, 5, 2], [8, 6, 4, 2], [6, 2])):
                out[j, 0, tokens[idx] if idx < len(tokens) else 9] = 1
            return SimpleNamespace(logits=out, past_key_values=idx + 1)

    queries = [([1], [7, 6]), ([1, 9], [7, 6]), ([3, 1], [6])]
    p, q, r = tt.greedy(Scripted(), codec, queries, "cpu", limit=8)
    assert p["strict"] and p["exact"] and p["choice"] == 1 and p["length"] == 3
    assert not q["exact"] and q["choice"] == 0 and not q["text_exact"]
    assert r["stopped"] and r["exact"] and not r["strict"] and r["choice"] is None
    with pytest.raises(ValueError):
        tt.greedy(Scripted(), codec, queries, "cpu", limit=2)
