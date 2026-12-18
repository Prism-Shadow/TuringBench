"""Make sure the cyclic-menu optimization has no cross-menu attention or position leakage."""

import pytest

MESSAGES = (
    [[1, 4, 7, 11, 2], [1, 4, 7, 12, 14, 2], [1, 4, 7, 13, 1, 8, 2]],
    [[1, 3, 4, 5, 6, 7], [1, 3, 4, 5, 7], [1, 3, 4, 5, 1, 1, 7]],
)


def fixture():
    np = pytest.importorskip("numpy")
    from turingbench.origin import choice_shared as c

    return np, c


def test_each_visible_history_reconstructs_exactly():
    np, c = fixture()
    values = [c.split(q) for q in MESSAGES]
    ids, pos, seg, ends = c.layout(values, 0)
    assert ids.shape == pos.shape == seg.shape and ids.shape[1] % 8 == 0
    for i, rows in enumerate(MESSAGES):
        for j, sentence in enumerate(rows):
            visible = (seg[i] == 0) | (seg[i] == j + 1)
            assert ids[i, visible].tolist() == sentence
            assert np.array_equal(pos[i, visible], np.arange(len(sentence)))
            assert ids[i, ends[j]] == sentence[-1] and seg[i, ends[j]] == j + 1
    for rows in ([[1, 2], [2, 3]], [[1, 2], [1, 2]], [[1, 2], [1, 2, 3]]):
        with pytest.raises(ValueError):
            c.split(rows)


def test_ordinary_distribution_audit():
    np, _ = fixture()
    pytest.importorskip("scipy")
    from turingbench.origin.order_study import discrepancy

    orders = np.array([np.roll(np.arange(11), i) for i in range(11)])
    z = np.full((11, 11), -10.0)
    z[orders == 0] = -0.2
    row = dict(orders=orders, regular=z, shared=z)
    ok = discrepancy([row])
    assert ok["same"] == 1 and ok["max_tv"] == 0
    wrong = discrepancy([dict(row, shared=np.roll(z, 1, axis=1))])
    assert wrong["same"] == 0 and wrong["mean_tv"] > 0.98
    with pytest.raises(ValueError):
        discrepancy([dict(row, orders=np.arange(121).reshape(11, 11))])


def test_only_self_visible_for_padding_and_no_sibling_connection():
    _, c = fixture()
    torch = pytest.importorskip("torch")
    ids, pos, seg, ends = c.layout([c.split(q) for q in MESSAGES], 0)
    mask = c.mask_for(torch.as_tensor(seg)).numpy()
    for i, row in enumerate(seg):
        for j, stage in enumerate(row):
            keep = mask[i, 0, j]
            if stage < 0:
                assert keep.sum() == 1 and keep[j]
            else:
                seen = ids[i, keep].tolist()
                assert seen == MESSAGES[i][max(stage - 1, 0)][: pos[i, j] + 1]
                assert not keep[j + 1 :].any()


@pytest.mark.parametrize("family", ["qwen3", "phi3"])
def test_packed_and_independent_next_token_logits_match(family):
    _, c = fixture()
    torch = pytest.importorskip("torch")
    tr = pytest.importorskip("transformers")
    if not hasattr(tr, "Qwen3ForCausalLM") or not hasattr(tr, "Phi3ForCausalLM"):
        pytest.skip("The research checkpoint families are not installed")
    params = dict(
        vocab_size=32,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=48,
        max_position_embeddings=512,
        head_dim=8,
        pad_token_id=0,
        eos_token_id=2,
        bos_token_id=1,
        attention_dropout=0.0,
        attn_implementation="sdpa",
    )
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.manual_seed(729)
        if family == "qwen3":
            model = tr.Qwen3ForCausalLM(tr.Qwen3Config(**params)).eval()
        else:
            model = tr.Phi3ForCausalLM(tr.Phi3Config(**params, sliding_window=512)).eval()
        groups = [c.split(q) for q in MESSAGES]
        given = c.logits(model, groups, 0, "cpu")
        for i, group in enumerate(MESSAGES):
            for j, row in enumerate(group):
                actual = model(input_ids=torch.tensor([row]), use_cache=False, logits_to_keep=1).logits
                torch.testing.assert_close(given[i, j], actual[0, -1], atol=1e-6, rtol=1e-5)
        changed = [list(t) for t in MESSAGES[0]]
        changed[1][3] = 19
        other = c.logits(model, [c.split(changed), groups[1]], 0, "cpu")
        assert not torch.allclose(given[0, 1], other[0, 1])
        torch.testing.assert_close(given[0, [0, 2]], other[0, [0, 2]])
        torch.testing.assert_close(given[1], other[1])
