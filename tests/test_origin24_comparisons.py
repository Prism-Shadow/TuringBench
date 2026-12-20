"""Small invariance and negative-control fixtures. No source in this file is a historical example."""

from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")


def test_position_reversal_is_mapped_back_before_averaging():
    from turingbench.origin.agent_policy import combine, prepare, query

    r = dict(case="q", index=1, text="choose", options=["near", "far", "back"], observed=0, baseline=2)
    assert "observed" not in query(r) and "baseline" not in query(r)
    forwards, backwards = prepare(query(r))
    assert forwards[0] == backwards[0][::-1]
    # Both judgments favor the same underlying action.
    result = combine([([1, 2, 0], [3.0, 2.0, 1.0], 0.8), ([0, 2, 1], [0.0, 2.0, 4.0], 0.7)])
    assert result["choice"] == 1 and result["agrees"] == 1
    assert result["mass"] == 0.75 and sum(result["prob"]) == pytest.approx(1.0)
    shifted = combine([([0, 1], [3.0, 1.0], 0.8), ([1, 0], [3.0, 1.0], 0.8)])
    assert shifted["prob"] == [0.5, 0.5] and not shifted["agrees"]
    with pytest.raises(ValueError):
        combine([([0, 1], [0.0, 1.0], 1.0)])


def test_turn_instruction_preserves_roles_options_order_and_observations():
    from turingbench.origin.agent_policy import prepare, query
    from turingbench.origin.turn_prompt import AFTER, BEFORE, SENTENCES, intervention

    history = "YOU: " + SENTENCES["wait"] + " " + AFTER + "P3: hello"
    text = "X " + BEFORE + SENTENCES["wait"] + " " + AFTER + history
    raw = dict(case="one", index=3, text=text, options=["wait", "speak now"], actual=1)
    assert intervention(raw, "wait") == query(raw)
    for version, sentence in SENTENCES.items():
        q = intervention(raw, version)
        assert set(q) == {"case", "index", "options", "text"}
        assert not sentence or len(sentence.split()) == 16
        assert q["text"].partition(AFTER)[2] == history
        assert prepare(q)[0][0] == prepare(query(raw))[0][0]
        assert q == intervention(dict(raw, actual=0), version)
    with pytest.raises(ValueError):
        intervention(dict(raw, text=history), "neutral")


def test_turn_effect_weights_windows_but_forecasts_weight_events():
    from turingbench.origin.turn_prompt import evaluate, valid

    def window(group, decisions):
        return (
            group,
            [dict(actual=d) for d in decisions],
            [{"q25": {"wait": [0, 0.25, 1, 0.8], "neutral": [d, d, 0, 0.9]}} for d in decisions],
        )

    result = evaluate([window("a", [1]), window("b", [0, 0, 0])], "q25", "neutral", "demo")
    assert result["minus_wait"]["diff"] == 0.5
    assert result["minus_observed"]["diff"] == 0
    assert result["changed"] == 0.25 and result["wait_to_speak"] == 1
    assert result["score_auc"] == 1 and result["brier"] == 0
    with pytest.raises(ValueError):
        valid(dict(choice=1, prob=[0.8, 0.2], mass=0.99, agrees=1))
    with pytest.raises(ValueError):
        valid(dict(choice=1, prob=[0.7, 0.7], mass=0.99, agrees=1))


def test_order_balancing_recovers_action_preferences_and_position_artifacts():
    from turingbench.origin.order_study import orders, vote

    q = dict(case="task", index=2, options=list("ABC"), text="task")
    six = orders(q, "typing")
    assert len(set(map(tuple, six))) == 6
    positions = [[-3, -1, -5]] * 6
    by_letter = vote(six, positions, middle=True)
    assert by_letter["by_middle"] == [0, 1, 2]
    assert by_letter["agrees"] == pytest.approx(1 / 3)
    assert by_letter["prob"] == pytest.approx([1 / 3] * 3)
    semantic = [[-1 if j == 2 else -3 for j in order] for order in six]
    by_action = vote(six, semantic, middle=True)
    assert by_action["by_middle"] == [2, 2, 2] and by_action["choice"] == 2 and by_action["agrees"] == 1

    full = dict(q, options=list("ABCDEFGHIJK"))
    for slot in zip(*orders(full, "cycle"), strict=True):
        assert sorted(slot) == list(range(11))
    assert orders(full, "literal") == [list(range(11))]
    with pytest.raises(ValueError):
        orders(q, "literal")
    with pytest.raises(ValueError):
        vote(six, positions[:4], middle=True)


def test_mirrored_world_and_target_visibility():
    from turingbench.origin.agent_worlds import K, feedback, title_list, transform

    assert all(transform(transform(i, True), True) == i for i in range(121))
    with pytest.raises(ValueError):
        transform(121, False)
    state = dict(field=[50.0, 18.0], noise=[0.1], scale=100, actions=[0], displayed=[55])
    assert feedback(state, 0, 0) == 55
    assert feedback(state, 0, 1) == 23
    state["displayed"] = [0]
    with pytest.raises(ValueError):
        feedback(state, 0, 0)
    # Equal title scores put the target beyond the tie cutoff.
    graph = SimpleNamespace(out=[list(range(1, K + 2)), []])
    vectors = np.ones((K + 2, 3))
    choices = title_list(graph, vectors, 0, K + 1)
    assert len(choices) == K and choices[-1] == K + 1
    assert title_list(graph, vectors, 1, 0) == []


def test_crossed_reviews_require_all_votes_and_retain_clusters():
    from turingbench.origin.photo_review import two_way

    def panel(delta):
        return [(i, i + delta) for i in (1, 2, 3)]

    pairs = [("a", panel(1), panel(0)), ("b", panel(2), panel(1))]
    outcome = two_way(pairs)
    assert outcome["mean_diff"] == -1 and outcome["se"] == 0
    assert outcome["clusters"] == [2, 3, 6]
    with pytest.raises(ValueError):
        two_way([("a", panel(0), panel(1)[:2])])


def test_geometry_uses_only_other_author_groups():
    from turingbench.origin.graphic_study import repetition

    result = repetition(["a", "a", "b", "c"], [[0, 0], [0, 0], [1, 0], [1, 0]])
    assert result == dict(nearest=0.25, distance=0.4, duplicate=0.5)
    with pytest.raises(ValueError):
        repetition(["a", "a"], [[0], [1]])


def test_reading_deletion_and_matched_human_scoring():
    from turingbench.origin.grounded import evidence_edits
    from turingbench.origin.grounded_review import compare, f1, measurement

    s = "A long opening sentence explains the arrangement of the collection. "
    t = "The largest painting hangs in the north hall. "
    u = "A very long description mentions the drawings and six sculptures."
    edited = evidence_edits(
        s + t + u, "Where is the largest painting?", ["north hall", "north hall", "the north hall"]
    )
    assert edited is not None and "north hall" not in edited[0] and "north hall" in edited[1]
    assert evidence_edits(s + t + u, "Where is the north hall?", ["north hall"]) is None
    assert evidence_edits(s + t + t + u, "Where?", ["north hall"]) is None
    result = compare(["Blue", "Blue", "Cyan"], "Blue")
    assert result["human_em"] == pytest.approx(2 / 3)
    assert result["model_em"] == 1 and result["error_floor"] == pytest.approx(1 / 3)
    assert result["match_any"] == 1 and result["difference_f1"] == pytest.approx(1 / 3)
    assert f1(["红", "红"], ["红", "蓝"]) == 0.5
    row = dict(passages=dict(base=s), impossible=True, lures=["collection"])

    def score(answer):
        return measurement(row, "base", dict(clipped=False, answer=answer))

    assert not score("")["abstain"] and not score("")["returned"]
    assert score("NO_ANSWER")["abstain"] and not score("NO_ANSWER")["outside_span"]
    assert score("collection")["copied_lure"] and not score("collection")["outside_span"]
    assert score("no answer")["abstain_broad"] and not score("no answer")["abstain"]
    assert score("invented")["outside_span"]


def test_guarded_graphics_and_reading_prompt_budgets():
    from turingbench.origin.challenge_generate import process, query, request
    from turingbench.origin.charts import parse_design

    r = dict(instruction="Theme", max_tokens=1152, context="", lang="zxx", task="layout", case="theme")
    assert query(r) == ("Theme", 1152)
    assert process(r, "  body { color: blue; } ") == "body { color: blue; }"
    value = parse_design(
        '{"mark":"bar","data":{"url":"https://example.invalid"},"opacity":3,"grid_y":true}', {}
    )
    assert value == {"mark": "bar", "grid_y": True}
    with pytest.raises(ValueError):
        parse_design('{"mark":"html"}', {})
    r1 = dict(task="extract", case="first", sample_seed="same", max_tokens=96, instruction="first")
    r2 = dict(r1, case="second", instruction="second")
    assert request(r1, "glm9")["seed"] == request(r2, "glm9")["seed"]
    assert request(r1, "glm9")["messages"] != request(r2, "glm9")["messages"]


def test_prevalence_uses_only_one_response_per_group_and_keeps_abstentions():
    from turingbench.origin.alert_study import PRIORS, bounds, count, pick, scenarios

    cases = {"A": "same", "B": "same", "C": "other"}
    chosen = pick("study", cases)
    assert chosen == pick("study", dict(reversed(list(cases.items()))))
    assert len(chosen) == 2 and "C" in chosen
    assert bounds(0, 50, 1) == pytest.approx([0, 1 - (0.025 ** (1 / 50))])
    assert bounds(50, 50, 1) == pytest.approx([0.025 ** (1 / 50), 1])
    assert bounds(0, 50, 4)[1] > bounds(0, 50, 1)[1] > 0

    answers = {}
    for c in chosen:
        answers[c] = {
            "human": dict.fromkeys(PRIORS, "human" if c == "C" else "uncertain"),
            "m": {p: "model" if p > 10 else "uncertain" for p in PRIORS},
        }
    tally = count(chosen, answers, ["human", "m"], True)
    assert tally["simultaneous_rates"] == 20
    estim = {(t["prevalence"], t["setting"]): t for t in scenarios(tally)}
    assert len(estim) == 9
    r = estim[10, 50]
    assert r["uncertain_per_1000"] == pytest.approx(450)
    assert r["model"]["correct_per_1000"] == 100
    assert r["model"]["precision"] == 1
    assert 0 < r["model"]["interval"][0] < 0.1
    assert estim[10, 10]["model"]["precision"] is None
    assert estim[10, 10]["model"]["interval"] is None
    assert estim[10, 10]["uncertain_per_1000"] == pytest.approx(550)
    with pytest.raises(ValueError):
        count(["C", "C"], answers, ["human", "m"], True)


def test_prior_shift_and_confidence_use_the_same_refusal_logic_as_single_inputs():
    from turingbench.origin import (
        decision,
        evidence,
        short_inputs,
        short_study,
        short_text,
    )

    items = short_inputs.inputs("personal-essay")
    found = False
    for views in items.values():
        q = views["native"]
        if "removed" not in q:  # Calibration rows do not trigger a second pass.
            continue
        _, _, result, _ = short_study.evaluate("review", "personal-essay", q)
        if result == "model":
            calibration = short_text.mapping(short_study.config("personal-essay"), q["desc"])
            base = evidence.calibrated(q["margin"], calibration)
            actual = evidence.calibrated(q["margin"], calibration, 0.01)
            if actual >= 0.8:
                continue
            r = short_study.evaluate("review", "personal-essay", q, prior=0.01)
            assert r[0] == base and r[2:] == decision.decide(calibration, base, actual, [])
            assert r[2] == "uncertain"
            found = True
            break
    assert found


def test_output_limit_rerun_changes_only_length_and_preserves_generator_seed(monkeypatch):
    from turingbench.origin import budget

    msg = {"max_tokens": 512, "seed": 7, "messages": [{"role": "user", "content": "write a line"}]}
    monkeypatch.setattr(budget.generator, "request", lambda task, name: msg)
    monkeypatch.setattr(budget.generator, "process", lambda task, content: content.strip())
    original = {"model": "glm9", "input_tokens": 23, "answer": "A"}
    task = {"case": "example"}
    calls = budget.messages(task, "glm9", original)
    assert calls["repeat"] == msg
    assert calls["relaxed"] == dict(msg, max_tokens=1440)

    def answer(query):
        first = query["max_tokens"] == 512
        return {
            "choices": [
                {
                    "finish_reason": "length" if first else "stop",
                    "message": {"content": "A" if first else "A longer version."},
                }
            ],
            "usage": {"prompt_tokens": 23, "completion_tokens": 512 if first else 781},
        }

    out = budget.replay_one(answer, (task, original, calls, "test"))
    assert out["same"] and out["prefix"]
    assert out["content"]["repeat"]["clipped"] and not out["content"]["relaxed"]["clipped"]
    with pytest.raises(ValueError):
        budget.messages(task, "glm9", dict(original, input_tokens=800))
    assert not budget.response("", "en")["readable"]
    row = {"group": "a", "repeat": {"metric": 2, "missing": None}, "relaxed": {"metric": 5, "missing": 0}}
    effect = budget.effects([row])
    assert set(effect) == {"metric"}
    assert effect["metric"]["diff"] == 3 and effect["metric"]["relaxed_higher"] == 1
