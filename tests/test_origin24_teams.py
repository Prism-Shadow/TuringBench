"""Mechanical checks on pre-existing cooperative trajectories. No simulation."""

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

from turingbench.origin import team_responses as response
from turingbench.origin import team_study as study
from turingbench.origin import teams
from turingbench.origin.catalog import load_json, sha256


def frame(a, b, left=None, right=None, centre=None):
    def side(pos, sign, obj):
        v = {"position": pos, "orientation": [sign, 0]}
        if obj:
            v["held_object"] = dict(name=obj)
        return v

    objects = [] if centre is None else [dict(name=centre, position=(1, 0))]
    return dict(players=[side(a, 1, left), side(b, -1, right)], objects=objects)


def test_shared_destination_swap_and_follow_up_outcomes():
    a = frame((0, 0), (2, 0))
    b = frame((0, 0), (1, 0))
    v = frame((1, 0), (2, 0))
    assert teams.conflict(a, a, ("R", "L"), {(1, 0)})
    assert not teams.conflict(a, a, ("R", "L"), set())
    assert not teams.conflict(a, b, ("R", "L"), {(1, 0)})
    assert not teams.conflict(a, a, ("I", "L"), {(1, 0)})
    assert teams.conflict(b, b, ("R", "L"), set())
    assert response.entered([(0, 0), (2, 0)], ("R", "L"), [response.positions(v)], 0) == "first"
    assert response.entered([(0, 0), (2, 0)], ("R", "L"), [response.positions(v)], 1) == "second"
    assert response.entered([(0, 0), (1, 0)], ("R", "L"), [response.positions(v)], 0) == "separate"
    assert response.first_response([("W", "W"), ("R", "I")], 0, "R") == "same"
    assert response.first_response([("W", "W"), ("R", "I")], 1, "R") == "different"
    assert response.first_response([("W", None)], 1, "R") == "missing"
    with pytest.raises(ValueError):
        response.movement((2, 1), (2, 4))


def test_handoff_requires_uninterrupted_history_between_two_players():
    ab = ((0, 0), (2, 0))
    a = frame(*ab, left="onion")
    b = frame(*ab, centre="onion")
    c = frame(*ab, right="onion")
    memory = {}
    assert teams.transfers(a, b, ("I", "W"), memory) == [("placed", 0)]
    assert teams.transfers(b, b, ("W", "W"), memory) == []
    assert teams.transfers(b, c, ("W", "I"), memory) == [("received", 1), ("passed", 0)]
    assert memory == {}
    assert not teams.transfers(b, c, ("W", "I"), memory)
    teams.transfers(a, b, ("I", "W"), memory)
    assert not teams.transfers(b, a, ("I", "W"), memory)
    assert memory == {}
    teams.transfers(a, b, ("I", "W"), memory)
    teams.transfers(b, frame(*ab), ("W", "W"), memory)
    assert not teams.transfers(b, c, ("W", "I"), memory)


def test_seat_reversal_and_censoring_preserve_denominators():
    a = frame((0, 0), (1, 0))
    seq = dict(state=[a] * 12, next_state=[a] * 12, joint_action=[[(1, 0), (-1, 0)]] * 12, reward=[0] * 12)
    views = [teams.games.player_view(seq, range(12), k) for k in (0, 1)]
    record = teams.process(seq, views, 12, 1, teams.MIX)
    assert record["collision"] == dict(steps=12, episodes=1, observable=1, both_repeat=1)
    count = response.responses(seq, 1, record)["conflict"]
    assert count["complete"] == count["input_same_same"] == count["move_missing_missing"] == 1
    seq = {k: v[:10] for k, v in seq.items()}
    record = teams.process(seq, views, 10, 1, teams.MIX)
    count = response.responses(seq, 1, record)["conflict"]
    assert count["censored"] == 1 and count["complete"] == 0


def test_archived_human_controls_are_not_counted_as_new_2019_games():
    data = study.population()
    report = load_json(study.OBSERVED)
    assert report["sessions"] == sha256(teams.DATASET)
    assert report["responses"] == sha256(response.TARGET)
    for k, n, g, t in [
        (teams.MIX, 286, 58, 108859),
        (teams.HH19, 100, 20, 119177),
        (teams.HH20, 287, 43, 113060),
    ]:
        subset = [r for r in data if r["cohort"] == k]
        assert len(subset) == n
        assert len({r["group"] for r in subset}) == g
        assert sum(r["length"] for r in subset) == t
        assert [r for r in subset if r["signals"]] == [r for r in subset if r["split"] in ("test", "control")]
    main = report["reports"]["common"][teams.MIX]
    assert main["sessions"] == 265
    assert main["collision_counts"]["observable"] == 300
    follow = main["followup"]["conflict"]
    assert follow["totals"]["complete"] == 293
    assert follow["move"]["first"]["denominator"] == 217
    assert follow["arrival"]["second"]["numerator"] == 134
    assert "deliveries" not in report["reports"]["common"][teams.HH20]["equal_layout"]["values"]
    assert not [
        r
        for r in data
        if set(r)
        - {
            "case",
            "cohort",
            "group",
            "layout",
            "policy",
            "seat",
            "signals",
            "split",
            "study",
            "length",
            "responses",
        }
    ]


def test_false_flags_are_counted_by_seat_and_by_group():
    report = load_json(study.ASSESSMENT)
    assert report["record"] == sha256(study.team_scores.META)
    assert sum(v["n"] for v in report["drift"].values()) == 264
    assert all(v["changed"] == 0 for v in report["drift"].values())
    values = {(r["cohort"], r["y"]): r for r in report["readings"] if r["engine"] == "lora"}
    for cohort, n, full, active, groups in ((teams.HH19, 166, 0, 81, 19), (teams.HH20, 546, 1, 288, 40)):
        matched = values[cohort, 0]["matched"]
        assert all(x["n"] == n for x in matched.values())
        assert matched["full"]["as_model"]["numerator"] == full
        assert matched["active"]["as_model"]["numerator"] == active
        assert matched["active"]["as_human"]["numerator"] == 0
        combined = values[cohort, 0]["complete"]
        assert combined["groups_positive"] == groups
        assert combined["opposite"]["numerator"] == active
    assert values[teams.MIX, 0]["matched"]["active"]["as_model"]["numerator"] == 32
    assert values[teams.MIX, 1]["matched"]["no_op"]["as_human"]["numerator"] == 24


def test_downsampling_holds_count_fixed_and_tracks_true_last_step():
    from turingbench.origin import team_gaps as gaps

    raw = [(a,) for a in "WWLRWWUWDR"]
    ix = gaps.filters(raw, 4, "example", 1)
    assert ix["prefix"] == [0, 1, 2, 3]
    assert ix["100"] == [2, 3, 6, 8]
    assert ix["span"][-1] == 8 and len(set(ix["span"])) == 4
    assert all(sorted(v) == v and len(v) == 4 for v in ix.values())
    assert len(list(gaps.validate())) == 166 + 546
    assert len(gaps.queries(gaps.validate())) == 4968
