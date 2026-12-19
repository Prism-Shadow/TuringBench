"""Strategy timing, feedback windows and aggregate-only independent calculation."""

import pytest

from turingbench.origin.catalog import load_json, sha256
from turingbench.origin.common import RELEASE


def helpers():
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    from turingbench.origin import support_choice as c
    from turingbench.origin import support_human as h

    return np, h, c


def test_archive_windows_and_aggregate_only():
    p = RELEASE / "data/support/totals.json"
    totals = load_json(p)
    result = load_json(RELEASE / "results/support/feedback.json")
    assert result["index"] == sha256(p)
    assert (totals["conversations"], totals["messages"]) == (1300, 38365)
    assert (sum(totals["spans"].values()), totals["spans"]["2"]) == (7681, 6381)
    assert totals["decisions"]["paired"] == 1152
    assert result["cues"]["advice"]["recall"] == pytest.approx(972 / 2954)
    assert result["cues"]["ack"]["precision"] == pytest.approx(749 / 1652)
    assert not any(
        t in p.read_text(encoding="utf8")
        for t in ('"case"', '"history"', '"content"', '"speaker"', '"situation"')
    )
    assert set(f.name for f in p.parent.iterdir()) <= {"totals.json", "q25.json", "q4.json", "phi.json"}


def seeker(words="help", rating=None):
    return dict(
        speaker="seeker", annotation={} if rating is None else {"feedback": str(rating)}, content=words
    )


def listener(h, strategy=0, content="Message"):
    return dict(speaker="supporter", annotation={"strategy": h.LABELS[strategy]}, content=content)


def test_feedback_reset_and_no_carry_in_ack():
    _, h, _ = helpers()
    conv = [
        listener(h, 4),
        seeker(rating=4),
        listener(h, 5),
        seeker(),
        listener(h, 2),
        seeker(rating=2),
        listener(h, 1),
        listener(h, 5),
        seeker(rating=5),
        seeker(rating=1),
    ]
    assert list(h.feedback_windows(conv)) == [(1, (4,), 4), (2, (5, 2), 2), (3, (1, 5), 5), (4, (), 1)]
    assert h.category((5, 2), h.COMFORT) == "suggestion"
    assert h.category((1, 5), h.COMFORT) == "suggestion"
    assert h.category((1, 5), (*h.COMFORT, 1)) == "after_ack"
    with pytest.raises(ValueError):
        h.category((5,), h.COMFORT)


def test_question_freezes_before_reply_excluding_all_metadata_and_future_messages():
    _, h, c = helpers()
    people = [seeker("Just " * 10), listener(h, 4, "FUTURE1")]
    people += [listener(h, 1), listener(h, 2), listener(h, 1), listener(h, 5)]
    people += [seeker("care " * 380, rating=2), listener(h, 0, "FUTURE2"), seeker("FUTURE3", rating=4)]
    first, later = list(h.opportunities(people))
    assert (first[0], first[2], later[0], later[2]) == ("early", 4, "later", 0)
    assert not first[1]["clipped"] and later[1]["clipped"]
    assert len(later[1]["history"].split()) == 320
    assert "FUTURE1" not in first[1]["history"] and "FUTURE2" not in later[1]["history"]
    job = dict(case="secret_key", **first[1])
    texts = c.presentations(job, c.GOAL)
    assert len(texts) == 16 and all("secret_key" not in t and "FUTURE" not in t for t in texts)
    assert all(sorted(p) == sorted(list(range(8)) * 2) for p in zip(*c.shuffled(job), strict=True))
    with pytest.raises(ValueError):
        c.presentations(dict(**job, score=2), c.GOAL)


def test_cluster_moments_equal_explicit_residual_sandwich():
    np, h, _ = helpers()
    rg = np.random.default_rng(888)
    observations = [
        [(j + 1, tuple(rg.integers(8, size=2)), int(rg.integers(1, 6))) for j in range(9)] for _ in range(45)
    ]
    stats = h.aggregate(observations, h.COMFORT)
    terms = h.fit(stats)
    raw = []
    for rows in observations:
        rows = np.array(
            [
                [5 in tags, 2 in tags or 4 in tags, *(min(j, 6) == k for k in range(2, 7)), rating]
                for j, tags, rating in rows
            ],
            float,
        )
        rows -= rows.mean(axis=0)
        raw.append(rows)
    design = np.concatenate(raw)
    x = design[:, :-1]
    beta = np.linalg.lstsq(x, design[:, -1], rcond=None)[0]
    scores = np.array([a[:, :-1].T @ (a[:, -1] - a[:, :-1] @ beta) for a in raw])
    bread = np.linalg.inv(x.T @ x)
    se = np.sqrt(np.diag(bread @ scores.T @ scores @ bread))
    assert [terms[key]["coefficient"] for key in h.COVARIATES] == pytest.approx(beta)
    assert [terms[key]["se"] for key in h.COVARIATES] == pytest.approx(se)


def test_change_of_advice_paired_within_dialogue():
    np, h, c = helpers()
    cells = [[0, 5, 5, 5, 3], [5, 5, 5, 0, 2], [0, 0, 1, 5, 5]]
    out = c.estimate(cells, 10)
    assert out["early_advice_gap"]["mean"] == pytest.approx(0.3)
    assert out["increase_gap"]["mean"] == pytest.approx(0)
    assert out["increase_gap"]["se"] == pytest.approx(np.std([-1] * 5 + [1] * 5, ddof=1) / np.sqrt(10))
    assert out["early"]["human_listener"][h.SUG] == 2
    assert out["later"]["model"][h.SUG] == 8
    assert out["early"]["same"] == 7
    with pytest.raises(ValueError):
        c.estimate(cells * 2, 20)
