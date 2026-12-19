"""Within-conversation changes under replacement and omission of a requested value."""

from __future__ import annotations

from collections import Counter
from statistics import mean

from .catalog import save_json
from .metrics import paired
from .transfer_cases import HUMAN, MODELS, RESULT, card_items


def partitions(rows):
    yield "all", rows
    yield "unique", [r for r in rows if not r["duplicate"]]
    yield "no_old_in_history", [r for r in rows if not r["history_mentions_target"]]
    yield "single_request", [r for r in rows if not r["multiple"]]
    yield "named", [r for r in rows if r["explicit"]]
    yield "prior_mention", [r for r in rows if not r["explicit"]]
    for field in sorted({r["field"] for r in rows}):
        yield field, [r for r in rows if r["field"] == field]


def outcomes(q):
    n = q["native"]
    values = {
        "hit": n["old"],
        "hit_without_alternative": n["old"] and not n["new"],
        "has_digit": n["number_count"] > 0,
        "present": n["present"],
    }
    if "changed" in q:
        c, a = q["changed"], q["absent"]
        if c["new"] is None or a["new"] is None:
            raise ValueError("No replacement")
        values.update(
            new_hit=c["new"],
            old_after_change=c["old"],
            old_if_absent=a["old"],
            followed_both=n["old"] and c["new"],
            followed_only=n["old"] and c["new"] and not n["new"] and not c["old"],
            new_without_old=c["new"] and not c["old"],
            digit_if_absent=a["number_count"] > 0,
            other_if_absent=a["new"],
            would_hit_alternative=n["new"],
            changed_present=c["present"],
            missing_present=a["present"],
        )
    return values


def analyze(rows, by="group", draws=1000):
    """Summarize paired differences. Retain non-answers in denominators."""
    out = []
    for subset, part in partitions(rows):
        if not part:
            continue
        for m in MODELS:
            grp = [r[by] for r in part]
            original = [outcomes(r["responses"][HUMAN]) for r in part]
            generated = [outcomes(r["responses"][m]) for r in part]
            values = {}
            for key in original[0]:
                values[key] = paired(
                    grp,
                    [v[key] for v in original],
                    [v[key] for v in generated],
                    ("cross", subset, m, by, key),
                    draws=draws,
                    tests=False,
                )
            changed = [(g, v) for g, v in zip(grp, generated, strict=True) if "new_hit" in v]
            contrasts = {}
            if changed:
                gids, extra = zip(*changed)
                for a, b in (
                    ("hit", "old_after_change"),
                    ("hit", "new_hit"),
                    ("hit", "old_if_absent"),
                    ("would_hit_alternative", "new_hit"),
                    ("hit", "followed_only"),
                ):
                    contrasts[a + "_to_" + b] = paired(
                        gids,
                        [v[a] for v in extra],
                        [v[b] for v in extra],
                        ("cross", subset, m, by, a, b),
                        draws=draws,
                        tests=False,
                    )
            summary = {k: mean(v[k] for g, v in changed) for k in changed[0][1]} if changed else {}
            out.append(
                dict(
                    model=m,
                    subset=subset,
                    clusters=by,
                    n=len(part),
                    groups=len(set(grp)),
                    paired=values,
                    perturbed=len(changed),
                    variants=summary,
                    within_model=contrasts,
                )
            )
    return out


def main():
    rows = card_items()
    results = []
    for k in ("group", "page"):
        results.extend(analyze(rows, k))
    save_json(
        RESULT / "cards.json", dict(fields=dict(Counter(r["field"] for r in rows)), comparisons=results)
    )
    for v in results:
        if v["subset"] == "all" and v["clusters"] == "group":
            print(v["model"], v["paired"]["hit"], v["variants"], flush=True)


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    with threadpool_limits(1):
        main()
