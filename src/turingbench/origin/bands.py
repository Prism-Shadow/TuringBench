"""Empirical composition of probability bands. This diagnostic never enters the predictor."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from functools import lru_cache

from .catalog import DOMAINS, RESULTS, load_json, matrix, save_json, sha256
from .common import read, uid
from .evidence import VERSION, calibrated, score
from .writing import TEXT_DOMAINS

HOME = RESULTS / "score-bands"
DRAWS = 2000
AUTO = "auto"
KNOWN = "known"
PROFILES = ("reference", "lora", "direct", "review")


def which(p):
    if not 0 <= p <= 1:
        raise ValueError("Score outside [0,1]")
    return min(9, int(p * 10))


def summarize(rows, key, draws=DRAWS):
    """r = (source group, y, balanced probability, incorrectly routed)."""
    if not rows:
        return None
    by_group = defaultdict(lambda: [0, 0])
    for group, y, p, wrong in rows:
        if y not in (0, 1) or which(p) != key[-1]:
            raise ValueError("Mismatched band")
        by_group[group][y] += 1
    g = len(by_group)
    n = len(rows)
    positives = sum(y for _, y, _, _ in rows)
    counts = [by_group[k] for k in sorted(by_group)]
    hc = sum(h > 0 for h, _ in counts)
    ac = sum(m > 0 for _, m in counts)
    effective = n**2 / sum((h + m) ** 2 for h, m in counts)
    equal = math.fsum(m / (h + m) for h, m in counts) / g
    interval = None
    if g >= 20 and effective >= 10 and min(hc, ac) >= 5:
        import numpy as np

        from .metrics import rand

        rnd = rand("band", *key)
        c = np.asarray(counts)
        sample = np.empty(draws)
        block = max(1, min(draws, 150_000 // g))
        for start in range(0, draws, block):
            size = min(block, draws - start)
            ix = rnd.integers(g, size=(size, g))
            bins = c[ix].sum(axis=1)
            sample[start : start + size] = bins[:, 1] / bins.sum(axis=1)
        interval = np.quantile(sample, [0.025, 0.975]).tolist()
    return dict(
        n=n,
        human=n - positives,
        model=positives,
        rate=positives / n,
        mean_score=math.fsum(r[2] for r in rows) / n,
        groups=g,
        human_groups=hc,
        model_groups=ac,
        effective_groups=effective,
        equal_group=equal,
        interval=interval,
        wrong_domain=sum(int(r[3]) for r in rows),
    )


def records():
    from . import automatic, short_inputs, short_study
    from .classify import artifacts
    from .predictions import replay

    # Keyed by the predicted domain, so an automatic result cannot assume perfect routing.
    routes = short_inputs.routes()
    for d in DOMAINS:
        text = d in TEXT_DOMAINS
        cache = short_inputs.inputs(d) if text else {}
        scores = replay(d)
        _, ref, cal, _ = artifacts(d)
        for row in matrix(d, ["test"]):
            for y, vector in enumerate(row["x"]):
                key = row["case"], y
                route = routes[key] if text else {}
                script = route.get("script")
                for reader, z in (
                    ("lora", scores[uid(VERSION, d, vector)]["margin"]),
                    ("reference", score(ref, vector)),
                ):
                    yield reader, KNOWN, d, script, (row["group"], y, calibrated(z, cal[reader]), False)
                if text:
                    for reader in ("direct", "review"):
                        p = short_study.evaluate(reader, d, cache[key]["native"])[0]
                        yield reader, KNOWN, d, script, (row["group"], y, p, False)
                        pred = route["predicted"]
                        if pred in TEXT_DOMAINS:
                            p = short_study.evaluate(reader, pred, cache[key]["auto"], route["confidence"])[0]
                            yield reader, AUTO, pred, script, (row["group"], y, p, pred != d)
                        else:
                            yield reader, AUTO, None, None, None
    auto = list(automatic.inputs())
    meta = load_json(RESULTS / "automatic-cache.json")
    if meta["fingerprint"] != automatic.fingerprints(auto) or meta["sha256"] != sha256(automatic.CACHE):
        raise ValueError("Stale route predictions")
    lookup = {r["id"]: r["margin"] for r in read(automatic.CACHE)}
    for row in auto:
        if row["split"] != "test":
            continue
        pred = row["predicted"]
        if not pred:
            for reader in ("reference", "lora"):
                yield reader, AUTO, None, None, None
            continue
        _, ref, cal, _ = artifacts(pred)
        for reader, z in (("lora", lookup[row["id"]]), ("reference", score(ref, row["vec"]))):
            yield (
                reader,
                AUTO,
                pred,
                row.get("script"),
                (row["group"], row["y"], calibrated(z, cal[reader]), pred != row["domain"]),
            )


def verify_primary(d, reader, bins):
    """Match in-domain counts, score means and positive fractions in the published benchmark."""
    if reader == "review":
        src = load_json(RESULTS / "short-text" / (d + ".json"))["scores"]
        report = next(
            r for r in src if r["split"] == "test" and r["view"] == "native" and r["engine"] == reader
        )
    else:
        src = load_json(RESULTS / ("direct" if reader == "direct" else "domains") / (d + ".json"))
        report = next(
            r for r in src if r["split"] == "test" and r["kind"] == "main" and r["engine"] == reader
        )
    if sum(v["n"] for v in bins if v) != report["real"] + report["synthetic"]:
        raise ValueError("Incomplete primary data")
    for r in report["calibration" if reader == "review" else "calibration_curve"]:
        s = bins[r["bin"]]
        if (
            not s
            or r["n"] != s["n"]
            or abs(r["pred"] - s["mean_score"]) > 1e-12
            or abs(r["rate"] - s["rate"]) > 1e-12
        ):
            raise ValueError(f"Band mismatch for {reader} on {d}")


def build(draws=DRAWS):
    groups = defaultdict(list)
    counts = Counter()
    missed = Counter()
    for reader, mode, d, script, observation in records():
        if d is None:
            missed[reader] += 1
            continue
        counts[f"{reader}-{mode}"] += 1
        for subset in ["all", script] if script else ["all"]:
            groups[d, reader, mode, subset, which(observation[2])].append(observation)
    reports = {d: {} for d in DOMAINS}
    for key, rows in sorted(groups.items()):
        d, reader, mode, subset, i = key
        slices = reports[d].setdefault(reader, {}).setdefault(mode, {})
        slices.setdefault(subset, [None] * 10)[i] = summarize(rows, key, draws)
    for d, report in reports.items():
        expected = set(PROFILES if d in TEXT_DOMAINS else PROFILES[:2])
        if set(report) != expected:
            raise ValueError("Incomplete score profiles")
        for reader, modes in report.items():
            verify_primary(d, reader, modes[KNOWN]["all"])
            for slices in modes.values():
                for i, item in enumerate(slices["all"]):
                    if not item or len(slices) == 1:
                        continue
                    if sum((a[i] or {}).get("n", 0) for k, a in slices.items() if k != "all") > item["n"]:
                        raise ValueError("Overlapping script categories")
        save_json(HOME / f"{d}.json", report)
    result = dict(draws=draws, outputs=dict(counts), no_auto_rating={r: missed[r] for r in PROFILES})
    save_json(HOME / "index.json", result)
    print(result)


@lru_cache(maxsize=32)
def report(d):
    if d not in DOMAINS:
        raise ValueError("Unknown domain")
    return load_json(HOME / f"{d}.json")


def lookup(d, reader, p, automatic=False, script=None):
    """Run only after making a decision. Does not require NumPy, model access or user content."""
    if d not in DOMAINS or not (HOME / f"{d}.json").is_file():
        return None
    mode = AUTO if automatic else KNOWN
    choices = report(d).get(reader, {}).get(mode)
    i = which(p)
    if not choices:
        return None
    result = dict(
        reader=reader,
        routing=mode,
        low=i / 10,
        high=(i + 1) / 10,
        all=choices["all"][i],
        script=script,
        script_only=choices[script][i] if script in choices else None,
    )
    if reader == "review" and not automatic:
        from .score_shift import lookup as shift

        if diagnosis := shift(reader, d, result):
            result["shift"] = diagnosis
    return result


def describe(data):
    if not data:
        return []
    mode = "自动选入" if data["routing"] == AUTO else "指定"
    left, right = data["low"], data["high"]
    header = f"按两类各半计算，{mode}此领域且估计在 {left:.0%} 至 {right:.0%} 的主测试材料"
    s = data["all"]
    shift = [data["shift"]["description"]] if data.get("shift") else []
    if not s:
        return [header + "为零，无法核对该分数段。", *shift]
    lines = [header + f"共 {s['n']} 份，来自 {s['groups']} 组。人类 {s['human']} 份，模型 {s['model']} 份。"]
    if data["routing"] == AUTO:
        lines.append(f"其中 {s['wrong_domain']} 份选错了领域。")
    if s["interval"]:
        a, b = s["interval"]
        lines.append(
            f"该段实测模型占比 {s['rate']:.1%}，按组重采样区间为 {a:.1%} 至 {b:.1%}。区间只描述测试材料的构成。"
        )
    else:
        lines.append("该段的有效组或某一来源的组数不足，不估计区间。")
    if data.get("script") in ("zh", "en") and (v := data.get("script_only")) and v["n"] < s["n"]:
        lines.append(f"只看相同文字系统，人类 {v['human']} 份，模型 {v['model']} 份。")
    return [*lines, *shift]


if __name__ == "__main__":
    build()
