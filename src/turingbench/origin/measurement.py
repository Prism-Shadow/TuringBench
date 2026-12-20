"""Attach bounded, non-identifying calculation notes after scoring, never to the prompt."""

from __future__ import annotations

import math
from statistics import fmean, pstdev


class Observed(dict):
    """Only measurements are mapping entries. Intermediate values are local attachments."""

    def __init__(self, values, domain, terms):
        super().__init__(values)
        self.domain = domain
        self.terms = terms
        if set(values) != set(terms):
            raise ValueError("Incomplete measurement explanations")


class Ledger:
    def __init__(self, methods, qualification):
        self.methods = methods
        self.qualification = qualification
        self.terms = {}

    def add(self, key, value, details, note=None):
        if key in self.terms or not math.isfinite(float(value)) or not details:
            raise ValueError("Invalid measurement explanation")
        self.terms[key] = dict(
            key=key,
            value=round(float(value), 7),
            calculation=self.methods[key],
            details=details,
            qualification=note or self.qualification,
        )

    def fraction(self, key, hits, *, start=1, positions=True, prefix=""):
        flags = list(map(bool, hits))
        n = len(flags)
        count = sum(flags)
        text = f"计入 {count:,} 次，共 {n:,} 个可比较位置。" if n else "可比较位置不足，记 0。"
        if positions and count:
            samples = [str(start + i) for i, flag in enumerate(flags) if flag][:3]
            text += "位置举例为第 " + "、".join(samples) + " 个。"
        self.add(key, count / max(1, n), prefix + text)

    def summary(self, key, values, *, operation="mean", prefix=""):
        x = [float(z) for z in values]
        if not x:
            self.add(key, 0, prefix + "没有符合条件的读数，记 0。")
            return
        avg = fmean(x)
        sd = pstdev(x)
        value = {"mean": avg, "std": sd, "max": max(x), "min": min(x)}[operation]
        self.add(
            key,
            value,
            prefix
            + f"共 {len(x):,} 个值，均值 {avg:.6g}，总体标准差 {sd:.6g}，范围 {min(x):.6g} 至 {max(x):.6g}。",
        )

    def finish(self, values, domain):
        for k, row in self.terms.items():
            if not math.isclose(row["value"], float(values[k]), rel_tol=1e-7, abs_tol=1.1e-7):
                raise ValueError(f"Measurement replay mismatch for {domain} / {k}")
            row["value"] = round(float(values[k]), 7)
        return Observed(values, domain, self.terms)


def attach(report, stats):
    if placement := getattr(stats, "placement", None):
        report["placement"] = placement
    if visual := getattr(stats, "visual_audit", None):
        from .image_trace import attach as attach_visual

        attach_visual(report, visual)
    elif isinstance(stats, Observed):
        if report["domain"] != stats.domain:
            raise ValueError("Wrong measurement domain")
        selected = report["evidence"]
        if report["engine"] == "counts":
            rows = list(selected.values())
        else:
            rows = [e for group in selected.values() for e in group]
        for e in rows:
            note = stats.terms[e["key"]]
            if not math.isclose(note["value"], e["value"], rel_tol=0, abs_tol=1e-7):
                raise ValueError("Wrong measurement value")
            e["computation"] = note


def dictionary():
    """Also available in tests and the browser without numerical dependencies."""
    from . import event_trace, media_trace, program_trace
    from .catalog import ACTIONS

    d = {k: dict(methods=event_trace.RULES, note=event_trace.NOTES[k]) for k in sorted(ACTIONS)}
    d.update(
        {k: dict(methods=media_trace.MOTION, note=media_trace.CUTS) for k in ("storyboard", "finished-video")}
    )
    d["speech"] = dict(methods=media_trace.SOUND, note=media_trace.AUDIO)
    d["python"] = dict(methods=program_trace.METHODS, note=program_trace.NOTE)
    return d
