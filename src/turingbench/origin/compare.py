"""Estimate task outcomes and style differences separately from attribution performance."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from threadpoolctl import threadpool_limits

from .catalog import DOMAINS, RESULTS, domain_table, matrix, schema
from .metrics import adjust_bh, paired


def compare(d, draws, *, numbers="corrected"):
    groups = defaultdict(list)
    rows = matrix(d, ["test", "external"])
    if d == "localization" and numbers != "initial":
        from .anchor_review import apply

        apply(rows, "primary", numbers)
    for r in rows:
        info = {"primary": r["checks"], **r.get("other_checks", {})}
        for generator, outcomes in info.items():
            for name, (h, a) in outcomes.items():
                groups[r["split"], generator, "all", name].append((r["group"], h, a))
                if generator == "primary" and r["lang"] in ("en", "zh"):
                    groups[r["split"], generator, r["lang"], name].append((r["group"], h, a))
    out = []
    colors = schema(d)["checks"]
    for (split, gen, lang, name), triples in sorted(groups.items()):
        main = split == "test" and gen == "primary" and lang == "all"
        if lang != "all" and len(triples) == len(groups[split, gen, "all", name]):
            continue
        key = (d, split, gen, lang, name)
        effect = paired(*zip(*triples), key, draws=draws if main else min(draws, 1000), tests=main)
        if name not in colors:
            raise ValueError(f"Undocumented endpoint {name}")
        out.append(
            dict(domain=d, split=split, model=gen, lang=lang, key=name, measure=colors[name], **effect)
        )
    return out


def export(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    table = domain_table()
    headings = [
        "domain",
        "label",
        "split",
        "model",
        "lang",
        "key",
        "measure",
        "n",
        "groups",
        "human",
        "ai",
        "diff",
        "lower",
        "upper",
        "group_mean",
        "ai_higher",
        "same",
        "p",
        "q",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as out:
        dest = csv.DictWriter(out, fieldnames=headings, lineterminator="\n")
        dest.writeheader()
        for row in records:
            record = {**row, "label": table[row["domain"]]["label"]}
            if (ci := record.pop("interval", None)) is not None:
                record["lower"], record["upper"] = ci
            dest.writerow({k: round(v, 9) if isinstance(v, float) else v for k, v in record.items()})


def main(domains, draws, outdir):
    result = []
    initial = []
    for d in domains:
        values = compare(d, draws)
        print(d, len(values), flush=True)
        result.extend(values)
        initial.extend(
            compare(d, draws, numbers="initial") if d == "localization" else [r.copy() for r in values]
        )
    primary = [r for r in result if r["split"] == "test" and r["model"] == "primary" and r["lang"] == "all"]
    supplementary = [
        r for r in result if not (r["split"] == "test" and r["model"] == "primary" and r["lang"] == "all")
    ]
    adjust_bh(primary)
    if "localization" in domains:
        old = [r for r in initial if r["split"] == "test" and r["model"] == "primary" and r["lang"] == "all"]
        adjust_bh(old)
        export(outdir / "numbers/initial.csv", old)
        export(
            outdir / "numbers/initial-extra.csv",
            [r for r in initial if r["domain"] == "localization" and r["model"] != "primary"],
        )
    export(outdir / "outcomes.csv", primary)
    export(outdir / "outcomes-extra.csv", supplementary)
    print("corrected", len(primary), sum(r.get("q", 1) < 0.05 for r in primary))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("domains", nargs="*")
    p.add_argument("--draws", type=int, default=2000)
    p.add_argument("--outdir", type=Path, default=RESULTS)
    a = p.parse_args()
    if a.domains and a.outdir == RESULTS:
        p.error(
            "Exploratory runs require a separate --outdir. Recompute corrections on all domains for release."
        )
    with threadpool_limits(1):
        main(a.domains or DOMAINS, a.draws, a.outdir)
