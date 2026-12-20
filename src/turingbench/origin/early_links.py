"""Independent corroboration using lowercase historical URLs and complete ordered pairs of paragraphs."""

from __future__ import annotations

import argparse
import re
from collections import Counter, defaultdict
from datetime import datetime
from urllib.parse import urlsplit

from . import page_history as history
from . import period
from .catalog import load_json, save_json, sha256
from .common import read, uid, write
from .period_sources import checked, inventory

VERSION = "article-links-v1"
DOMAIN = "technical-blog"
POLICY = "archive-plus"
HOST = "tech.meituan.com"
COPIES = period.BASE / "early-links.jsonl.gz"
PAIRS = period.BASE / "linked-pairs.jsonl.gz"
OUT = period.BASE / "early-links.json"
SCORES = period.BASE / "linked-scores.json"
SOURCES = ("commoncrawl", "wayback")
PREFIX = "tech-pages/"


def path_for(url):
    """Do not decode or rewrite paths, origins, suffixes, escapes or queries."""
    parts = urlsplit(url)
    if not (
        parts.netloc == HOST
        and parts.path.isascii()
        and re.fullmatch(r"/20(?:[01]\d|2[01])/\d{2}/\d{2}/[a-zA-Z0-9_+. -]+\.html", parts.path)
        and not parts.query
        and not parts.fragment
        and parts.scheme in ("https", "http")
    ):
        raise ValueError("Not a dated article URL")
    return parts.path


def aliases(entries):
    candidates = {}
    for name, record in entries.items():
        if not name.startswith("meituan/"):
            continue
        path = path_for(record["url"])
        if path.lower() in candidates:
            raise ValueError("Ambiguous original article")
        if path[1:11].replace("/", "-") != record["asof"]:
            raise ValueError("Unexpected article date")
        candidates[path.lower()] = name
    return candidates


def targets(entries):
    _, collection = history.validated()
    unconfirmed = [r for r in collection.values() if r["source"] == "meituan" and not history.confirmed(r)]
    selected = {}
    reasons = Counter()
    for r in unconfirmed:
        if r["domain"] != DOMAIN:
            raise ValueError("Unexpected article domain")
        path = path_for(entries[r["page"]]["url"])
        if r["copies"]:
            reasons["different"] += 1
        elif path.lower() == path:
            reasons["no_case_change"] += 1
        else:
            selected[r["case"]] = r
    return selected, reasons


def check_capture(entries, lookup, item):
    """Validate source identity and archive parameters even in a clone without the private payloads."""
    name = item["name"]
    entry = entries[name]
    page = item["page"]
    stamp = datetime.strptime(entry["created"], "%Y%m%d%H%M%S")
    path = path_for(item["url"])
    archive = entry["collection"]
    digest = entry["revision"]
    ext = "warc.gz" if archive == "commoncrawl" else "html"
    token = uid("papertrail", page, archive, entry["created"], digest)
    if (
        archive not in SOURCES
        or item["archive"] != archive
        or entry["study"] != "early-links"
        or path != path.lower()
        or lookup.get(path) != page
        or path == path_for(entries[page]["url"])
        or item["asof"] != entry["asof"]
        or entry["asof"] != stamp.date().isoformat()
        or not entries[page]["asof"] <= entry["asof"] < "2022-01-01"
        or not re.fullmatch("[A-Z2-7]{32}", digest)
        or name != f"{PREFIX}{archive}/{token}.{ext}"
        or item["sha256"] != entry["sha256"]
        or not re.fullmatch("[0-9a-f]{64}", entry["sha256"])
    ):
        raise ValueError("Source, date, path or checksum mismatch")
    if archive == "wayback":
        if entry["url"] != f"https://web.archive.org/web/{entry['created']}id_/{item['url']}":
            raise ValueError("Different replay address")
    elif (
        not entry["url"].startswith("https://data.commoncrawl.org/crawl-data/CC-MAIN-")
        or entry["byte_end"] + 1 - entry["byte_start"] != entry["size"]
        or entry["byte_start"] < 0
    ):
        raise ValueError("Different archive range")


def captures(entries):
    names = sorted(n for n in entries if n.startswith(PREFIX))
    lookup = aliases(entries)
    for name in names:
        rec = entries[name]
        url, body = history.payload(rec, checked(entries, name).read_bytes())
        page = lookup[path_for(url)]
        meta = dict(
            name=name, page=page, url=url, archive=rec["collection"], asof=rec["asof"], sha256=rec["sha256"]
        )
        check_capture(entries, lookup, meta)
        yield meta, history.visible(body)


def collect():
    entries = inventory()
    selected, _ = targets(entries)
    by_page = defaultdict(list)
    for r in read("work/zh-cases.jsonl.gz"):
        if r["case"] in selected:
            meta = selected[r["case"]]
            if r["source"] != meta["page"] or any(
                meta[k] != r[k] for k in ("split", "year", "group", "domain")
            ):
                raise ValueError("Unrecognized primary excerpt")
            by_page[r["source"]].append(r)
    if sorted(r["case"] for v in by_page.values() for r in v) != sorted(selected):
        raise ValueError("Missing or repeated article pair")
    sources = []
    results = {k: dict(case=k, copies=[]) for k in sorted(selected)}
    for item, text in captures(entries):
        sources.append(item)
        for r in by_page[item["page"]]:
            checks = history.compare(text, r["context"], r["human"])
            results[r["case"]]["copies"].append(dict(name=item["name"], **checks))
    write(COPIES, sources)
    write(PAIRS, results.values())
    print(len(sources), len(results), flush=True)


def verified():
    entries = inventory()
    lookup = aliases(entries)
    base, reasons = targets(entries)
    names = sorted(n for n in entries if n.startswith(PREFIX))
    sources = list(read(COPIES))
    if names != [r["name"] for r in sources] or not names:
        raise ValueError("Changed archive inventory")
    valid_pages = {v["page"] for v in base.values()}
    seen = set()
    by_page = defaultdict(list)
    for item in sources:
        check_capture(entries, lookup, item)
        k = item["page"], item["archive"]
        if k in seen or item["page"] not in valid_pages:
            raise ValueError("Unexpected or duplicate alternate capture")
        seen.add(k)
        by_page[item["page"]].append(item["name"])
    records = {}
    for case, evidence in zip(sorted(base), read(PAIRS), strict=True):
        r = base[case]
        if case != evidence["case"] or by_page[r["page"]] != [x["name"] for x in evidence["copies"]]:
            raise ValueError("Unpaired article observation")
        for v in evidence["copies"]:
            history.flags(v)
        records[case] = dict(r, copies=evidence["copies"])
    return records, {r["name"]: r for r in sources}, reasons


def recovered(records):
    accepted = {c: r for c, r in records.items() if history.confirmed(r)}
    if not set(accepted) <= period.excluded("archive"):
        raise ValueError("An already corroborated pair entered the supplement")
    return accepted


def metadata():
    return dict(
        version=VERSION,
        baseline=sha256(period.SUMMARY),
        earlier=sha256(history.EVIDENCE),
        pages=sha256(COPIES),
        targets=sha256(PAIRS),
    )


def extension(selected):
    """Count by reusing the locked original selection. Report deltas only for the affected domain."""
    skip = period.excluded("archive")
    accepted = set(selected)
    anchors = set()
    measured = []
    groups = {}
    for r in period.entries(DOMAIN):
        c = r["case"]
        if c in accepted:
            v = selected[c]
            if (
                any(v[k] != r[k] for k in ("year", "group", "split"))
                or r["lang"] != "zh"
                or r["source"] != "meituan"
            ):
                raise ValueError("Recovered measurement changed")
            anchors.add(c)
        if c not in skip or c in accepted:
            if groups.setdefault(r["group"], r["split"]) != r["split"]:
                raise ValueError("Group crosses splits")
            measured.append(r["split"])
    if anchors != accepted:
        raise ValueError("Missing recovered case")
    public = {}
    for profile in period.export_sft.PROFILES:
        cases = Counter(r["case"] for r in period.sft_file(profile) if r["case"] in accepted)
        if any(selected[c]["split"] != "train" or n % 2 for c, n in cases.items()):
            raise ValueError("Unpaired training examples")
        public[profile] = sum(cases.values())
    return dict(
        revised=dict(
            pairs=len(measured),
            groups=len(groups),
            splits=Counter(measured),
            split_groups=Counter(groups.values()),
        ),
        public_additions=public,
    )


def export_settings():
    details = evidence()
    out = load_json(OUT)
    new = load_json(period.SUMMARY)["policies"]["archive"]
    if new["pairs"]["combined"]["pairs"] != out["original"]:
        raise ValueError("Inconsistent reference population")
    new["pairs"][DOMAIN] = out["revised"]
    new["pairs"]["combined"]["pairs"] += len(details)
    for profile, delta in out["public_additions"].items():
        t = new["training"][profile]
        t["public_rows"] += delta
        if delta:
            t["shared"][DOMAIN] = t["shared"].get(DOMAIN, 0) + delta
    return new, details


def summary():
    records, copies, reasons = verified()
    selected = recovered(records)
    source_counts = {}
    for archive in SOURCES:
        each = [
            dict(r, copies=[c for c in r["copies"] if copies[c["name"]]["archive"] == archive])
            for r in records.values()
        ]
        source_counts[archive] = history.describe(each)
    both = [r for r in records.values() if len(r["copies"]) == 2]
    compare = Counter(tuple(v["strict"]["ordered"] for v in r["copies"]) for r in both)
    comparison = {"-".join(str(int(v)) for v in k): n for k, n in compare.items()}
    out = dict(
        inputs=metadata(),
        unchanged=reasons,
        totals=history.describe(list(records.values())),
        sources=source_counts,
        both=len(both),
        overlap=comparison,
        discrepancy=sum(n for k, n in compare.items() if k[0] != k[1]),
        by_year=Counter(str(r["year"]) for r in selected.values()),
        by_split=Counter(r["split"] for r in selected.values()),
        original=load_json(period.SUMMARY)["policies"]["archive"]["pairs"]["combined"]["pairs"],
        additions=len(selected),
        **extension(selected),
    )
    save_json(OUT, out)
    print(out, flush=True)


def evidence():
    result = load_json(OUT)
    if result["inputs"] != metadata():
        raise ValueError("Stale supplemental chronology")
    records, copies, _ = verified()
    selected = recovered(records)
    if len(selected) != result["additions"]:
        raise ValueError("Stale recovered count")
    return {
        case: [dict(**copies[c["name"]], strict=c["strict"], relaxed=c["relaxed"]) for c in row["copies"]]
        for case, row in selected.items()
    }


def extended(info, details):
    """Retain the reason the earlier edition excluded a recovered item."""
    case = info["case"]
    if case in details:
        if info["reason"] != period.NO_PAGE or info["domain"] != DOMAIN:
            raise ValueError("Changed original evidence")
        info = dict(
            info,
            original_reason=info["reason"],
            reason=None,
            basis="历史网址仅路径大小写有别。同一旧页依次出现两个完整片段。",
            captures=details[case],
        )
    if info["reason"] is None:
        return dict(info, policies=(*info["policies"], POLICY))
    return info


def assess():
    """Assess the same frozen models and thresholds. Preserve all primary study editions."""
    import numpy as np

    from . import period_eval as base
    from .catalog import matrix
    from .reliability import KEYS, bounds

    extra = evidence()
    excluded = period.excluded("archive")
    rows = matrix(DOMAIN, ["test"])
    original = np.asarray([r["case"] not in excluded for r in rows])
    more = np.asarray([r["case"] in extra for r in rows])
    chinese = np.asarray([r["lang"] == "zh" for r in rows])
    if (more & (original | ~chinese)).any() or int(more.sum()) != load_json(OUT)["by_split"].get("test", 0):
        raise ValueError("Unexpected supplementary test set")
    masks = dict(
        original=original,
        added=more,
        expanded=original | more,
        primary=np.ones_like(more),
        original_zh=original & chinese,
        expanded_zh=(original | more) & chinese,
    )
    groups = [r["group"] for r in rows]
    ids, index = np.unique(groups, return_inverse=True)
    weights = base.rand(VERSION, "test").standard_exponential((base.DRAWS, len(ids)))[:, index]
    counts = {k: base.describe(rows, v) for k, v in masks.items()}
    reports = {}
    for engine in base.ENGINES:
        v = base.review(DOMAIN, rows) if engine == "review" else base.scores(DOMAIN, engine)
        if v.groups != groups:
            raise ValueError("Changed group order")
        data = {}
        draws = {}
        for k, mask in masks.items():
            data[k] = dict(
                called_model=v.issued[mask].sum(axis=0).tolist(),
                called_human=(v.covered[mask] & ~v.issued[mask]).sum(axis=0).tolist(),
                abstain=(~v.covered[mask]).sum(axis=0).tolist(),
            )
            if int(mask.sum()) < 20:
                continue
            result = base.point(v, mask)
            sim = v.weighted(weights * mask)
            draws[k] = sim
            data[k].update(scores=result, interval=bounds(sim) if counts[k]["groups"] >= 2 else None)
        delta = {}
        for suffix in ("", "_zh"):
            a, b = "original" + suffix, "expanded" + suffix
            if a in draws and b in draws:
                diff = {key: data[b]["scores"][key] - data[a]["scores"][key] for key in KEYS}
                delta[b] = dict(change=diff, interval=bounds(draws[b] - draws[a]))
        reports[engine] = dict(subsets=data, paired=delta)
    save_json(SCORES, dict(selection=sha256(OUT), draws=base.DRAWS, counts=counts, models=reports))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("collect", "summary", "assess"))
    args = p.parse_args()
    if args.step == "collect":
        collect()
    elif args.step == "summary":
        summary()
    else:
        from threadpoolctl import threadpool_limits

        with threadpool_limits(1):
            assess()
