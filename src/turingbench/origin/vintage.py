"""Sensitivity to the kind of historical evidence that supports the human control."""

from __future__ import annotations

import argparse
import hashlib
import tarfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from zipfile import ZipFile

from .catalog import CORE, DOMAINS, RESULTS, load_json, matrix, save_json, sha256
from .common import RAW, RELEASE, read
from .lineage import match, registry
from .writing import TEXT_DOMAINS

DATES = RESULTS / "archive-dates.json"
REPORT = RESULTS / "vintage.json"
KINDS = {"dated", "snapshot", "archive", "linked", "catalogue", "corpus"}
KEEP = KINDS - {"catalogue", "corpus"}
LATEST_YEARS = {
    **{k + ".zip": y for k, y in (("keys", 2018), ("daily", 2017), ("blogs", 2004))},
    **{f"wmt{i}.tgz": 2000 + i for i in range(18, 21)},
    "ed.tgz": 2019,
}
HISTORIC = "712adf84d696233fc1ccbab34b797a5bacdd3ebd"
GIT_BLOB = "fb0e8b98b63283155186380892c2959e883d466c"
GIT_PTR = "d6472e987dc6dd561e97d6220fb68a1a8514010d"


def blob(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def archive_dates():
    """Member timestamps are metadata, not independent or signed publication dates."""
    manifest = {r["name"]: r for r in read(RELEASE / "sources/files.jsonl.gz")}
    archives = {}
    for name, year in LATEST_YEARS.items():
        path = RAW / name
        h = sha256(path)
        if h != manifest[name]["sha256"]:
            raise ValueError("Wrong archive")
        if name.endswith(".zip"):
            with ZipFile(path) as z:
                dates = Counter(r.date_time[0] for r in z.infolist() if not r.is_dir())
        else:
            with tarfile.open(path, "r|gz") as z:
                dates = Counter(datetime.fromtimestamp(r.mtime, timezone.utc).year for r in z if r.isfile())
        if not dates or max(dates) > year:
            raise ValueError(f"Unexpected archive timestamp in {name}")
        archives[name] = dict(years=dates, sha256=h)
    p = RAW / "cook_hh.csv"
    digest = sha256(p)
    pointer = (
        f"version https://git-lfs.github.com/spec/v1\noid sha256:{digest}\nsize {p.stat().st_size}\n"
    ).encode()
    q = RAW / "coop.pkl"
    regular = blob(q.read_bytes())
    ref = blob(pointer)
    if (regular, ref) != (GIT_BLOB, GIT_PTR) or any(
        sha256(RAW / name) != manifest[name]["sha256"] for name in ("coop.pkl", "cook_hh.csv")
    ):
        raise ValueError("Game archives differ from the 2019 objects")
    save_json(
        DATES,
        dict(
            archives=archives,
            cooperation=dict(
                revision=HISTORIC,
                year=2019,
                git_blob=regular,
                git_lfs_blob=ref,
                git_lfs_sha256=digest,
                git_lfs_size=p.stat().st_size,
            ),
        ),
    )


def restricted(d, rows, strict):
    import numpy as np

    from .reliability import scores
    from .review_metrics import assess

    if not any(strict):
        return {}
    if all(strict):
        raise ValueError("Unchanged domains should use the published estimates")
    mask = np.array(strict)
    groups = np.array([r["group"] for r in rows])
    out = {}
    for engine in ["lora", "reference"] + (["direct"] if d in TEXT_DOMAINS else []):
        v = scores(d, engine)
        if groups.tolist() != v.groups:
            raise ValueError("Misaligned test cases")
        v.fixed()
        labels = np.where(v.issued, "model", np.where(v.covered, "human", "uncertain"))
        stats = {}
        for key, index in [("retained", mask), ("excluded", ~mask)]:
            y = np.tile([0, 1], int(index.sum()))
            s, _ = assess(
                y, v.p[index].ravel(), np.repeat(groups[index], 2), v.high, labels[index].ravel(), draws=1000
            )
            stats[key] = s
        out[engine] = stats
    return out


def summary():
    from threadpoolctl import threadpool_limits

    source = registry()
    if {v["method"] for v in source.values()} != KINDS:
        raise ValueError("Missing source category")
    dates = load_json(DATES)
    digests = {r["name"]: r["sha256"] for r in read(RELEASE / "sources/files.jsonl.gz")}
    for name in LATEST_YEARS:
        record = dates["archives"][name]
        if record["sha256"] != digests[name] or max(map(int, record["years"])) > LATEST_YEARS[name]:
            raise ValueError("Bad archive dates")
    keys = tuple(source)
    amounts = defaultdict(Counter)
    results = {}
    for d in DOMAINS:
        rows = matrix(d)
        kinds = Counter()
        test = Counter()
        strict = []
        held = []
        for r in rows:
            kind = source[match(r["source"], keys)]["method"]
            amounts["core" if d in CORE else "extra"][kind] += 1
            kinds[kind] += 1
            if r["split"] == "test":
                held.append(r)
                strict.append(kind in KEEP)
                test[kind] += 1
        result = dict(methods=kinds, test=test, before=len(held), after=sum(strict))
        if not all(strict):
            with threadpool_limits(limits=1):
                result["comparison"] = restricted(d, held, strict)
        results[d] = result
    save_json(REPORT, dict(methods=amounts, retained=sorted(KEEP), domains=results))
    print(dict(amounts), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("collect", "summary"))
    a = p.parse_args()
    if a.step == "collect":
        archive_dates()
    else:
        summary()
