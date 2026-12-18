"""Case-level chronology overlay and paired exports. Requires only the published files."""

from __future__ import annotations

import argparse
import csv
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from . import book_history, export_sft, page_history, period_sources, qa_cache, qa_more
from .catalog import CORE, DATA, DOMAINS, RESULTS, load_json, save_json, schema, sha256
from .common import RELEASE, dump, read, write
from .lineage import PARTS, REGISTRY, match, registry
from .period_sources import BASE
from .writing import TEXT_DOMAINS

POLICIES = ("all", "qa-verified", "archive")
EXPORTS = (*POLICIES, "archive-plus")
SUMMARY = BASE / "selection.json"
ELIGIBILITY = BASE / "eligibility.csv"
EXCLUSIONS = BASE / "exclusions.csv"
SETS = {"core": CORE, "extra": sorted(set(DOMAINS) - set(CORE)), "combined": DOMAINS}
QA_GAP = "qa-answer-unconfirmed"
NO_PAGE = "no-early-page"
DIFFERENT = "page-not-matched"
PASSES = {
    None: POLICIES,
    QA_GAP: POLICIES[:1],
    NO_PAGE: POLICIES[:2],
    DIFFERENT: POLICIES[:2],
}
REASONS = {
    QA_GAP: "旧库中尚未同时确认题目与完整回答",
    NO_PAGE: "本次未取得截止日前的可核验网页",
    DIFFERENT: "旧页面未按顺序匹配两个完整片段",
}
BASIS = {
    "wiki.tgz": "点击记录时间与旧服务器日期",
    "keys.zip": "压缩包内日期与旧服务器日期",
    "coop.pkl": "2019 年两个 Git 对象",
    "irc.zip": "对话时间与 2021 年仓库",
    "lccc*.parquet": "完整语料与 2020 年归档逐行核对",
    "daily.zip": "完整对话在 2021 年旧库内出现",
    "ed.tgz": "与 2021 年记录的 SHA-256 和大小一致",
    "crello*.parquet": "与早期模板的图层位置相符",
    "ad.json": "与 2019 年处理文件中的属性和正文对应",
    "wmt*.tgz": "与 2021 年记录的 MD5 一致",
    "blogs.zip": "所属 XML 与 2019 年文件逐字节相同",
    "arxiv": "论文末次版本日期与标题核对",
    "paired": "COCO 2017 图像经统一变换后像素一致",
    "cifake": "CIFAR-10 的色差和亮度核对",
    "la": "ASVspoof 2019 协议与成员校验和",
    "voice": "ASVspoof 2019 协议与成员校验和",
    "mbpp.jsonl": "2021 年仓库及同期 SHA-256 和大小",
    **dict.fromkeys(("boards", "films", "prelinger", "travel"), "馆藏上传时间与源文件时间上界"),
    **dict.fromkeys(("pg", "pg19*.parquet"), "早期版本内两个完整片段连续匹配"),
}


def policies(reason):
    if reason not in PASSES:
        raise ValueError("Unknown chronology flag")
    return PASSES[reason]


def training_counts(domain):
    """Use the *actual* capped draws. A crop variant contributes two rows."""
    result = {}
    for profile in export_sft.PROFILES:
        if profile != "table" and domain not in TEXT_DOMAINS:
            continue
        cases = Counter(t["case"] for t in export_sft.selected(domain, profile))
        if not cases or (profile != "passages" and max(cases.values()) != 1):
            raise ValueError("Invalid training draw")
        result[profile] = cases
    return result


def entries(domain):
    target = DATA / (domain + ".jsonl.gz")
    if schema(domain)["sha256"] != sha256(target):
        raise ValueError("Changed primary data")
    return read(target)


class Evidence:
    """No predictions, prompts, model outputs, ratings or human-side features enter the filter."""

    def __init__(self):
        self.sources = registry()
        self.patterns = tuple(self.sources)
        self.qa = {r["case"]: r for r in qa_cache.validated()}
        self.lookup, self.pages = page_history.validated()
        self.books = {v["case"]: v for r in book_history.validated() for v in r["rows"]}
        self.abstracts = {r["case"]: r for r in read(RELEASE / "sources/abstracts.jsonl.gz")}
        self.archives = period_sources.validated()

    def proof(self, domain, row, pattern):
        case = row["case"]
        if not 0 < row["year"] < 2022 or row["split"] not in PARTS:
            raise ValueError("Invalid source date or split")
        if domain == "open-qa":
            item = self.qa[case]
            if item["split"] != row["split"] or not pattern.startswith("eli5/"):
                raise ValueError("Wrong Q&A reference")
            if not qa_cache.corroborated(item):
                return QA_GAP, REASONS[QA_GAP]
            return None, "旧库问题中含标题且完整回答匹配"
        if pattern in page_history.SOURCES:
            item = self.pages[case]
            if not item["copies"]:
                return NO_PAGE, REASONS[NO_PAGE]
            if not page_history.confirmed(item):
                return DIFFERENT, REASONS[DIFFERENT]
            return None, "旧网页按顺序出现上文与目标段落"
        if pattern in ("pg", "pg19*.parquet"):
            item = self.books[case]
            if item["split"] != row["split"] or not (item["strict"] and item["strict"]["adjacent"]):
                raise ValueError("Unmatched historic book excerpt")
        if pattern == "arxiv":
            item = self.abstracts[case]
            if item["year"] != row["year"]:
                raise ValueError("Wrong paper date")
            if not item["equal"]:
                return None, "末次论文版本在截止日前，与另一个语料库的底稿有差异"
        if pattern in BASIS:
            return None, BASIS[pattern]
        if self.sources[pattern]["method"] == "snapshot":
            return None, "截止日前仓库版本"
        raise ValueError("Unclassified evidence for " + pattern)

    def detail(self, domain, row):
        pattern = match(row["source"], self.patterns)
        reason, basis = self.proof(domain, row, pattern)
        src = self.sources[pattern]
        return dict(
            case=row["case"],
            group=row["group"],
            domain=domain,
            split=row["split"],
            year=row["year"],
            source=row["source"],
            pattern=pattern,
            collection=src["collection"],
            method=src["method"],
            initial=src["date_basis"],
            basis=basis,
            reason=reason,
            policies=policies(reason),
        )

    def additional(self, case):
        if case in self.qa:
            stages = (*qa_more.STAGES, "cached")
            return dict(matched_stages=[k for k in stages if qa_more.success(self.qa[case], k)])
        if case in self.pages:
            item = self.pages[case]
            return dict(
                page=item["page"],
                captures=[
                    dict(**self.lookup[v["name"]], strict=v["strict"], relaxed=v["relaxed"])
                    for v in item["copies"]
                ],
            )
        if case in self.books:
            return dict(book_segments=self.books[case]["strict"])
        if case in self.abstracts:
            return dict(raid_reference_agrees=self.abstracts[case]["equal"])
        return {}


def check_support(sources, raw_counts):
    chinese = load_json(RESULTS / "zh-provenance.json")
    dialogues = chinese["lccc"]
    if dialogues["compared"] != dialogues["equal"] or dialogues["date"][0] >= 2022:
        raise ValueError("Dialogue coverage changed")
    for d, n in dialogues["selected"].items():
        if sources[d, "lccc*.parquet"] != n:
            raise ValueError("Changed LCCC sample")
    ads = chinese["copywriting"]
    if (
        ads["member_year"] >= 2022
        or ads["all"]["counts"]["n"] != sources["copywriting", "ad.json"]
        or ads["records"] != sha256(DATA / "copy-history.jsonl.gz")
    ):
        raise ValueError("Changed advertising archive")
    for d, v in load_json(RESULTS / "template-history.json").items():
        if not sources[d, "crello*.parquet"] == v["pairs"] == v["at_001"]:
            raise ValueError("Not all layouts were accounted for")
    if raw_counts != period_sources.validated():
        raise ValueError("Changed archive sizes")


def csv_output(path, headers, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        output = csv.DictWriter(f, fieldnames=headers, lineterminator="\n")
        output.writeheader()
        output.writerows(rows)


def sft_file(profile):
    meta = load_json(RELEASE / "sft/index.json")[profile]
    file = RELEASE / "sft" / (profile + ".jsonl.gz")
    if meta["file"] != file.name or sha256(file) != meta["sha256"]:
        raise ValueError("Changed public training examples")
    return read(file)


def summary():
    evidence = Evidence()
    groups = {}
    patterns = Counter()
    counts = Counter()
    tally = defaultdict(Counter)
    group_totals = defaultdict(set)
    raw = Counter()
    seen = set()
    negatives = []
    by_part = Counter()
    training = defaultdict(Counter)
    original = defaultdict(dict)
    public = defaultdict(Counter)
    labels = Counter()
    exceptions = defaultdict(Counter)
    for domain in DOMAINS:
        windows = training_counts(domain)
        for row in entries(domain):
            case, group, part = row["case"], row["group"], row["split"]
            if case in seen or groups.setdefault(group, part) != part:
                raise ValueError("Duplicate task or group spanning partitions")
            seen.add(case)
            item = evidence.detail(domain, row)
            source = item["pattern"]
            patterns[domain, source] += 1
            if row["source"] in evidence.archives:
                raw[row["source"]] += 1
            if item["reason"]:
                negatives.append({k: item[k] for k in ("case", "domain", "source", "split", "reason")})
                exceptions[item["reason"]][part] += 1
            cells = (domain, "combined", "core" if domain in CORE else "extra")
            for method in item["policies"]:
                for cell in cells:
                    tally[method, cell][part] += 1
                    group_totals[method, cell].add(group)
                counts[domain, source, method] += 1
                by_part[domain, source, method, part] += 1
            for profile, data in windows.items():
                times = data.pop(case, 0)
                if times:
                    if part != "train":
                        raise ValueError("Non-training example")
                    original[profile][case] = (domain, group, times, item["policies"])
                    for method in item["policies"]:
                        training[method, profile][domain] += times * 2
            labels[item["basis"]] += 1
        if any(windows.values()):
            raise ValueError("Unaccounted training case")
    check_support(patterns, raw)
    if set(p for d, p in patterns) != set(evidence.sources):
        raise ValueError("Unassigned source")
    for profile in export_sft.PROFILES:
        seen_sft = Counter()
        for r in sft_file(profile):
            case = r["case"]
            d, g, n, eligible = original[profile][case]
            if (d, g, "train") != (r["domain"], r["group"], r["split"]):
                raise ValueError("Public SFT row mismatch")
            seen_sft[case] += 1
            for policy in eligible:
                public[policy, profile][d] += 1
        if any(n != 2 * original[profile][c][2] for c, n in seen_sft.items()) or (
            profile == "table" and set(seen_sft) != set(original[profile])
        ):
            raise ValueError("Incomplete public training pair")
    policies_summary = {}
    for method in POLICIES:
        rows = {}
        for cell in [*SETS, *DOMAINS]:
            counter = tally[method, cell]
            gs = group_totals[method, cell]
            rows[cell] = dict(
                pairs=sum(counter.values()),
                groups=len(gs),
                splits=counter,
                split_groups=Counter(groups[g] for g in gs),
            )
        sft = {}
        for profile in export_sft.PROFILES:
            detail = training[method, profile]
            shared = public[method, profile]
            sft[profile] = dict(
                rows=sum(detail.values()),
                public_rows=sum(shared.values()),
                cases=sum(method in r[3] for r in original[profile].values()),
                domains=detail,
                shared=shared,
            )
        policies_summary[method] = dict(pairs=rows, training=sft)
    records = []
    for d, pattern in sorted(patterns):
        reg = evidence.sources[pattern]
        for method in POLICIES:
            records.append(
                dict(
                    domain=d,
                    source=pattern,
                    collection=reg["collection"],
                    original=reg["method"],
                    policy=method,
                    pairs=counts[d, pattern, method],
                    **{s: by_part[d, pattern, method, s] for s in PARTS},
                )
            )
    csv_output(ELIGIBILITY, list(records[0]), records)
    csv_output(
        EXCLUSIONS,
        ["case", "domain", "source", "split", "reason"],
        sorted(negatives, key=lambda r: r["case"]),
    )
    result = dict(
        policies=policies_summary,
        reasons=REASONS,
        excluded=exceptions,
        basis=labels,
        exclusions_sha256=sha256(EXCLUSIONS),
        eligibility_sha256=sha256(ELIGIBILITY),
    )
    save_json(SUMMARY, result)
    for k, t in policies_summary.items():
        print(k, t["pairs"]["combined"], {p: v["rows"] for p, v in t["training"].items()}, flush=True)
    return result


def excluded(policy):
    if policy == "archive-plus":
        from .early_links import evidence

        return excluded("archive") - set(evidence())
    if policy not in POLICIES or sha256(EXCLUSIONS) != load_json(SUMMARY)["exclusions_sha256"]:
        raise ValueError("Unexpected policy or exclusions")
    with EXCLUSIONS.open(encoding="utf-8-sig", newline="") as f:
        return {r["case"] for r in csv.DictReader(f) if policy not in policies(r["reason"])}


def inspect_case(case, domain=None):
    evidence = Evidence()
    for d in [domain] if domain else DOMAINS:
        for row in entries(d):
            if row["case"] == case:
                item = evidence.detail(d, row)
                train = {p: 2 * windows.get(case, 0) for p, windows in training_counts(d).items()}
                result = dict(item, training_rows=train, **evidence.additional(case))
                if d == "technical-blog" and item["reason"] == NO_PAGE:
                    from . import early_links

                    if early_links.OUT.exists():
                        extra = early_links.evidence()
                        result["supplementary_captures"] = extra.get(case, [])
                        result["added_in_archive_plus"] = case in extra
                return result
    raise ValueError("Unknown case in this release")


def export(folder, policy, index_only=False):
    """Export intact pairs, grouping and original SFT rows. Never modify the source release."""
    if policy not in EXPORTS or folder.resolve().is_relative_to(RELEASE.resolve()):
        raise ValueError("Use a new directory outside the study and a known policy")
    if policy == "archive-plus":
        from . import early_links

        summary_record, extra = early_links.export_settings()
        skip = excluded("archive") - set(extra)
    else:
        summary_record = load_json(SUMMARY)["policies"][policy]
        skip = excluded(policy)
    evidence = Evidence()
    folder.mkdir(parents=True, exist_ok=False)
    observed = set()
    keep = set()
    items = {}
    for domain in DOMAINS:
        expected = summary_record["pairs"][domain]
        rows = Counter()
        manifest = []

        def chosen():
            for row in entries(domain):
                info = evidence.detail(domain, row)
                case = row["case"]
                if policy == "archive-plus":
                    info = early_links.extended(info, extra)
                if (case in skip) != (policy not in info["policies"]) or case in observed:
                    raise ValueError("Unexpected selection")
                observed.add(case)
                if case not in skip:
                    keep.add(case)
                    rows[row["split"]] += 1
                    manifest.append(info)
                    yield row

        target = folder / "data" / (domain + ".jsonl.gz")
        if index_only:
            for _ in chosen():
                pass
        else:
            write(target, chosen())
            info = schema(domain)
            info.update(counts=expected["splits"], groups=expected["split_groups"], sha256=sha256(target))
            save_json(folder / "data/schema" / (domain + ".json"), info)
        if rows != expected["splits"] or len({r["group"] for r in manifest}) != expected["groups"]:
            raise ValueError("Different partition counts")
        out = folder / "index" / (domain + ".jsonl.gz")
        write(out, manifest)
        items[domain] = dict(pairs=len(manifest), index_sha256=sha256(out))
    if observed - keep != skip or len(keep) != summary_record["pairs"]["combined"]["pairs"]:
        raise ValueError("Incorrect export size")
    public = {}
    if not index_only:
        original = load_json(RELEASE / "sft/index.json")
        for profile in export_sft.PROFILES:
            target = folder / "sft" / (profile + ".jsonl.gz")
            write(target, (r for r in sft_file(profile) if r["case"] in keep))
            counts = Counter(r["domain"] for r in read(target))
            num = sum(counts.values())
            if (
                num != summary_record["training"][profile]["public_rows"]
                or counts != summary_record["training"][profile]["shared"]
            ):
                raise ValueError("Incomplete SFT export")
            metadata = {k: original[profile][k] for k in ("file", "base", "revision", "response_weights")}
            public[profile] = dict(rows=num, domains=counts, sha256=sha256(target), **metadata)
        save_json(folder / "sft/index.json", public)
        shutil.copytree(DATA / "readable/notices", folder / "data/readable/notices")
        shutil.copyfile(DATA / "readable/README.md", folder / "data/readable/original-notes.txt")
        shutil.copyfile(RELEASE / "sft/README.md", folder / "sft/original-notes.txt")
    shutil.copyfile(REGISTRY, folder / "collections.csv")
    text = [
        "# Origin24 年代筛选",
        "",
        f"按 {policy} 口径保留 {len(keep):,} 对。每个领域的 index 文件每行对应一对，带原始年代依据、复核结果和可用口径。完整文件清单见 selection.json。",
        "",
        "来源和分区字段只用于追溯和控制抽样，不能交给判别模型。只使用训练分区。抽样后的内容仍来自原版。原模型、校准和监督信号没有按本次子集重新训练。",
    ]
    if policy == "archive-plus":
        text.extend(
            [
                "",
                f"此口径在 archive 版上补入 {len(extra):,} 对技术文章。新增项目的 captures 列出早期副本与顺序命中记录，original_reason 保留第一版未纳入的原因。",
            ]
        )
    if not index_only:
        text.extend(
            [
                "",
                "同域 data 和 index 的 case 逐行对齐。sft 中只提供可公开训练行，行数和权重见 sft/index.json。请保留原始声明、材料署名与使用条件。两份 original-notes.txt 保留原版说明，原文中的相对路径指向原仓库。",
            ]
        )
    text.extend(
        [
            "",
            "详见[历史核查与复用条件](https://github.com/Prism-Shadow/TuringBench/blob/work/three-stage-pipeline/research/origin24/PERIOD.md)。",
        ]
    )
    (folder / "README.md").write_text("\n".join(text) + "\n", encoding="utf-8", newline="\n")
    result = dict(
        policy=policy,
        pairs=len(keep),
        domains=items,
        public_sft=public,
        original_selection=sha256(SUMMARY),
        release="research/origin24",
        warning="原版的统计量、折外监督和权重未重拟合。所附原版说明按原仓库的路径与分母解读。",
    )
    if policy == "archive-plus":
        result.update(supplement=sha256(early_links.OUT), additional_pairs=len(extra))
    save_json(folder / "selection.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    tasks = p.add_subparsers(dest="action", required=True)
    tasks.add_parser("summary")
    lookup = tasks.add_parser("lookup")
    lookup.add_argument("case")
    lookup.add_argument("--domain", choices=DOMAINS)
    out = tasks.add_parser("export")
    out.add_argument("--policy", choices=EXPORTS, default="archive")
    out.add_argument("--out", type=Path, required=True)
    out.add_argument("--index-only", action="store_true")
    args = p.parse_args()
    if args.action == "summary":
        summary()
    elif args.action == "lookup":
        print(dump(inspect_case(args.case, args.domain)))
    else:
        record = export(args.out, args.policy, args.index_only)
        print(record["policy"], record["pairs"], str(args.out), flush=True)


if __name__ == "__main__":
    main()
