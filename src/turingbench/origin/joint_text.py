"""Optional conservative verdict for two text readers. Never average the two estimates."""

from __future__ import annotations

from functools import lru_cache

from .catalog import RESULTS, load_json
from .decision import LABELS_ZH
from .writing import TEXT_DOMAINS

LABELS = {"review": "默认文字复核", "passages": "逐段估计"}


def verdict(a, b):
    if a not in LABELS_ZH or b not in LABELS_ZH:
        raise ValueError("Unknown decision")
    return a if a == b else "uncertain"


@lru_cache(maxsize=1)
def study():
    return load_json(RESULTS / "agreement.json")


def benchmark(d):
    row = study()["domains"][d]["ai"]
    result = row["reports"]["both"]
    return {k: row[k] for k in ("n", "groups", "real", "synthetic", "opposite")} | {
        k: result[k]
        for k in (
            "coverage",
            "issued_tpr",
            "issued_fpr",
            "model_as_human",
            "false_human",
            "false_model",
            "accepted",
            "detections",
            "groups_affected",
        )
    }


def combine(a, b):
    if (
        (a["engine"], b["engine"]) != ("review", "passages")
        or a["domain"] not in TEXT_DOMAINS
        or any(a[k] != b[k] for k in ("domain", "domain_zh", "prior", "candidates"))
    ):
        raise ValueError("两种读法的材料领域或先验不一致")
    d = a["domain"]
    result = verdict(a["decision"], b["decision"])
    if result != "uncertain":
        flags = []
    elif a["decision"] == b["decision"]:
        flags = ["两种读法都没有足够证据"]
    elif "uncertain" in (a["decision"], b["decision"]):
        flags = ["有一种读法认为证据不足"]
    else:
        flags = ["两种读法给出了相反的判断"]
    note = "只在两种读法都给出同一明确方向时保留。两者共享基座和部分训练材料，不能合并概率，也不能视为两份独立证明。"
    metrics = benchmark(d)
    history = (
        f"已知领域、两类各半的 {metrics['real']:,} 对测试中，"
        f"两种读法共同给出方向 {metrics['accepted']:,} 次，"
        f"人类稿误报 {metrics['false_model']:,} 份，模型稿检出 {metrics['detections']:,} 份，"
        f"判为更接近人类的模型稿 {metrics['false_human']:,} 份。"
    )
    limits = ["严格筛选会漏掉更多生成材料。误报较少可能只是判定数量减少。"]
    if a["clipped"]:
        limits.append("默认文字复核只读了开头约 300 个词元。")
    ledger = b["ledger"]
    if ledger["retained"] < ledger["units"]:
        limits.append(f"逐段估计只抽取 {ledger['retained']} / {ledger['units']} 个有效字词。")
    if a["candidates"]:
        limits.append("领域由两种读法共用的程序自动建议，选错领域会同时影响两边。")
    if d == "context-recall":
        source = study()["archives"]["crosswoz"]["qwen9"]
        risk = source["reports"]["both"]
        limits.insert(
            0,
            f"在 CrossWOZ 的 {source['synthetic']} 份 Qwen3.5 中文咨询回复里，两种读法一致将 "
            f"{risk['detections']} 份判为模型，另将 {risk['false_human']} 份误判为人类。此类咨询不宜归因。",
        )
    if d == "copywriting":
        limits.append("两路共同表现用同一份有遮盖的文案测试，逐段版单独成绩用未遮盖的原稿。")
    return dict(
        engine="agreement",
        decision=result,
        conclusion=LABELS_ZH[result],
        flags=flags,
        domain=d,
        domain_zh=a["domain_zh"],
        prior=a["prior"],
        candidates=a["candidates"],
        readers={"review": a, "passages": b},
        estimates={"review": a["probability"], "passages": b["probability"]},
        note=note,
        history=history,
        test=metrics,
        limits=limits,
        caution=a["caution"],
    )


def describe(result):
    from . import typicality

    return [
        f"{result['domain_zh']}　两种读法核对　{result['conclusion']}",
        *result["flags"],
        *typicality.lines(result),
        result["note"],
        result["history"],
        *result["limits"],
    ]


def attach(r):
    from . import brief

    readings = {k: brief.attach(t, standalone=False) for k, t in r["readers"].items()}
    highlights = []
    for k, t in readings.items():
        highlights.extend(f"{LABELS[k]} · {v}" for v in t["brief"]["highlights"])
    lines = ["TuringBench · Origin24　两种读法核对", *describe(r)]
    for k, t in readings.items():
        lines.extend(["", LABELS[k], t["brief"]["text"]])
    return dict(r, readers=readings, brief=dict(highlights=highlights, text="\n".join(lines)))
