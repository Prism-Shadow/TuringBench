"""Give the reader cohort-specific error rates without changing scores or decision gates."""

from __future__ import annotations

from .catalog import RESULTS, load_json
from .writing import TEXT_DOMAINS

LABELS = {"glm9": "GLM-4 9B", "ministral14": "Ministral 14B", "qwen9": "Qwen3.5 9B"}
EXTERNAL = {
    "context-recall": {"crosswoz": "CrossWOZ 中文咨询"},
    "architecture": {"d2l-en": "英文教材", "d2l-zh": "中文教材"},
    "fiction": {"wp2018": "WritingPrompts 故事"},
}


def sources(domain, engine):
    extra = EXTERNAL.get(domain, {})
    if engine == "archive":
        from .archive_reader import scores

        stats = scores()["domains"][domain]
        rows = [dict(**stats[k]["archive"], model=k, view="native") for k in LABELS]
        yield "test", "历史版留出题", rows
        return
    if engine == "passages":
        src = RESULTS / "passages"
        yield "test", "原测试题", load_json(src / (domain + ".json"))["scores"]
        if extra:
            archived = load_json(src / "archives.json")
            for key, label in extra.items():
                if archived[key]["domain"] != domain:
                    raise ValueError("Mismatched archive name")
                yield key, label, archived[key]["scores"]
    else:
        src = RESULTS / "text-transfer" / "assessment"
        for key, label in {"test": "原测试题", **extra}.items():
            tag = "held-" + domain if key == "test" else key
            rows = load_json(src / (tag + ".json"))["test" if key == "test" else "external"]
            yield key, label, [r for r in rows if r["engine"] == engine]


def reading(label, r):
    return dict(
        generator=label,
        n=r["real"],
        groups=r["groups"],
        auc=r["auc"],
        coverage=r["coverage"],
        issued_fpr=r["issued_fpr"],
        issued_tpr=r["issued_tpr"],
        model_as_human=r["model_as_human"],
        auc_interval=r.get("interval", {}).get("auc"),
    )


def speech(engine):
    names = {
        "diffwave": "DiffWave",
        "melgan": "MelGAN",
        "parallel_wave_gan": "Parallel WaveGAN",
        "wavegrad": "WaveGrad",
        "wavenet": "WaveNet",
        "wavernn": "WaveRNN",
    }
    labels = {"native": "原文件", "matched": "匹配时长与振幅并量化", "narrow": "匹配后再限带"}
    scores = [r for r in load_json(RESULTS / "voice.json")["scores"] if r["engine"] == engine]
    archives = []
    for key, label in labels.items():
        records = [r for r in scores if r["history"] == key]
        by = {r["model"]: r for r in records}
        if set(by) != set(names) or len(records) != len(names):
            raise ValueError("Missing or duplicated speech transfers")
        rows = [reading(name, by[m]) for m, name in names.items()]
        if len({(r["n"], r["groups"], r["issued_fpr"]) for r in rows}) != 1:
            raise ValueError("Unmatched speakers or recordings")
        archives.append(dict(key=key, label=label, rows=rows))
    h = archives[0]["rows"][0]
    primary = [r["auc"] for r in archives[0]["rows"]]
    summary = (
        f"另用 LibriSeVoc 的 {h['n']:,} 段历史朗读，分别和六种声码器对同一句的重建比较。"
        f"按原文件读入时，排序 AUC 为 {min(primary):.3f} 至 {max(primary):.3f}，"
        f"人类误报率为 {h['issued_fpr']:.1%}。"
    )
    context, worst = min(
        ((a["label"], v) for a in archives for v in a["rows"]), key=lambda pair: pair[1]["auc"]
    )
    risk = max(archives, key=lambda a: a["rows"][0]["issued_fpr"])
    warning = None
    if worst["auc"] < 0.5:
        setting = "此时" if context == risk["label"] else context + "时"
        warning = (
            f"真人朗读误报风险高。另一个档案中，{risk['label']}后人类误报率为 {risk['rows'][0]['issued_fpr']:.1%}。"
            f"{setting}，{worst['generator']} 出现反向排序，AUC 为 {worst['auc']:.4f}。"
            "请先核实录音与转码历史，勿依据该分数归因。"
        )
    return dict(
        archives=archives,
        summary=summary,
        warning=warning,
        condition="各行共用同一批真人原声，按朗读者分组，两类各半。这里只检验波形重建，无法确定文稿来源或说话人身份。",
    )


def service_followup():
    """Use the specified-domain full replies. Both conditions share human answers."""
    info = load_json(RESULTS / "text-transfer" / "service" / "summary.json")["studies"]["all"]
    conditions = info["versus_human"]
    for key, limit in (("standard", 80), ("concise", 15)):
        rows = []
        for model, label in LABELS.items():
            selected = conditions[model + "-" + key]["scores"]["native"]
            if selected["real"] != selected["synthetic"] or selected["real"] > info["n"]:
                raise ValueError("Inconsistent service denominators")
            rows.append(reading(label, selected))
        yield dict(key="service-" + key, label=f"CrossWOZ 另一批咨询 · 要求尽量在 {limit} 字以内", rows=rows)


def writer_followup(domain):
    """One historical continuation per parsed byline. All three generators see the same context."""
    label = {"personal-essay": "散文", "fiction": "小说"}[domain]
    study = load_json(RESULTS / "writer" / "summary.json")["domains"][domain]
    human = study["sources"]["human"]
    n = human["n"]
    bad = human["decisions"].get("model", 0)
    lo, hi = human["human_flag_interval"]
    rows = []
    for model, name in LABELS.items():
        result = study["comparisons"][model]["native"]
        if result["real"] != result["synthetic"] or result["real"] > n:
            raise ValueError("Check writer denominators")
        rows.append(reading(name, result))
    summary = (
        f"在另取的 {n} 份 2022 年前中文{label}节选中，{bad} 份历史稿被误报，"
        f"误报率的二项区间为 {lo:.1%} 至 {hi:.1%}。每个解析署名一篇，"
        "只代表能从存档取回并通过筛选的片段。"
    )
    return dict(key="archived-writer", label=f"另批中文{label}存档", rows=rows), summary


def study(domain, engine):
    """Always use selected domain and 50/50 prior for historical rates, including abstentions."""
    if domain == "speech" and engine in ("lora", "reference"):
        return speech(engine)
    if domain not in TEXT_DOMAINS or engine not in ("review", "lora", "direct", "passages", "archive"):
        return None
    comparisons = []
    for key, label, rows in sources(domain, engine):
        selected = {}
        for r in rows:
            source = r.get("model", r.get("source"))
            if source not in LABELS or r["view"] != "native" or r.get("split", "test") != "test":
                continue
            if source in selected:
                raise ValueError("Duplicate transfer estimate")
            selected[source] = reading(LABELS[source], r)
        if set(selected) != set(LABELS):
            raise ValueError("Missing generator")
        comparisons.append(dict(key=key, label=label, rows=[selected[m] for m in LABELS]))
    main = comparisons[0]["rows"]
    auc = [v["auc"] for v in main]
    detected = [v["issued_tpr"] for v in main]
    corpus = "历史版留出题" if engine == "archive" else "原测试题"
    summary = (
        f"在{corpus}上换用三种生成器后，排序 AUC 为 {min(auc):.3f} 至 {max(auc):.3f}，"
        f"模型稿检出率为 {min(detected):.1%} 至 {max(detected):.1%}。"
    )
    if engine == "review" and domain in ("personal-essay", "fiction"):
        extra, note = writer_followup(domain)
        comparisons.append(extra)
        summary += note
    if (domain, engine) == ("context-recall", "review"):
        a, b = service_followup()
        comparisons.extend((a, b))
        original, shorter = (
            next(v for v in arm["rows"] if v["generator"] == LABELS["qwen9"]) for arm in (a, b)
        )
        path = RESULTS / "text-transfer" / "service" / "trace.json"
        both = load_json(path)["studies"]["all"]["qwen9-standard"]["numbers"]
        summary += (
            f"另一批咨询中，{original['generator']} 在尽量不超过 80 字时的排序 AUC 为 "
            f"{original['auc']:.3f}，改成 15 字要求后为 {shorter['auc']:.3f}。两组分别生成。"
            f"按原要求，双方都写到所问数值的 {both['n']:,} 题中，生成回复比同题人类得分高的比例为 "
            f"{both['case']['mean']['win']:.1%}，并列各计一半。"
        )
    warning = None
    for archive in comparisons:
        bad = min(archive["rows"], key=lambda v: v["auc"])
        if bad["auc"] < 0.5:
            warning = (
                f"{archive['label']}中出现反向排序。与 {bad['generator']} 对照的 {bad['n']:,} 题里，"
                f"AUC 只有 {bad['auc']:.3f}，{bad['model_as_human']:.1%} 的生成回答被判得更接近人类。"
                "遇到类似任务，请勿依据该分数判定来源，优先核对原始记录。"
            )
            break
    return dict(
        archives=comparisons,
        summary=summary,
        warning=warning,
        condition="指定领域、人类和模型各半，分母包括证据不足的材料。这里只反映给定档案和生成设置，不能套用到新材料。",
    )


def lines(report):
    return [t for t in (report["warning"], report["summary"], report["condition"]) if t]
