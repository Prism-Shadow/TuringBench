"""Give the reader cohort-specific error rates without changing scores or decision gates."""

from __future__ import annotations

from .catalog import RESULTS, load_json, sha256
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
    controls = load_json(RESULTS / "voice-controls.json")
    quantized = controls["results"][engine]["conditions"]["001"]
    if controls["inputs"]["n"] != h["n"] or controls["groups"] != h["groups"]:
        raise ValueError("Different readers in audio preprocessing test")
    quantization = (
        f"同批真人录音在统一读入后只做 16 位量化，{quantized['alerts']:,} 段被误报"
        f"（{quantized['fpr']:.1%}）。这项测试没有改变说话人或朗读内容。"
    )
    summary += quantization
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
            f"单独做 16 位量化时，误报率为 {quantized['fpr']:.1%}。请先核实录音与转码历史，勿依据该分数归因。"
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


def movie_followup(engine):
    """Compare the fixed personal-essay route on matched Chinese movie reviews, separately from prose."""
    if engine not in ("review", "counts"):
        raise ValueError("No movie study for this reader")
    study = load_json(RESULTS / "movie-opinions" / "detector.json")
    panel = study["panels"]["controlled"]
    n, groups = panel["unique_cases"], panel["groups"]
    if study["domain"] != "personal-essay" or set(panel["systems"]) != set(LABELS):
        raise ValueError("Unmatched movie reader")
    rows = []
    for model, label in LABELS.items():
        result = panel["systems"][model]["native"][engine]
        if result["pairs"] != n or result["groups"] != groups:
            raise ValueError("Check movie denominators")
        info = dict(result, real=n, interval={"auc": result["auc_interval"]})
        rows.append(reading(label, info))
    if len({r["issued_fpr"] for r in rows}) != 1:
        raise ValueError("Historical movie reviews were not shared")
    detected = [v["issued_tpr"] for v in rows]
    if engine == "review":
        note = (
            f"另用 {groups} 部电影的 {n} 份历史短评，三款模型按星级和篇幅要求各写一份对应稿，"
            f"原长检出率为 {min(detected):.1%} 至 {max(detected):.1%}。"
            "年代、写作要求和用语都可能提供捷径，无法推断普通随笔的检出率。"
        )
    else:
        short = panel["equal_systems"]["equal"][engine]
        if any(s["equal"][engine]["pairs"] != n for s in panel["systems"].values()):
            raise ValueError("Missing equal-prefix movie comparisons")
        note = (
            f"中文观影短评外测，手动指定生活随笔、先验各半。{n} 份历史稿的原长误报率为 "
            f"{rows[0]['issued_fpr']:.1%}，各对取等长开头（最多 48 个字词单元），"
            f"三款生成器等权的误报率为 {short['issued_fpr']:.1%}。请勿据此给短评归因。"
        )
    return dict(key="opinion", label="中文观影短评 · 同片与星级条件，按原长读入", rows=rows), note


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


def draft_followup():
    """Treat machine editing of a human first version as a separate condition."""
    stats = load_json(RESULTS / "drafts" / "summary.json")
    control = stats["submissions"]["all"]
    rows = []
    for model, label in LABELS.items():
        comparison = stats["models"][model]["second_to_model"]["detection"]
        if comparison["real"] != comparison["synthetic"] or comparison["real"] != comparison["groups"]:
            raise ValueError("Check counts for revised abstracts")
        rows.append(reading(label, comparison))
    if len({(x["n"], x["issued_fpr"]) for x in rows}) != 1:
        raise ValueError("Models must share historical versions")
    rates = [r["issued_tpr"] for r in rows]
    issued = round(control["alert"]["end"] * control["n"])
    note = (
        f"另有 {control['n']:,} 篇早期英文摘要，真实二稿中有 {issued} 篇被误报。"
        f"在其中 {rows[0]['n']} 篇的同底稿试验中，三款模型润色后有 {min(rates):.1%} 至 "
        f"{max(rates):.1%} 的稿件被提示。润色稿保留人类初稿内容，得分无法估算改动比例。数字和单位应另行核实。"
    )
    return dict(key="revisions", label="两次投稿 · 真实二稿与人类初稿经模型润色的版本", rows=rows), note


def translations(engine):
    """Keep WMT 2021 separate from the primary news cohort, with a row per human reference."""
    src = RESULTS / "news-translation"
    study = load_json(src / "summary.json")
    space = load_json(src / "spacing.json")
    data = study["scores"][engine]
    n, groups = study["items"], study["groups"]
    variants = data["reference"]
    a, b = ("translator-A", "translator-B")
    if set(variants) != {a, b} or set(variants[a]["systems"]) != set(variants[b]["systems"]):
        raise ValueError("Reference mismatch for translations")
    system_count = len(variants[a]["systems"])
    shifted = space["scores"][engine]["versions"]["all"]
    if (
        shifted["n"] != n * system_count
        or space["items"] != n
        or space["groups"] != groups
        or space["sample"] != study["selection"]
        or space["baseline"] != sha256(src / "summary.json")
        or any(sum(v.values()) != n for v in data["outcomes"].values())
    ):
        raise ValueError("Unpaired translation scores")
    rows = []
    for label in (a, b):
        numbers = variants[label]["macro"]
        stats = {k: v["estimate"] for k, v in numbers.items()}
        stats.update(real=n, groups=groups, interval={"auc": numbers["auc"]["interval"]})
        rows.append(reading(f"机构 {label[-1]} 对 {system_count} 套系统均值", stats))
    av = data["ranking"]["verified"]
    note = (
        f"在 WMT 2021 的 {n:,} 道英译中新闻题中，两家机构的译文和同一批机译比较，"
        f"误报率分别为 {rows[0]['issued_fpr']:.1%}、{rows[1]['issued_fpr']:.1%}。"
        f"按题平均，来源分数将读者评分较低的机译排在更像模型一侧的比例为 {av['estimate']:.1%}，"
        f"来源分相等各计一半。仅删中文标点紧邻的空格，{shifted['edited']:,} 份有改动的机译中，"
        f"{shifted['changed']:,} 份的三类判定改变。"
    )
    return dict(key="wmt21", label="WMT 2021 英译中新闻 · 两家机构分别参照", rows=rows), note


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
    if (domain, engine) == ("personal-essay", "review"):
        extra, note = movie_followup(engine)
        comparisons.append(extra)
        summary += note
    if engine == "review" and domain in ("personal-essay", "fiction"):
        extra, note = writer_followup(domain)
        comparisons.append(extra)
        summary += note
    if domain == "localization" and engine in ("review", "direct"):
        extra, note = translations(engine)
        comparisons.append(extra)
        summary += note
    if (domain, engine) == ("abstract", "review"):
        extra, note = draft_followup()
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
            if archive["key"] == "wmt21":
                warning = (
                    f"英译中新闻有反向排序风险。WMT 2021 中，{bad['generator']}的 AUC 为 "
                    f"{bad['auc']:.4f}，机译检出率只有 {bad['issued_tpr']:.1%}。"
                    "请核实原文、译者记录和排版，勿根据此分数归因或评价译文质量。"
                )
                break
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
