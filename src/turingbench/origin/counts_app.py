"""Single-item analysis and independent prediction replay for the Chinese evidence reader."""

from __future__ import annotations

import hashlib
from functools import lru_cache

from . import archive_set, bands, cue_transfer, genres
from . import counts as c
from . import counts_reader as reader
from . import counts_sensitivity as sensitivity
from .catalog import STUDIES, load_json, vector
from .common import dump, read
from .decision import LABELS_ZH
from .evidence import calibrated

NOTE = (
    "仅比较同一题的一份稿件入档、另一份不入档的情形。两份都入档或都在档外不计。"
    "移除时只隐藏提示表的一行，不修改原作品。原始分差的变化至少为 0.08 且同向才算通过。"
    "这些数字表示训练档案中的关联，不能证明创作过程。"
)


def sample(d, index, side):
    if d not in c.NAMES or index < 0 or side not in (0, 1):
        raise ValueError("请检查领域、序号和来源位置")
    for i, r in enumerate(r for r in c.matrix(d) if r["split"] == "test"):
        if i == index:
            cols = c.definition(d)["columns"]
            return (d, dict(zip(cols, r["x"][side], strict=True)), [], None), r["case"]
    raise ValueError("没有这个测试序号")


def test_info(data):
    stats = data["chinese"]
    return dict(
        real=data["pairs"],
        synthetic=data["pairs"],
        groups=data["groups"],
        auc=stats["auc"],
        brier=stats["brier"],
        ece=stats["ece"],
        coverage=stats["coverage"],
        issued_fpr=stats["fpr"],
        issued_tpr=stats["tpr"],
        reverse=stats["reverse"],
        auc_interval=stats["interval"]["auc"],
        simple_auc=data["simple"]["auc"],
        evidence_exact=data["evidence"]["exact"],
        groups_alerted=stats["any_alert_groups"],
    )


def evidence(d, ref, cells, observations, cal, prior):
    facts = reader.statement(d, ref, cells, observations["chinese"])
    for value in facts.values():
        value["without"] = calibrated(observations["chinese"]["raw"] - value["change"], cal, prior)
    return facts


@lru_cache(maxsize=36)
def transfer_scores(d):
    if d not in genres.LABELS and d not in archive_set.DOMAINS:
        return {}
    info = load_json(c.path(d, "detail"))["test"]
    return {k: v for k, v in info.items() if v["pairs"] >= 30}


@lru_cache(maxsize=36)
def transfer(d):
    usable = transfer_scores(d)
    if not usable:
        return None
    lo = min(usable, key=lambda k: usable[k]["chinese"]["auc"])
    low = usable[lo]
    high = max(q["chinese"]["auc"] for q in usable.values())
    if "setting" in low:
        system, mode, penalty = low["setting"]
        name = (
            system
            + " "
            + ("随机" if mode == "sampling" else "贪心")
            + ("、加重复惩罚" if penalty == "yes" else "、无额外重复惩罚")
        )
    else:
        name = {"glm9": "GLM-4-9B", "ministral14": "Ministral-3-14B", "qwen9": "Qwen3.5-9B"}[lo]
    stats = low["chinese"]
    return (
        f"另按同题生成设置分列，至少有 30 对的 {len(usable)} 项中，AUC 范围为 {stats['auc']:.3f} 到 {high:.3f}。"
        f"最低的一项是 {name}，共 {low['pairs']:,} 对，"
        f"其中 {stats['counts']['model'].get('human', 0):,} 份模型稿被明确判向人类，"
        f"检出 {stats['counts']['model'].get('model', 0):,} 份。"
        "各设置可能覆盖不同的题，极值只作提示。"
        + ("换生成条件后排序出现逆转，低分也不能排除模型参与。" if stats["auc"] < 0.5 else "")
    )


def conditions(d, stats, ref, options, text):
    from .classify import DEFAULT_NOTE, MIN_CONFIDENCE, NOTES, observed_language

    flags = []
    notes = []
    if options:
        notes.append("按建议领域估计。若领域不符，请手动重选。新增六类英文写作需手动选择。")
        if options[0]["probability"] < MIN_CONFIDENCE:
            flags.append("route")
    if d in genres.LABELS:
        end = "末尾" if d == "recipes" else "开头"
        notes.append(
            f"只读英文材料{end} 80 个字词单元。使用同类历史材料作参照和校准，此类文章未参与更新语言模型参数。"
        )
    else:
        notes.append(NOTES.get(d, DEFAULT_NOTE))
    if d in STUDIES["editing"]:
        notes.append("视频分析前 420 秒检出的前 6 至 8 个镜头。分镜按提供顺序分析。")
    if d == "speech":
        notes.append("最多读取前 30 秒，不鉴定说话者。")
    if page := getattr(stats, "page", None):
        notes.append(f"主判定只检查第 {page} 页的渲染图，未评估其余页面。")
    if text and d in archive_set.DOMAINS:
        langs = load_json(archive_set.SELECTION)["domains"][d]["languages"]["train"]
        lang = observed_language(text)
        if lang not in langs:
            flags.append("language")
        elif langs[lang] < 100:
            notes.append("该语言在同领域训练档案中不足 100 对，读数不稳定。")
        if stats["units"] < 5:
            flags.append("short")
    outside = sum(
        not t["span"][0] <= stats[ref["columns"][t["column"]]] <= t["span"][1] for t in ref["terms"]
    )
    if outside >= max(3, len(ref["terms"]) * 0.25):
        flags.append("outlier")
    return flags, notes


def review(observation, prior, *, detector=None, record=None):
    from .counts_infer import batch_scores, validate

    if (detector is None) == (record is None):
        raise ValueError("请选择运行模型或重放现有记录")
    d, values, options, text = observation
    spec = c.definition(d)
    ref, params, study = reader.resources(d)
    data = params["parameters"]
    row = vector(spec["columns"], values)
    flags, notes = conditions(d, values, ref, options, text)
    cells = c.clues(ref, row)
    messages = {name: c.generate(d, subset) for name, subset in c.variants(cells)}
    if record is None:
        detector.prepare()
        dataset = [({}, messages, False, cells, None, None)]
        pred = next(batch_scores(detector.model, detector.codec, dataset, detector.device, 3, 1))
        scores = pred["output"]
    else:
        case, side = record
        if type(side) is int and side in (0, 1):
            tag = ("H", "M")[side]
        elif d in genres.LABELS and side in tuple(f"v{j:02d}" for j in range(len(genres.CONFIGS))):
            tag = side
        else:
            raise ValueError("所选的留出版本无效")
        key = dict(
            case=case,
            split="test",
            tag=tag,
            input=hashlib.sha256(dump(messages).encode()).hexdigest()[:32],
        )
        pred = next((z for z in read(c.path(d, "raw")) if z["case"] == case and z["tag"] == key["tag"]), None)
        if pred is None:
            raise ValueError("未保存这个测试条目")
        validate(pred, key, messages, pred["free"] is not None)
        scores = pred["output"]
        flags = []
        notes.insert(0, "重放同领域留出测试记录，没有现场生成。新材料另查篇幅、语种和异常范围。")
    obs = reader.observed(cells, scores)
    main = reader.decide(obs["chinese"], data["chinese"], prior, flags)
    simple = reader.decide(obs["simple"], data["simple"], prior, flags)
    facts = evidence(d, ref, cells, obs, data["chinese"], prior)
    if text and record is None and (d in archive_set.DOMAINS or d in genres.LABELS):
        from .text_trace import attach

        attach(text, facts)
    audit_cells = cue_transfer.evidence(d, ref, cells, record[0] if record else None)
    for key, item in facts.items():
        item["transfer"] = audit_cells[key]
    q = study["test"]
    spread = sensitivity.spread(obs["chinese"], sensitivity.reduced(data["chinese"]), main, prior, flags)
    if spread:
        spread["description"] = sensitivity.describe(spread)
    m = test_info(q)
    head = scores["full"]
    if prior != 0.5:
        notes.append("换算先验假设同类材料的分布不变，只有模型稿的占比变化。")
    if m["groups"] < 30:
        notes.append("本领域测试不足 30 个来源组，区间可能不稳定。")
    if extra := transfer(d):
        notes.insert(0, extra)
    if d == "personal-essay":
        from .transfer_note import movie_followup

        notes.append(movie_followup("counts")[1])
    if main["direction"] != simple["direction"]:
        notes.append("微调模型与同表简易加总未给出相同方向，请核对参照条件。")
    verified = messages["full"][1].removesuffix("\n来源判断　")
    corrections = head["corrections"]
    audit = (
        f"给定前面已核实的内容，逐个检查说明的 {head['tokens']} 个词元，"
        + (f"其中 {corrections} 处已按参照表校正。" if corrections else "全部与参照表一致。")
        + "来源分差在核实后的说明上读取，概率经独立样本校准。"
    )
    report = dict(
        domain=d,
        domain_zh=spec["label"],
        engine="counts",
        decision=main["direction"],
        conclusion=LABELS_ZH[main["direction"]],
        probability=main["p"],
        balanced_probability=main["balanced"],
        prior=prior,
        flags=[reader.REASONS[k] for k in main["reasons"]],
        candidates=options[:3],
        evidence=facts,
        evidence_note=NOTE,
        limits=notes,
        sensitivity=spread,
        score_band=sensitivity.band(q, main["balanced"], bool(options)),
        label_margin=obs["chinese"]["raw"],
        test=m,
        simple=dict(
            probability=simple["p"], conclusion=LABELS_ZH[simple["direction"]], margin=obs["simple"]["raw"]
        ),
        explanation=verified,
        audit=dict(tokens=head["tokens"], corrections=corrections, note=audit),
        tail=main["tail"],
        calibration_pairs=data["chinese"]["n"],
        reference_pairs=ref["pairs"],
        prompt=messages["full"][0].split("user\n", 1)[1].split("<|im_end|>", 1)[0],
        replayed=record is not None,
        caution="概率只适用于相近材料与设定先验，无法换算成机器创作占比。请勿据此认定作弊、抄袭或作者身份。",
    )
    if not options and (record is None or type(record[1]) is int):
        from . import counts_alerts

        alert = counts_alerts.display(d, prior, main["direction"])
        if alert is not None:
            report["alert_stream"] = alert
            notes.append(alert["note"])
    if page := getattr(values, "page", None):
        report["page"] = page
    from .measurement import attach as attach_measurements

    attach_measurements(report, values)
    if report["score_band"]:
        from .score_shift import lookup

        if extra := lookup("counts", d, report["score_band"]):
            report["score_band"]["shift"] = extra
    from .typicality import attach as compare_distances

    return compare_distances(report, values)


def highlights(r):
    from .brief import measurement, percent

    lines = []
    for key, side in zip(c.DIRECTIONS, ("偏模型", "偏人类"), strict=True):
        f = r["evidence"].get(key)
        if not f:
            lines.append(f"{side}　没有符合计数标准的指标。")
            continue
        status = "通过" if f["confirmed"] else "未通过"
        note = "" if f["within"] else "输入值在训练范围外。"
        lines.append(
            f"{side}　{f['label']}为 {f['rounded']}。仅模型稿同档 {f['model']} 对，仅历史稿同档 "
            f"{f['human']} 对，涉及 {f['groups']} 组。隐藏这一行后估计为 {percent(f['without'])}，"
            f"{status}方向复核。{note}"
            f"{f['transfer']['description']}"
        )
        lines[-1] += measurement(f)
    return lines


def brief(r):
    from . import typicality
    from .brief import percent, placement, visual

    lines = highlights(r)
    source = "测试预测重放" if r["replayed"] else "本机分析"
    routing = "自动建议" if r["candidates"] else "指定"
    m = r["test"]
    a = r["simple"]
    rows = [
        "TuringBench · Origin24　中文计数说明",
        f"{source}　{routing}领域　{r['domain_zh']}",
        "",
        r["conclusion"],
        f"模型来源条件估计 {percent(r['probability'])}，设定模型先验 {percent(r['prior'])}。"
        f"先验各半时为 {percent(r['balanced_probability'])}。",
        *(["判定限制　" + "、".join(r["flags"]) + "。"] if r["flags"] else []),
        "",
        *typicality.lines(r),
        f"主要线索 · 同领域参照 {r['reference_pairs']:,} 对",
        *visual(r),
        *placement(r),
        *lines,
        r["evidence_note"],
        r["audit"]["note"],
        f"校准材料 {r['calibration_pairs']:,} 对。历史稿高分尾部 {percent(r['tail']['model'])}，"
        f"模型稿低分尾部 {percent(r['tail']['human'])}。两个排名均含加一校正。",
        *([r["sensitivity"]["description"]] if r.get("sensitivity") else []),
        f"另以同表简易加总估计为 {percent(a['probability'])}，{a['conclusion']}。",
        "",
        "已知领域的留出测试",
        f"{m['real']:,} 对，{m['groups']:,} 组。排序 AUC {m['auc']:.3f}，同表加总 AUC {m['simple_auc']:.3f}。"
        f"明确判定 {percent(m['coverage'])}，人类误报 {percent(m['issued_fpr'])}，模型检出 {percent(m['issued_tpr'])}。"
        f"逐词元复核无需校正整段说明的比例为 {percent(m['evidence_exact'])}。",
        *bands.describe(r.get("score_band")),
        *r["limits"],
        "",
        r["caution"],
    ]
    return dict(text="\n".join(rows), highlights=lines)
