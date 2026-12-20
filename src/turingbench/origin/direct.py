"""Optional text-only reader. Evidence proposals precede a class score and are checked by ablation."""

from __future__ import annotations

from functools import lru_cache

from . import segments
from .catalog import ARTIFACTS, RESULTS, load_json, matrix, schema, sha256, vector
from .common import read
from .decision import DISQUALIFIERS, LABELS_ZH, decide
from .decoder import Codec, load_adapter, predict
from .evidence import CUES, calibrated
from .writing import TEXT_DOMAINS


class PassageCodec(Codec):
    # The 300-token material limit is imposed before JSON quoting. Repeated
    # backslashes can expand the serialization, including on ablation inputs.
    prompt_limit = 1024
    weights = (0.35, 0.35, 0.35, 0.35, 3, 0.25)
    selected = staticmethod(segments.signed)
    allowed = staticmethod(segments.available)

    def text(self, d, t):
        return segments.prompt(d, t)


def prepare_direct(codec, domains, cap, dev_cap):
    from .fit import fold
    from .fragments import PRIVATE

    train = []
    development = {}
    stats = {}
    for d in domains:
        if d not in TEXT_DOMAINS:
            raise ValueError("Direct adapter requires a supported text domain")
        path = PRIVATE / f"{d}.jsonl.gz"
        public = segments.INPUT / f"{d}.jsonl.gz"
        control = {r["case"]: r for r in matrix(d, ["train", "dev"])}
        by_split = {"train": [], "dev": []}
        for r, meta in zip(read(path), read(public), strict=True):
            q = control.pop(r["case"])
            f = fold(q["group"]) if q["split"] == "train" else None
            target = [segments.target(z) + c for z, c in zip(meta["effects"], "RM", strict=True)]
            if (
                q["split"] != r["split"]
                or q["split"] != meta["split"]
                or meta["case"] != r["case"]
                or meta["fold"] != f
                or f != r["fold"]
                or r["targets"] != target
                or meta["targets"] != target
            ):
                raise ValueError("Invalid fragment supervision")
            by_split[r["split"]].append(r)
        n = 0
        for stage, limit in (("train", cap), ("dev", dev_cap)):
            group = by_split[stage][: limit or None]
            prompts = [v for r in group for v in r["inputs"]]
            labels = [v for r in group for v in r["targets"]]
            if not prompts:
                raise ValueError("Missing training or development set")
            enc = codec.encode(d, prompts)
            if max(map(len, enc)) > 507:
                raise ValueError("Raw input longer than expected")
            if stage == "train":
                n = len(group)
                train.extend((p, codec.answer(a)) for p, a in zip(enc, labels, strict=True))
            else:
                development[d] = [
                    (t, e, a[:4], int(a[-1] == "M")) for t, e, a in zip(prompts, enc, labels, strict=True)
                ]
        stats[d] = dict(
            train_pairs=n,
            dev_pairs=len(group),
            supervision_sha256=sha256(public),
            input_set_sha256=sha256(path),
        )
    return train, development, stats


def model_for(device, base=None):
    m, t = load_adapter(base, device, segments.ADAPTER)
    return m, PassageCodec(t)


@lru_cache(maxsize=16)
def artifacts(d):
    if d not in TEXT_DOMAINS:
        raise ValueError("请使用原文模式支持的文字领域")
    cfg = load_json(ARTIFACTS / "direct-calibration" / f"{d}.json")
    if cfg["sha256"] != schema(d)["sha256"]:
        raise ValueError("原文模型的输入版本不一致")
    scores = load_json(RESULTS / "direct" / f"{d}.json")
    m = next(r for r in scores if r["split"] == "test" and r["kind"] == "main")
    return cfg, m


def verified_reasons(problem, codes, raw, removed, cal, prior):
    base = calibrated(raw, cal, prior)
    audit = segments.checks(codes, raw, removed)
    selected = segments.signed(codes)
    reasons = {"for_model": [], "against_model": []}
    details = []
    for i, delta in enumerate(audit["deltas"]):
        c = CUES[i]
        direction = 1 if delta > 0 else -1
        p = calibrated(removed[i], cal, prior)
        proposed = 1 if (c, 1) in selected else -1 if (c, -1) in selected else 0
        item = dict(
            fragment=c,
            excerpt=problem["parts"][i].strip(),
            without=p,
            probability_change=base - p,
            effect=delta,
            proposed=proposed,
            confirmed=direction == proposed and abs(delta) >= segments.MIN_CHANGE,
        )
        details.append(item)
    for item in sorted(details, key=lambda e: (not e["confirmed"], -abs(e["effect"]))):
        key = "for_model" if item["effect"] > 0 else "against_model"
        if abs(item["effect"]) >= segments.MIN_CHANGE and len(reasons[key]) < 2:
            reasons[key].append(item)
    return reasons, details, audit


def analyze(detector, observation, prior, *, adjusted_length=False, archived=False):
    from .classify import DEFAULT_NOTE, NOTES, input_flags, observed_language
    from .classify import artifacts as reference

    d, measurements, options, text = observation
    if not text or d not in TEXT_DOMAINS:
        raise ValueError("原文模型只支持中英文文字，请用跨领域模型分析其他材料")
    if archived:
        from .archive_reader import language_note, resources

        if options or adjusted_length:
            raise ValueError("历史版请明确指定对应文字领域，校准仅适用于已知领域")
        s, ref, settings, cal, m = resources(d)
    else:
        cfg, m = artifacts(d)
        original = cal = cfg["direct"]
        s, ref, settings, _ = reference(d)
    if adjusted_length:
        from . import short_text

        revised, m = short_text.artifacts(d)
        cal = short_text.mapping(revised, short_text.describe(text))
    detector.prepare()
    prob = segments.segment(text, detector.codec.tok.backend_tokenizer)
    tasks = [prob]
    if len(prob["parts"]) > 1:
        tasks.extend(segments.drop(prob, i) for i in range(len(prob["parts"])))
    records = predict(detector.model, detector.codec, d, tasks, detector.device, 8)
    codes, z = records[0]["codes"], records[0]["margin"]
    drops = [r["margin"] for r in records[1:]]
    evidence, details, audit = verified_reasons(prob, codes, z, drops, cal, prior)
    balanced = calibrated(z, cal)
    posterior = calibrated(z, cal, prior)
    x = vector(s["columns"], measurements)
    flags = input_flags(
        x, s, ref, settings, options[0]["probability"] if options else None, observed_language(text)
    )
    flags.extend(segments.support_flags(audit, balanced))
    decision, reasons = decide(cal, balanced, posterior, flags)
    report = {
        k: m[k]
        for k in (
            "real",
            "synthetic",
            "groups",
            "auc",
            "brier",
            "ece",
            "fpr",
            "tpr",
            "coverage",
            "issued_fpr",
            "issued_tpr",
        )
    }
    report["auc_interval"] = m.get("interval", {}).get("auc")
    notes = [NOTES.get(d, DEFAULT_NOTE)]
    if adjusted_length:
        notes.append("复核按全段的字词数及标点状态校准，删段时固定使用原段的校准参数。")
    if d == "abstract":
        notes.append(
            "学术摘要的编辑标注可能包含原有文字。较长的片段本身就更容易覆盖部分改动，不能根据试删结果标记机器撰写的范围。"
        )
    if prob["clipped"]:
        notes.append("本次只分析约 300 个词元的开头，未读取后文进行原文判别。")
    if options:
        notes.append("条件估计依赖已选领域，自动分错时可能失准。")
    if prior != 0.5:
        notes.append("先验调整假设同类材料的分布不变。")
    from .bands import lookup
    from .groupcheck import diagnostic

    if archived:
        notes.insert(0, language_note(d, observed_language(text)))
        notes.append("本版以历史核验通过的文字重新训练和校准。换题材、换生成器或混合编辑时仍需独立核实。")
    review = None if archived else diagnostic(d, "direct", z)
    if review:
        notes.append(review["description"] + "复核依据每组的极端分数，适用性取决于材料来源是否相近。")
    result = dict(
        domain=d,
        group_check=review,
        score_band=None
        if archived
        else lookup(
            d, "review" if adjusted_length else "direct", balanced, bool(options), observed_language(text)
        ),
        domain_zh=s["label"],
        engine="archive" if archived else "direct",
        decision=decision,
        conclusion=LABELS_ZH[decision],
        probability=posterior,
        balanced_probability=balanced,
        prior=prior,
        flags=[DISQUALIFIERS[k] for k in reasons],
        evidence=evidence,
        ablations=details,
        codes=codes,
        candidates=options[:3],
        test=report,
        limits=notes,
        high_threshold=cal["high"],
        low_threshold=cal["low"],
        label_margin=z,
        evidence_note="每次只删除一段，保留其余段号，重新运行整个原文模型。分数下降支持模型方向，上升支持人类方向。篇幅和连贯性也会影响分数。高亮片段只说明删掉哪段会影响估计，无法划定人类与模型各自写了哪些字。",
        caution="估计取决于本研究的参考材料，不能换算成机器写作占比，也不能据此认定作者身份、作弊或抄袭。",
    )
    if archived:
        from .classify import examples
        from .evidence import explain, table, target

        result["observed_units"] = measurements["units"]
        result["surface_reference"] = explain(ref, x, target(table(ref, x)), s)
        examples(result["surface_reference"], text)
        result["surface_note"] = (
            "以下统计按历史版同领域的训练样本重新计算。它们描述整个输入，没有用于原文模型的单次打分。"
            "多项共同拟合后的贡献方向可能与单项出现频率的差异相反。"
        )
    if adjusted_length:
        from . import ending_check, peers, word_checks
        from .classify import examples
        from .evidence import explain, table, target

        result["engine"] = "review"
        result["reader"] = "direct"
        result["unadjusted_length_probability"] = calibrated(z, original, prior)
        result["observed_units"] = measurements["units"]
        variant = ending_check.inspect(detector, result, observation, prob, records, cal, revised)
        if variant is not None:
            result["ending_check"] = variant
        local = word_checks.examine(detector, d, x, prob, codes, z, drops, cal, prior)
        if local:
            result["word_check"] = local
        result["surface_reference"] = explain(ref, x, target(table(ref, x)), s)
        examples(result["surface_reference"], text)
        result["peers"] = peers.attach(d, x, result["surface_reference"])
        result["surface_note"] = (
            "统计贡献来自同域全文特征。它在控制其他列后估计，方向可能与分档频率差相反。"
            "这些特征和可比对的频率均未输入直接读文模型。"
        )
    if not archived and not options:
        from . import form_score

        result["format_check"] = form_score.inspect(d, prob, prior)
    result["clipped"] = prob["clipped"]
    result["fragments"] = len(prob["parts"])
    return result
