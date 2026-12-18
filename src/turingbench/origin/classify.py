"""Local, single-material inference. No labels, peer answers or metadata go into the decoder."""

from __future__ import annotations

import ast
import json
import math
import os
import re
from functools import lru_cache
from pathlib import Path

from .catalog import (
    ACTIONS,
    ARTIFACTS,
    DOMAINS,
    IMAGES,
    RESULTS,
    STUDIES,
    load_json,
    schema,
    vector,
)
from .decision import DISQUALIFIERS, LABELS_ZH, decide, sample_flags
from .evidence import calibrated, explain, score, table, target
from .routes import MIN_CONFIDENCE, image_route, text_route
from .writing import RULES, TEXT_DOMAINS, TOKEN, clean, features, text_language

NOTES = {
    "browser-exploration": "只比较百科图上寻找指定页面的路径，需要到目标的图距离。",
    "desktop-workflow": "只读前台应用切换记录，不推断任务目的、保存意图或工作效率。",
    "error-recovery": "限抄写时首次错误之后的按键操作，不能代表任意软件故障。",
    "interaction-pace": "限按键间隔。记录精度、硬件和网络均可能影响结果。",
    "game-cooperation": (
        "限协作游戏的连续记录。仅保留非等待操作并对齐长度后，跨域模型在 40 个人类窗口中误报了 32 个。"
        "在另一批 546 条双人类席位记录中，保留等待时误报 1 条，只留非等待并对齐后误报 288 条。"
        "等待操作不完整时请勿据此判断来源。"
    ),
    "game-exploration": "限 11×11 网格选点。更换为按行列作答的指令模型后，来源分数排序可能反转。",
    "proactive-speaking": "只看未点名提问后的下一轮，无法核实插话价值。",
    "restraint": "只看近期活跃者是否紧接发言，未发言不等于有意沉默。",
    "poster": "限同一背景和字形的文字重排实验，不能鉴定底图或文案作者。",
    "slide-aesthetics": "限单页文字重排实验，无法评价整份演示的逻辑和作者身份。",
    "data-viz": "基于统一重绘的静态图表，无法核实数据准确性。",
    "web-ui": "基于老式网页和同一 HTML 的新 CSS，年代与渲染环境可能主导结果。",
    "finished-video": "只判断镜头排序特征。不能据此断言视频画面、声音或人物由模型生成。",
    "storyboard": "只判断相邻分镜的编排特征，不能鉴定图像或故事内容。",
    "speech": "限 ASVspoof 2019 英语语音，录制和编解码条件改变可能导致明显误差。",
    "photo": "限 COCO 与指定生成器的图像比较，转码、裁切或截图可能改变结论。",
    "photo-32": "仅适用 32×32 微型图像。类别与生成链路可能影响分数。",
    "python": "仅静态解析独立 Python 编程题答案。不会执行输入，也不判断其正确性。",
    "abstract": "限英文论文摘要，篇幅和年代可能影响分数。",
    "open-qa": "限中英文开放问答，训练中的模型对照是 HC3 收录的回答。",
    "localization": "只读取中文译文表面特征。没有原文时不能判断翻译对错。",
    "copywriting": "训练素材是中文服装文案。其他行业的概率缺乏验证。",
}
DEFAULT_NOTE = "限同类中英文短文或对话，文本很短、经过润色、混合创作或换生成器时误差可能很大。"
MOVIES = {".mp4", ".avi", ".mov", ".m4v", ".webm", ".gif", ".mkv", ".mpg", ".mpeg"}
AUDIO = {".wav", ".ogg", ".mp3", ".flac", ".aif", ".aiff", ".opus"}
RASTER = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}
EVENT_TYPES = {
    "apps": "desktop-workflow",
    "hops": "browser-exploration",
    "ms": "interaction-pace",
    "ops": "error-recovery",
    "points": "game-exploration",
    "events": "game-cooperation",
}


def action_type(item):
    if not isinstance(item, dict):
        raise ValueError("操作素材应为一条 JSON 对象")
    matches = [d for k, d in EVENT_TYPES.items() if k in item]
    if "state" in item and "actions" in item:
        states = item["state"]
        if (
            not isinstance(states, list)
            or not states
            or any(not isinstance(v, list) or len(v) != 9 for v in states)
        ):
            raise ValueError("发言状态应为每轮 9 个值")
        if all(v[0] and not v[1] and not v[2] for v in states):
            matches.append("proactive-speaking")
        elif all(v[1] or (v[2] and not v[0]) for v in states):
            matches.append("restraint")
        else:
            raise ValueError("请把未点名提问与收尾或点名他人的机会分开分析")
    if len(matches) != 1:
        raise ValueError("无法识别唯一的操作类型，请参照输入示例")
    return matches[0]


def text_observation(text, domain=None):
    if not isinstance(text, str) or not text.strip() or len(text) > 40000:
        raise ValueError("需要非空的短素材，最多四万字符")
    if domain and domain not in DOMAINS:
        from . import genres

        if domain in genres.LABELS:
            try:
                snippet, _ = genres.window(text, domain)
            except ValueError as exc:
                raise ValueError(
                    "请提供至少 80 个字词单元的英文正文。食谱取末尾，其余取开头，片段须有至少 50 个英文词。"
                ) from exc
            return domain, dict(zip(genres.COLS, genres.features(snippet), strict=True)), [], snippet
        raise ValueError("未知领域")
    route = []
    if (not domain and text.lstrip().startswith("{")) or domain in ACTIONS:
        from .actions import features as event_features

        try:
            item = json.loads(text)
            actual = action_type(item)
            if domain and actual != domain:
                raise ValueError("指定领域与事件格式不一致")
            from .event_trace import capture

            return actual, capture(event_features(item, actual), actual, item), route, None
        except (TypeError, KeyError, IndexError, json.JSONDecodeError, RecursionError, OverflowError) as exc:
            raise ValueError("请核对事件 JSON 字段和数据类型") from exc
    if not domain and re.search(r"(?m)^\s*(?:async\s+)?(?:def |class |from [\w.]+ import |import \w+)", text):
        try:
            ast.parse(text)
            domain = "python"
        except (SyntaxError, ValueError, RecursionError):
            pass
    if domain == "python":
        from .program_trace import capture
        from .programs import features as code_features

        return domain, capture(code_features(text), text), route, None
    if domain and domain not in TEXT_DOMAINS:
        raise ValueError("此领域需要图片、音视频或结构化事件")
    observed = features(text)
    if not domain:
        route = text_route(text)
        domain = route[0]["domain"]
    return domain, observed, route, text


class FileMeasurements(dict):
    """Only pixel measurements enter the cross-domain model. The review may read the RGB image."""

    rgb = None
    page = None
    visual_audit = None

    @classmethod
    def from_image(cls, rgb, domain):
        from .pixels import features as image_features

        audit = {}
        item = cls(image_features(rgb, domain, audit=audit))
        item.visual_audit = audit
        return item


def pdf_page(path, domain, page=1):
    if domain not in ("poster", "slide-aesthetics"):
        raise ValueError("对于 PDF，请明确选择海报 poster 或单页演示 slide-aesthetics")
    if path.stat().st_size > 64 * 1024 * 1024 or page < 1:
        raise ValueError("PDF 最大 64 MiB，页码从 1 开始")
    try:
        import pymupdf
    except ImportError as exc:
        raise ValueError("读取 PDF 需要可选依赖 PyMuPDF，请安装 origin-pdf") from exc
    from .conference import raster

    try:
        with pymupdf.open(path) as doc:
            if not doc.is_pdf or doc.needs_pass or page > len(doc):
                raise ValueError("请检查 PDF 格式、加密状态和页码")
            current = doc[page - 1]
            rgb = raster(current)
            from .layout_score import read_layout

            try:
                placement = read_layout(current, domain)
            except (ArithmeticError, IndexError, KeyError, RuntimeError, ValueError, OSError):
                placement = {"reason": "未能完成独立的三块文字位置测量。渲染图仍可单独分析。"}
    except (RuntimeError, pymupdf.FileDataError, IndexError, ZeroDivisionError) as exc:
        raise ValueError("无法读取此 PDF 页面") from exc
    item = FileMeasurements.from_image(rgb, domain)
    item.page = page
    item.placement = placement
    return domain, item, [], None


def file_observation(path, domain=None, page=1):
    path = Path(path)
    if not path.is_file():
        raise ValueError("需要本地素材文件")
    ext = path.suffix.lower()
    if ext == ".pdf":
        return pdf_page(path, domain, page)
    if page != 1:
        raise ValueError("页码只适用于 PDF 材料")
    if ext in AUDIO:
        if domain and domain != "speech":
            raise ValueError("音频只支持语音任务")
        from .speech import features as speech_features
        from .speech import load_audio

        return "speech", speech_features(load_audio(path), trace=True), [], None
    if ext in RASTER:
        if domain and domain not in IMAGES:
            raise ValueError("请选择适用的图像领域")
        from .pixels import decode_rgb

        rgb = decode_rgb(path)
        options = [] if domain else image_route(rgb)
        d = domain or options[0]["domain"]
        if d == "photo-32" and rgb.shape[:2] != (32, 32):
            raise ValueError("微型图像任务只接受 32×32 原图")
        measurements = FileMeasurements.from_image(rgb, d)
        if d == "photo":
            measurements.rgb = rgb
        return d, measurements, options, None
    if ext in MOVIES:
        if domain and domain not in STUDIES["editing"]:
            raise ValueError("视频支持分镜或成片任务")
        from .motion import describe, media
        from .motion import features as motion_features

        d = domain or "finished-video"
        board = d == "storyboard"
        frames, db = media(path)
        if len(frames) < 6:
            raise ValueError("有效画面太少")
        segments = describe(frames, db, board)
        if len(segments) < 6:
            raise ValueError("前 420 秒内未检出至少 6 个镜头，证据不足")
        return d, motion_features(segments[:8], board, trace=True), [], None
    if ext not in (".txt", ".md", ".rst", ".py", ".json", ".csv", ""):
        raise ValueError("未支持这种文件，请提供纯文本、图片、音视频或事件 JSON")
    if path.stat().st_size > 200000:
        raise ValueError("请先选取较短材料")
    return text_observation(
        path.read_text(encoding="utf-8-sig"), domain or ("python" if ext == ".py" else None)
    )


def panel_observation(paths):
    if not 6 <= len(paths) <= 8:
        raise ValueError("请按顺序提供 6 至 8 张分镜图")
    from .motion import features as motion_features
    from .motion import panels

    return "storyboard", motion_features(panels(paths), True, trace=True), [], None


@lru_cache(maxsize=32)
def artifacts(d):
    s = schema(d)
    params = load_json(ARTIFACTS / "reference" / f"{d}.json")
    settings = load_json(ARTIFACTS / "calibration" / f"{d}.json")
    if not s["sha256"] == params["sha256"] == settings["sha256"]:
        raise ValueError("检测器与输入规格的版本不一致")
    scores = load_json(RESULTS / "domains" / f"{d}.json")
    test = {r["engine"]: r for r in scores if r["split"] == "test" and r["kind"] == "main"}
    return s, params["reference"], settings, test


def observed_language(text):
    """A script-coverage screen only. Latin-script languages can still be confused."""
    letters = [c for c in text if c.isalpha()]
    covered = sum(c.isascii() or "\u3400" <= c <= "\u9fff" for c in letters)
    if not letters or covered / len(letters) < 0.8 or not TOKEN.search(text):
        return "unknown"
    return text_language(text)


def input_flags(x, s, ref, settings, confidence=None, lang=None):
    flags = sample_flags(x, s, ref)
    if confidence is not None and confidence < MIN_CONFIDENCE:
        flags.append("route")
    if lang and lang not in settings["languages"]:
        flags.append("unknown_language")
    return flags


def examples(reasons, text):
    if not text:
        return
    from .text_trace import attach

    attach(text, {e["key"]: e for entries in reasons.values() for e in entries})
    s = clean(text)
    for entries in reasons.values():
        for entry in entries:
            key = entry["key"]
            if key in RULES:
                markers = list(dict.fromkeys(m.group(0) for m in RULES[key].finditer(s)))
                if markers:
                    entry["examples"] = [m[:24] for m in markers[:3]]
            if key == "units":
                entry["unit_note"] = "按汉字、英文词和数值计数"


class Detector:
    def __init__(self, engine="lora", device="auto", base=None):
        if engine not in (
            "lora",
            "reference",
            "direct",
            "review",
            "passages",
            "agreement",
            "archive",
            "counts",
        ):
            raise ValueError("Unknown engine")
        self.engine = engine
        self.device = device
        self.base = base
        self.model = None
        self.application = None

    def prepare(self):
        if self.engine in ("review", "agreement"):
            if self.application is None:
                from .application import Review

                self.application = Review(self.device, self.base)
            return
        if self.model is not None or self.engine == "reference":
            return
        import torch

        from .decoder import Codec, load_adapter

        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.set_num_threads(min(6, os.cpu_count() or 1))
        if self.engine == "direct":
            from .direct import model_for

            self.model, self.codec = model_for(self.device, self.base)
        elif self.engine == "counts":
            from .counts import ADAPTER
            from .counts_tokens import Chinese

            self.model, tok = load_adapter(self.base, self.device, ADAPTER)
            self.codec = Chinese(tok)
        elif self.engine == "archive":
            from .archive_set import ADAPTER
            from .direct import PassageCodec

            self.model, tok = load_adapter(self.base, self.device, ADAPTER)
            self.codec = PassageCodec(tok)
        elif self.engine == "passages":
            from .passages import MODEL, PassageReader

            self.model, tok = load_adapter(self.base, self.device, MODEL)
            self.codec = PassageReader(tok)
        else:
            self.model, tok = load_adapter(self.base, self.device)
            self.codec = Codec(tok)

    def predict(self, observation, prior=0.5):
        from .typicality import attach

        result = self._predict(observation, prior)
        return result if "typicality" in result else attach(result, observation[1])

    def _predict(self, observation, prior):
        d, statistics, options, text = observation
        if not 0 < prior < 1 or not math.isfinite(prior):
            raise ValueError("先验概率应当在 0 与 1 之间")
        if self.engine == "counts":
            from .counts_app import review

            return review(observation, prior, detector=self)
        if d not in DOMAINS:
            raise ValueError("新增英文文类需选择中文计数说明模式 --engine counts")
        if self.engine == "agreement":
            self.prepare()
            return self.application.compare(observation, prior)
        if self.engine == "review":
            self.prepare()
            return self.application.predict(observation, prior)
        if self.engine == "passages":
            from .passages import analyze

            return analyze(self, observation, prior)
        if self.engine in ("direct", "archive"):
            from .direct import analyze

            return analyze(self, observation, prior, archived=self.engine == "archive")
        s, ref, _, _ = artifacts(d)
        x = vector(s["columns"], statistics)
        problem = table(ref, x)
        if self.engine == "lora":
            from .decoder import predict

            self.prepare()
            item = predict(self.model, self.codec, d, [problem], self.device, 1)[0]
            codes, raw = item["codes"], item["margin"]
        else:
            codes, raw = target(problem), score(ref, x)
        result = self.report(d, x, codes, raw, prior, options, text, getattr(statistics, "script", None))
        if page := getattr(statistics, "page", None):
            result["page"] = page
            result["limits"].insert(
                0, f"主判定只检查 PDF 第 {page} 页的渲染图，未评估文档其余页面或核实内容。"
            )
        if self.engine == "lora":
            from .influence import annotate, intervene

            ablated = intervene(self.model, self.codec, d, ref, x, codes, self.device)
            annotate(result, ablated, artifacts(d)[2]["lora"], s)
        from .measurement import attach

        attach(result, statistics)
        return result

    def report(self, d, x, codes, raw, prior=0.5, options=None, text=None, script=None):
        s, ref, settings, test = artifacts(d)
        options = options or []
        cal = settings[self.engine]
        balanced = calibrated(raw, cal)
        posterior = calibrated(raw, cal, prior)
        flags = input_flags(
            x,
            s,
            ref,
            settings,
            options[0]["probability"] if options else None,
            observed_language(text) if text else script,
        )
        decision, why = decide(cal, balanced, posterior, flags)
        evidence = explain(ref, x, codes, s)
        examples(evidence, text)
        m = test[self.engine]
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
        if d in STUDIES["editing"]:
            notes.append("视频文件分析前 420 秒中检出的首批 6 至 8 个镜头。分镜图片则按提供顺序分析。")
        if d == "speech":
            notes.append("最多读取前 30 秒，不鉴定说话者。")
        if m["groups"] < 20:
            notes.append("测试集独立分组不足 20 个，误差估计不稳定。")
        if options:
            notes.append("概率以所选领域为条件，自动分类错误会影响判断。")
        if prior != 0.5:
            notes.append("先验换算假设同类材料分布不变，只有两类占比改变。")
        from .bands import lookup
        from .groupcheck import diagnostic

        review = diagnostic(d, self.engine, raw)
        if review:
            notes.append(review["description"] + "复核依据每组的极端分数，适用性取决于材料来源是否相近。")
        return dict(
            domain=d,
            group_check=review,
            score_band=lookup(
                d, self.engine, balanced, bool(options), observed_language(text) if text else script
            ),
            domain_zh=s["label"],
            engine=self.engine,
            decision=decision,
            conclusion=LABELS_ZH[decision],
            probability=posterior,
            balanced_probability=balanced,
            prior=prior,
            flags=[DISQUALIFIERS[k] for k in why],
            evidence=evidence,
            candidates=options[:3],
            test=report,
            limits=notes,
            high_threshold=cal["high"],
            low_threshold=cal["low"],
            reference_margin=score(ref, x),
            label_margin=raw,
            evidence_note="贡献是训练集分箱模型在控制其他特征后的分值，正值支持模型来源，负值支持人类来源。单项频率有时会与贡献方向不同。线索不能证明创作事实。",
            caution="分数是同类研究条件下的来源估计，不能换算成机器创作占比，也不能据此认定作弊、抄袭或作者身份。",
        )
