"""End-user profile. Keep the original reader's score interpretable and apply optional checks."""

from __future__ import annotations

from functools import lru_cache

from .catalog import RESULTS, load_json
from .classify import Detector
from .decision import LABELS_ZH
from .writing import TEXT_DOMAINS


@lru_cache(maxsize=1)
def joint_test():
    data = load_json(RESULTS / "photo-review" / "paired.json")
    population = next(r for r in data["scores"] if r["source"] == "primary" and not r["exclude_near"])
    return next(r for r in population["by_history"] if r["view"] == "native" and r["engine"] == "joint")


@lru_cache(maxsize=1)
def pressure_check():
    """Observed risk on a separate high-resolution archive, without refitting."""
    data = load_json(RESULTS / "photo-review" / "historical.json")
    archive = next(r for r in data["scores"] if r["source"] == "div2k" and not r["exclude_near"])
    by_view = {r["view"]: r for r in archive["by_history"] if r["engine"] == "joint"}
    numbers = []
    for view, label in (("native", "原图"), ("half", "缩至 256 像素后重存"), ("twice", "再放大压缩")):
        record = by_view[view]
        numbers.append(
            dict(
                view=view,
                label=label,
                n=record["n"],
                errors=record["errors"],
                issued_fpr=record["issued_fpr"],
                interval=record["issued_interval"]["issued_fpr"],
            )
        )
    a, b, c = numbers
    ranks = load_json(RESULTS / "photo-review" / "archive-ranks.json")["tests"]
    audit = []
    for code, label in (
        ("clic-mobile", "CLIC 手机"),
        ("clic-professional", "CLIC 专业"),
        ("flowers102", "花卉"),
    ):
        entry = next(
            r for r in ranks if r["family"] == "lens" and r["source"] == code and not r["exclude_near"]
        )
        rows = entry["by_rule"]
        audit.append(
            dict(
                source=label,
                n=entry["n"],
                original=rows["joint"]["native"]["model"]["total"],
                small=rows["joint"]["half"]["model"]["total"],
                twice=rows["joint"]["twice"]["model"]["total"],
                stricter=rows["rank5"]["twice"]["model"]["total"],
                uncertain=rows["rank5"]["twice"]["uncertain"]["total"],
            )
        )
    examples = [r for r in ranks if r["family"] == "synthbuster" and not r["exclude_near"]]
    if len(examples) != 9:
        raise ValueError("Incomplete comparison of generated images")

    def detected(rule):
        return sum(r["by_rule"][rule]["native"]["model"]["total"] for r in examples)

    pro = audit[1]
    warning = (
        f"另在 {pro['n']:,} 张 CLIC 专业照片中，再次放大压缩时误报 {pro['twice']} 张（{pro['twice'] / pro['n']:.2%}）。"
        f"追加 5% 历史排名条件后仍误报 {pro['stricter']} 张，{pro['uncertain']} 张证据不足。"
        f"同一条件下，Synthbuster 的 {sum(r['n'] for r in examples):,} 张生成图原版检出由 {detected('joint'):,} 降到 {detected('rank5'):,} 张。"
    )
    return dict(
        external=audit,
        risk=warning,
        source="DIV2K",
        measurements=numbers,
        note=(
            f"另测 DIV2K 的 {a['n']} 张历史照片。联合复核误报率由原图的 {a['issued_fpr']:.1%} "
            f"升至裁成 256 像素方图并重存后的 {b['issued_fpr']:.1%}（{b['errors']} 张），"
            f"再放大压缩后为 {c['issued_fpr']:.1%}。"
            f"{warning}压缩历史不明时请先查找原件。"
        ),
    )


def combine(primary, review, metrics=None):
    """Two probabilities refer to different models. Only the discrete verdict requires agreement."""
    out = {
        **primary,
        "test": dict(primary["test"]),
        "flags": list(primary["flags"]),
        "limits": list(primary["limits"]),
    }
    out.update(engine="review", reader="lora", primary_decision=primary["decision"], photo_review=review)
    if review is None:
        out["decision"] = "uncertain"
        out["flags"].append("尚未安装可选视觉复核权重")
        out["limits"].insert(
            0, "仅列出跨域模型的估计。要检查重复压缩的影响，请按说明获取 DINOv2 和 CLIP 权重。"
        )
        for k in ("coverage", "issued_fpr", "issued_tpr"):
            out["test"][k] = 0.0
    else:
        from .photo_guard import unanimous
        from .photo_ranks import report as historical_report

        out["decision"] = unanimous([primary["decision"], review["decision"]])
        if review["decision"] == "uncertain":
            out["flags"].append("当前图和两种重存版本未能同时越过同向门槛")
        elif out["decision"] == "uncertain":
            out["flags"].append("原始判别与视觉复核没有给出一致方向")
        out["limits"].insert(0, review["note"])
        out["photo_history"] = pressure_check()
        out["limits"].insert(0, out["photo_history"]["note"])
        out["archive_check"] = historical_report(review, out["decision"])
        out["limits"].append(out["archive_check"]["note"])
        if metrics is None:
            metrics = joint_test()
        for k in ("coverage", "issued_fpr", "issued_tpr"):
            out["test"][k] = metrics[k]
    out["conclusion"] = LABELS_ZH[out["decision"]]
    out["limits"].insert(0, "来源估计取自跨域模型。实际给出方向须通过视觉复核，两个模型的概率分别展示。")
    return out


class Review:
    def __init__(self, device, base):
        self.cross = Detector("lora", device, base)
        self.text = Detector("direct", device, base)
        self.parts = Detector("passages", device, base)
        self.photo = None

    def _select(self, mode):
        # The adapters are merged into separate base weights. Never hold
        # both in a long-running UI, particularly on CPU where they use fp32.
        import gc

        changed = False
        for label, reader in (("cross", self.cross), ("text", self.text), ("parts", self.parts)):
            if mode != label and reader.model is not None:
                reader.model = reader.codec = None
                changed = True
        if self.photo is not None and (
            mode in ("text", "parts") or (mode == "cross" and self.cross.device == "cpu")
        ):
            self.photo = None
            changed = True
        if changed:
            gc.collect()

    def compare(self, obs, prior):
        """Read the same observation twice, keeping at most one merged Qwen in memory."""
        from .joint_text import combine

        if obs[0] not in TEXT_DOMAINS or not obs[3]:
            raise ValueError("两种读法核对仅支持十二个中英文文字领域")
        if self.parts.model is not None:
            segments = self.parts.predict(obs, prior)
            standard = self.predict(obs, prior)
        else:
            standard = self.predict(obs, prior)
            self._select("parts")
            segments = self.parts.predict(obs, prior)
        return combine(standard, segments)

    def predict(self, obs, prior):
        d, x, _, text = obs
        if d in TEXT_DOMAINS:
            from .direct import analyze

            if not text:
                raise ValueError("复核原文需要输入文字内容")
            self._select("text")
            return analyze(self.text, obs, prior, adjusted_length=True)
        self._select("cross")
        report = self.cross.predict(obs, prior)
        if d != "photo":
            return dict(report, profile="review")
        from . import photo_guard

        if getattr(x, "rgb", None) is None:
            raise ValueError("复核照片需要输入图像文件")
        if not photo_guard.available():
            return combine(report, None)
        # On CPU, evaluate the two checks consecutively. Peak private memory
        # on Windows otherwise includes the decoder as well as the CLIP file.
        if self.cross.device == "cpu":
            self._select("photo")
        if self.photo is None:
            self.photo = photo_guard.Reviewer(self.cross.device)
        return combine(report, self.photo.analyze(x.rgb, prior))
