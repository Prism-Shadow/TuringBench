"""Add separately labeled curator observations without changing machine verdicts."""
from html import escape
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from turingbench.essay_discriminator import frozen
from turingbench.expansion_intake import write_once_or_same
from turingbench.io import Invalid, digest, write

RUN = ROOT / "outputs/essay-paired-004-conditions-002-run-001"
PUBLIC = ROOT / "validation/essay-paired-004/conditions-002-run-001"
PAGE = ROOT / "private/essay-paired-004/nanxiong-conditions-002.html"
observations = [
    ("deepseek", "possible_unsupported_schedule", "下个月动工",
     "素材只给出宗祠建设会议与募捐，没有给出动工时间。正文将具体时间写成听到的话，机器把它当作合理细节；应由人核对是否构成不当新增。"),
    ("deepseek", "instruction_echo", "记录到首日为止，尚未翻过大庾岭。",
     "末句接近复述任务范围说明，可能影响自然表达。忠实保留尚未翻岭的状态，不要求照抄任务说明。此项不是已经确认的事实错误。"),
    ("claude", "instruction_echo", "以下是我查来的资料，不是眼前所见：",
     "显式声明资料与亲历的边界符合要求，但可能显得解释过多。区分知识来源不要求反复使用任务式说明；这是表达方面的待评项。")]


def main():
    plan = frozen(RUN / "plan.json")
    rows = []
    for family, kind, quote, reason in observations:
        gen = frozen(RUN / "results" / f"essay-004-nanxiong-day--{family}.json")
        if gen["text_sha256"] != digest(gen["text"]) or quote not in gen["text"]:
            raise Invalid("Observation is not grounded in the frozen draft")
        start = gen["text"].index(quote)
        rows.append({"family": family, "text_sha256": gen["text_sha256"], "kind": kind,
                     "quote": quote, "start": start, "end": start + len(quote), "reason": reason,
                     "origin": "assistant_curator_observation", "human_decision": None})
    notes = {"schema": "essay-revision-curator-notes/1", "plan_sha256": digest(plan),
             "status": "pending_independent_review", "machine_scores_changed": False, "observations": rows}
    write_once_or_same(RUN / "curator-notes.json", notes)
    write_once_or_same(PUBLIC / "curator-notes-summary.json", {
        "schema": "essay-revision-curator-summary/1", "plan_sha256": digest(plan),
        "notes_sha256": digest(notes), "origin": "assistant_curator_observation",
        "possible_content_issues": 1, "expression_observations": 2, "human_decisions": 0,
        "machine_scores_changed": False, "formal_accepted": 0})
    marker = '<section id="curator-notes">'
    html = PAGE.read_text(encoding="utf-8")
    if marker in html:
        html = html[:html.index(marker)] + html[html.index('</section>', html.index(marker)) + len('</section>'):]
    section = marker + '<h2>另外保留的三个待核点</h2><p>下面是助手读稿后的观察，与机器“通过”结果并列保存，不是你的审核结论。先完成王安忆篇的条件确认，之后可集中核对新稿；本页只供查阅。</p><ol>'
    for row in rows:
        section += f'<li><strong>{escape(row["family"])}</strong> · 原句：<q>{escape(row["quote"])}</q><p>{escape(row["reason"])}</p></li>'
    section += '</ol></section>'
    html = html.replace('<details><summary>共同写作条件</summary>', section + '<details><summary>共同写作条件</summary>', 1)
    PAGE.write_text(html, encoding="utf-8")
    print(json.dumps({"observations": len(rows), "machine_scores_changed": False, "page": str(PAGE)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
