"""Publish current metadata and point old forms to the completed conditions stage."""
from html import escape
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "validation/essay-paired-004"
PRIVATE = ROOT / "private/essay-paired-004"
status = json.loads((PUBLIC / "current-set-001.json").read_text(encoding="utf-8"))
review = json.loads((PUBLIC / "content-review-001.json").read_text(encoding="utf-8"))
human = json.loads((PUBLIC / "content-human-001.json").read_text(encoding="utf-8"))
repair = json.loads((PUBLIC / "repair-001/report.json").read_text(encoding="utf-8"))
disposition = json.loads((PUBLIC / "repair-001/disposition.json").read_text(encoding="utf-8"))
if (human["decision_counts"] != {"deviation": 2, "detail": 1, "awkward": 2}
        or repair["calls_recorded"] != 9 or repair["machine_checks_passed"] != 3
        or disposition["withheld_drafts"] != 1 or disposition["unresolved_targeted_issues"] != 1):
    raise ValueError("The status page must be updated for these actual results")
rows = []
for row in status["rows"]:
    values = [row["author"], row["title"], "原条件" if row["version"] == "original" else "修订条件",
              row["models"]["deepseek"]["objective"]["character_count"], row["models"]["claude"]["objective"]["character_count"]]
    rows.append('<tr>' + ''.join('<td>'+escape(str(value))+'</td>' for value in values) + '</tr>')
base = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>TuringBench · 五篇任务当前状态</title><style>body{max-width:1000px;margin:35px auto;padding:24px;font:17px/1.9 system-ui;color:#26382e;background:#faf9f5}h1{font-size:30px}.notice{border-left:4px solid #28624d;background:#edf3ed;padding:16px 20px}.scroll{overflow:auto}table{border-collapse:collapse;white-space:nowrap;font-size:15px;width:100%}td,th{padding:10px;border-bottom:1px solid #d5ded5;text-align:left}a{color:#28624d}</style><h1>本轮审核已接收，三份改稿可查阅</h1><p>同一位评审完成了五篇来源审核及后续条件复核。三篇沿用原条件；黑陶篇使用已认可的 conditions-002，王安忆篇使用已认可的 conditions-003，并保留全文。</p><div class="notice">五处判断已登记：两处素材偏离、一处合理细节、两处表达生硬。已用 9 次调用局部修订三份稿件；一处人物关系仍未解决，该改稿暂不采用。现在可以查看前后对照，无需重填审核表。</div><div class="scroll"><table><thead><tr><th>作者</th><th>作品</th><th>共同写作条件</th><th>DeepSeek 修改前字数</th><th>Claude 修改前字数</th></tr></thead><tbody>__ROWS__</tbody></table></div><p>表中保留五篇任务、十份基准稿的冻结版本。另有三份局部改稿；两份表达调整后保留为候选，城市记忆 Claude 改稿仍有关系错误。机器均判通过，助手仍发现问题，说明检查器尚需校准。本轮没有新增整篇人工验收或来源盲评。</p>__ENTRY__<p><a href="README.md">实验与复现说明</a> · <a href="current-set-001.json">当前版本记录</a> · <a href="human-review-003.json">最新条件确认记录</a> · <a href="content-human-001.json">本次五处实际判断</a> · <a href="repair-001/README.md">修订结果与限制</a></p></html>'''
for directory in (PUBLIC, PRIVATE):
    entry = '<p><a href="repair-001.html">查看审核结果与修改对照（只读）</a></p>' if directory == PRIVATE else '<p>本机查阅入口：<code>private/essay-paired-004/repair-001.html</code>。公共仓库提供状态与匿名记录，本机核对页包含稿件全文。</p>'
    html = base.replace('__ROWS__',''.join(rows)).replace('__ENTRY__',entry)
    if directory == PRIVATE:
        for name in ('README.md','current-set-001.json','human-review-003.json','content-human-001.json','repair-001/README.md'):
            html = html.replace('href="'+name+'"','href="../../validation/essay-paired-004/'+name+'"')
    (directory / "status.html").write_text(html,encoding="utf-8")
    for name in ("review-001.html", "review-002.html"):
        path = directory / name
        if not path.exists():
            continue
        page = path.read_text(encoding="utf-8")
        if 'id="conditions-completed"' not in page:
            page = page.replace('<header>', '<header><div class="notice" id="conditions-completed">本页条件复核已完成，王安忆篇也已认可并保留全文。<a href="status.html">查看当前状态与下一步</a>。下方保留历史表单内容。</div>', 1)
            path.write_text(page,encoding="utf-8")
print(json.dumps({"conditions_confirmed":status["conditions_confirmed"],"current_generations":status["current_generations"],"issues":review["issues"]},ensure_ascii=False))

content = PRIVATE / "content-review-001.html"
if content.exists():
    page = content.read_text(encoding="utf-8")
    if 'id="content-review-received"' not in page:
        page = page.replace('<header>', '<header><div class="notice" id="content-review-received">本页五处审核已接收，无需重复填写。<a href="repair-001.html">查看实际判断与修改对照</a>。下方保留历史表单。</div>', 1)
        content.write_text(page,encoding="utf-8")
