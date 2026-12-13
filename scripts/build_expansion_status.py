"""Publish current metadata and point old forms to the completed conditions stage."""
from html import escape
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "validation/essay-paired-004"
PRIVATE = ROOT / "private/essay-paired-004"
status = json.loads((PUBLIC / "current-set-001.json").read_text(encoding="utf-8"))
review = json.loads((PUBLIC / "content-review-001.json").read_text(encoding="utf-8"))
rows = []
for row in status["rows"]:
    values = [row["author"], row["title"], "原条件" if row["version"] == "original" else "修订条件",
              row["models"]["deepseek"]["objective"]["character_count"], row["models"]["claude"]["objective"]["character_count"]]
    rows.append('<tr>' + ''.join('<td>'+escape(str(value))+'</td>' for value in values) + '</tr>')
base = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>TuringBench · 五篇任务当前状态</title><style>body{max-width:1000px;margin:35px auto;padding:24px;font:17px/1.9 system-ui;color:#26382e;background:#faf9f5}h1{font-size:30px}.notice{border-left:4px solid #28624d;background:#edf3ed;padding:16px 20px}.scroll{overflow:auto}table{border-collapse:collapse;white-space:nowrap;font-size:15px;width:100%}td,th{padding:10px;border-bottom:1px solid #d5ded5;text-align:left}a{color:#28624d}</style><h1>五篇条件已确认，十份当前版本稿件已备齐</h1><p>同一位评审完成了五篇来源审核及后续条件复核。三篇沿用原条件；黑陶篇使用已认可的 conditions-002，王安忆篇使用已认可的 conditions-003，并保留全文。</p><div class="notice">下一步是新稿的素材核对与表达判断。四份重生成稿件中，当前标出五处待核点。全文、模型回执和答卷保存在本机，未作为公共数据发布。</div><div class="scroll"><table><thead><tr><th>作者</th><th>作品</th><th>共同写作条件</th><th>DeepSeek 字数</th><th>Claude 字数</th></tr></thead><tbody>__ROWS__</tbody></table></div><p>四份新稿篇幅均达标，机器内容检查均返回通过；另有三处可能涉及素材含义的疑点、两处表达待评点。当前尚未完成新稿的人审，也未校准来源判别器。本轮条件审核不记为人机来源盲测。</p>__ENTRY__<p><a href="README.md">实验与复现说明</a> · <a href="current-set-001.json">当前版本记录</a> · <a href="human-review-003.json">最新条件确认记录</a></p></html>'''
for directory in (PUBLIC, PRIVATE):
    entry = '<p><a href="content-review-001.html">打开四份新稿与五处待核点</a></p>' if directory == PRIVATE else '<p>本机操作入口：<code>private/essay-paired-004/content-review-001.html</code>。公共仓库提供状态与匿名记录，本机核对页包含稿件全文。</p>'
    html = base.replace('__ROWS__',''.join(rows)).replace('__ENTRY__',entry)
    if directory == PRIVATE:
        for name in ('README.md','current-set-001.json','human-review-003.json'):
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
