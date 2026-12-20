"""Build the public Q v2 result page from metadata only."""
from html import escape
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
target=ROOT/'validation/essay-quality-002'
audit=json.loads((target/'audit.json').read_text(encoding='utf-8'))
cards=json.loads((ROOT/'03_curation/collections/essay-quality-002/index.json').read_text(encoding='utf-8'))
rows=[]
for group,label in [('regression','旧稿回归'),('controlled','工程控制'),('fresh','新来源任务')]:
    r=audit['groups'][group]
    rows.append(f'<tr><td>{label}</td><td>{r["planned_items"]}</td><td>{r["independent_groups"]}</td><td>{r["protocol_valid"]} / {r["planned_items"]}</td><td>{r["actual_calls"]}</td></tr>')
sources=[]
for item in cards['items']:
    card=json.loads((ROOT/item['record_path']).read_text(encoding='utf-8'));s=card['source'];limits=card['length']
    link='../../'+item['record_path'].replace('record.json','prompt.md')
    sources.append(f'<tr><td><a href="{escape(s["url"])}">{escape(s["title"])}</a></td><td>{escape(s["author"])}</td><td>{limits["minimum"]}–{limits["maximum"]}</td><td><a href="{link}">匿名任务</a></td></tr>')
html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>TuringBench · Q v2 验证结果</title>
<style>body{margin:0;background:#f7f5f0;color:#263b31;font:16px/1.8 system-ui,"Microsoft YaHei",sans-serif}main{max-width:980px;padding:28px;margin:auto}h1{font-size:30px}h2{font-size:22px;margin-top:30px}table{border-collapse:collapse;width:100%;background:white}td,th{padding:12px;text-align:left;border-bottom:1px solid #d9dfd9}a{color:#245d4b}aside{padding:18px;background:#fbedd8;border-left:4px solid #a97439}.muted{color:#647267}code{overflow-wrap:anywhere}@media(max-width:600px){main{padding:14px}td,th{padding:7px;font-size:14px}h1{font-size:25px}}</style><main>
<p class="muted">TURINGBENCH / 2026-12-06 / 内容质量 Q</p><h1>验证已完成，检查器尚未达标</h1>
<aside>本轮 27 次调用全部保留。23 次内容检查中 15 次通过输出协议，8 次失败；整体工程门槛未通过。这里没有真人 / AI 来源准确率或 RSI 提升结论。</aside>
<h2>三个验证组分别看</h2><table id="groups"><thead><tr><th>组别</th><th>项目</th><th>独立组</th><th>协议有效</th><th>调用数</th></tr></thead><tbody>'''+''.join(rows)+'''</tbody></table>
<p>12 个控制样例与助手预设标签全部一致，4 个明确缺陷均检出、8 个可接受样例无误报。这是四组简单变体，尚非人类金标准。新来源的四篇生成稿只有一篇达到原定篇幅。</p>
<h2>实际问题</h2><p>8 份失败回复均超出证据句数限制，其中 4 份漏字段；没有发现未知或重复句子编号。还观察到原始回复把已经人工确认的关键事件编造误当作合理补充。输出格式与内容判断都需要继续改进。</p>
<p>协议失败不等于文章差，也不算文章通过。离线复算通过仅表明请求、正文、证据与预算记录一致。</p>
<h2>四份新来源与共同要求</h2><table id="sources"><thead><tr><th>作品</th><th>作者</th><th>要求字数</th><th>任务</th></tr></thead><tbody>'''+''.join(sources)+'''</tbody></table>
<p>原作质量、熟悉度与反推素材公平性仍待人审；搜索筛选不保证不熟悉。真人全文仅在本机私有查阅页中，不随公共仓库发布。</p>
<h2>现在怎么审核</h2><p>本机文件 <code>private/essay-quality-002/review.html</code> 默认显示四篇新稿。可以逐篇对照素材，展开真人参照，明确作答后导出已答部分。既有三条人工裁定只读保留，无需重新作答。</p>
<p><a href="README.md">完整说明</a> · <a href="audit.json">复算审计</a> · <a href="protocol-diagnostics.json">失败定位</a> · <a href="artifacts.json">调用回执与哈希</a> · <a href="../../.agents/skills/turingbench-essay-quality/SKILL.md">内容检查 Skill</a> · <a href="../../index.html">项目查阅页</a></p>
<p class="muted">下一版本需重新冻结，并使用另留材料验证。不能在本轮验证集上修到通过后宣称独立提升。</p></main></html>'''
(target/'index.html').write_text(html,encoding='utf-8')
print('Built public quality report without private bodies')
