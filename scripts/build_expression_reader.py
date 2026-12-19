"""Build an offline, read-only guide from the labelled development examples."""
from html import escape as h
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "validation/direct-expression-001"


def build():
    data = json.loads((DIRECTORY / "controls.json").read_text(encoding="utf-8"))
    actions = {"delete": "删除多余说明", "direct_rephrase": "直接改写，保留含义", "move_outside": "移出正文", "keep": "保留"}
    cards = []
    for row in data["cases"]:
        keep = row["expected"]["action"] == "keep"
        bad = '<details><summary>为什么不能再删？看一个改错的反例</summary><p>'+h(row["bad_rewrite"])+'</p><p class="muted">这个版本丢失或改变了必要信息，不能因更简短而采用。</p></details>' if "bad_rewrite" in row else ''
        cards.append('<article data-group="'+('keep' if keep else 'change')+'"><p class="label">'+h(row["task"]["genre"])+
                     '</p><h3>'+h(actions[row["expected"]["action"]])+'</h3><div class="pair"><div><h4>原句</h4><p>'+h(row["task"]["text"])+
                     '</p></div><div><h4>处理后</h4><p>'+h(row["suggested_rewrite"])+
                     '</p></div></div><p>'+h(row["reason"])+'</p>'+bad+'</article>')
    page = '''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>TuringBench · 直接表述</title><style>
*{box-sizing:border-box}body{margin:0;background:#f6f5f0;color:#24352c;font:17px/1.85 system-ui,sans-serif}main{max-width:1060px;margin:auto;padding:36px 24px 72px}h1{font-size:34px;line-height:1.4}h2{font-size:24px;margin-top:32px}h3{font-size:20px;margin:4px 0 14px}h4{font-size:16px;margin:0}a{color:#285e47}.lead{max-width:48em}.note{background:#eaf0e8;padding:16px 20px;border-left:4px solid #507657}.muted,.label{color:#586b5e;font-size:15px}.label{margin:0}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;min-width:620px}td,th{padding:13px 12px;border-bottom:1px solid #d1d9cd;vertical-align:top;text-align:left}th{font-size:16px}td:first-child{white-space:nowrap;font-weight:600}.tools{display:flex;gap:15px;align-items:center;margin:22px 0}select{font:inherit;padding:6px 12px;border:1px solid #b5c5b7;border-radius:5px;background:white}article{background:#fffefa;border:1px solid #d6ded1;padding:24px;margin:20px 0;border-radius:8px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:18px}.pair>div{padding:16px;background:#f4f5ef;border-radius:5px}.pair p{margin-bottom:0}details{border-top:1px solid #dce1d7;padding-top:10px}summary{cursor:pointer;color:#285e47}footer{font-size:15px;margin-top:32px}@media(max-width:650px){main{padding:24px 14px 50px}h1{font-size:28px}article{padding:18px}.pair{grid-template-columns:1fr}}
</style></head><body><main><header><p class="label">TuringBench · 表达评测规则</p><h1>删掉多余说明，直接写内容</h1><p class="lead">重点处理四类 AI 味线索：<strong>防御性措辞、自证说明、验证记录和多余的来源引用。</strong>把必要信息融入正文，检查过程和出处记录另存。</p><div class="note">这是规则与例子的查阅页，无需填写。下面的 16 条都是助手编写的开发对照，尚未经过独立人审，也不是模型实测结果。</div></header>
<h2>各环节怎么用</h2><div class="scroll"><table><thead><tr><th>环节</th><th>处理方式</th></tr></thead><tbody><tr><td>Benchmark</td><td>增加四类可定位诊断；内容质量与直接表述分别看。</td></tr><tr><td>采集</td><td>分开正文、网站附属信息与采集记录。真人原作中本来就有的表达保留，双方使用同一展示规则。</td></tr><tr><td>内容检查器 Q</td><td>指出多余说明，同时核对删改有没有丢失事实、限定或必要引用。</td></tr><tr><td>来源分类器 D</td><td>把它们当作有局限的线索；不能见到就判 AI，也不能没有就判真人。</td></tr><tr><td>生成与润色</td><td>直接完成作品，去掉自证和过程说明；改稿先核对含义，再比较阅读体验。</td></tr></tbody></table></div>
<h2>必要信息仍然保留</h2><p>“据说”“可能”“尚未确认”可能承载事实边界。学术论文需要的引用、新闻归因、技术约束和验证报告中的实际测试结果也有作用。判断依据是语句在任务中做什么，而非命中了哪个词。</p><p>直接表述单列 0—3 档：3 无明显问题，2 局部轻微，1 多次明显打断，0 说明大幅挤占内容；无法判断则留为未确定。这项分数不换算成真人概率。</p>
<h2>16 条开发对照</h2><div class="tools"><label for="filter">查看</label><select id="filter"><option value="all">全部</option><option value="change">应删改的 5 条</option><option value="keep">应保留的 11 条</option></select><span id="count" aria-live="polite">16 条</span></div>__CARDS__
<footer><p>规则已接入通用文本评审。单篇 Q/D 是新的候选配置；旧实验和冻结裁判保持原样。真实效果要继续用独立材料验证。</p><p><a href="../../00_methods/direct-expression-v1.md">规则、评分与配置说明</a> · <a href="controls.json">查看开发数据</a> · <a href="../../README.md">返回项目说明</a></p></footer></main><script>const filter=document.getElementById('filter');filter.addEventListener('change',()=>{let n=0;document.querySelectorAll('article[data-group]').forEach(el=>{el.hidden=filter.value!=='all'&&el.dataset.group!==filter.value;if(!el.hidden)n++;});document.getElementById('count').textContent=n+' 条';});</script></body></html>'''
    path = DIRECTORY / "index.html"
    path.write_text(page.replace('__CARDS__', ''.join(cards)), encoding="utf-8")
    print(json.dumps({"page": str(path), "development_examples": len(cards)}, ensure_ascii=False))


if __name__ == "__main__":
    build()
