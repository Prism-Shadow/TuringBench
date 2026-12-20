"""Render a stand-alone, offline local viewer. All document content is treated as text."""

import argparse

from core import (
    LOCALES,
    OUT,
    SOURCES,
    TASKS,
    dump,
    index,
    read,
    write,
)
from corpus import DOCS, PAIRS, gather
from generation import session_records

TEMPLATE = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>TuringBench · 稿源对照</title><style>
*{box-sizing:border-box}body{background:#f4f4ef;color:#182d30;font:15px/1.6 system-ui,'Microsoft YaHei',sans-serif;margin:0}header,main{max-width:1480px;margin:auto;padding:20px 4vw}
header{display:flex;justify-content:space-between;align-items:center;padding-bottom:0;gap:18px;flex-wrap:wrap}
h1{font-size:clamp(22px,3vw,34px);letter-spacing:-.8px;margin:0}h2{font-size:17px;margin:0 0 8px}
p{margin:8px 0}small{color:#486365;overflow-wrap:anywhere}nav{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:12px 0}
button,select,input{background:white;border:1px solid #c7d4d2;color:#1b3b40;font:inherit;border-radius:6px;padding:7px 11px;max-width:100%}button,select{cursor:pointer}
button:hover{background:#e6f3ec}button:focus-visible,input:focus-visible,select:focus-visible{outline:3px solid #ac712d}
input{flex:1;min-width:130px}#topic{font-size:17px;margin:14px 0}#note{color:#82491c}
.grid{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:18px}
article{padding:20px clamp(16px,2vw,32px);background:#fff;border-radius:7px;border-top:4px solid #267464;overflow-wrap:anywhere}article+article{border-color:#bf773f}
.body{white-space:pre-wrap;line-height:1.95;font-size:16px;font-family:'Noto Serif SC','Microsoft YaHei',Georgia,serif}
.pill{font-size:14px;border-radius:4px;color:#6c4a2a;background:#f8e8d5;padding:7px 10px}
.card{margin:12px 0;background:#f1f7f4;padding:12px;border-radius:5px;font-size:14px}
details{margin-bottom:15px;overflow-wrap:anywhere}summary{cursor:pointer;color:#165947}#pick{width:min(680px,100%)}
@media (max-width:820px){.grid{grid-template-columns:1fr}header,main{padding:12px}article{padding:13px}.body{font-size:16px}}
</style></head><body><header><h1>TuringBench <span style="font-weight:400">稿源对照</span></h1>
<div class="pill">本地研究资料 · 请勿转发原文</div></header>
<main><p id="intro"></p><small>同一题材的独立写作对照。技术资料去掉代码等非正文内容，长篇小说开头单独标注。历史时间是发表或快照年份。稿源标签来自采集与生成记录。</small>
<nav><select id="track" aria-label="生成组"></select><select id="domain" aria-label="体裁"></select><select id="split" aria-label="用途"></select><select id="wave" aria-label="批次"></select><select id="issue" aria-label="复核项"></select><input type="search" id="q" placeholder="按题材、标题、编号或正文查找" aria-label="查找"></nav>
<nav><button id="prev">上一对</button><button id="next">下一对</button><strong id="count"></strong><select id="pick" aria-label="选择题目"></select></nav>
<div id="subject"><p id="topic"></p><small id="meta"></small><p id="note"></p>
<details><summary>核对来源、编号和校验值</summary><div id="origin"></div></details></div>
<div class="grid" id="panels"></div></main>
<script type="application/json" id="data">PAYLOAD_HERE</script>
<script>
"use strict";
const DATA=JSON.parse(document.getElementById('data').textContent),pairs=DATA.pairs,docs=DATA.docs,$=k=>document.getElementById(k);
let filtered=pairs,pos=0;
function add(tag,txt='',cls=''){let x=document.createElement(tag);x.textContent=txt;x.className=cls;return x}
const names={track:{astra:'Astra 原稿',control:'本地对照',transfer:'Qwen3-4B 跨模型测试',revision:'判别器反馈改稿'},domain:DATA.domains,split:{train:'训练',dev:'开发',cal:'校准',test:'测试'},wave:{main:'主数据集',additional:'训练后追加'}};
for(const [k,all] of [['track','全部生成组'],['domain','全部体裁'],['split','全部用途'],['wave','全部批次']]){
 let sel=$(k);sel.add(new Option(all,''));Object.entries(names[k]).forEach(([v,n])=>{if(pairs.some(r=>r[k]===v))sel.add(new Option(n,v))});sel.onchange=filter;
}
$('wave').hidden=!pairs.some(r=>r.wave==='additional');
$('intro').textContent=DATA.intro;
$('issue').add(new Option('全部复核项',''));
for (const [key,title] of [['notes','抽查笔记'],['mismatch','人工核对后发现题材偏移'],['topic','题材相似度低'],['fp','历史稿被误报'],['fn','模型稿被漏判'],['conflict','线索与分数相反'],['recomputed','依据需要重算']]){
 const n=pairs.filter(r=>r.flags.includes(key)).length;if(n)$('issue').add(new Option(title+' · '+n+' 对',key));
}
$('issue').onchange=filter;
function filter(){let term=$('q').value.trim().toLowerCase();filtered=pairs.filter(r=>['track','domain','split','wave'].every(k=>!$(k).value||$(k).value===r[k])&&(!$('issue').value||r.flags.includes($('issue').value))&&(!term||[r.id,r.sid,r.title,r.topic,r.a,r.b,docs[r.a].text,docs[r.b].text].join(' ').toLowerCase().includes(term)));pos=0;
 $('pick').replaceChildren(...filtered.map((r,i)=>new Option((i+1)+'  ·  '+r.title.slice(0,42)+'  /  '+r.topic.slice(0,42),i)));show();}
function pane(id,title){
 let doc=docs[id],item=add('article');item.append(add('h2',title),add('small',doc.units+' '+doc.unit+'  ·  '+doc.scope));
 if(doc.score){
   const score=doc.score,card=add('div','','card');
   const display=score.p_ai>.999?'高于 99.9%':score.p_ai<.001?'低于 0.1%':(score.p_ai*100).toFixed(1)+'%';
   card.append(add('b','Qwen3 判为模型稿的概率 '+display),add('p',score.analysis),add('small',score.source+'。'+score.warning));
   if(score.examples){const d=add('details');d.append(add('summary','核对原文证据'));score.examples.forEach(line=>d.append(add('p',line)));card.append(d)}
   item.append(card);
 }
 item.append(add('div',doc.text,'body'));return item;
}
function show(){
 const n=filtered.length;$('subject').hidden=!n;$('panels').replaceChildren();$('count').textContent=n?(pos+1)+' / '+n:'没有匹配项';
 if(!n)return;$('pick').value=String(pos);const r=filtered[pos];
 $('topic').textContent=r.topic;$('meta').textContent=names.wave[r.wave]+'   ·   '+names.domain[r.domain]+'   ·   '+names.split[r.split]+'集   ·   '+names.track[r.track]+'   ·   目标约 '+r.target+' '+docs[r.a].unit;
 $('note').textContent=r.note||'';
 $('origin').replaceChildren(...['题号  '+r.sid,'快照  '+r.locator,'历史稿  '+r.a+'  SHA-256  '+docs[r.a].sha,'生成稿  '+r.b+'  SHA-256  '+docs[r.b].sha,'生成记录  '+r.receipt].map(t=>add('p',t)));
 $('panels').append(pane(r.a,'历史稿 · '+r.year+' · '+r.title),pane(r.b,'生成稿 · '+r.model));
}
$('q').oninput=filter;$('pick').onchange=()=>{pos=Number($('pick').value);show()};
$('prev').onclick=()=>{if(filtered.length){pos=(pos+filtered.length-1)%filtered.length;show()}};
$('next').onclick=()=>{if(filtered.length){pos=(pos+1)%filtered.length;show()}};
filter();</script></body></html>"""


def render(preview=False, combined=False):
    src = index(SOURCES)
    tasks = index(TASKS)
    direct = list(session_records(src, tasks))
    session = {r["id"]: r["receipt"]["batch_index"] for r in direct}
    scores = {}
    if preview:
        docs, pairs = gather(src, direct)
    else:
        docs = list(read(DOCS))
        pairs = list(read(PAIRS))
    if (OUT / "results/test_details.jsonl.gz").exists():
        scores = index(OUT / "results/test_details.jsonl.gz")
    topics = OUT / "results/topic_pairs.jsonl"
    topical = index(topics) if topics.exists() else {}
    native = OUT / "results/native_check.jsonl"
    checks = index(native) if native.exists() else {}
    extra_ids = set()
    if combined:
        folder = OUT / "supplement"
        new_pairs = list(read(folder / "pairs.jsonl"))
        extra_ids = {p["id"] for p in new_pairs}
        pairs.extend(new_pairs)
        docs = list({r["id"]: r for r in [*docs, *read(folder / "documents.jsonl.gz")]}.values())
        # Main scores take precedence where both sessions evaluated a historical document.
        scores = {**index(folder / "test_details.jsonl.gz"), **scores}
        checks = {**index(folder / "native_check.jsonl"), **checks}
        topical.update(index(folder / "topic_pairs.jsonl"))
        session.update({r["id"]: r["batch_index"] + 60 for r in read(folder / "astra-extra.jsonl")})
    data = {}
    for r in docs:
        score = scores.get(r["id"])
        data[r["id"]] = dict(
            units=r["units"],
            unit="字" if r["lang"] == "zh" else "词",
            text=r["text"],
            sha=r["text_sha256"],
            scope=dict(article="清理后的全文", prose="技术说明正文", opening="小说开头")[r["scope"]],
            score=score,
        )
    by_id = {d["id"]: d for d in docs}
    output = []
    for p in pairs:
        human = src[p["source_id"]]
        task = tasks[p["source_id"]]
        ai = by_id[p["ai_id"]]
        n = session.get(ai["receipt_id"], 999)
        note = {
            28: "复核案例。生成稿开头写叙述者已经上车离开，末段又写自己留在原地。请比较叙事视角。该观察不参与训练。",
            42: "题材抽查。两份稿件都涉及通信、行军、脚伤和奖章。生成稿采用纪念馆讲解员的视角，和题卡的向量相似度偏低。",
            51: "题材抽查。两篇稿件都提到 Go、HTTP/2、context 和编译器，生成稿侧重技术交流场景。正文相似度低，仍有共同题材。",
        }.get(n, "")
        note = {
            "55b76e280d5173901ef24c30": "题材偏移。题卡讲编辑器功能，生成稿却用大段篇幅讲快速排序。文中虽有书签、宏等关键词，主体已改变。保留来源标签，配对研究请留意。",
            "6a1ef73efcd86ac7f058dc91": "小说题材抽查。两篇都有吐纳和养生情节，生成稿把重点转到家人与重逢，和配对稿的故事走向不同。",
            "8e9305df5e7a63a8b6c4b4ad": "技术题材抽查。两稿均涉及 impl Trait 与 dyn Trait，但历史稿集中讨论括号，生成稿把篇幅更多分给特征约束和语法。",
        }.get(p["id"], note)
        if p["source_id"] == "fe02befe04aaf35336fb3aec":
            note = "题卡错误。原文是 OI Wiki 的投稿指南，题卡把文件名 htc 误解为手机品牌，生成稿讨论手机使用。来源标签有效，做同题内容研究时请排除此题。"
        if n in (62, 63, 67, 68):
            note = "合成写作样本。历史人物或地点与虚构的第一人称经历可能混合，情节、对话和细节未作史料核实。"
        flags = ["notes"] if note else []
        if p["source_id"] == "fe02befe04aaf35336fb3aec" or p["id"] == "55b76e280d5173901ef24c30":
            flags.append("mismatch")
        if topical.get(p["id"], {}).get("review"):
            flags.append("topic")
            if not note:
                note = (
                    "题材相似度需要复核。与同体裁其他文稿或题卡比较，至少一项排名处于后 10%。这不等于跑题。"
                )
        if p["human_id"] in scores and p["ai_id"] in scores:
            if any(scores[k].get("leading_cues_conflict") for k in (p["human_id"], p["ai_id"])):
                flags.append("conflict")
            if scores[p["human_id"]]["p_ai"] >= 0.5:
                flags.append("fp")
            if scores[p["ai_id"]]["p_ai"] < 0.5:
                flags.append("fn")
            if any(not checks[k]["verified"] for k in (p["human_id"], p["ai_id"])):
                flags.append("recomputed")
        title = human["title"]
        if title.lower() in ("summary", "motivation", "introduction"):
            title = human["locator"].split("/")[-1]
        output.append(
            dict(
                id=p["id"],
                sid=p["source_id"],
                track=p["track"],
                domain=p["domain"],
                split=p["split"],
                a=p["human_id"],
                b=p["ai_id"],
                title=title,
                year=human["year"],
                locator=human["url"],
                topic=task["topic"],
                target=task["target"],
                receipt=ai["receipt_id"],
                model=ai["model"],
                ordinal=n,
                wave="additional" if p["id"] in extra_ids else "main",
                flags=flags,
                note=note,
            )
        )
    output.sort(
        key=lambda r: (r["ordinal"] != 28 if preview else r["split"] != "test", r["ordinal"], r["id"])
    )
    intro = f"共 {len(output):,} 对，含 {len({p['sid'] for p in output}):,} 份历史原文和 {len(output):,} 份模型稿。"
    if combined:
        intro += " 其中 42 份 Astra 稿在训练后追加，仅供复测。"
    if scores:
        intro += " 仅测试集显示本轮判别结果。"
    payload = (
        dump(dict(intro=intro, pairs=output, docs=data, domains=LOCALES))
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    file = OUT / (
        ("astra-102.html" if preview else "all-2145.html")
        if combined
        else ("astra-60.html" if preview else "dataset.html")
    )
    write(file, TEMPLATE.replace("PAYLOAD_HERE", payload))
    print(file, file.stat().st_size, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--preview", action="store_true")
    p.add_argument("--combined", action="store_true")
    opts = p.parse_args()
    render(opts.preview, opts.combined)
