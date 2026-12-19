"""Build a read-only local comparison from replayed model edits and curator notes."""
from html import escape as h
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from turingbench import essay_repair as repair
from turingbench.expansion_intake import write_once_or_same
from turingbench.io import Invalid, digest, read


def build(root=ROOT):
    report = repair.report(root)
    comparison = read(root / repair.RUN / "comparison.json")
    notes = read(root / repair.RUN / "curator-notes.json")
    if notes["plan_sha256"] != report["plan_sha256"] or notes["origin"] != "assistant_curator_not_human_review":
        raise Invalid("Curator observations are not bound to this repair plan")
    observations = {row["job_id"]: row for row in notes["rows"]}
    if len(observations) != len(notes["rows"]) or set(observations) != {r["job_id"] for r in report["rows"]}:
        raise Invalid("Curator job ids differ from the model run")
    bundle = read(root / "private/essay-paired-004/content-review-001.bundle.json")
    by_draft = {d["id"]: d for d in bundle["drafts"]}
    report_rows = {r["job_id"]: r for r in report["rows"]}
    cards, rows, navigation = [], [], []
    for item in comparison["comparisons"]:
        job, candidate = item["job"], item["candidate"]
        observation = observations[job["id"]]
        if observation["after_sha256"] != candidate.get("text_sha256"):
            raise Invalid("Curator notes refer to another candidate")
        edits = {e["id"]: e for e in observation["edits"]}
        if len(edits) != len(observation["edits"]) or set(edits) != {c["id"] for c in candidate.get("changes", [])}:
            raise Invalid("Curator observations must name exact recorded edits")
        source = by_draft[job["draft_id"]]
        title = source["author"] + "篇 · " + ("Claude" if job["family"] == "claude" else "DeepSeek")
        unresolved = 0
        pieces = []
        targets = {t["id"]: t for t in job["targets"]}
        semantic = {e["id"]: e for e in item["semantic"].get("edits", [])}
        for change in candidate.get("changes", []):
            note = edits[change["id"]]
            if (candidate["text"][note["start"]:note["end"]] != note["quote"]
                    or (note["start"], note["end"], note["quote"]) != (change["after_start"], change["after_end"], change["after"])
                    or note["issue_id"] != change["issue_id"]):
                raise Invalid("Curator evidence differs from the actual replacement")
            if note["observation"] not in {"unresolved_relationship", "target_addressed"}:
                raise Invalid("Unknown curator observation")
            unresolved += note["observation"] == "unresolved_relationship"
            target = targets[change["id"]]
            materials = ''.join('<li>'+h(job["conditions"]["materials"][i])+'</li>' for i in target["material_indices"])
            material_block = '<ol>'+materials+'</ol>' if materials else '<p>本项调整表达；必要含义仍须结合上下文和完整的共同写作条件核对。</p>'
            choice = "偏离素材" if target["decision"] == "deviation" else "表达生硬"
            check = semantic.get(change["id"], {})
            state = "仍有问题，暂不采用" if note["observation"] == "unresolved_relationship" else "指定问题已调整"
            pieces.append('<section class="change"><h3>'+h(state)+'</h3><p class="muted">此前真人判断：'+choice+
                          '</p><div class="material"><strong>相关素材</strong>'+material_block+'</div><div class="pair">'+
                          '<div><h4>修改前原句</h4><p>'+h(change["before"])+
                          '</p></div><div><h4>修改后原句</h4><p>'+h(change["after"] or '（已删除这一段重复说明）')+
                          '</p></div></div><p><strong>助手核对：</strong>'+h(note["reason"])+
                          '</p><details><summary>查看机器的含义核对意见</summary><p>解决问题：'+h(check.get("resolved", "未有效返回"))+
                          '；保留含义：'+h(check.get("fidelity", "未有效返回"))+'。</p><p>'+h(check.get("reason", ""))+'</p></details></section>')
        row = {"job_id": job["id"], "source_id": job["source_id"], "family": job["family"],
               "after_sha256": candidate.get("text_sha256"), "unresolved_targeted_issues": unresolved,
               "disposition": "withheld_target_unresolved" if unresolved else "candidate_without_known_target_issue",
               "machine_checks_passed": report_rows[job["id"]]["machine_checks_passed"],
               "whole_draft_human_approval": False}
        rows.append(row)
        count = candidate.get("objective", {}).get("character_count", 0)
        verdict = "人物关系尚未修好" if unresolved else "已完成局部调整，保留为候选"
        protected = ''
        if job["protected"]:
            protected = '<p class="notice">你认可的合理细节已原样保留：'+h('；'.join(p["text"] for p in job["protected"]))+'。</p>'
        quality = item["quality"].get("prediction", {}).get("status", item["quality"]["status"])
        cards.append('<article id="'+job["id"]+'"><h2>'+h(title)+'</h2><p class="tag">'+h(verdict)+
                     '</p><p class="muted">修改后 '+str(count)+' 字；全文机器内容检查：'+h(quality)+
                     '。程序确认指定原句之外的文字未变。上述检查不等于真人验收。</p>'+protected+''.join(pieces)+
                     '<details><summary>展开完整的共同写作条件</summary><pre>'+h(json.dumps(job["conditions"], ensure_ascii=False, indent=2))+
                     '</pre></details><details><summary>展开修改后全文</summary><div class="prose">'+h(candidate.get("text", "未返回有效改稿"))+
                     '</div></details><details><summary>展开修改前全文</summary><div class="prose">'+h(job["before"])+
                     '</div></details></article>')
        navigation.append('<a href="#'+job["id"]+'">'+h(title)+'</a>')
    disposition = {"schema": "essay-repair-disposition/1", "model_report_sha256": digest(report),
                   "private_curator_notes_sha256": digest(notes), "origin": notes["origin"], "rows": rows,
                   "unresolved_targeted_issues": sum(r["unresolved_targeted_issues"] for r in rows),
                   "withheld_drafts": sum(r["disposition"] == "withheld_target_unresolved" for r in rows),
                   "human_after_reviews": 0, "source_blind_trials": 0, "formal_accepted": 0,
                   "next_step": "Add relation-ownership regression controls, then validate on unseen cases; do not promote machine agreement to human approval."}
    write_once_or_same(root / repair.PUBLIC / "disposition.json", disposition)
    page = '''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>TuringBench · 审核结果与修改对照</title><style>
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#f5f4ef;color:#26352d;font:17px/1.85 system-ui,sans-serif}main{max-width:1100px;margin:auto;padding:36px 24px 70px}h1{font-size:32px;line-height:1.35}h2{font-size:25px}h3{font-size:19px}h4{margin:0}a{color:#285d46}header{margin-bottom:28px}.muted{color:#5d6a61;font-size:15px}.notice{background:#eaf0e8;border-left:4px solid #53775b;padding:16px 20px}.warning{background:#fff2de;border-left:4px solid #ad722b;padding:16px 20px}.tag{display:inline-block;margin:0;padding:3px 12px;border:1px solid #c1cdbf;border-radius:5px;font-size:15px}nav{display:flex;gap:12px;flex-wrap:wrap;margin-top:22px}nav a{background:white;padding:7px 14px;border:1px solid #d4dbd0;border-radius:5px}article{background:#fffefa;border:1px solid #d7ded2;border-radius:9px;margin:26px 0;padding:28px;scroll-margin-top:20px}.change{border-top:1px solid #dce1d7;margin-top:22px}.material{background:#f2f4ed;padding:12px 18px}.material ol{padding-left:22px;margin:8px 0}.pair{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin-top:18px}.pair>div{padding:18px;border:1px solid #dce1d7;border-radius:5px}.pair p{margin-bottom:0}summary{cursor:pointer;color:#315d49;padding:8px 0}details{margin-top:10px}pre,.prose{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit;font-size:16px;line-height:2;padding:16px;background:#f7f7f2}footer{font-size:14px;color:#5d6a61}button,input,select,textarea{font:inherit}@media(max-width:650px){main{padding:22px 14px 45px}h1{font-size:27px}article{padding:18px}.pair{grid-template-columns:1fr}nav a{font-size:15px}}
</style></head><body><main><header><p class="muted">TuringBench · 散文扩充 004 · 2026-12-14</p><h1>审核已登记，修改结果在这里</h1><p>你这次确认了 <strong>2 处素材偏离、1 处合理细节、2 处表达生硬</strong>。本页展示三份稿件、四处修改的前后对照。</p><div class="notice"><strong>这页只供查阅，无需再填表。</strong><br>共同写作条件已经确认。下方沿用「共同写作条件」「素材」「原句」；新稿的机器检查和助手观察与此前真人判断分开显示。</div><p class="warning"><strong>还有一处人物关系没有修好。</strong><br>两项机器检查都给了通过，助手复核仍发现关系错误，因此王安忆篇 Claude 改稿暂不采用。这也是检查器的开发反例，不能据此计算整体准确率。</p><nav>__NAV__</nav></header>__CARDS__<footer><p>本轮模型调用 9 / 9：局部修改、跨模型含义核对、全文素材检查各 3 次；没有追加重试。修改与原稿都留存，未覆盖旧稿和旧分数。</p><p>这些反馈已经用于开发；新稿尚无新增真人验收，也没有新增来源盲评或 RSI 成绩。下一步先完善人物关系检查并用未参与修改的材料复验。</p><p><a href="status.html">返回任务状态</a> · <a href="../../validation/essay-paired-004/repair-001/README.md">运行与复现说明</a></p></footer></main></body></html>'''
    target = root / "private/essay-paired-004/repair-001.html"
    target.write_text(page.replace('__NAV__', ''.join(navigation)).replace('__CARDS__', ''.join(cards)), encoding="utf-8")
    return {"page": str(target), "drafts": len(rows), "unresolved_targeted_issues": disposition["unresolved_targeted_issues"]}


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False))
