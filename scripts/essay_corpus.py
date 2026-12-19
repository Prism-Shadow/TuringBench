"""Check/fetch/export the source-grounded essay corpus; build an offline source reader."""
from __future__ import annotations
import argparse
import csv
import html
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from turingbench.essay_data import COLLECTION, fetch, generator_input, load
from turingbench.io import Invalid, write
from turingbench.essay_review_intake import template, intake, qualitative_feedback


def build(root=ROOT):
    records = load(root)
    feedback = qualitative_feedback(root, records)
    summary = {"candidate_cards": len(records), "author_groups": len({r['source']['source_group'] for r in records}),
               "generation_ready": sum(r["generation_ready"] for r in records),
               "human_accepted": 0, "formal_benchmark_tasks": 0,
               "public_full_texts": 0, "local_snapshot_recheck": "run check --cache outputs/essay-next-001",
               "part_of_public_001": False, **feedback['summary']}
    write(root / COLLECTION / "summary.json", summary)
    with (root / COLLECTION / "catalog.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["ID", "作品", "作者", "组别", "时代层", "正文字数", "AI最少字数", "AI最多字数", "来源", "审核状态", "整体审核反馈"])
        for r in records:
            n = r["common_conditions"]["length"]
            reviewed = feedback['by_source'][r['id']]
            writer.writerow([r["id"], r["source"]["title"], r["source"]["author"], r["split"], r["era_cohort"], n["reference_body_count"], n["minimum"], n["maximum"], r["source"]["url"], "可试生成，逐项审核待完成" if r["generation_ready"] else "暂缓：检索到阅读试题", json.dumps(reviewed,ensure_ascii=False) if reviewed else "尚未收到"])
    esc = html.escape
    cards = []
    for r in records:
        b = generator_input(r)
        state = "可试生成，逐项审核待完成" if r["generation_ready"] else "暂缓：检索到阅读试题"
        reviewed = feedback['by_source'][r['id']]
        if reviewed:
            quality={'good':'好','mixed':'有好有坏','poor':'较弱',None:'未说明'}
            familiarity={'unfamiliar':'此前不熟悉','familiar':'此前熟悉','mixed':'部分熟悉',None:'未说明'}
            opinions='；'.join(f'质量{quality[x["quality_label"]]}、{familiarity[x["prior_familiarity"]]}、素材公平性{ {True:"认可",False:"不认可",None:"未说明"}[x["materials_fair"]]}' for x in reviewed)
            state += f'。已收 {len({x["reviewer_alias"] for x in reviewed})} 位评审的整体反馈：{opinions}。'
        cards.append(f'<article data-search="{esc(r["source"]["title"]+r["source"]["author"]+r["split"], quote=True)}"><h2>{esc(r["source"]["title"])} · {esc(r["source"]["author"])}</h2><p><strong>{state}</strong></p><p>{esc(r["split"])} / {esc(r["era_cohort"])} · {r["common_conditions"]["length"]["reference_body_count"]} 字</p><p><a href="{esc(r["source"]["url"],quote=True)}">核对来源</a></p><pre>{esc(json.dumps(b,ensure_ascii=False,indent=2))}</pre><details><summary>核验记录与未完成检查</summary><pre>{esc(json.dumps({k:r[k] for k in ("source","reference_scope","familiarity_screening","pending_checks")},ensure_ascii=False,indent=2))}</pre></details></article>')
    page = '<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>散文样本与共同写作条件</title><style>body{max-width:960px;margin:40px auto;padding:0 20px;font:16px/1.8 system-ui;color:#173b40;background:#f5f8f7}article{background:white;border:1px solid #cad9d7;padding:24px;margin:20px 0}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.8 system-ui}a{color:#176b69}input{font:inherit;padding:8px;width:90%}</style><h1>散文样本与共同写作条件</h1><p>20 篇候选；正文已在本地缓存并记录哈希。独立人工审核尚未完成。本页是出处与任务查阅页，不能用作盲测页面。原文再分发许可逐项待确认，点击来源阅读。</p><p><a href="catalog.csv">下载领域表 CSV</a> · <a href="../../../.. /00_methods/essay-discriminator.md">评测方法</a></p><input id="q" placeholder="筛选标题、作者、train / validation / test">'+''.join(cards)+'<script>document.querySelector("#q").addEventListener("input",e=>document.querySelectorAll("article").forEach(a=>a.hidden=!a.dataset.search.toLowerCase().includes(e.target.value.toLowerCase())))</script>'
    page = page.replace("../../../.. /", "../../../")
    page = page.replace("20 篇候选；", f'{len(records)} 篇候选，{summary["generation_ready"]} 篇可试生成，{len(records)-summary["generation_ready"]} 篇暂缓；')
    if summary['human_qualitative_reviewers']:
        page = page.replace('独立人工审核尚未完成。',f'已收到 {summary["human_qualitative_reviewers"]} 位评审覆盖 {summary["human_qualitative_reviewed_works"]} 篇的整体反馈；逐项核验和独立人机盲测尚未完成。')
    (root / COLLECTION / "index.html").write_text(page, encoding="utf-8")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("check"); c.add_argument("--cache", type=Path)
    sub.add_parser("build")
    c = sub.add_parser("export"); c.add_argument("id"); c.add_argument("output", type=Path)
    c = sub.add_parser("fetch"); c.add_argument("id"); c.add_argument("cache", type=Path)
    c = sub.add_parser("review-form"); c.add_argument("output", type=Path); c.add_argument("--reviewer", required=True)
    c = sub.add_parser("review-import"); c.add_argument("form", type=Path); c.add_argument("output", type=Path); c.add_argument("--cache", type=Path, required=True)
    a = p.parse_args()
    try:
        if a.command == "build": result = build()
        elif a.command == "review-form": result = template(ROOT,a.output,a.reviewer)
        elif a.command == "review-import": result = intake(ROOT,a.cache,a.form,a.output)
        else:
            records = load(ROOT, cache=getattr(a,"cache",None) if a.command == "check" else None)
            if a.command == "check": result = {"valid":len(records), "snapshot_checked":a.cache is not None,
                                                "qualitative_feedback":qualitative_feedback(ROOT,records)['summary']}
            else:
                r = next((r for r in records if r["id"] == a.id), None)
                if r is None: raise Invalid("Unknown essay ID")
                if a.command == "fetch": result = {"file":str(fetch(r,a.cache))}
                else:
                    if a.output.exists(): raise Invalid("Export exists; choose a new file")
                    write(a.output, generator_input(r)); result = {"file":str(a.output)}
        print(json.dumps(result,ensure_ascii=False))
    except Invalid as e: p.exit(1,str(e)+"\n")

if __name__ == "__main__": main()
