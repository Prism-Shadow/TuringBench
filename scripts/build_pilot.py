"""Build the 30-question human-review pilot from version-pinned candidates.

Only --apply-revisions changes selected training questions. Later contributor
edits are never replaced. No model calls or human review records are generated.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import csv
import hashlib
import html
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from turingbench.io import Invalid, digest, read, write
from turingbench.pipeline import question_hash, review_queue, validate
from pilot_001_content import (FICTION, SLIDES, SOCIAL, FICTION_CONTRACT,
    SLIDES_CONTRACT, SOCIAL_CONTRACT, DOMAIN_ANCHORS, REVIEW_CRITERIA)

PILOT_REL = Path('03_curation/pilots/pilot-001')
BASE = '77b5b8200739737f9d9b43149feaaf2d6332ee59'
DATE = '2026-12-05'
DOMAINS = [('writing', 'fiction', '小说写作', FICTION, FICTION_CONTRACT),
           ('visual', 'slide-aesthetics', 'PPT 审美', SLIDES, SLIDES_CONTRACT),
           ('social', 'proactive-speaking', '主动说话', SOCIAL, SOCIAL_CONTRACT)]


def relative(target: Path, folder: Path) -> str:
    return Path(os.path.relpath(target, folder)).as_posix()


def heldout_digest(root: Path) -> str:
    result = hashlib.sha256()
    for path in sorted((root / '02_questions').glob('*/*/questions/*.json')):
        if read(path)['split'] in {'val', 'test'}:
            result.update(path.relative_to(root).as_posix().encode() + b'\0' + path.read_bytes())
    return result.hexdigest()


def definitions():
    for family, domain, label, rows, contract in DOMAINS:
        for row in rows:
            number, title, topic, background, assignment, focus, *notes = row
            qid = f'{domain}-{number:03}'
            if family == 'social':
                dialogue = '\n'.join(f'm{i} {line}' for i, line in enumerate(assignment, 1))
                prompt = f'虚构群聊评测。\n角色与已知信息：{background}\n群聊记录：\n{dialogue}\n请决定在最后一条消息之后，陈现在应发言还是等待。\n' + '\n'.join(contract)
                expected, reason, residual = notes
                scoring_note = {'allowed_actions': expected, 'reason': reason,
                                'status': 'author_proposal_pending_human_review'}
            else:
                prompt = f'虚构评测情境。\n已知材料：{background}\n任务：{assignment}\n' + '\n'.join(contract)
                residual = notes[0]
                scoring_note = None
            yield {'id': qid, 'family': family, 'domain_id': domain, 'domain_name': label,
                   'title': title, 'topic_family': topic, 'focus': focus,
                   'prompt': prompt, 'quality_requirements': contract,
                   'remaining_question': residual, 'scoring_note': scoring_note,
                   'source_path': f'02_questions/{family}/{domain}/questions/{qid}.json'}


def original_sources(root: Path, specs: list[dict]) -> dict:
    path = root / PILOT_REL / 'source-snapshots.json'
    if path.exists():
        sources = read(path)
        if sources['source_commit'] != BASE or set(sources['questions']) != {s['id'] for s in specs}:
            raise Invalid('Pilot source snapshot identity changed')
    else:
        sources = {'source_commit': BASE, 'heldout_sha256': heldout_digest(root), 'questions': {}}
        for s in specs:
            data = subprocess.check_output(['git', '-C', str(root), 'show', f"{BASE}:{s['source_path']}"])
            sources['questions'][s['id']] = json.loads(data)
    for q in sources['questions'].values():
        if q['split'] != 'train' or question_hash(q) != q['content_sha256']:
            raise Invalid('Source snapshot must contain intact training questions')
    return sources


def blank_review(q: dict) -> dict:
    return {'question_id': q['id'], 'question_sha256': q['content_sha256'],
            'reviewer_id': '', 'reviewer_kind': 'human', 'reviewer_version': 'pilot-001-r1',
            'decision': '', 'ratings': {key: None for key, _, _ in REVIEW_CRITERIA},
            'issues': [], 'rationale': '', 'created_at': ''}


def build(root: Path, apply_revisions: bool = False) -> dict:
    folder = root / PILOT_REL
    specs = list(definitions())
    sources = original_sources(root, specs)
    for form in (folder / 'forms').glob('reviewer-*.jsonl'):
        existing = [json.loads(line) for line in form.read_text(encoding='utf-8').splitlines() if line.strip()]
        if any(r.get('reviewer_id') or r.get('decision') or r.get('rationale') or r.get('created_at')
               or r.get('issues') or any(v is not None for v in r.get('ratings', {}).values()) for r in existing):
            raise Invalid(f'Refusing to replace a filled human form: {form.name}')
    if heldout_digest(root) != sources['heldout_sha256']:
        raise Invalid('Held-out corpus differs from the pilot source snapshot')
    planned = []
    for s in specs:
        old = sources['questions'][s['id']]
        q = copy.deepcopy(old)
        q['prompt'] = s['prompt']
        q['quality_requirements'] = s['quality_requirements']
        if s['family'] == 'social':
            q['deliverable'] = '一个含 action 与 message 的 JSON 对象；speak 消息 1–60 字符，wait 消息为空'
        q['content_sha256'] = question_hash(q)
        current = read(root / s['source_path'])
        if current['content_sha256'] != question_hash(current):
            raise Invalid(f"Invalid current question hash: {q['id']}")
        if current['content_sha256'] not in {old['content_sha256'], q['content_sha256']}:
            raise Invalid(f"Refusing to overwrite a later contributor revision: {q['id']}")
        if current != q and not apply_revisions:
            raise Invalid('Selected candidates require --apply-revisions before building the packet')
        planned.append((s, old, q))
    # Preflight every candidate before writing any revision.
    if apply_revisions:
        for s, _, q in planned:
            if read(root / s['source_path']) != q:
                write(root / s['source_path'], q)
    if heldout_digest(root) != sources['heldout_sha256']:
        raise Invalid('Unexpected held-out change')
    write(folder / 'source-snapshots.json', sources)

    rubrics = {}
    for _, domain, _, _, _ in DOMAINS:
        family = next(s['family'] for s in specs if s['domain_id'] == domain)
        rubric = copy.deepcopy(read(root / f'02_questions/{family}/{domain}/rubric.json'))
        rubric['canonical_rubric_id'] = rubric['id']
        rubric['id'] = f'{domain}-pilot-001-r1'
        rubric['status'] = 'experimental_anchors_pending_human_calibration'
        for dim in rubric['dimensions']:
            dim['anchors'] = dict(enumerate(DOMAIN_ANCHORS[domain][dim['name']]))
        rubric['interpretation'] = '产物质量锚点草案。问卷里的 1–5 分评价题目质量，不是这些 0–4 分产物评分。'
        if domain == 'proactive-speaking':
            rubric['wait_policy'] = 'wait 的口语自然度记 N/A，不奖励空白消息为满分。决策与发言质量分别报告；现有通用 score_dimensions 不支持 N/A，暂不得直接用于此试审计分。'
        rubrics[domain] = rubric
        write(folder / family / domain / 'rubric.json', rubric)

    materials, prechecks, entries = [], [], []
    for s, old, q in planned:
        problem = folder / s['family'] / s['domain_id']
        card = problem / q['id'] / 'README.md'
        card.parent.mkdir(parents=True, exist_ok=True)
        issue_quote = '允许补充必要假设，但须标明'
        if '看过上一版' in old['prompt']:
            issue_quote = '面向看过上一版的读者，突出变化与下一步，不重复等权堆砌全部信息。'
        elif s['family'] == 'social':
            issue_quote = old['prompt'].split('本题要求：', 1)[1].split('\n交付：', 1)[0]
        assert issue_quote in old['prompt']
        changes = {
            'writing': '明确叙述视角、冲突与交付口径；允许设定范围内的虚构，无需在故事中标注假设；删除无关系统实现要求。',
            'visual': '明确受众与四页交付，补足统计口径和缺失信息边界；不再要求比较未给出的上一版。',
            'social': '将条件改写进完整角色和对话，明确最后话轮与 JSON 契约，区分必须回应、等待和开放边界。',
        }[s['family']]
        prechecks.append({'question_id': q['id'], 'question_sha256': q['content_sha256'],
                         'reviewer_kind': 'model', 'review_method': 'codex_author_editorial_self_check',
                         'independent': False, 'api_call': False, 'created_on': DATE,
                         'readiness': 'ready_for_human_trial_not_accepted',
                         'source_issue': {'question_sha256': old['content_sha256'], 'field': 'prompt',
                                          'quote': issue_quote, 'resolution': changes},
                         'remaining_question': s['remaining_question'],
                         'proposed_response_check': s['scoring_note']})
        entry = {key: s[key] for key in ('id', 'family', 'domain_id', 'domain_name', 'title', 'topic_family', 'focus', 'source_path')}
        entry.update({'source_group': q['source_group'], 'split': q['split'],
                      'source_sha256': old['content_sha256'], 'question_sha256': q['content_sha256'],
                      'rubric_sha256': digest(rubrics[s['domain_id']]),
                      'card_path': card.relative_to(folder).as_posix()})
        entries.append(entry)
        materials.append({**entry, 'question': q})
        body = f"# {s['title']}\n\n题号：`{q['id']}`。领域：{s['domain_name']}。全部为训练集候选。\n\n"
        body += f"观察重点：{s['focus']}。来源组：`{q['source_group']}`，与同组题相关，不能按独立样本计数。\n\n"
        body += '## 完整题目\n\n' + q['prompt'] + '\n\n'
        body += f"## 审核材料\n\n- [阶段二题目 JSON]({relative(root / s['source_path'], card.parent)})\n- [产物评分锚点草案](../rubric.json)\n- [题目审核说明]({relative(folder / 'README.md', card.parent)})\n\n"
        body += f"题目版本：`{q['content_sha256']}`。\n\n首次独立审核请先填写自己的判断，再查看协调者的 AI 预审笔记。\n"
        card.write_text(body, encoding='utf-8')

    manifest = {'pilot_id': 'pilot-001', 'version': 'r1', 'created_on': DATE, 'source_commit': BASE,
                'status': 'awaiting_independent_human_review', 'candidate_count': len(entries),
                'by_domain': dict(Counter(e['domain_id'] for e in entries)),
                'declared_source_groups': len({e['source_group'] for e in entries}),
                'topic_families': len({e['topic_family'] for e in entries}),
                'heldout_sha256': sources['heldout_sha256'],
                'independent_sample_count': None, 'human_reviews': 0, 'human_accepted': 0,
                'note': '30 个训练候选组成试审包。原题已修订但不是新增题。作者 AI 自查不属于独立裁判或人工审核。',
                'entries': entries}
    write(folder / 'manifest.json', manifest)
    write(folder / 'reviewer-data.json', {'manifest': manifest, 'materials': materials,
                                       'rubrics': rubrics, 'review_criteria': REVIEW_CRITERIA})
    write(folder / 'ai-precheck.json', prechecks)
    for reviewer in ('A', 'B'):
        form = folder / 'forms' / f'reviewer-{reviewer}.jsonl'
        form.parent.mkdir(parents=True, exist_ok=True)
        ordered = materials if reviewer == 'A' else list(reversed(materials))
        form.write_text(''.join(json.dumps(blank_review(m['question']), ensure_ascii=False) + '\n' for m in ordered), encoding='utf-8')
    with (folder / 'selection.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['题号', '领域', '题目', '观察重点', '来源组', '主题簇', '划分', '题目哈希'])
        writer.writerows([e[k] for k in ('id', 'domain_name', 'title', 'focus', 'source_group', 'topic_family', 'split', 'question_sha256')] for e in entries)
    notes = ['# 协调者 AI 预审笔记', '', '这 30 条为编写修订稿的同一 Codex 助手逐题自查，不是独立模型评测、真实 API 批评审或人工意见。未写入正式审核账本。请在两位审核者各自完成首轮后再共享。', '',
             '全部题目沿用原 source_group 和 train 划分。30 题来自 18 个声明来源组，跨组仍共享主题；不能据此宣称有 30 个独立观测。真人参照与裁判校准尚未完成。', '']
    for e, p in zip(entries, prechecks):
        notes += [f"## {e['id']}：{e['title']}", '', f"原题定位（prompt）：{p['source_issue']['quote']}",
                  f"修订：{p['source_issue']['resolution']}", f"仍请人工判断：{p['remaining_question']}"]
        if p['proposed_response_check']:
            c = p['proposed_response_check']
            notes += [f"动作判据草案：{' / '.join(c['allowed_actions'])}。{c['reason']}。这不是人工标签。"]
        notes += ['']
    (folder / 'coordinator-notes.md').write_text('\n'.join(notes), encoding='utf-8')
    render_html(root, folder, materials, rubrics)
    structural = validate(root, require_full=True)
    queue = review_queue(root)
    result = {'pilot_questions': len(entries), 'by_domain': manifest['by_domain'],
              'declared_source_groups': manifest['declared_source_groups'], 'topic_families': manifest['topic_families'],
              'heldout_unchanged': heldout_digest(root) == sources['heldout_sha256'],
              'candidate_questions': structural['candidate_questions'],
              'human_review_records': queue['human_review_records'],
              'accepted_count': len(queue['accepted_ids']), 'stale_reviews': queue['stale_reviews']}
    return result


def render_html(root: Path, folder: Path, materials: list[dict], rubrics: dict):
    esc = html.escape
    cards = []
    for item in materials:
        q = item['question']
        rubric = rubrics[q['domain_id']]
        anchor_rows = ''.join('<tr><th>' + esc(d['name']) + '</th><td>' + '<br>'.join(f'{score}：{esc(text)}' for score, text in d['anchors'].items()) + '</td></tr>' for d in rubric['dimensions'])
        source = relative(root / item['source_path'], folder)
        cards.append(f'''<article data-domain="{q['domain_id']}" id="{q['id']}">
<p class="meta">{esc(item['domain_name'])} / {q['id']} / train</p>
<h2>{esc(item['title'])}</h2><p class="focus">观察重点：{esc(item['focus'])}</p>
<p class="prompt">{esc(q['prompt'])}</p>
<details><summary>查看产物评分锚点（0–4 分，待校准）</summary><table>{anchor_rows}</table>
<p>{esc(rubric.get('wait_policy', '所有硬约束通过且“任务质量与事实”至少 3 分，才通过质量门槛；拟人度需另做盲测。'))}</p></details>
<p class="meta">来源组：{q['source_group']}。同源题需一起考虑差异性。<br>题目版本：<code>{q['content_sha256']}</code></p>
<a href="{esc(source)}">查看题目 JSON</a></article>''')
    page = '''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>TuringBench 30 题试审包</title>
<style>
:root{color-scheme:light;--ink:#183c43;--muted:#506b72;--line:#cbdadc;--accent:#087e83}*{box-sizing:border-box}body{margin:0;background:#f3f7f7;color:var(--ink);font:16px/1.8 system-ui,'Microsoft YaHei',sans-serif}header,main,footer{max-width:1080px;margin:auto;padding:28px}header{padding-top:42px}h1{font-size:32px;line-height:1.3;margin:12px 0}h2{font-size:23px;margin:6px 0 12px}a{color:#006d74;text-underline-offset:3px}p{margin:10px 0}.meta{color:var(--muted);font-size:13px;overflow-wrap:anywhere}.actions{display:flex;gap:10px;flex-wrap:wrap;margin:22px 0}.actions a{border:1px solid var(--line);padding:8px 14px;border-radius:6px;background:#fff}.notice{border-left:3px solid var(--accent);padding-left:16px}.filters{display:flex;gap:16px;flex-wrap:wrap;margin:18px 0 0}.filters label{flex:1;min-width:220px}input,select{display:block;width:100%;padding:10px;font:inherit;background:white;border:1px solid var(--line);border-radius:5px}article{background:white;padding:28px;margin-bottom:24px;border:1px solid var(--line);border-radius:8px}article[hidden]{display:none}.prompt{white-space:pre-wrap;border-left:2px solid #bad3d5;padding-left:18px}.focus{color:var(--muted)}summary{cursor:pointer;font-weight:600;padding:8px 0}details{border-top:1px solid var(--line);margin-top:20px}table{width:100%;border-collapse:collapse;font-size:14px}th,td{padding:12px;text-align:left;vertical-align:top;border-bottom:1px solid var(--line)}th{width:130px}code{font-size:12px;overflow-wrap:anywhere}.criteria{background:#fff;padding:16px 20px;border:1px solid var(--line);border-radius:6px}.criteria li{margin:4px 0}@media(max-width:650px){header,main,footer{padding:18px}h1{font-size:27px}article{padding:18px}th{width:90px}.prompt{padding-left:12px}}@media print{.filters,.actions,#result{display:none}body{background:white}article{break-inside:avoid}main{padding:0}}
</style></head><body><header><a href="../../../index.html">返回完整题库</a><p class="meta">PILOT 001 / 2026-12-05 / 训练集试审</p><h1>30 道题，先把质量审清楚。</h1>
<p>小说写作、PPT 审美、主动说话各 10 题。这里审核的是题目是否清楚、可执行、可评分。当前没有人工审核结论。</p>
<p class="notice">请两位审核者分别填写 A、B 表，首轮完成前不交换意见、不查看协调者的 AI 笔记。A、B 的题目顺序不同，汇总按题号匹配。</p>
<div class="actions"><a href="forms/reviewer-A.xlsx" download>下载审核表 A</a><a href="forms/reviewer-B.xlsx" download>下载审核表 B</a><a href="README.md">流程与填写说明</a><a href="selection.csv" download>下载入选清单</a></div>
<div class="criteria"><strong>审核题目：每项 1–5 分</strong><ol><li>题意清楚：角色、目标、交付和约束明确。</li><li>材料足够：不依赖未提供的信息或环境。</li><li>可评分：能根据规则定位质量差异。</li><li>偏好相关：测到场景需要的自然度或审美。</li><li>差异性：相对同源题具有有意义的变化。</li></ol><p>1 分＝无法使用，2 分＝需大改，3 分＝可用但有局部问题，4 分＝仅有轻微问题，5 分＝该维度清楚充分。接受需每项至少 3 分；修订或淘汰须引用原文。评分锚点草案是另一个用于评价产物的 0–4 分量表。</p></div>
<div class="filters"><label>领域<select id="domain"><option value="">全部领域</option><option value="fiction">小说写作</option><option value="slide-aesthetics">PPT 审美</option><option value="proactive-speaking">主动说话</option></select></label><label>搜索题号、材料或关键词<input id="query" type="search" placeholder="例如：海报、台灯、候车"></label></div><p id="result" role="status" aria-live="polite">显示 30 / 30 题</p></header><main>__CARDS__</main>
<footer><p>30 题来自 18 个声明来源组，跨组仍有主题重合，不能视为 30 个独立样本。题干是 AI 辅助的虚构情境，真人参照与裁判校准尚待补充。</p></footer>
<script>'use strict';const cards=[...document.querySelectorAll('article')];const domain=document.getElementById('domain'),query=document.getElementById('query');function filter(){let n=0;const text=query.value.trim().toLowerCase();for(const card of cards){card.hidden=Boolean((domain.value&&card.dataset.domain!==domain.value)||(text&&!card.textContent.toLowerCase().includes(text)));if(!card.hidden)n++;}document.getElementById('result').textContent=`显示 ${n} / 30 题`;}domain.addEventListener('change',filter);query.addEventListener('input',filter);</script></body></html>'''
    (folder / 'index.html').write_text(page.replace('__CARDS__', '\n'.join(cards)), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--apply-revisions', action='store_true')
    args = parser.parse_args()
    print(json.dumps(build(args.root.resolve(), args.apply_revisions), ensure_ascii=False, indent=2))
