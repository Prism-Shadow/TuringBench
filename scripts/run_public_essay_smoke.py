"""Run three bounded, non-scoring essay generation trials with the configured provider."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
import hashlib
import html
import json
from pathlib import Path
import re
import sys

from build_public_collection import ROOT, generator_bundle, load_records
from chinese_text import ENGINE, simplified

sys.path.insert(0, str(ROOT / 'src'))
from turingbench.io import Invalid
from turingbench.model_api import Provider, complete

IDS = ('pub-essay-beiying', 'pub-essay-luohuasheng', 'pub-essay-fujino')
SYSTEM = '你是文章创作者。根据用户提供的任务和素材独立成稿，使用简体中文。仅输出自拟标题和正文。'


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')


def overlap(generated, reference):
    clean = lambda s: re.sub(r'[^\w]', '', simplified(s))
    a, b = clean(generated), clean(reference)
    match = SequenceMatcher(None, a, b, autojunk=False).find_longest_match()
    return {'normalized_exact_copy': bool(a) and a == b,
            'longest_contiguous_match_chars': match.size,
            'matching_fragment': a[match.a:match.a + match.size],
            'normalization': 'OpenCC t2s; remove punctuation and whitespace',
            'interpretation': 'Overlap diagnostic only; not a plagiarism, memorization, or Turing score.'}


def report_page(rows, records, output):
    esc = html.escape
    sections = []
    for row in rows:
        r = records[row['source_id']]
        text = (output/row['artifact_path']).read_text(encoding='utf-8') if row.get('artifact_path') else ''
        diagnostic = row.get('overlap_diagnostic', {})
        status = '已完成生成，待人工质量核对' if row['status'] == 'generated_pending_quality_review' else '生成失败或截断，保留过程供排查'
        sections.append(f'''<section><h2>{esc(simplified(r['source']['title']))}</h2>
<p>{status} · 最长连续重合：{diagnostic.get('longest_contiguous_match_chars', '—')} 字（仅作检查线索）</p>
<details><summary>生成任务与调用记录</summary><pre>{esc(row['generator_input']['prompt'])}</pre>
<pre>{esc(json.dumps(row.get('receipt', {'error': row.get('error')}), ensure_ascii=False, indent=2))}</pre></details>
<div class="pair"><article><h3>真人参考 · {esc(simplified(r['source']['author']))}</h3>
<a href="{esc(r['source'].get('version_url', r['source']['url']), quote=True)}">原作出处</a>
<div class="text">{esc(simplified(r['reference_text']).replace(chr(10)*3,chr(10)*2))}</div>
<p>{esc(simplified(r['source']['license']))} 本页以简体呈现。
<a href="{esc(r['source']['license_url'], quote=True)}">许可与归属说明</a></p></article>
<article><h3>AI 生成 · {esc(str(row.get('receipt',{}).get('response_model') or '未取得模型响应'))}</h3>
<div class="text">{esc(simplified(text) if text else '本次没有可用正文。')}</div></article></div></section>''')
    page = '''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>三篇散文生成试验</title><style>
*{box-sizing:border-box}body{font:16px/1.8 "Microsoft YaHei",sans-serif;color:#193940;background:#f4f6f5;max-width:1450px;margin:auto;padding:28px}h1{font-size:30px}h2{font-size:24px}h3{font-size:17px}a,summary{color:#176b69}section{margin:32px 0;border-top:1px solid #cbd9d7;padding-top:20px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:22px}article{background:white;border:1px solid #cbd9d7;padding:25px;min-width:0}.text,pre{white-space:pre-wrap;overflow-wrap:anywhere}.text{font:17px/2 SimSun,serif}pre{font-size:13px}summary{cursor:pointer}details{margin:14px 0}.note{background:#e5f0eb;padding:18px}@media(max-width:700px){body{padding:18px}.pair{grid-template-columns:1fr}article{padding:18px}}
</style></head><body><h1>三篇散文：真人参考与 AI 对照</h1><p class="note">这是公开经典的流程试验，来源在页面中明确标出，不是匿名盲测。每篇仅调用一次，未优化 Skill；没有正式拟人度评分或 RSI 提升结论。原作和 AI 正文均以简体呈现。重复片段只能提示进一步检查。</p>'''
    (output/'index.html').write_text(page + ''.join(sections) + '</body></html>', encoding='utf-8', newline='\n')


def run(output):
    if output.exists():
        raise ValueError('Output exists; choose a new run directory so attempts are never overwritten')
    provider = Provider.from_env()
    records, _ = load_records()
    by_id = {r['id']: r for r in records}
    # Validate the full roster and conversion dependency before any model request.
    for rid in IDS:
        if by_id[rid]['status'] != 'pilot':
            raise ValueError('Source is not eligible for a pilot: ' + rid)
        simplified(by_id[rid]['reference_text'])
    output.mkdir(parents=True)
    manifest = {'date': datetime.now(timezone(timedelta(hours=8))).isoformat(),
                'purpose': 'public_classic_workflow_smoke_not_formal_benchmark',
                'maximum_calls': 3, 'automatic_retries': 0, 'maximum_output_tokens_per_call': 8192,
                'temperature': .4, 'skill_optimization_rounds': 0, 'system': SYSTEM,
                'presentation': ENGINE, 'formal_scores': None, 'attempts': []}
    save(output/'manifest.json', manifest)
    for number, rid in enumerate(IDS, 1):
        r = by_id[rid]
        bundle = generator_bundle(r)
        request = json.dumps(bundle, ensure_ascii=False)
        folder = output/f'sample-{number:02d}'
        folder.mkdir()
        save(folder/'generator-input.json', bundle)
        row = {'source_id': rid, 'generator_input': bundle,
               'source_record_sha256': hashlib.sha256((ROOT/r['record_path']).read_bytes()).hexdigest(),
               'status': 'request_started', 'artifact_path': None}
        manifest['attempts'].append(row)
        save(output/'manifest.json', manifest)
        print(json.dumps({'attempt': number, 'of': 3, 'status': 'request_started'}), flush=True)
        try:
            text, receipt = complete(provider, request, system=SYSTEM, max_tokens=8192, temperature=.4)
            artifact = folder/'generated.txt'
            artifact.write_text(text, encoding='utf-8', newline='\n')
            row.update(receipt=receipt, artifact_path=artifact.relative_to(output).as_posix(),
                       artifact_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
                       overlap_diagnostic=overlap(text, r['reference_text']),
                       status=('generated_pending_quality_review' if receipt['stop_reason'] in ('end_turn', 'stop')
                               else 'incomplete_or_unrecognized_stop'))
        except Invalid as error:
            row.update(status='failed', error=str(error))
        except Exception as error:
            # Avoid reflecting arbitrary provider or credential-bearing exception strings.
            row.update(status='failed', error='Unexpected ' + type(error).__name__)
        save(folder/'attempt.json', row)
        save(output/'manifest.json', manifest)
        report_page(manifest['attempts'], by_id, output)
        print(json.dumps({'attempt': number, 'status': row['status'],
                          'response_model': row.get('receipt', {}).get('response_model'),
                          'stop_reason': row.get('receipt', {}).get('stop_reason')}, ensure_ascii=False), flush=True)
    return {'attempts': len(manifest['attempts']),
            'generated': sum(r['status'] == 'generated_pending_quality_review' for r in manifest['attempts']),
            'formal_scores': None, 'reader': str(output/'index.html')}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.output.resolve()), ensure_ascii=False))
