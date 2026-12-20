"""Validate public work/task cards and build their offline reader. No network/model calls."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
COLLECTION = Path('03_curation/collections/public-001')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def local(root: Path, value: str) -> Path:
    path = (root / value).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f'Missing or out-of-root file: {value}')
    return path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def http_url(value):
    parsed = urlsplit(value)
    if parsed.scheme not in ('http', 'https') or not parsed.netloc:
        raise ValueError(f'Not a public source URL: {value}')


def load_records(root=ROOT):
    collection = root / COLLECTION
    paths = read(collection / 'record-index.json')
    records, seen = [], set()
    domain_rows = list(csv.DictReader((root / '01_domains/domains.csv').open(encoding='utf-8-sig')))
    domains = {x['领域ID']: x['大类'] for x in domain_rows}
    for path in paths:
        r = read(local(root, path))
        if r['id'] in seen:
            raise ValueError('Duplicate record ID: ' + r['id'])
        seen.add(r['id'])
        if r['record_path'] != path or domains.get(r['domain']) != r['family']:
            raise ValueError('Record/domain path mismatch: ' + path)
        if r['schema_version'] != 'public-pair/1' or r['collection'] != 'public-001':
            raise ValueError('Unexpected schema/collection: ' + path)
        if r['status'] not in ('pilot', 'hold'):
            raise ValueError('Collection cannot self-promote to accepted: ' + r['id'])
        if r['review_state'] != 'ai_screened_pending_human' or r['formal_benchmark_eligible'] is not False:
            raise ValueError('No independent human acceptance is recorded for this collection')
        q = r['quality_selection']
        if q['tier'] not in ('quality_candidate', 'human_control', 'source_lead') or q['human_quality_validated'] is not False:
            raise ValueError('Invalid quality evidence: ' + r['id'])
        src = r['source']
        for field in ('title', 'author', 'publication_date', 'license', 'source_group', 'human_evidence', 'event_type'):
            if not src.get(field):
                raise ValueError('Missing source evidence ' + field)
        http_url(src['url']); http_url(src['license_url'])
        if len(src['sha256']) != 64 or any(c not in '0123456789abcdef' for c in src['sha256']):
            raise ValueError('Invalid source digest: ' + r['id'])
        if r['split'] != 'unassigned_public_pilot':
            raise ValueError('Public contaminated material must not be silently assigned to hidden test')
        g = r['generator']
        prompt = local(root, g['prompt_path']).read_text(encoding='utf-8')
        if len(prompt.strip()) < 40 or g['reference_access'] is not False:
            raise ValueError('Missing brief/reference isolation: ' + r['id'])
        if not r['rubric']['quality_gate'] or not r['selection']['limitations']:
            raise ValueError('Missing checks or limitations: ' + r['id'])
        refs = {x['path'] for x in r['reference']['files']}
        mats = {x['path'] for x in g['materials']}
        if refs & mats:
            raise ValueError('Human reference appears in generator materials')
        for f in r['reference']['files'] + g['materials']:
            if digest(local(root, f['path'])) != f['sha256']:
                raise ValueError('Asset checksum mismatch: ' + f['path'])
        if r['status'] == 'pilot' and not refs:
            raise ValueError('Pilot requires a concrete local reference: ' + r['id'])
        if r['reference'].get('target_lines'):
            if g['context_last_line'] >= min(r['reference']['target_lines']):
                raise ValueError('Future chat target leaked into context')
            context = read(local(root, g['materials'][0]['path']))
            if max(x['line'] for x in context) > g['context_last_line']:
                raise ValueError('Context cutoff does not match actual input')
        r['prompt_text'] = prompt
        r['input_previews'] = [{'name': Path(x['path']).name, 'text': local(root, x['path']).read_text(encoding='utf-8')}
                               for x in g['materials']]
        r['reference_text'] = '\n\n'.join(local(root, x['path']).read_text(encoding='utf-8')
                                          for x in r['reference']['files'] if x['kind'] == 'text')
        records.append(r)
    coverage = []
    for d in domain_rows:
        selected = [r for r in records if r['domain'] == d['领域ID']]
        coverage.append(dict(d, cards=len(selected), pilot=sum(x['status'] == 'pilot' for x in selected),
                             quality_candidates=sum(x['quality_selection']['tier'] == 'quality_candidate' for x in selected)))
    return records, coverage


def generator_bundle(r):
    """Export no reference, source URL, author, meaningful sample ID, or target turn."""
    return {'prompt': r['prompt_text'], 'output_language': r['output_language'],
            'materials': r['input_previews']}


def csv_cell(value):
    text = str(value)
    return "'" + text if text.lstrip().startswith(('=', '+', '-', '@')) else text


def build(root=ROOT):
    from chinese_text import ENGINE, display_card
    records, coverage = load_records(root)
    collection = root / COLLECTION
    stats = {'task_cards': len(records), 'quality_candidates': sum(r['quality_selection']['tier'] == 'quality_candidate' for r in records),
             'pilot_cards': sum(r['status'] == 'pilot' for r in records),
             'held_cards': sum(r['status'] == 'hold' for r in records),
             'domain_cards': sum(d['cards'] > 0 for d in coverage),
             'domains_with_quality_candidate': sum(d['quality_candidates'] > 0 for d in coverage),
             'domains_with_pilot': sum(d['pilot'] > 0 for d in coverage),
             'source_urls': len({r['source']['url'] for r in records}),
             'conservative_source_groups': len({r['source']['source_group'] for r in records}),
             'reference_languages': dict(Counter(r['reference_language'] for r in records)),
             'human_accepted': 0, 'formal_benchmark_tasks': 0}
    # Rendering does not rewrite source records, reference bytes, or generator assets.
    displayed = [display_card(r) for r in records]
    data = {'date': '2026-12-06', 'stats': stats, 'records': displayed, 'coverage': coverage,
            'presentation': dict(ENGINE, language='zh-Hans', source_files_unchanged=True),
            'screening': read(collection / 'screening-log.json')}
    encoded = json.dumps(data, ensure_ascii=False).replace('<', '\\u003c').replace('\u2028', '\\u2028').replace('\u2029', '\\u2029')
    template = (root / 'scripts/public_collection.template.html').read_text(encoding='utf-8')
    if template.count('__COLLECTION_JSON__') != 1:
        raise ValueError('Template requires exactly one embedded-data marker')
    (collection / 'index.html').write_text(template.replace('__COLLECTION_JSON__', encoded), encoding='utf-8')
    (collection / 'summary.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    headings = ['ID','大类','领域','题目','质量层级','试用状态','原作语言','作者','原作','日期','原作地址','定位','许可','来源组','为什么入选','限制','提示词','题目文件']
    with (collection/'catalog.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f);writer.writerow(headings)
        for r in displayed:
            s=r['source'];writer.writerow(map(csv_cell,[r['id'],r['family'],r['domain_name'],r['title'],r['quality_selection']['tier'],r['status'],r['reference_language'],s['author'],s['title'],s['publication_date'],s['url'],r['reference']['locator'],s['license'],s['source_group'],r['selection']['reason'],' / '.join(r['selection']['limitations']),r['prompt_text'],r['record_path']]))
    return stats


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true',help='Validate only; do not rebuild files')
    args=parser.parse_args()
    if args.check:
        records, coverage=load_records();print(json.dumps({'valid':True,'cards':len(records),'domains':sum(bool(x['cards']) for x in coverage)},ensure_ascii=False))
    else:
        print(json.dumps(build(),ensure_ascii=False))
