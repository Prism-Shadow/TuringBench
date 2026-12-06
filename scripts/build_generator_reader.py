"""Build offline generator results: private prose reader or public metadata dashboard."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from turingbench.essay_data import load
from turingbench.essay_content_review import load_reviews
from turingbench.essay_discriminator import frozen
from turingbench.essay_generator import report
from turingbench.io import Invalid, digest, read


def phase(plan):
    label = '验证' if plan['split'] == 'validation' else '训练'
    version = 'v2' if plan.get('protocol_revision', '').endswith('_v2') else 'v1'
    return f"{label} {version} · {len(plan['samples'])} 篇"


def build(runs, output, private):
    output = output.resolve()
    if private and not any(output.is_relative_to(ROOT / name) for name in ('private', 'outputs')):
        raise Invalid('Full-text reader must stay in private/ or outputs/')
    if output.exists() and private:
        raise Invalid('Private reader exists; choose a new path')
    sources = {r['id']: r['source'] for r in load(ROOT)}
    payload = {'private': private, 'runs': []}
    for folder in runs:
        plan = frozen(folder / 'plan.json')
        if private:
            summary = report(folder)
            finish = frozen(folder / 'finished.json')
            if finish['report_sha256'] != digest(summary) or finish['plan_sha256'] != digest(plan):
                raise Invalid('Unfinished or changed run')
            refs = frozen(folder / 'references.json', plan['references_sha256'])
            items = [frozen(folder / 'results' / (s['source_id'] + '.json')) for s in plan['samples']]
        else:
            summary = read(folder / 'report.json')
            audit = read(folder / 'audit.json')
            if not audit['verified'] or audit['plan_sha256'] != digest(plan):
                raise Invalid('Public export audit differs from plan')
            items = read(folder / 'artifacts.json')['items']
        human_reviews = load_reviews(ROOT, plan, items)
        run = {'label': phase(plan), 'split': plan['split'], 'summary': summary, 'items': [],
               'author_groups': len({s['source_group'] for s in plan['samples']})}
        for sample, row in zip(plan['samples'], items, strict=True):
            rid = sample['source_id']
            if row['source_id'] != rid:
                raise Invalid('Reader roster differs from plan')
            source = sources[rid]
            item = {k: row[k] for k in ('source_id', 'initial', 'final', 'call_count', 'edits', 'quality_proxy_qualified')}
            item.update(title=source['title'], author=source['author'], url=source['url'],
                        length=sample['conditions']['length'])
            item['human_findings'] = human_reviews[rid]
            finding_count = (len(row['quality'].get('prediction', {}).get('unsupported_details', []))
                             if private else (row.get('unsupported_detail_count') or 0))
            item['human_pending_findings'] = finding_count - len({j['finding_index'] for j in human_reviews[rid]})
            if private:
                item.update(conditions=sample['conditions'], reference=refs[rid]['text'],
                            initial_text=row['initial_text'], final_text=row['final_text'], quality=row['quality'])
                item['quality_status'] = row['quality']['status']
                if row['quality']['status'] == 'failed':
                    attempt = frozen(folder / 'traces' / rid / f"call-{row['call_count']:02d}.json")
                    item['quality_raw'] = attempt.get('raw')
            else:
                for key in ('quality_status', 'quality_error', 'quality_dimensions', 'material_statuses', 'unsupported_detail_count'):
                    item[key] = row.get(key)
            run['items'].append(item)
        payload['runs'].append(run)
    encoded = json.dumps(payload, ensure_ascii=False).replace('<', '\\u003c').replace('&', '\\u0026')
    page = (ROOT / 'scripts/generator-reader.template.html').read_text(encoding='utf-8')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page.replace('__GENERATOR_DATA__', encoded), encoding='utf-8')
    return {'output': str(output), 'runs': len(runs), 'private': private,
            'distinct_works': len({i['source_id'] for r in payload['runs'] for i in r['items']})}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', nargs='+', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--public', action='store_true', help='Read only exported metadata, never private bodies')
    args = parser.parse_args()
    try:
        print(json.dumps(build(args.runs, args.output, not args.public), ensure_ascii=False))
    except Invalid as exc:
        parser.exit(1, str(exc) + '\n')
