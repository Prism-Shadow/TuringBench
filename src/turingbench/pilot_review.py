"""Validate a filled pilot XLSX/JSONL and export review records for inspection.

This never writes the canonical review ledger or asserts a reviewer's identity.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
from pathlib import Path, PurePosixPath
import json
import math
import posixpath
import xml.etree.ElementTree as ET
import zipfile

from .io import Invalid, digest, loads, read, sha256, write
from .pipeline import REVIEW_DIMENSIONS, question_hash, review_validate

MAIN = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
REL = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}'
PACKAGE_REL = '{http://schemas.openxmlformats.org/package/2006/relationships}'
PILOT_REL = Path('03_curation/pilots/pilot-001')
DECISIONS = {'接受': 'accept', '修订': 'revise', '淘汰': 'reject'}
HELDOUT_HASH_FORMAT = 'relative-path-nul-plus-lf-normalized-file-bytes-v1'


def heldout_digest(root: Path) -> str:
    """Hash tracked text as Git stores it, independent of checkout newlines.

    .gitattributes declares text with LF. Preserve all content and spacing;
    normalize only CRLF, without rewriting any validation/test files.
    """
    result = hashlib.sha256()
    for path in sorted((root / '02_questions').glob('*/*/questions/*.json')):
        if read(path)['split'] in {'val', 'test'}:
            content = path.read_bytes().replace(b'\r\n', b'\n')
            result.update(path.relative_to(root).as_posix().encode() + b'\0' + content)
    return result.hexdigest()


def read_xlsx(path: Path) -> dict:
    """Read typed cells, never execute formulas or external workbook links."""
    with zipfile.ZipFile(path) as archive:
        if sum(i.file_size for i in archive.infolist()) > 50_000_000:
            raise Invalid('Review workbook is too large')
        strings = []
        if 'xl/sharedStrings.xml' in archive.namelist():
            for item in ET.fromstring(archive.read('xl/sharedStrings.xml')).findall(MAIN + 'si'):
                strings.append(''.join(n.text or '' for n in item.iter(MAIN + 't')))
        rels = {r.attrib['Id']: r.attrib['Target'] for r in ET.fromstring(archive.read('xl/_rels/workbook.xml.rels')).findall(PACKAGE_REL + 'Relationship') if r.attrib.get('TargetMode') != 'External'}
        result = {}
        for sheet in ET.fromstring(archive.read('xl/workbook.xml')).find(MAIN + 'sheets'):
            target = rels[sheet.attrib[REL + 'id']]
            part = target.lstrip('/') if target.startswith('/') else posixpath.normpath('xl/' + target)
            if not PurePosixPath(part).is_relative_to('xl'):
                raise Invalid('Unexpected worksheet target')
            cells, formulas = {}, set()
            for cell in ET.fromstring(archive.read(part)).iter(MAIN + 'c'):
                address = cell.attrib['r']
                if cell.find(MAIN + 'f') is not None:
                    formulas.add(address)
                value = cell.findtext(MAIN + 'v')
                kind = cell.attrib.get('t', 'n')
                if kind == 'inlineStr':
                    value = ''.join(t.text or '' for t in cell.iter(MAIN + 't'))
                elif value is not None and kind == 's':
                    value = strings[int(value)]
                elif value is not None and kind == 'b':
                    value = bool(int(value))
                elif value is not None and kind == 'n':
                    number = float(value)
                    value = int(number) if math.isfinite(number) and number.is_integer() else number
                cells[address] = value
            result[sheet.attrib['name']] = {'cells': cells, 'formulas': formulas}
        return result


def empty(value) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def records_from_workbook(book: dict, materials: dict) -> list[dict]:
    for name in ('审核', '问题定位', '题目材料'):
        if name not in book:
            raise Invalid(f'Missing sheet: {name}')

    def literal(name, address):
        if address in book[name]['formulas']:
            raise Invalid(f'Review inputs must be literal values: {name}!{address}')
        return book[name]['cells'].get(address)

    reviewer = literal('审核', 'C5')
    timestamp = literal('审核', 'J5')
    if empty(reviewer) or empty(timestamp) or literal('审核', 'C6') != '已独立完成':
        raise Invalid('Fill reviewer ID, timezone-aware completion time and independent-review confirmation')
    # Bind what the reviewer saw to the version being reviewed, even after sort.
    seen_materials = set()
    for row in range(9, 39):
        qid = literal('题目材料', f'B{row}')
        if qid not in materials or qid in seen_materials:
            raise Invalid('Material sheet has missing, unknown or duplicated IDs')
        seen_materials.add(qid)
        m = materials[qid]
        if (literal('题目材料', f'C{row}') != m['title'] or
            literal('题目材料', f'D{row}') != m['question']['prompt'] or
            literal('题目材料', f'E{row}') != m['source_group'] or
            literal('题目材料', f'F{row}') != m['question_sha256']):
            raise Invalid(f'Material sheet changed or is stale: {qid}')
    if seen_materials != set(materials):
        raise Invalid('Material sheet does not contain the full packet')

    issues = defaultdict(list)
    issue_rows = sorted({int(address.lstrip('ABCDEFGHIJKLMNOPQRSTUVWXYZ')) for address in book['问题定位']['cells'] if address.startswith(('B', 'C', 'D', 'E'))} - set(range(1, 9)))
    for row in issue_rows:
        qid, field, quote, reason = [literal('问题定位', f'{col}{row}') for col in 'BCDE']
        if all(empty(x) for x in (field, quote, reason)):
            continue
        if qid not in materials or any(empty(x) for x in (field, quote, reason)):
            raise Invalid(f'Incomplete or unknown issue row: {row}')
        issues[qid].append({'field': field, 'quote': quote, 'reason': reason})

    records, seen = [], set()
    for row in range(9, 39):
        qid = literal('审核', f'B{row}')
        if qid not in materials or qid in seen or literal('审核', f'C{row}') != materials[qid]['title']:
            raise Invalid('Review rows must preserve unique IDs and matching titles')
        seen.add(qid)
        scores = [literal('审核', f'{col}{row}') for col in 'DEFGH']
        decision, rationale = literal('审核', f'I{row}'), literal('审核', f'J{row}')
        if all(empty(v) for v in [*scores, decision, rationale]) and qid not in issues:
            continue
        if decision not in DECISIONS:
            raise Invalid(f'Missing or invalid decision: {qid}')
        records.append({'question_id': qid, 'question_sha256': materials[qid]['question_sha256'],
                        'reviewer_id': reviewer, 'reviewer_kind': 'human', 'reviewer_version': 'pilot-001-r1',
                        'created_at': timestamp, 'decision': DECISIONS[decision],
                        'ratings': dict(zip(REVIEW_DIMENSIONS, scores)),
                        'issues': issues[qid], 'rationale': rationale})
    return records


def prepare_records(root: Path, input_path: Path, *, independent_confirmed: bool = False) -> list[dict]:
    packet = read(root / PILOT_REL / 'reviewer-data.json')
    manifest = read(root / PILOT_REL / 'manifest.json')
    if packet['manifest'] != manifest:
        raise Invalid('Reviewer packet and manifest differ')
    materials = {m['id']: m for m in packet['materials']}
    if len(materials) != 30 or len(materials) != len(packet['materials']):
        raise Invalid('Pilot requires 30 unique materials')
    if len(manifest['entries']) != 30 or {e['id'] for e in manifest['entries']} != set(materials):
        raise Invalid('Pilot manifest must identify exactly the material set')
    for entry in manifest['entries']:
        m = materials.get(entry['id'])
        q = read(root / entry['source_path'])
        rubric = read(root / PILOT_REL / entry['family'] / entry['domain_id'] / 'rubric.json')
        if (m is None or m['question'] != q or entry['question_sha256'] != question_hash(q)
            or q['content_sha256'] != entry['question_sha256']
            or digest(rubric) != entry['rubric_sha256']
            or packet['rubrics'][entry['domain_id']] != rubric):
            raise Invalid(f'Question or rubric revision changed; rebuild/review first: {entry["id"]}')
    if input_path.suffix.lower() == '.xlsx':
        records = records_from_workbook(read_xlsx(input_path), materials)
    elif input_path.suffix.lower() == '.jsonl':
        if not independent_confirmed:
            raise Invalid('JSONL imports require --independent-confirmed after actual independent review')
        records = [loads(line) for line in input_path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
        if any(not isinstance(r, dict) for r in records):
            raise Invalid('Every JSONL review must be an object')
        records = [r for r in records if not (empty(r.get('decision')) and empty(r.get('reviewer_id')) and
                   empty(r.get('created_at')) and empty(r.get('rationale')) and not r.get('issues') and
                   all(empty(v) for v in r.get('ratings', {}).values()))]
    else:
        raise Invalid('Expected a filled .xlsx or .jsonl form')
    if not records:
        raise Invalid('No completed human review rows; blank templates are not evidence')
    seen = set()
    identities = set()
    for review in records:
        qid = review.get('question_id')
        if not isinstance(qid, str) or qid not in materials or qid in seen or review.get('reviewer_kind') != 'human':
            raise Invalid('Only one human review per selected question is allowed per input')
        seen.add(qid)
        review_validate(review, materials[qid]['question'])
        identities.add(review['reviewer_id'])
    if len(identities) != 1:
        raise Invalid('Each independent form must contain exactly one reviewer identity')
    return records


def export_reviews(root: Path, input_path: Path, output: Path, *, independent_confirmed: bool = False) -> dict:
    records = prepare_records(root, input_path, independent_confirmed=independent_confirmed)
    if output.resolve().is_relative_to((root / '03_curation').resolve()):
        raise Invalid('Export outside 03_curation; canonical reviews require record-review')
    if output.exists():
        raise Invalid('Output must be a new directory; previous reviews are never overwritten')
    output.mkdir(parents=True)
    for record in records:
        write(output / f'{record["question_id"]}-review.json', record)
    result = {'pilot_id': 'pilot-001', 'reviews_exported': len(records),
              'input_sha256': sha256(input_path), 'manifest_sha256': digest(read(root / PILOT_REL / 'manifest.json')),
              'reviewer_id': records[0]['reviewer_id'], 'canonical_ledger_updated': False,
              'identity_verified': False, 'independence_verified': False,
              'note': '表单声明须由协调者核实。导出不代表正式接受；用 record-review 逐条入账。'}
    write(output / 'import-receipt.json', result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--independent-confirmed', action='store_true')
    args = parser.parse_args(argv)
    try:
        result = export_reviews(args.root.resolve(), args.input, args.output, independent_confirmed=args.independent_confirmed)
    except (Invalid, ValueError, KeyError, OSError, zipfile.BadZipFile, ET.ParseError) as exc:
        parser.exit(1, f'Review import rejected: {exc}\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
