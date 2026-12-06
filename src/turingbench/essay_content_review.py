"""Attach issue-specific human adjudications without changing frozen model results."""
from pathlib import Path
import re

from .io import Invalid, digest, fields, read

REVIEW_DIR = '03_curation/collections/essay-next-001/generated-content-reviews'
VERDICTS = {'confirmed_defect', 'reasonable_elaboration'}


def load_reviews(root: Path, plan: dict, rows: list[dict]) -> dict[str, list[dict]]:
    by_id = {r['source_id']: r for r in rows}
    attached = {rid: [] for rid in by_id}
    seen_reviews = set()
    seen_findings = set()
    for path in sorted((root / REVIEW_DIR).glob('*.json')):
        review = read(path)
        fields(review, {'schema', 'review_id', 'reviewer_alias', 'received_date', 'plan_sha256',
                        'review_method', 'scope', 'private_receipt_sha256', 'judgments'})
        if review['schema'] != 'essay-generated-content-review/1':
            raise Invalid('Unknown generated-content review schema')
        if review['review_method'] != 'unblinded_chat_adjudication' or review['scope'] != 'specific_findings_only':
            raise Invalid('Content finding review cannot claim blind or whole-work acceptance')
        for key in ('review_id', 'reviewer_alias', 'received_date'):
            if not isinstance(review[key], str) or not review[key].strip():
                raise Invalid('Missing human review identity or date')
        for key in ('plan_sha256', 'private_receipt_sha256'):
            if not isinstance(review[key], str) or not re.fullmatch(r'[0-9a-f]{64}', review[key]):
                raise Invalid('Invalid human review binding hash')
        if review['review_id'] in seen_reviews:
            raise Invalid('Duplicate human review ID')
        seen_reviews.add(review['review_id'])
        if review['plan_sha256'] != digest(plan):
            continue  # A review for another frozen run must not attach to this one.
        if not isinstance(review['judgments'], list) or not review['judgments']:
            raise Invalid('Human finding review is empty')
        for judgment in review['judgments']:
            fields(judgment, {'source_id', 'final_text_sha256', 'finding_index', 'finding_sha256',
                             'issue_summary', 'verdict', 'comment'})
            rid = judgment['source_id']
            if rid not in by_id:
                raise Invalid('Human review references a work outside its frozen run')
            row = by_id[rid]
            private = 'final_text' in row
            body_hash = digest(row['final_text']) if private else row['final_text_sha256']
            if judgment['final_text_sha256'] != body_hash:
                raise Invalid('Human review refers to a different generated draft')
            findings = row.get('quality', {}).get('prediction', {}).get('unsupported_details', [])
            n = len(findings) if private else row.get('unsupported_detail_count', 0)
            index = judgment['finding_index']
            if type(index) is not int or not 0 <= index < n:
                raise Invalid('Human review finding index is outside the model findings')
            if not isinstance(judgment['finding_sha256'], str) or not re.fullmatch(r'[0-9a-f]{64}', judgment['finding_sha256']):
                raise Invalid('Invalid finding binding hash')
            if private and digest(findings[index]) != judgment['finding_sha256']:
                raise Invalid('Human review refers to a different model finding')
            if judgment['verdict'] not in VERDICTS or any(not isinstance(judgment[k], str) or not judgment[k].strip()
                                                        for k in ('issue_summary', 'comment')):
                raise Invalid('Invalid human finding verdict or explanation')
            key = (review['reviewer_alias'], rid, index)
            if key in seen_findings:
                raise Invalid('Duplicate finding vote by the same reviewer')
            seen_findings.add(key)
            attached[rid].append({**judgment, 'review_id': review['review_id'],
                                 'reviewer_alias': review['reviewer_alias'], 'scope': review['scope']})
    return attached
