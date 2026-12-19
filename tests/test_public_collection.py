"""Protect provenance and generator/reference separation in the public corpus."""
import importlib.util
import json
from pathlib import Path
import shutil

import pytest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('public_collection',ROOT/'scripts/build_public_collection.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.fixture
def copied_collection(tmp_path):
    shutil.copytree(ROOT/'01_domains',tmp_path/'01_domains')
    col=module.COLLECTION
    shutil.copytree(ROOT/col,tmp_path/col)
    for path in module.read(ROOT/col/'record-index.json'):
        source=(ROOT/path).parent;target=(tmp_path/path).parent
        shutil.copytree(source,target,dirs_exist_ok=True)
    return tmp_path


def test_public_material_is_not_self_declared_formal_benchmark():
    records,coverage=module.load_records()
    assert len(coverage)==24
    assert all(r['formal_benchmark_eligible'] is False for r in records)
    assert all(r['quality_selection']['human_quality_validated'] is False for r in records)
    assert any(r['quality_selection']['tier']=='source_lead' for r in records)


def test_generator_export_omits_sources_references_and_meaningful_id():
    records,_=module.load_records()
    r=next(x for x in records if x['id']=='pub-chat-forgot-me')
    bundle=module.generator_bundle(r)
    encoded=json.dumps(bundle,ensure_ascii=False)
    assert set(bundle)=={'prompt','output_language','materials'}
    assert r['id'] not in encoded and r['source']['url'] not in encoded
    target=json.loads(r['reference_text'])[0]
    assert target['text'] not in encoded
    assert max(x['line'] for x in json.loads(bundle['materials'][0]['text']))<target['line']


def test_changed_reference_bytes_fail_validation(copied_collection):
    records,_=module.load_records(copied_collection)
    path=copied_collection/records[0]['reference']['files'][0]['path']
    path.write_text(path.read_text(encoding='utf-8')+' tampered',encoding='utf-8')
    with pytest.raises(ValueError,match='checksum'):
        module.load_records(copied_collection)


def test_future_chat_cutoff_is_rejected(copied_collection):
    records,_=module.load_records(copied_collection)
    r=next(x for x in records if x.get('reference',{}).get('target_lines'))
    path=copied_collection/r['record_path'];raw=module.read(path)
    raw['generator']['context_last_line']=min(raw['reference']['target_lines'])
    path.write_text(json.dumps(raw),encoding='utf-8')
    with pytest.raises(ValueError,match='Future chat'):
        module.load_records(copied_collection)


def test_outside_workspace_file_cannot_be_embedded(tmp_path):
    root=tmp_path/'root';root.mkdir();(tmp_path/'private.txt').write_text('private')
    with pytest.raises(ValueError,match='out-of-root'):
        module.local(root,'../private.txt')


def test_spreadsheet_formulas_are_neutralized():
    assert module.csv_cell('=HYPERLINK("https://example.com")').startswith("'")
    assert module.csv_cell('  @SUM(A1)')=="'  @SUM(A1)"
    assert module.csv_cell('普通原作')=='普通原作'
