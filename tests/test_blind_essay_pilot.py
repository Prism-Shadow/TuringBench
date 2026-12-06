"""Protect exploratory blind assignments and keep abstention/exposure out of success claims."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
import zipfile

import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
spec=importlib.util.spec_from_file_location('blind_essay_pilot',ROOT/'scripts/blind_essay_pilot.py')
pilot=importlib.util.module_from_spec(spec);spec.loader.exec_module(pilot)


@pytest.fixture(scope='module')
def built(tmp_path_factory):
    folder=tmp_path_factory.mktemp('blind-pilot');out=folder/'out';private=folder/'private'
    result=pilot.build(out,private)
    return out,private,json.loads((private/'key.json').read_text(encoding='utf-8')),result


def response(form,alias='synthetic-test-rater'):
    value=pilot.blank_response(form['payload'])
    value.update(reviewer_alias=alias,human_attestation=True,prior_exposure='no')
    mapping={r['pair_id']:r for r in form['mapping']}
    by_id={p['id']:p for p in form['payload']['pairs']}
    for row in value['rows']:
        slot=mapping[row['pair_id']]['ai_slot']
        row.update(quality_a=4,quality_b=4,comparable='yes',more_natural='tie',which_ai=slot,
                   confidence=.7,recognition='none',evidence_slot=slot,
                   evidence_quote=by_id[row['pair_id']]['slots'][slot][:16],
                   reason='自动化合成测试，不是实际人类评审。')
    return value


def test_reviewer_archives_do_not_contain_answers_or_metadata(built):
    out,private,key,result=built
    assert result['reviewer_packets']==3 and result['excluded_generations']==1
    for i,form in enumerate(key['forms'],1):
        payload=form['payload']
        assert set(payload)=={'schema','study_id','packet_id','purpose','pairs','payload_sha256'}
        for pair in payload['pairs']:
            assert set(pair)=={'id','prompt','slots'} and set(pair['slots'])=={'A','B'}
        page=(out/f'reviewer-{i}.html').read_text(encoding='utf-8')
        for forbidden in ('ai_slot','source_id','pub-essay-','deepseek','朱自清','许地山','record.json'):
            assert forbidden not in page
        with zipfile.ZipFile(out/f'reviewer-{i}.zip') as z:
            assert set(z.namelist())=={'review.html','credits.html'}
            assert z.read('review.html').decode('utf-8')==page
            assert '来源与版本' in z.read('credits.html').decode('utf-8')
    assert not (out/'key.json').exists()
    assert key['formal_benchmark_eligible'] is False
    assert key['excluded'][0]['id']=='pub-essay-fujino'


def test_first_two_versions_swap_positions_and_no_outputs_overwritten(built):
    out,private,key,_=built
    mappings=[{r['source_id']:r['ai_slot'] for r in f['mapping']} for f in key['forms']]
    assert all(mappings[0][rid]!=mappings[1][rid] for rid in mappings[0])
    with pytest.raises(ValueError,match='immutable'):
        pilot.build(out,private)


def test_private_mapping_cannot_be_nested_in_reviewer_output(tmp_path):
    with pytest.raises(ValueError,match='separate'):
        pilot.build(tmp_path/'out',tmp_path/'out/private')


def test_normalization_drops_titles_symmetrically_without_cutting_body():
    a,title=pilot.normalized('## 一個標題\n\n這是正文。\n\n\n第二段。')
    b,none=pilot.normalized('這是正文。\n\n\n第二段。')
    assert a==b=='这是正文。\n\n第二段。'
    assert title=='一个标题' and none is None


def test_abstentions_are_not_successful_deception(built):
    key=built[2];r=response(key['forms'][0])
    for row in r['rows']:
        row.update(which_ai='unsure',confidence=None,evidence_slot='',evidence_quote='')
    result=pilot.summarize(key,[r])
    assert result['counts']['abstentions']==2
    assert result['accuracy_among_eligible_decided'] is None
    assert result['formal_score'] is None


@pytest.mark.parametrize('change,excluded',[
    ({'recognition':'A'},'recognized_or_uncertain_original'),
    ({'comparable':'no'},'conditions_not_comparable'),
    ({'quality_a':2},'quality_below_basic_completion')])
def test_recognition_comparability_and_quality_are_separate_exclusions(built,change,excluded):
    key=built[2];r=response(key['forms'][0])
    for row in r['rows']:row.update(change)
    result=pilot.summarize(key,[r])
    assert result['counts'][excluded]==2
    assert result['accuracy_among_eligible_decided'] is None


def test_prior_exposure_excluded_but_keeps_quality_feedback(built):
    key=built[2];r=response(key['forms'][0]);r['prior_exposure']='yes'
    result=pilot.summarize(key,[r])
    assert result['counts']['prior_source_exposure']==2 and len(result['details'])==2
    assert result['accuracy_among_eligible_decided'] is None


@pytest.mark.parametrize('mutation',['duplicate_pair','stale','score_bool','invented_quote','blank'])
def test_invalid_responses_never_get_scored(built,mutation):
    form=built[2]['forms'][0];r=response(form)
    if mutation=='duplicate_pair':r['rows'][1]=deepcopy(r['rows'][0])
    elif mutation=='stale':r['payload_sha256']='0'*64
    elif mutation=='score_bool':r['rows'][0]['quality_a']=True
    elif mutation=='invented_quote':r['rows'][0]['evidence_quote']='完全不存在的虚构引文测试'
    else:r=pilot.blank_response(form['payload'])
    with pytest.raises(ValueError):pilot.validate_response(r,form['payload'])


def test_duplicate_rater_or_packet_rejected(built):
    key=built[2];a=response(key['forms'][0],'fixture-A');b=response(key['forms'][1],'FIXTURE-A')
    with pytest.raises(ValueError,match='Duplicate'):pilot.summarize(key,[a,b])
    with pytest.raises(ValueError,match='Duplicate'):pilot.summarize(key,[a,a])


def test_counts_materials_separately_from_judgments(built):
    key=built[2];responses=[response(f,f'fixture-{i}') for i,f in enumerate(key['forms'])]
    result=pilot.summarize(key,responses)
    assert result['counts']['all_judgments']==6
    assert result['unique_material_pairs']==result['author_groups']==2
    assert result['accuracy_among_eligible_decided']==1
    assert result['formal_score'] is None and result['independently_verified_raters']==0
