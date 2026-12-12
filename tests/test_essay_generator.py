import copy
import hashlib
import json
from pathlib import Path

import pytest

from turingbench import essay_generator as g
from turingbench.essay_discriminator import frozen
from turingbench.io import Invalid,digest,write
from turingbench.model_api import Provider


FIRST='早晨的院子还很安静，雨水从檐口落下来。'+'甲'*100+'。'
SECOND='门口那把木椅已经晾了一个晚上。'+'乙'*100+'。'
THIRD='他把书放回桌上，屋里的灯还没有熄。'+'丙'*100+'。'
DRAFT='\n\n'.join([FIRST,SECOND,THIRD])
QUOTE='早晨的院子还很安静'


def quality():
    return {'era':{'status':'pass','reason':'合成测试，时代一致。'},
            'perspective':{'status':'pass','reason':'合成测试，视角一致。'},
            'coherence':{'status':'pass','reason':'合成测试，衔接合理。'},
            'materials':[{'index':0,'status':'covered','quotes':[QUOTE],'reason':'测试用素材已体现。'}],
            'unsupported_details':[]}


def fixture(monkeypatch,tmp_path,split='train',ready=True):
    provider=Provider('anthropic','https://api.deepseek.com/anthropic','TEST_TOKEN','fixture-model')
    monkeypatch.setattr(g.Provider,'from_env',lambda:provider)
    write(tmp_path/'record.json',{'fixture':True})
    reference='HUMAN_REFERENCE_SENTINEL_NEVER_GIVE_TO_GENERATOR'
    records=[{'id':'fixture','source':{'source_group':'author-fixture'},'split':split,
              'generation_ready':ready,'era_cohort':'fixture','record_path':'record.json',
              'reference_text':reference,'presentation_sha256':hashlib.sha256(reference.encode()).hexdigest()}]
    monkeypatch.setattr(g,'load',lambda *a,**k:records)
    conditions={'instruction':'合成测试输入','materials':['雨后院子的观察'],
                'length':{'minimum':g.count(DRAFT)+70,'maximum':g.count(DRAFT)+130}}
    monkeypatch.setattr(g,'generator_input',lambda r:conditions)
    return conditions


def test_local_replacement_preserves_outside_and_uses_identical_counting():
    conditions={'length':{'minimum':g.count(DRAFT)+70,'maximum':g.count(DRAFT)+130}}
    edit=g.select_edit(DRAFT,conditions,1)
    assert edit['stop_paragraph_exclusive']-edit['start_paragraph']<3
    replacement='丁'*edit['replacement_target']+'。'
    result=g.replace_span(DRAFT,edit,replacement)
    assert result.startswith(FIRST+'\n\n')
    assert g.objective(result,conditions,True)['passed']
    assert g.count(replacement)+edit['outside_count']==g.count(result)
    assert not g.objective(result,conditions,False)['passed']
    compressed=g.select_edit(result,{'length':{'minimum':100,'maximum':160}},1)
    assert compressed['replacement_minimum']>0
    assert compressed['replacement_maximum']>=compressed['replacement_target']


@pytest.mark.parametrize('split,ready',[('test',True),('train',False)])
def test_test_and_held_sources_are_rejected_before_call(monkeypatch,tmp_path,split,ready):
    fixture(monkeypatch,tmp_path,split,ready)
    with pytest.raises(Invalid,match='Held or test'):
        g.prepare(tmp_path,tmp_path,tmp_path/'outputs/run','train',['fixture'])
    with pytest.raises(Invalid,match='private/ or outputs/'):
        g.prepare(tmp_path,tmp_path,tmp_path/'public-run','train',['fixture'])


def test_bounded_edit_run_has_no_reference_or_judge_leak(monkeypatch,tmp_path):
    fixture(monkeypatch,tmp_path)
    folder=tmp_path/'outputs/run';g.prepare(tmp_path,tmp_path,folder,'train')
    calls=[]
    def complete(provider,prompt,**kwargs):
        assert 'HUMAN_REFERENCE_SENTINEL' not in prompt
        assert not any(x in prompt for x in ['source_id','source_group','p_ai','D_test','reference_text'])
        payload=json.JSONDecoder().raw_decode(prompt)[0];calls.append(payload)
        if 'edit' in payload:raw='丁'*payload['edit']['replacement_target']+'。'
        elif 'article' in payload:raw=json.dumps(quality(),ensure_ascii=False)
        else:raw=DRAFT
        return raw,{'stop_reason':'end_turn','requested_model':provider.model,
                    'prompt_sha256':digest({'system':kwargs['system'],'prompt':prompt}),
                    'temperature':kwargs['temperature'],'max_tokens':kwargs['max_tokens']}
    monkeypatch.setattr(g,'complete',complete)
    report=g.run(folder)
    assert len(calls)==3
    assert report['initial_objective_pass']==0 and report['final_objective_pass']==1
    assert report['quality_proxy_qualified']==1 and not report['rsi_improvement_claim']
    assert frozen(folder/'results/fixture.json')['edits'][0]['accepted']
    import runpy
    audit=runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/verify_essay_generator.py'))['verify']
    assert audit(folder,tmp_path)['actual_calls']==3
    original=json.loads((folder/'results/fixture.json').read_text(encoding='utf-8'))
    tampered=copy.deepcopy(original);tampered['data']['final_text']+='私自填补';tampered['sha256']=digest(tampered['data'])
    write(folder/'results/fixture.json',tampered)
    with pytest.raises(Invalid,match='replayed trace'):audit(folder,tmp_path)
    write(folder/'results/fixture.json',original)
    with pytest.raises(Invalid,match='already started'):g.run(folder)


def test_unchanged_edits_stop_at_budget_and_never_get_quality_credit(monkeypatch,tmp_path):
    fixture(monkeypatch,tmp_path)
    folder=tmp_path/'outputs/run';g.prepare(tmp_path,tmp_path,folder,'train')
    calls=[]
    def complete(provider,prompt,**kwargs):
        payload=json.JSONDecoder().raw_decode(prompt)[0];calls.append(payload)
        assert 'article' not in payload
        if 'edit' in payload:
            raw=payload['text_to_replace']
        else:raw=DRAFT
        return raw,{'stop_reason':'end_turn'}
    monkeypatch.setattr(g,'complete',complete)
    report=g.run(folder)
    assert len(calls)==4 and report['final_objective_pass']==0
    row=frozen(folder/'results/fixture.json')
    assert row['initial_text']==row['final_text'] and all(not e['accepted'] for e in row['edits'])
    assert row['quality']['status']=='skipped_objective_failure'


def test_failed_initial_call_is_retained_without_retry(monkeypatch,tmp_path):
    fixture(monkeypatch,tmp_path)
    folder=tmp_path/'outputs/run';g.prepare(tmp_path,tmp_path,folder,'train')
    calls=[]
    def fail(*args,**kwargs):calls.append(1);raise Invalid('Synthetic transport failure')
    monkeypatch.setattr(g,'complete',fail)
    report=g.run(folder)
    assert len(calls)==1 and report['final_objective_pass']==0
    assert frozen(folder/'results/fixture.json')['final_text'] is None


def test_content_check_requires_verbatim_unique_evidence_and_no_numeric_source_score():
    result=g.quality_prediction(json.dumps(quality(),ensure_ascii=False),DRAFT,1)
    assert result['proxy_pass'] and 'p_ai' not in result
    q=copy.deepcopy(quality());q['materials'][0]['quotes']=['原文里并不存在的拼接证据']
    with pytest.raises(Invalid,match='verbatim'):g.quality_prediction(json.dumps(q),DRAFT,1)
    q=copy.deepcopy(quality());q['materials'][0]['status']='partial'
    assert not g.quality_prediction(json.dumps(q),DRAFT,1)['proxy_pass']
    q=copy.deepcopy(quality());q['materials'][0]['index']=True
    with pytest.raises(Invalid,match='index'):g.quality_prediction(json.dumps(q),DRAFT,1)


def test_repeated_quality_quote_has_all_real_positions_instead_of_guessed_location():
    text=DRAFT+'\n\n'+QUOTE+'，这是合成的重复引用测试。'
    result=g.quality_prediction(json.dumps(quality()),text,1)
    positions=result['materials'][0]['evidence'][0]['occurrences']
    assert len(positions)==2
    assert all(text[p['start']:p['end']]==QUOTE for p in positions)


def test_editor_gets_literal_selected_span_and_separate_unchanged_context():
    conditions={'length':{'minimum':g.count(DRAFT)-70,'maximum':g.count(DRAFT)-20}}
    edit=g.select_edit(DRAFT,conditions,1)
    payload=json.JSONDecoder().raw_decode(g.edit_prompt(conditions,DRAFT,edit))[0]
    pieces=DRAFT.split('\n\n')
    assert payload['text_to_replace']=='\n\n'.join(pieces[edit['start_paragraph']:edit['stop_paragraph_exclusive']])
    assert payload['operation']=='压缩'
    assert 'own_draft_paragraphs' not in payload
