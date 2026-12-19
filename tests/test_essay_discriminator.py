import copy
import json
from pathlib import Path
import pytest
from turingbench.io import Invalid, digest, write
from turingbench.essay_data import count,bounds,present,generator_input,load,checked_url
from turingbench import essay_discriminator as d

ARTICLE='风从门口吹进来，桌上的旧书翻过一页。\n\n他没有说话，把碗挪到窗边。'

def response(p=.8,quality=.8,recognized=False):
    return {'p_ai':p,'quality':quality,'recognized':recognized,'evidence':[{'quote':'桌上的旧书翻过一页','reason':'具体动作与前后环境相接，单独不构成来源结论。'}],'quality_reason':'素材和时代一致。'}

def row(label,p,group='g1',split='test',**kwargs):
    return dict(label=label,source_group=group,split=split,era_cohort='contemporary',length_ok=True,generation_complete=True,prediction=d.prediction(json.dumps(response(p),ensure_ascii=False),ARTICLE,d.POLICY),**kwargs)

def test_quote_validation_and_offsets():
    p=d.prediction(json.dumps(response()),ARTICLE,d.POLICY)
    e=p['evidence'][0]
    assert ARTICLE[e['start']:e['end']]==e['quote']
    bad=response();bad['evidence'][0]['quote']='这是一段原文中不存在的捏造句子'
    with pytest.raises(Invalid,match='quote'):d.prediction(json.dumps(bad),ARTICLE,d.POLICY)
    with pytest.raises(Invalid,match='Ambiguous'):d.prediction(json.dumps(response()),ARTICLE*2,d.POLICY)

@pytest.mark.parametrize('value',[True,-.1,1.1,float('nan')])
def test_probability_is_finite_not_boolean(value):
    with pytest.raises(Invalid):d.prediction(json.dumps(response(value)),ARTICLE,d.POLICY)

def test_all_abstain_not_fooling_and_all_fail_not_random_accuracy():
    rows=[row('human',.5),row('ai',.5)]
    m=d.metrics(rows)
    assert m['ai_fooling_rate_all_planned']==0
    assert m['decided_accuracy'] is None and m['forced_balanced_accuracy']==.5
    assert not d.summarize(rows)['calibrated']
    failed=[{k:v for k,v in r.items() if k!='prediction'} for r in rows]
    assert d.metrics(failed)['forced_balanced_accuracy'] is None
    assert d.metrics(failed)['planned']==2

def test_fooling_quality_false_positives_and_recognition_denominators():
    rows=[row('human',.9),row('ai',.1),row('human',.1,'g2'),row('ai',.9,'g2')]
    m=d.metrics(rows)
    assert m['ai_fooling_rate_all_planned']==.5 and m['human_fpr_all_planned']==.5
    assert m['forced_balanced_accuracy']==.5
    assert d.cluster_ci(rows) is not None
    rows[1]['length_ok']=False
    assert d.metrics(rows)['quality_proxy_valid_fooling_rate_all_planned']==0
    rows[0]['prediction']['recognized']=True; rows[0]['prediction']['decision']='recognized'
    assert d.metrics(rows)['planned_human']==2
    assert d.metrics(rows)['forced_denominators']['human']==1
    assert d.cluster_ci(rows) is None  # Too many resamples lack a usable human class.
    assert d.cluster_ci(rows[:2]) is None

def test_freeze_refuses_overwrite_and_changed_body(tmp_path):
    p=tmp_path/'frozen.json';e=d.immutable(p,{'role':'D_test','system':'fixed'})
    assert d.frozen(p,e['sha256'])['system']=='fixed'
    with pytest.raises(FileExistsError):d.immutable(p,{'system':'other'})
    e['data']['system']='tampered';write(p,e)
    with pytest.raises(Invalid,match='hash mismatch'):d.frozen(p)

def test_real_corpus_has_anonymous_complete_materials_and_group_disjointness():
    root=Path(__file__).resolve().parents[1]
    records=load(root)
    assert len(records)==20
    groups={}
    for r in records:
        assert groups.setdefault(r['source']['source_group'],r['split'])==r['split']
        bundle=generator_input(r)
        assert set(bundle)=={'instruction','narrative_period','recollection_period','point_of_view','materials','length','material_scope'}
        assert r['source']['author'] not in str(bundle)
        assert all(isinstance(s,str) and s for s in bundle['materials'])
    changed=copy.deepcopy(records[0]);changed['brief']['materials'][0]=changed['source']['url']
    with pytest.raises(Invalid,match='leaks'):generator_input(changed)

def test_length_and_network_boundary():
    assert count('甲，乙\nA 1')==4
    assert bounds('甲'*101)['minimum']==91 and bounds('甲'*101)['maximum']==111
    assert present('舊書\r\n\r\n桌子')=='旧书\n\n桌子'
    for url in ['file:///etc/passwd','https://127.0.0.1/x','https://www.chinawriter.com.cn@evil.test/x']:
        with pytest.raises(Invalid):checked_url(url)

def test_replay_rejects_duplicate_or_modified_predictions_and_feedback_is_train_only(tmp_path):
    cfg={'policy':d.POLICY};c1=d.immutable(tmp_path/'D_train.json',cfg)['sha256'];c2=d.immutable(tmp_path/'D_test.json',cfg)['sha256']
    plan={'configs':{'D_train':c1,'D_test':c2}}
    d.immutable(tmp_path/'plan.json',plan)
    roster=[];attempts=[]
    for split in ['train','validation','test']:
        r={'blind_id':split,'label':'ai','split':split,'source_group':split,'era_cohort':'contemporary','brief':{'task':'test fixture'},'text':ARTICLE,'length_ok':True,'generation_complete':True}
        roster.append(r);role='D_test' if split=='test' else 'D_train'
        raw=json.dumps(response());attempts.append({'blind_id':split,'role':role,'config_sha256':c2 if role=='D_test' else c1,'input_sha256':digest({'conditions':r['brief'],'article':ARTICLE}),'raw':raw,'prediction':d.prediction(raw,ARTICLE,d.POLICY)})
    d.immutable(tmp_path/'key.json',{'plan_sha256':digest(plan),'roster':roster});write(tmp_path/'predictions.json',attempts)
    result=d.training_feedback(tmp_path,tmp_path/'feedback.json');assert result['training_items']==1
    attempts[0]['prediction']['p_ai']=.1;write(tmp_path/'predictions.json',attempts)
    with pytest.raises(Invalid,match='modified'):d.evaluated_rows(tmp_path)
    write(tmp_path/'predictions.json',[attempts[1],attempts[1]])
    with pytest.raises(Invalid,match='Duplicate'):d.evaluated_rows(tmp_path)

def test_deepseek_thinking_setting_is_explicit_and_not_sent_elsewhere(monkeypatch):
    from turingbench.model_api import Provider,complete
    monkeypatch.setenv('TEST_TOKEN','fixture-secret-never-publish')
    with pytest.raises(Invalid,match='verified only'):complete(Provider('anthropic','https://other.example','TEST_TOKEN','fixture'), 'x',system='s',thinking='disabled')

def test_bounded_run_preserves_generation_failure_no_label_leak_or_retry(tmp_path,monkeypatch):
    from turingbench.model_api import Provider
    provider=Provider('anthropic','https://api.deepseek.com/anthropic','FIXTURE_TOKEN','fixture-only')
    monkeypatch.setattr(d.Provider,'from_env',lambda:provider)
    records=[]
    for i,split in enumerate(['train','validation','test']):
        rec=tmp_path/f'record{i}.json';write(rec,{'test_fixture':True})
        records.append({'id':f'task{i}','source':{'source_group':f'g{i}'},'split':split,'era_cohort':'contemporary','record_path':rec.name,'reference_text':ARTICLE,'presentation_sha256':digest(ARTICLE),'generation_ready':True})
    monkeypatch.setattr(d,'load',lambda *a,**k:records)
    monkeypatch.setattr(d,'generator_input',lambda r:{'instruction':'synthetic fixture','length':{'minimum':1,'maximum':200},'materials':['fixture']})
    folder=tmp_path/'run';d.prepare(tmp_path,tmp_path,folder,['task0','task1','task2'])
    calls=[]
    def fake(provider,prompt,**kwargs):
        payload=json.JSONDecoder().raw_decode(prompt)[0];calls.append(payload)
        assert not any(s in payload for s in ['label','source_group','blind_id','source_id','split'])
        if len(calls)==2:raise Invalid('Fixture generation failed')
        if 'article' in payload:
            assert set(payload)=={'article','conditions'}
            return json.dumps(response()),{'stop_reason':'end_turn','response_model':'synthetic-only'}
        return ARTICLE,{'stop_reason':'end_turn','response_model':'synthetic-only'}
    monkeypatch.setattr(d,'complete',fake)
    result=d.run(folder)
    assert len(calls)==7  # 3 generation attempts + 4 judgments; failed pair retained, neither side judged.
    assert result['splits']['validation']['planned']==2
    assert result['splits']['validation']['prediction_failures']==2
    assert result['splits']['validation']['ai_fooling_rate_all_planned']==0
    assert not result['calibrated']
    with pytest.raises(Invalid,match='already started'):d.run(folder)

def test_human_review_intake_does_not_promote_or_invent_identity(tmp_path,monkeypatch):
    from turingbench import essay_review_intake as intake
    records=[{'id':'fixture','generator_input_sha256':'a','presentation_sha256':'b','reference_text':ARTICLE}]
    monkeypatch.setattr(intake,'load',lambda *a,**k:records)
    form=tmp_path/'form.json';intake.template(tmp_path,form,'real-alias-needed')
    with pytest.raises(Invalid,match='Quality'):intake.intake(tmp_path,tmp_path,form,tmp_path/'incomplete.json')
    v=json.loads(form.read_text(encoding='utf-8'));item=v['items'][0]
    item.update(quality=4,recognized_before_reading=False,era_comparable=True,length_comparable=True,materials_sufficient=True,source_verified=True,quote='桌上的旧书翻过一页',reason='合成测试记录，仅验证导入协议，绝非真实人的评价。',decision='keep')
    write(form,v);result=intake.intake(tmp_path,tmp_path,form,tmp_path/'valid.json')
    assert result['passes_this_review']==1 and result['human_accepted']==0
    assert not result['identity_and_independence_verified']


def test_scoped_chat_feedback_preserves_categories_and_deduplicates_people(tmp_path):
    from turingbench.essay_data import COLLECTION
    from turingbench.essay_review_intake import qualitative_feedback
    records=[{'id':k,'generator_input_sha256':k+'-input','presentation_sha256':k+'-body'} for k in ('one','two')]
    assert qualitative_feedback(tmp_path,records)['summary']['human_qualitative_reviewed_works']==0
    folder=tmp_path/COLLECTION/'qualitative-reviews'
    feedback={'schema':'essay-qualitative-feedback/1','review_id':'fixture-1','reviewer_alias':'same-person',
              'received_date':'2026-12-06','corpus_sha256':digest(records),'source_ids':['one','two'],
              'review_method':'unblinded_source_selection_chat','scope_confirmation':'explicit_source_ids_confirmed_by_reviewer',
              'findings':{'quality_label':'good','prior_familiarity':'unfamiliar','materials_fair':True},'private_receipt_sha256':'a'*64}
    write(folder/'one.json',feedback)
    # A repeated submission from one reader is not a second independent reader.
    write(folder/'two.json',dict(feedback,review_id='fixture-2',source_ids=['one']))
    summary=qualitative_feedback(tmp_path,records)
    assert summary['summary']['human_qualitative_reviewers']==1
    assert summary['summary']['human_qualitative_reviewed_works']==2
    assert summary['summary']['human_blind_calibration_reviews']==0
    assert 'quality' not in summary['by_source']['one'][0]  # No invented numeric score.
    bad=copy.deepcopy(feedback);bad['scope_confirmation']='inferred_all'
    write(folder/'one.json',bad)
    with pytest.raises(Invalid,match='explicitly confirm'):qualitative_feedback(tmp_path,records)
    bad=copy.deepcopy(feedback);bad['corpus_sha256']='old-version'
    write(folder/'one.json',bad)
    with pytest.raises(Invalid,match='different corpus'):qualitative_feedback(tmp_path,records)


def test_forced_accuracy_does_not_hide_unusable_abstention_coverage():
    rows=[row('human',.4,'g1'),row('ai',.6,'g1'),row('human',.4,'g2'),row('ai',.6,'g2')]
    result=d.summarize(rows,dict(d.POLICY,minimum_per_class=1,minimum_author_groups=2))
    assert result['gates']['accuracy_lower_bound']
    assert result['gates']['coverage']
    assert not result['gates']['decided_coverage']
    assert d.metrics([row('ai',.1)],dict(d.POLICY,quality_threshold=.95))['quality_proxy_qualified_ai']==0


def test_one_predeclared_length_repair_and_independent_label_receipt_audit(tmp_path,monkeypatch):
    import runpy
    import hashlib
    from turingbench.model_api import Provider
    provider=Provider('anthropic','https://api.deepseek.com/anthropic','FIXTURE_TOKEN','fixture-only')
    monkeypatch.setattr(d.Provider,'from_env',lambda:provider)
    write(tmp_path/'record.json',{'test_fixture':True})
    records=[{'id':'fixture','source':{'source_group':'g1'},'split':'train','era_cohort':'contemporary',
              'record_path':'record.json','reference_text':ARTICLE,'presentation_sha256':hashlib.sha256(ARTICLE.encode()).hexdigest(),'generation_ready':True}]
    monkeypatch.setattr(d,'load',lambda *a,**k:records)
    monkeypatch.setattr(d,'generator_input',lambda r:{'instruction':'synthetic fixture','length':{'minimum':count(ARTICLE)-1,'maximum':count(ARTICLE)+1},'materials':['fixture']})
    folder=tmp_path/'run';d.prepare(tmp_path,tmp_path,folder,['fixture'],length_repairs=1)
    calls=[]
    def fake(provider,prompt,**kwargs):
        calls.append(prompt);payload=json.JSONDecoder().raw_decode(prompt)[0]
        text=json.dumps(response()) if 'article' in payload else ('短稿' if len(calls)==1 else ARTICLE)
        return text,{'stop_reason':'end_turn','requested_model':provider.model,
                     'prompt_sha256':digest({'system':kwargs['system'],'prompt':prompt}),
                     'max_tokens':kwargs['max_tokens'],'temperature':kwargs['temperature']}
    monkeypatch.setattr(d,'complete',fake)
    d.run(folder)
    assert len(calls)==4 and '上一稿' in calls[1]
    assert 'p_ai' not in calls[1] and 'quality_reason' not in calls[1]
    verify=runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/verify_essay_run.py'))['verify']
    assert verify(folder)['actual_calls']==4
    original=json.loads((folder/'key.json').read_text(encoding='utf-8'))
    bad=copy.deepcopy(original);bad['data']['roster'][0]['label']='ai' if bad['data']['roster'][0]['label']=='human' else 'human'
    bad['sha256']=digest(bad['data']);write(folder/'key.json',bad)
    with pytest.raises(Invalid,match='Label'):verify(folder)
    write(folder/'key.json',original)
    predictions=json.loads((folder/'predictions.json').read_text(encoding='utf-8'))
    predictions[0]['receipt']['prompt_sha256']='wrong-prompt';write(folder/'predictions.json',predictions)
    with pytest.raises(Invalid,match='receipt prompt'):verify(folder)
