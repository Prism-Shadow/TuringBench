import copy
import importlib.util
import json
from pathlib import Path
import pytest
from turingbench import essay_quality as q
from turingbench.essay_discriminator import frozen,immutable
from turingbench.io import Invalid,digest,write
from turingbench.model_api import Provider
from turingbench.quality_review import validate_review

spec=importlib.util.spec_from_file_location('quality_auditor',Path(__file__).resolve().parents[1]/'scripts/verify_essay_quality.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)


@pytest.fixture
def controls(tmp_path,monkeypatch):
    provider=Provider('anthropic','https://api.deepseek.com/anthropic','FIXTURE_KEY','fixture-model')
    monkeypatch.setattr(q.Provider,'from_env',lambda:provider)
    version=tmp_path/'outputs/quality';q.freeze(version,tmp_path)
    conditions={'materials':['雨停后开门'],'length':{'minimum':1,'maximum':80}}
    dataset=tmp_path/'input.json'
    immutable(dataset,{'items':[{'id':f'c-{i}','group':'controlled','source_group':str(i//3),
                     'conditions':conditions,'text':'雨停了。门开着。','expected_status':'pass'} for i in range(12)]})
    folder=version/'controlled';q.prepare(version,dataset,folder,'controlled')
    def complete(provider,prompt,**kw):
        pred={k:{'status':'pass','sentence_ids':[],'reason':'synthetic'} for k in ('era','perspective','coherence')}
        pred.update(materials=[{'index':0,'status':'covered','sentence_ids':['S0002'],'reason':'synthetic'}],additions=[])
        return json.dumps(pred),{'stop_reason':'end_turn','prompt_sha256':digest({'system':kw['system'],'prompt':prompt}),
                                 'requested_model':'fixture-model','temperature':kw['temperature'],'max_tokens':kw['max_tokens']}
    monkeypatch.setattr(q,'complete',complete);q.run(folder)
    return version,folder,tmp_path


def rewrite(path,data):write(path,{'sha256':digest(data),'data':data})


@pytest.mark.parametrize('tamper',['request','result','extra'])
def test_replay_rejects_rehashed_tampering_and_hidden_calls(controls,tamper):
    version,folder,root=controls;config=frozen(version/'version.json')
    assert audit.verify_group(folder,config,root)['actual_calls']==12
    if tamper=='request':
        path=folder/'traces/c-0/quality.request.json';data=frozen(path);data['prompt']+=' HIDDEN_LABEL'
        rewrite(path,data)
    elif tamper=='result':
        path=folder/'results/c-0.json';data=frozen(path);data['quality']['prediction']['status']='defect'
        rewrite(path,data)
    else:immutable(folder/'traces/c-0/extra.json',{'unexpected':'call'})
    with pytest.raises(Invalid):audit.verify_group(folder,config,root)


def review_fixture():
    data={'questions':[{'id':'case/content','choices':{'faithful':'符合','defect':'缺陷'}},
                       {'id':'case/fairness','choices':{'fair':'公平'}}]}
    bound={'sha256':digest(data),'data':data}
    review={'schema':'essay-quality-human-review/1','bundle_sha256':bound['sha256'],'reviewer_alias':'reviewer-fixture',
            'review_method':'unblinded_content_and_source_review','exported_at':'2026-12-06T00:00:00Z',
            'answers':[{'question_id':'case/content','choice':'defect','comment':'synthetic fixture'}]}
    return bound,review


def test_partial_review_does_not_accept_corpus_or_recompute_history():
    bound,review=review_fixture();result=validate_review(review,bound)
    assert result['partial'] and result['answered']==1
    assert not result['whole_corpus_accepted'] and not result['old_scores_recomputed']


@pytest.mark.parametrize('tamper',['stale','duplicate','unknown','blank','claim'])
def test_review_requires_explicit_bound_answers(tamper):
    bound,review=review_fixture()
    if tamper=='stale':review['bundle_sha256']='0'*64
    if tamper=='duplicate':review['answers'].append(copy.deepcopy(review['answers'][0]))
    if tamper=='unknown':review['answers'][0]['question_id']='missing/content'
    if tamper=='blank':review['answers'][0]['choice']=''
    if tamper=='claim':review['accepted']=True
    with pytest.raises(Invalid):validate_review(review,bound)
