import copy
import json

import pytest

from turingbench import essay_quality as q
from turingbench.essay_discriminator import frozen, immutable
from turingbench.io import Invalid
from turingbench.model_api import Provider


def decision():
    return {**{k: {'status': 'pass', 'sentence_ids': [], 'reason': '合成协议测试'}
               for k in ('era', 'perspective', 'coherence')},
            'materials': [{'index': 0, 'status': 'covered', 'sentence_ids': ['S0002'], 'reason': '短句可定位'}],
            'additions': []}


def test_short_and_repeated_sentences_have_exact_distinct_offsets():
    body = '  雨停了。\n雨停了。\n门仍开着。  '
    segments = q.sentences(body)
    assert len(segments) == 3
    assert all(body[s['start']:s['end']] == s['text'] for s in segments)
    parsed = q.prediction(json.dumps(decision()), body, 1)
    evidence = parsed['materials'][0]['evidence'][0]
    assert evidence == segments[1] and evidence['start'] != segments[0]['start']


@pytest.mark.parametrize('ids', [['S9999'], ['S0001', 'S0001'], [True], []])
def test_rejects_invalid_sentence_evidence(ids):
    value = decision(); value['materials'][0]['sentence_ids'] = ids
    with pytest.raises(Invalid, match='sentence IDs'):
        q.prediction(json.dumps(value), '雨停了。门开着。', 1)


def test_program_not_model_provides_quotes_and_missing_stays_a_defect():
    value = decision(); value['materials'][0]['quote'] = '模型编写的引文'
    with pytest.raises(Invalid, match='Unknown fields'):
        q.prediction(json.dumps(value), '雨停了。门开着。', 1)
    value = decision(); value['materials'][0].update(status='missing', sentence_ids=[])
    assert q.prediction(json.dumps(value), '雨停了。门开着。', 1)['status'] == 'defect'
    value = decision(); value['coherence'].update(status='uncertain', sentence_ids=['S0001'])
    assert q.prediction(json.dumps(value), '雨停了。门开着。', 1)['status'] == 'uncertain'


def test_allowed_elaboration_does_not_erase_other_defects():
    value = decision()
    value['additions'] = [{'decision': 'allowed', 'kind': 'background_detail', 'sentence_ids': ['S0001'],
                           'material_indices': [0], 'reason': '正常景物'}]
    assert q.prediction(json.dumps(value), '雨停了。门开着。', 1)['status'] == 'pass'
    value['additions'].append({**value['additions'][0], 'decision': 'defect'})
    assert q.prediction(json.dumps(value), '雨停了。门开着。', 1)['status'] == 'defect'


def test_fresh_run_hides_metadata_and_preserves_truncation_without_retry(tmp_path, monkeypatch):
    provider = Provider('anthropic', 'https://api.deepseek.com/anthropic', 'FIXTURE_KEY', 'fixture-model')
    monkeypatch.setattr(q.Provider, 'from_env', lambda: provider)
    version = tmp_path/'outputs/quality'; q.freeze(version, tmp_path)
    conditions = {'materials': ['雨停后打开大门'], 'length': {'minimum': 2, 'maximum': 50}}
    items = [{'id': f'fixture-{i}', 'group': 'fresh', 'source_group': str(i), 'conditions': conditions,
              'source_metadata': {'author': 'PRIVATE_AUTHOR_SENTINEL'}, 'expected_status': 'HIDDEN_GOLD_SENTINEL'} for i in range(4)]
    dataset = tmp_path/'dataset.json'; immutable(dataset, {'items': items})
    folder = version/'fresh'; q.prepare(version, dataset, folder, 'fresh')
    calls = []
    def complete(provider, prompt, **kwargs):
        assert 'PRIVATE_AUTHOR_SENTINEL' not in prompt and 'HIDDEN_GOLD_SENTINEL' not in prompt
        calls.append(prompt)
        if 'sentences' in json.JSONDecoder().raw_decode(prompt)[0]:
            return json.dumps(decision()), {'stop_reason': 'end_turn'}
        return '雨停了。门开着。', {'stop_reason': 'max_tokens' if len(calls) == 1 else 'end_turn'}
    monkeypatch.setattr(q, 'complete', complete)
    report = q.run(folder)
    assert len(calls) == 7 and report['max_calls'] == 8 and report['protocol_valid'] == 3
    assert frozen(folder/'results/fixture-0.json')['quality']['status'] == 'skipped_generation_failure'
    with pytest.raises(Invalid, match='started'):
        q.run(folder)
    with pytest.raises(Invalid):
        q.prepare(version, dataset, version/'retry-fresh', 'fresh')
