"""Bound trial calls and preserve failures; synthetic responses never claim model evidence."""
import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
spec = importlib.util.spec_from_file_location('essay_smoke', ROOT/'scripts/run_public_essay_smoke.py')
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)


def test_three_calls_no_reference_leakage_or_retries(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(smoke.Provider, 'from_env', lambda: object())

    def fake_complete(provider, prompt, **kwargs):
        calls.append((prompt, kwargs))
        bundle = json.loads(prompt)
        assert set(bundle) == {'prompt', 'output_language', 'materials'}
        assert not any(value in prompt for value in ['朱自清', '许地山', '鲁迅', '藤野先生', 'pub-essay-', 'reference.txt'])
        assert kwargs['max_tokens'] == 8192
        if len(calls) == 2:
            raise smoke.Invalid('Fixture transport failure')
        return '这是自动化测试用的合成文本，不是真实模型生成证据。', {
            'response_model': 'synthetic-test-fixture',
            'stop_reason': 'end_turn' if len(calls) == 1 else 'max_tokens'}

    monkeypatch.setattr(smoke, 'complete', fake_complete)
    folder = tmp_path/'run'
    result = smoke.run(folder)
    manifest = json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    assert len(calls) == 3 and result['generated'] == 1
    assert [r['status'] for r in manifest['attempts']] == [
        'generated_pending_quality_review', 'failed', 'incomplete_or_unrecognized_stop']
    assert manifest['formal_scores'] is None
    assert (folder/'sample-03/generated.txt').is_file()
    with pytest.raises(ValueError, match='Output exists'):
        smoke.run(folder)
    assert len(calls) == 3


def test_copy_diagnostic_normalizes_script_without_claiming_score():
    result = smoke.overlap('我与父亲不相见已经二年余了。', '我與父親不相見已經二年餘了。')
    assert result['normalized_exact_copy']
    assert result['longest_contiguous_match_chars'] > 10
    assert 'not a' in result['interpretation']
