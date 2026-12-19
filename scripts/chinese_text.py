"""Deterministic simplified-Chinese presentation; source files and URLs stay untouched."""
from copy import deepcopy
from functools import lru_cache
from importlib.metadata import version

ENGINE = {'package': 'opencc-python-reimplemented', 'version': '0.1.7', 'config': 't2s'}


@lru_cache(maxsize=1)
def converter():
    from opencc import OpenCC
    if version(ENGINE['package']) != ENGINE['version']:
        raise ValueError('Install the pinned .[curation] dependency before rebuilding Chinese views')
    return OpenCC(ENGINE['config'])


@lru_cache(maxsize=512)
def simplified(text):
    return converter().convert(text)


def display_card(record):
    """Convert visible prose only, not identifiers, URLs, evidence hashes, or file paths."""
    r = deepcopy(record)
    for key in ('title', 'domain_name', 'prompt_text', 'reference_text'):
        if key in r:
            r[key] = simplified(r[key])
    for key in ('title', 'author', 'publication_date', 'human_evidence', 'license'):
        r['source'][key] = simplified(r['source'][key])
    r['reference']['locator'] = simplified(r['reference']['locator'])
    r['selection']['reason'] = simplified(r['selection']['reason'])
    r['selection']['limitations'] = list(map(simplified, r['selection']['limitations']))
    r['quality_selection']['basis'] = simplified(r['quality_selection']['basis'])
    for key in ('quality_gate', 'preference_dimensions'):
        r['rubric'][key] = list(map(simplified, r['rubric'][key]))
    r['rubric']['rule'] = simplified(r['rubric']['rule'])
    return r
