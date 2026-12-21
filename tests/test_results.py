"""Public dictionary contract, validation, and valid-target row alignment."""
import json

import numpy as np
import pandas as pd
import pytest

from uce import ConceptExplorer


@pytest.fixture
def explorer():
    rng = np.random.default_rng(123)
    scores = rng.random((120, 5)) > .5
    return ConceptExplorer(scores, [f'doc {i}' for i in range(120)],
                           {i: {'label': f'Concept {i}'} for i in range(5)})


def check_result(output):
    assert type(output) is dict
    assert set(output) == {'data', 'metadata'}
    data = output['data']
    assert all(type(values) is list for values in data.values())
    assert len({len(values) for values in data.values()}) == 1
    assert not {'count', 'rank_bound', 'separation_LCB'} & data.keys()
    assert pd.DataFrame(data).to_dict('list') == data
    json.dumps(output)


def test_every_method_returns_plain_dictionaries(explorer):
    labels = ['a', 'b'] * 60
    for output in [explorer.search('concept'), explorer.examples(0), explorer.prevalent(),
                   explorer.joint(labels, n_concepts=2)]:
        check_result(output)
    for method in [explorer.enrichment, explorer.risk]:
        for metric in ['difference', 'ratio']:
            for output in method(labels, metric=metric).values():
                check_result(output)
                assert {'effect', 'low', 'high', 'activation_count'} <= output['data'].keys()


@pytest.mark.parametrize('method', ['enrichment', 'risk'])
def test_missing_targets_match_explicit_row_filter(explorer, method):
    labels = np.array(['a', 'b'] * 60, dtype=object)
    labels[:4] = [None, np.nan, pd.NA, np.inf]
    valid = np.arange(120) >= 4
    filtered = ConceptExplorer(explorer.Z[valid], explorer.texts[4:], explorer.concept_dict)
    output = getattr(explorer, method)(labels)
    expected = getattr(filtered, method)(labels[valid])
    for category, value in output.items():
        assert value['data'] == expected[category]['data']
        assert value['metadata']['n_observations'] == 116
        assert value['metadata']['n_dropped'] == 4
        assert value['metadata']['category_size'] + value['metadata']['reference_size'] == 116


@pytest.mark.parametrize('method', ['enrichment', 'risk'])
@pytest.mark.parametrize('metric', ['difference', 'ratio'])
def test_effect_and_order_are_explicit(explorer, method, metric):
    for output in getattr(explorer, method)(['a', 'b'] * 60, metric=metric).values():
        data = output['data']
        p1 = np.array(data['category_mean' if method == 'enrichment' else 'risk_at_1'])
        p0 = np.array(data['reference_mean' if method == 'enrichment' else 'risk_at_0'])
        expected = p1 - p0 if metric == 'difference' else p1 / p0
        np.testing.assert_allclose(data['effect'], expected)
        low, high = np.array(data['low']), np.array(data['high'])
        score = np.maximum(np.maximum(low, -high), 0) if method == 'risk' and metric == 'difference' else low
        assert np.all(np.diff(score) <= 0)


@pytest.mark.parametrize('bad', [-1, 1.5, True, '1'])
def test_invalid_ids_and_limits(explorer, bad):
    calls = [lambda: explorer.examples(bad), lambda: explorer.examples(0, n=bad),
             lambda: explorer.search('', max_results=bad),
             lambda: explorer.prevalent(top_n=bad), lambda: explorer.prevalent(min_count=bad),
             lambda: explorer.enrichment(['a', 'b'] * 60, top_n=bad),
             lambda: explorer.risk(['a', 'b'] * 60, min_count=bad),
             lambda: explorer.joint(['a', 'b'] * 60, min_count=bad)]
    for call in calls:
        with pytest.raises(ValueError, match='integer'):
            call()


def test_out_of_range_and_zero_limits(explorer):
    with pytest.raises(ValueError, match='outside'):
        explorer.examples(5)
    for output in [explorer.search('', max_results=0), explorer.examples(0, n=0),
                   explorer.prevalent(top_n=0),
                   explorer.enrichment(['a', 'b'] * 60, top_n=0)['a'],
                   explorer.risk(['a', 'b'] * 60, top_n=0)['a']]:
        check_result(output)
        assert output['data']['concept_id'] == []


@pytest.mark.parametrize('method', ['enrichment', 'risk', 'joint'])
def test_categorical_targets_have_clear_validation(explorer, method):
    with pytest.raises(ValueError, match='comparable categories'):
        getattr(explorer, method)(['a', 1] * 60)
    with pytest.raises(ValueError, match='one value per document'):
        getattr(explorer, method)(['a', 'b'])
