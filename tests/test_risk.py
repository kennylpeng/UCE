"""Binary risk contrasts preserve counts and direction across sparse formats."""
from conftest import categories
import numpy as np
import pytest
from scipy import sparse
from uce import ConceptExplorer


@pytest.mark.parametrize('matrix', [np.asarray, sparse.csr_matrix, sparse.csc_matrix, sparse.coo_matrix])
@pytest.mark.parametrize('metric', ['difference', 'ratio'])
def test_binary_risk_contrasts(matrix, metric):
    active = np.array([True] * 80 + [False] * 20 + [True] * 20 + [False] * 80)
    X = matrix(np.column_stack([active, ~active]))
    E = ConceptExplorer(X, ['text'] * 200,
                        {0: {'label': 'Positive'}, 1: {'label': 'Negative'}})
    labels = [1] * 100 + [0] * 100
    table = categories(E.risk(labels, metric=metric))[1].set_index('concept_id')
    assert table.loc[0, 'risk_at_1'] == pytest.approx(.8)
    assert table.loc[0, 'risk_at_0'] == pytest.approx(.2)
    assert table.loc[0, 'effect'] == pytest.approx(.6 if metric == 'difference' else 4)
    assert table.loc[1, 'effect'] == pytest.approx(-.6 if metric == 'difference' else .25)
    assert table.activation_count.tolist() == [100, 100]
    assert table.inactive_count.tolist() == [100, 100]
    E.allowed[0] = False
    assert categories(E.risk(labels, metric=metric))[1].concept_id.tolist() == [1]
    assert categories(E.risk(labels, metric=metric, min_count=101))[1].empty
