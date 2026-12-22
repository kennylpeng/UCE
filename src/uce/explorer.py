"""CPU-only analysis of binary Universal Concept Encoder activations."""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from numbers import Real
import re

import numpy as np
from scipy import sparse
from scipy.stats import norm
from ._utils import integer, targets, result
from .statistics import contrast, ranked_ids, separation, wilson
from .modeling import _select_joint


def _wordcloud_label(label):
    """Shorten display labels without changing the concept dictionary."""
    while re.search(r'\([^()]*\)', label):
        label = re.sub(r'\([^()]*\)', '', label)
    label = re.split(r',\s*especially\b', label, maxsplit=1, flags=re.IGNORECASE)[0]
    return ' '.join(label.split()).strip(' ,;')


def _normalize_concept_dict(concept_dict, n_concepts):
    """Validate and copy the concept dictionary supplied by the encoder."""
    if not isinstance(concept_dict, Mapping):
        raise TypeError('concept_dict must be a dictionary keyed by integer concept IDs')
    normalized = {}
    for concept_id, record in concept_dict.items():
        if isinstance(concept_id, bool) or not isinstance(concept_id, (int, np.integer)) or concept_id < 0:
            raise ValueError('concept_dict keys must be nonnegative integer concept IDs')
        if not isinstance(record, Mapping):
            raise TypeError('Each concept_dict entry must be a dictionary containing label')
        if ('label' not in record or not isinstance(record['label'], str)
                or not record['label'].strip()):
            raise ValueError('Each concept_dict entry must contain a nonempty string label')
        normalized[int(concept_id)] = deepcopy(dict(record))
    ids = range(n_concepts)
    if set(normalized) != set(ids):
        raise ValueError('Concept dictionary does not align with matrix columns')
    return {i: normalized[i] for i in ids}


class ConceptExplorer:
    def __init__(self, Z, texts, concept_dict):
        """Copy binary encodings (booleans or 0/1 values) into a CSR matrix."""
        if not sparse.issparse(Z):
            Z = np.asarray(Z)
        if Z.ndim != 2:
            raise ValueError('Z must be a two-dimensional binary encoding matrix')
        binary = sparse.csr_matrix(Z, copy=True)
        if binary.dtype.kind not in 'biuf' or not np.isin(binary.data, [0, 1]).all():
            raise ValueError('Z must contain only binary encodings (0/1 or booleans)')
        binary.sum_duplicates()
        if not np.isin(binary.data, [0, 1]).all():
            raise ValueError('Z must contain only binary encodings (0/1 or booleans)')
        binary.eliminate_zeros()
        binary.sort_indices()
        self.binary = binary.astype(np.float32)
        self.Z = self.binary
        self.texts = list(texts)
        if len(self.texts) != self.binary.shape[0]:
            raise ValueError('texts length does not match matrix rows')
        if not self.texts:
            raise ValueError('Z must have at least one document')
        self.counts = np.asarray(self.binary.sum(axis=0)).ravel().astype(int)
        self.concept_dict = _normalize_concept_dict(concept_dict, self.binary.shape[1])
        self.allowed = np.ones(self.binary.shape[1], dtype=bool)

    def _result(self, ids, columns, **metadata):
        """Construct column lists after calculation, filtering, and ordering."""
        ids = np.asarray(ids, dtype=int)
        data = {'concept_id': ids,
                'concept_label': [self.concept_dict[i]['label'] for i in ids]}
        data.update({key: np.asarray(value)[ids] for key, value in columns.items()})
        return result(data, **metadata)

    def search(self, query, max_results=30, all_active=False):
        """Find eligible labels by substring; order by activation count, then label."""
        max_results = integer(max_results, 'max_results')
        if not isinstance(query, str):
            raise ValueError('query must be a string')
        query = query.casefold()
        ids = [i for i in range(self.Z.shape[1]) if self.allowed[i]
               and query in self.concept_dict[i]['label'].casefold()
               and (not all_active or self.counts[i] > 0)]
        ids.sort(key=lambda i: (-self.counts[i], self.concept_dict[i]['label']))
        return self._result(ids[:max_results], {'activation_count': self.counts},
                            n_observations=len(self.texts))

    def examples(self, concept_id, n=10):
        """Retrieve activating documents in original row order."""
        i = integer(concept_id, 'concept_id')
        n = integer(n, 'n')
        if i >= self.Z.shape[1]:
            raise ValueError('concept_id is outside the activation matrix')
        if not self.allowed[i]:
            raise ValueError(f'Concept {i} is excluded by E.allowed')
        idx = self.binary.getcol(i).nonzero()[0][:n]
        return result({'concept_id': [i] * len(idx),
                       'concept_label': [self.concept_dict[i]['label']] * len(idx),
                       'activation': self.Z[idx, i].toarray().ravel(),
                       'text_id': idx, 'text': [self.texts[j] for j in idx]})

    def prevalent(self, top_n=20, min_count=10):
        """Rank eligible concepts by activating-document count."""
        top_n = integer(top_n, 'top_n')
        min_count = integer(min_count, 'min_count')
        ids = ranked_ids(self.counts, self.allowed & (self.counts >= min_count), top_n)
        return self._result(ids, {'activation_count': self.counts,
                                 'prevalence': self.counts / len(self.texts)},
                            n_observations=len(self.texts))

    def wordcloud(self, top_n=50, min_count=10, **kwargs):
        """Return a PIL image of semantic concept labels weighted by document count.

        Requires category='semantic' in the concept dictionary and the optional
        wordcloud package. Display labels omit parentheticals and trailing
        ', especially ...' clauses. Rendering options are passed to WordCloud.
        """
        top_n = integer(top_n, 'top_n', minimum=1)
        min_count = integer(min_count, 'min_count')
        semantic = np.array([self.concept_dict[i].get('category') == 'semantic'
                             for i in range(len(self.counts))])
        ids = ranked_ids(self.counts, self.allowed & semantic & (self.counts > 0)
                         & (self.counts >= min_count), top_n)
        if not len(ids):
            raise ValueError("No active semantic concepts meet min_count; the dictionary "
                             "must mark semantic concepts with category='semantic'")
        try:
            from wordcloud import WordCloud
        except ImportError as exc:
            raise ImportError("Install wordcloud with pip install 'uce[visualization]'") from exc
        frequencies = {}
        for i in ids:
            label = _wordcloud_label(self.concept_dict[i]['label'])
            if label:
                frequencies[label] = frequencies.get(label, 0) + int(self.counts[i])
        if not frequencies:
            raise ValueError('No semantic labels remain after shortening word-cloud labels')
        options = dict(width=1200, height=600, background_color='white',
                       random_state=42, prefer_horizontal=1, relative_scaling=0.2,
                       max_font_size=48, margin=1, max_words=top_n)
        options.update(kwargs)
        return WordCloud(**options).generate_from_frequencies(frequencies).to_image()

    def _comparison_inputs(self, labels, metric, confidence_level, top_n, min_count):
        integer(top_n, 'top_n')
        integer(min_count, 'min_count')
        if metric not in ('difference', 'ratio'):
            raise ValueError("metric must be 'difference' or 'ratio'")
        if not isinstance(confidence_level, Real) or not 0 < confidence_level < 1:
            raise ValueError('confidence_level must be between 0 and 1')
        labels, valid = targets(labels, len(self.texts), 'labels')
        if len(np.unique(labels)) < 2:
            raise ValueError('Need at least two target classes')
        binary = self.binary[valid].astype(float)
        counts = np.asarray(binary.sum(axis=0)).ravel().astype(int)
        metadata = dict(metric=metric, activations='binary', confidence_level=float(confidence_level),
                        n_observations=len(labels), n_dropped=int((~valid).sum()))
        return labels, binary, counts, norm.ppf((1 + confidence_level) / 2), metadata

    def enrichment(self, labels, metric='difference', top_n=15, min_count=10,
                   confidence_level=0.99):
        """Compare concept prevalence within each category versus the rest.

        Returns category -> {data: column lists, metadata: analysis details}.
        Binary means are prevalences. Results sort by the lower effect bound.
        min_count counts binary activations among all valid-target documents.
        """
        labels, binary, counts, z, metadata = self._comparison_inputs(
            labels, metric, confidence_level, top_n, min_count)
        total = np.asarray(binary.sum(axis=0)).ravel()
        out = {}
        for group in np.unique(labels):
            mask = labels == group
            n1, n0 = int(mask.sum()), int((~mask).sum())
            a = np.asarray(binary[mask].sum(axis=0)).ravel()
            b = total - a
            p1, p0 = a / n1, b / n0
            variance1, variance0 = p1*(1-p1)/n1, p0*(1-p0)/n0
            effect, low, high = contrast(p1, p0, variance1, variance0, metric, z)
            ids = ranked_ids(low, self.allowed & (counts >= min_count) & np.isfinite(effect), top_n)
            out[group] = self._result(ids, {
                'activation_count': counts,
                'category_count': np.asarray(binary[mask].sum(axis=0)).ravel().astype(int),
                'category_mean': p1, 'reference_mean': p0,
                'effect': effect, 'low': low, 'high': high,
            }, **metadata, category_size=n1, reference_size=n0)
        return out

    def risk(self, labels, metric='difference', top_n=15, min_count=10,
             confidence_level=0.99):
        """Compare category probabilities at concept scores 1 and 0.

        Uses observed active/inactive samples. Differences sort by conservative
        absolute separation; ratios sort by the lower effect bound.
        """
        labels, binary, counts, z, metadata = self._comparison_inputs(
            labels, metric, confidence_level, top_n, min_count)
        inactive = len(labels) - counts
        eligible = self.allowed & (counts >= min_count) & (counts > 0) & (inactive > 0)
        n1, n0 = np.maximum(counts, 1), np.maximum(inactive, 1)
        out = {}
        for group in np.unique(labels):
            mask = labels == group
            a = np.asarray(binary[mask].sum(axis=0)).ravel()
            b = mask.sum() - a
            p1, p0 = a / n1, b / n0
            if metric == 'difference':
                la, ua = wilson(a, n1, z)
                lb, ub = wilson(b, n0, z)
                effect, low, high = p1 - p0, la - ub, ua - lb
            else:
                effect, low, high = contrast(p1, p0, p1*(1-p1)/n1, p0*(1-p0)/n0, metric, z)
            score = separation(low, high) if metric == 'difference' else low
            ids = ranked_ids(score, eligible & np.isfinite(effect), top_n)
            out[group] = self._result(ids, {
                'activation_count': counts, 'inactive_count': inactive,
                'risk_at_0': p0, 'risk_at_1': p1,
                'effect': effect, 'low': low, 'high': high,
            }, **metadata, category_size=int(mask.sum()), reference_size=int((~mask).sum()))
        return out

    def joint(self, y, kind='categorical', n_concepts=20, min_count=10,
              random_state=42):
        """Select concepts with L1 regression, aiming for n_concepts nonzeros.

        Returns data columns and metadata with the actual selection count,
        penalty, and search details. Fits all valid-target documents.
        """
        return _select_joint(self, y, kind=kind, n_concepts=n_concepts,
                             min_count=min_count,
                             random_state=random_state)
