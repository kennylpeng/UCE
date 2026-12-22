"""Semantic word clouds use document counts and shorten display labels."""
import numpy as np
import pytest

from uce import ConceptExplorer

wordcloud = pytest.importorskip('wordcloud')


def test_wordcloud_uses_semantic_labels_and_counts(monkeypatch):
    E = ConceptExplorer(
        [[1, 1, 1, 1], [1, 1, 0, 1], [1, 1, 0, 0]], ['a', 'b', 'c'],
        {0: {'label': 'Lexical phrase', 'category': 'lexical'},
         1: {'label': 'Political participation', 'category': 'semantic'},
         2: {'label': 'Climate policy', 'category': 'semantic'},
         3: {'label': 'Sentence structure', 'category': 'language_structure'}})
    received = {}
    generate = wordcloud.WordCloud.generate_from_frequencies

    def capture(self, frequencies, *args, **kwargs):
        if not received:
            received.update(frequencies)
        return generate(self, frequencies, *args, **kwargs)

    monkeypatch.setattr(wordcloud.WordCloud, 'generate_from_frequencies', capture)
    image = E.wordcloud(min_count=1, width=600, height=300)
    assert received == {'Political participation': 3, 'Climate policy': 1}
    assert image.size == (600, 300)
    assert np.asarray(image).min() < 255  # The image contains rendered labels.
    received.clear()
    E.allowed[1] = False
    E.wordcloud(top_n=1, min_count=1)
    assert received == {'Climate policy': 1}


@pytest.mark.parametrize('record', [{'label': 'Uncategorized'},
                                    {'label': 'Lexical', 'category': 'lexical'}])
def test_wordcloud_requires_semantic_metadata(record):
    E = ConceptExplorer([[1]], ['a'], {0: record})
    with pytest.raises(ValueError, match='No active semantic concepts'):
        E.wordcloud(min_count=1)


def test_wordcloud_requires_active_concepts_meeting_minimum():
    E = ConceptExplorer([[1, 0]], ['a'],
                        {0: {'label': 'Present', 'category': 'semantic'},
                         1: {'label': 'Absent', 'category': 'semantic'}})
    with pytest.raises(ValueError, match='No active semantic concepts'):
        E.wordcloud(min_count=2)
    with pytest.raises(ValueError, match='positive integer'):
        E.wordcloud(top_n=0)


def test_wordcloud_shortens_labels_and_combines_weights(monkeypatch):
    labels = ['Sports (including football (soccer)), especially tournaments',
              'Sports (basketball)', 'Business, Especially finance',
              'Political (local, especially elections) parties', '(details only)']
    E = ConceptExplorer([[1, 1, 1, 1, 1], [1, 0, 1, 0, 0]], ['a', 'b'],
                        {i: {'label': label, 'category': 'semantic'}
                         for i, label in enumerate(labels)})
    received = {}
    generate = wordcloud.WordCloud.generate_from_frequencies

    def capture(self, frequencies, *args, **kwargs):
        if not received:
            received.update(frequencies)
        return generate(self, frequencies, *args, **kwargs)

    monkeypatch.setattr(wordcloud.WordCloud, 'generate_from_frequencies', capture)
    E.wordcloud(min_count=1)
    assert received == {'Sports': 3, 'Business': 2, 'Political parties': 1}
    assert [record['label'] for record in E.concept_dict.values()] == labels
