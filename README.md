# Universal Concept Encoders (UCE)

**Kenny Peng, Jon Kleinberg, Nikhil Garg**

Turn text into named concept variables, explore differences between groups,
and evaluate how well those variables support statistical analysis.

This repository contains:

- **`uce`**, a CPU analysis library for binary concept activations, exposed
  through the `ConceptExplorer` class.
- A [quickstart notebook](notebooks/quickstart.ipynb) that encodes AG News
  headlines with UCE Gemma and explores concepts, word clouds, and category differences.
- An independent [benchmark suite](benchmarks/README.md) comparing UCE Gemma,
  Llama Nemotron UCE, UCE Gemini, HypotheSAEs, and Temporal SAE across six datasets.
- A [results snapshot](results/README.md) with comparison tables, pinned settings,
  input hashes, measurement provenance, and missing-annotation diagnostics.

Published models are available on Hugging Face:
[UCE Gemma](https://huggingface.co/klpeng/uce-gemma),
[Llama Nemotron UCE](https://huggingface.co/klpeng/llama-nemotron-uce), and
[UCE Gemini](https://huggingface.co/klpeng/uce-gemini).
Model weights and bulk benchmark artifacts are downloaded or supplied separately.

## Start with the quickstart

Open [notebooks/quickstart.ipynb](notebooks/quickstart.ipynb) locally or
[in Google Colab](https://colab.research.google.com/github/kennylpeng/uce/blob/main/notebooks/quickstart.ipynb).
In Colab, choose **Runtime → Change runtime type → T4 GPU** and run the cells in
order. The notebook installs its dependencies and pins the model and dataset
revisions. It also supports CUDA, Apple MPS, and CPU locally. Setup installs the
encoder dependencies before loading data or models, and uses float32 text
inference on CUDA GPUs without native BF16 support, including T4.

The quickstart uses 250 headlines per news category and keeps the encodings in
memory for exploration. It uses one sample and does not save artifacts.

## Install UCE

From a source checkout:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

For the notebook, install `python -m pip install -e '.[notebooks]'` instead.
Python 3.10 or later is required. Model inference has additional dependencies;
the [encoding guide](docs/encoding.md) explains how to install them.

The repository, Python distribution, import, and command are all named `uce`.
Use `from uce import ConceptExplorer` for analysis. Benchmark code is included
under `uce.benchmarks`; install `uce[benchmarks]` for cached analysis and dataset
preparation. Add the `api` extra on Python 3.11 or later to generate embeddings,
interpret features, or request annotations.

## Explore binary concepts

ConceptExplorer accepts a binary document-by-concept matrix, the texts in the
same row order, and a dictionary mapping each column ID to its label:

```python
import pandas as pd
from uce import ConceptExplorer

texts = [
    'The tennis player won the tournament.',
    'The football team scored twice.',
    'Find the roots of the quadratic equation.',
    'Prove that the sum of two even integers is even.',
]
binary = [[1, 0], [1, 0], [0, 1], [0, 1]]
concept_dict = {0: {'label': 'Sports'}, 1: {'label': 'Mathematics'}}
explorer = ConceptExplorer(binary, texts, concept_dict)

print(pd.DataFrame(explorer.prevalent(min_count=1)['data']))
print(pd.DataFrame(explorer.search('sports')['data']))
```

Use a UCE model to generate the matrix and dictionary for real texts. The
quickstart uses the same pinned Gemma checkpoint as the benchmark configuration
and retains continuous scores for ranking examples. It explicitly thresholds
those scores before the ConceptExplorer analyses. Use the corresponding model's
threshold when loading other continuous score caches.

| Method | Question |
|---|---|
| `search(query)` | Which concept labels match this text? |
| `examples(concept_id)` | Which documents activate this concept? |
| `prevalent()` | Which concepts occur most often? |
| `wordcloud()` | What are the most common semantic concepts? |
| `enrichment(labels)` | Is a concept more active in this category than in the rest? |
| `risk(labels)` | Is this category more likely when the concept is active? |
| `joint(y)` | Which concepts jointly explain a categorical or continuous target? |

Results use `{'data': {column: list, ...}, 'metadata': {...}}`. Convert `data`
to a DataFrame for display. Category comparisons return a result per category.
Selection uses the supplied targets; evaluate predictive performance on separate
data. See the [API reference](docs/api.md) and
[statistical methodology](docs/methodology.md) for definitions and limitations.

## Run the benchmarks

Install UCE with its benchmark dependencies:

```bash
python -m pip install -e '.[benchmarks,api]'
python benchmarks/run.py plan
```

`plan` shows the pinned methods and local workspace without downloading models
or making API requests. Follow the [benchmark guide](benchmarks/README.md) to
prepare shared splits, import compatible caches, encode, select hypotheses,
annotate, measure, and export comparisons. Model dependencies may require
separate environments. The command above needs Python 3.11 or later for the API
SDKs. In a Python 3.10 inference environment, install `.[benchmarks]` and the
method-specific requirements instead.

External cache directories are read-only. Reuse validates text hashes, request
settings, model revisions, and artifact contents as applicable. Generating
embeddings, interpreting baseline features, and requesting annotations require
an explicit `--allow-paid` flag. Measuring and reporting use saved artifacts and
make no API requests.

## Repository layout

```text
src/uce/                  Analysis library
src/uce/benchmarks/        Benchmark implementation and model adapters
notebooks/                AG News quickstart
docs/                     API, methodology, and encoding guides
benchmarks/               Runner, pinned configuration, guides, and tests
results/                  Compact historical benchmark snapshot
tests/                    Analysis-library tests
```

## Development

```bash
python -m pip install -e '.[benchmarks,api,dev,visualization]'
python -m pytest
```

The tests run offline. Tests requiring optional model dependencies are skipped
when those dependencies are absent. See [CONTRIBUTING.md](CONTRIBUTING.md) for
development and reproducibility conventions.

## License and attribution

Repository code is distributed under the [MIT license](LICENSE). Model weights,
datasets, and third-party dependencies retain their own terms; the repository
license does not replace them. See [THIRD_PARTY.md](THIRD_PARTY.md) for the model,
baseline, and dataset sources used by the benchmark.
