# Universal Concept Encoder benchmarks

Evaluate whether concept encoders support reliable statistical analysis of text.
This suite compares **UCE Gemma**, **Llama Nemotron UCE**, **UCE Gemini**,
**HypotheSAEs**, and **Temporal SAE (T-SAE)** on shared train/test splits.

The evaluation measures three properties:

- **Claim fidelity:** do category differences selected on training data hold in test annotations?
- **Label fidelity:** do concept activations agree with independent judgments of their labels?
- **Expressivity:** how well do the selected concept annotations jointly predict dataset categories?

Model revisions, thresholds, and evaluation settings are pinned in
[configs/final.json](configs/final.json). Embedding and annotation caches can be
imported from external directories; validated copies and new outputs are stored
in the benchmark's own workspace.

## Methods and datasets

| Method ID | Model or implementation | Concepts | Activation threshold |
|---|---|---:|---:|
| `uce-gemma` | [klpeng/uce-gemma](https://huggingface.co/klpeng/uce-gemma) | 62,311 | > 0.92278 |
| `llama-nemotron-uce` | [klpeng/llama-nemotron-uce](https://huggingface.co/klpeng/llama-nemotron-uce) | 64,735 | > 0.91293 |
| `uce-gemini` | [klpeng/uce-gemini](https://huggingface.co/klpeng/uce-gemini) | 69,397 | > 0.05 |
| `hypothesaes` | [HypotheSAEs](https://github.com/rmovva/HypotheSAEs) | 128 per dataset | > 0 |
| `tsae` | [Temporal SAEs](https://huggingface.co/alex-oesterling/temporal-saes), trainer 0 | 9,270 merged labels | > 1e-6 |

Counts describe the pinned configurations. The three UCE methods use their
published dictionaries; HypotheSAEs learns dataset-specific features and labels;
T-SAE uses pretrained features with default descriptions.

| Dataset ID | Prediction categories |
|---|---|
| `political_tweets` | Democrat / Republican |
| `math` | Algebra / geometry / number theory / discrete mathematics |
| `rotten_tomatoes` | Negative / positive sentiment |
| `rlhf_helpful` | Chosen / rejected responses |
| `rlhf_harmless` | Chosen / rejected responses |
| `news` | World / Sports / Business / Sci/Tech |

See the [evaluation protocol](docs/protocol.md) for dataset sources, preprocessing,
selection rules, model settings, and metric definitions.

## Installation

Run the commands below from the repository root with Python 3.11 or later.
Install the analysis, benchmark, and API dependencies:

```bash
python -m pip install -e '.[benchmarks,api]'
python benchmarks/run.py plan
```

`plan` displays the configured methods, paths, and saved stages without downloading
models or making API requests. The installed package also provides `uce`,
`python -m uce`, and `python -m uce.benchmarks` with the same arguments.

Use separate environments for incompatible model dependencies. Install the
UCE with the `benchmarks` extra in each environment, then the corresponding
requirements file:

| Method | Requirements | Runtime notes |
|---|---|---|
| UCE Gemma | [gemma.txt](requirements/gemma.txt) | Transformers 5.20.2 |
| Llama Nemotron UCE | [llama.txt](requirements/llama.txt) | Reference runtime: Linux, Python 3.10, Torch 2.7.1, Transformers 4.57.1; choose a CPU/CUDA Torch wheel |
| UCE Gemini | [gemini.txt](requirements/gemini.txt) | Local concept-head inference on cached embeddings |
| HypotheSAEs | [hypothesaes.txt](requirements/hypothesaes.txt) | Python 3.10–3.13; pinned upstream Git revision |
| T-SAE | [tsae.txt](requirements/tsae.txt) | Hugging Face access to Gemma-2-2B is required |

Set `GEMINI_API_KEY` to generate embeddings and `OPENAI_API_KEY` for interpretation
or annotation. Paid requests require `--allow-paid` on the relevant command.
The API SDKs require Python 3.11 or later. Python 3.10 inference environments,
including the Llama reference runtime, can install `.[benchmarks]` without the
`api` extra; use a separate API environment for embeddings and judgments.

## Run the benchmark

### 1. Prepare shared splits

Build splits from the pinned upstream dataset revisions:

```bash
python benchmarks/run.py prepare-data --rebuild-from-hub
```

Alternatively, import saved splits without changing their contents:

```bash
python benchmarks/run.py prepare-data --source-data /path/to/splits
```

A split directory contains `<dataset>/train.csv` and `test.csv`, each with
`text`, `category`, and `group_id` columns. The suite validates train/test
separation and RLHF response pairs, then records hashes and row counts. Use the
same frozen files for every method and retain them with the run provenance.

### 2. Prepare Gemini embeddings

Generate missing embeddings:

```bash
python benchmarks/run.py embeddings --allow-paid
```

This uses `gemini-embedding-2` with 3,072 dimensions, the prefix
`title: none | text: `, and no task-type field. Each document is supplied as a
separate `Content` object; returned vectors receive no additional normalization.
Completed batches resume after interruption.

To import compatible embeddings instead:

```bash
python benchmarks/run.py embeddings --embedding-cache /path/to/embedding-cache
```

Without `--allow-paid`, missing batches stop the command rather than triggering
requests. UCE Gemini and HypotheSAEs consume the same adopted embeddings.
See [cache formats and compatibility](docs/cache-formats.md) for supported layouts.

### 3. Encode texts and train the baseline

Run each command in its method's environment:

```bash
python benchmarks/run.py encode --methods uce-gemma
python benchmarks/run.py encode --methods llama-nemotron-uce --device cuda --batch-size 8
python benchmarks/run.py encode --methods uce-gemini
python benchmarks/run.py encode --methods tsae --batch-size 1
python benchmarks/run.py train --methods hypothesaes
```

Device selection defaults to CUDA, then MPS, then CPU. Llama supports CUDA or CPU;
pass `--device cpu` when running it without CUDA. UCE inference uses the loaders
from the pinned model repositories. Activations are saved as sparse continuous
scores so the fidelity calculation can rank examples.

Default encoding batch sizes are 32 for UCE Gemma and UCE Gemini, 8 for Llama,
and 1 for T-SAE. Override them with `--batch-size`.

Generate and score training-based HypotheSAEs feature descriptions:

```bash
python benchmarks/run.py interpret --methods hypothesaes --allow-paid --concurrency 32
```

Compatible weights, activations, and interpretations can also be imported with
`import-artifacts`; see the [cache guide](docs/cache-formats.md#model-artifacts).

### 4. Select hypotheses and annotate

```bash
python benchmarks/run.py select
python benchmarks/run.py reuse-annotations --annotation-cache /path/to/annotation-cache
python benchmarks/run.py estimate
```

Selection uses training data only. Annotation reuse matches exact labels and
frozen dataset rows, with the same prompt and judge configuration, even when
concept IDs differ. `estimate` reports remaining requests and approximate cost
using the rates configured in `final.json`.

When ready to request the remaining judgments:

```bash
python benchmarks/run.py annotate --allow-paid --concurrency 32
```

Annotation resumes saved progress and reuses matching judgments completed by
other methods in the same run. Lower `--concurrency` to limit simultaneous requests.

### 5. Measure and report

```bash
python benchmarks/run.py measure
python benchmarks/run.py report
```

These commands make no API requests. Measurement requires a saved attempt for
every selected text/concept pair. Unanswered judgments remain distinct from No;
regression exclusions and input hashes are recorded with the results.

Reports include overall and per-dataset comparisons in CSV, Markdown, and colored
LaTeX. Overall metrics weight the included datasets equally. LaTeX requires
`xcolor` with its `table` option and `graphicx`.

## Configuration and outputs

Default workspace layout:

```text
benchmarks/data/<dataset>/{train,test}.csv
benchmarks/cache/gemini_embeddings/<dataset>/
benchmarks/runs/final/config.json
benchmarks/runs/final/splits.json
benchmarks/runs/final/<method>/<dataset>/
benchmarks/runs/final/comparison/{overall,by_dataset}.{csv,md,tex}
```

Use `--datasets news` on each stage for a smaller run, or `--methods METHOD` to
select a method. Override paths with `--config`, `--data-dir`, `--cache-dir`, and
`--output-dir`. Paths in a configuration file are relative to that file; CLI paths
are relative to the working directory. Changing the evaluation configuration
requires a new output directory.

External cache roots are read-only. Embedding compatibility includes input hashes,
request formatting, dimensions, and vector-content fingerprints. Model-artifact
reuse also checks checkpoint and inference settings. Exact API outputs can vary
over time, so retain the adopted cache and its provenance for reproduction.

Data, bulk caches, run outputs, environments, and credentials are excluded from
Git. To publish results, include the compact comparison tables, frozen
configuration, measurement provenance, and exclusion counts. A separate
[historical results snapshot](../results/README.md) includes compact tables and
measurement records; the runner's default workspace starts empty.

## Tests

Install the development extra and run the offline tests:

```bash
python -m pip install -e '.[benchmarks,api,dev]'
PYTHONPATH=src python -m pytest benchmarks/tests -q
```

Tests cover split isolation, cache compatibility, annotation remapping, missing
judgments, paired regression, model-adapter score semantics, and standalone operation.
