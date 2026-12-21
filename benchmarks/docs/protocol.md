# Evaluation protocol

This protocol evaluates whether automatically labeled concept features support
statistical analysis across datasets. It separates training-based hypothesis
selection from test judgments and measurement.

## Datasets and splits

| Dataset | Source | Categories |
|---|---|---|
| Political tweets | `Jacobvs/PoliticalTweets` | Democrat, Republican |
| Math | `ShadenA/MathNet` | Algebra, geometry, number theory, discrete mathematics |
| Rotten Tomatoes | `cornell-movie-review-data/rotten_tomatoes` | Negative, positive |
| RLHF Helpful | `Anthropic/hh-rlhf`, helpful-base | Chosen, rejected |
| RLHF Harmless | `Anthropic/hh-rlhf`, harmless-base | Chosen, rejected |
| News | `fancyzhx/ag_news` | World, Sports, Business, Sci/Tech |

Upstream revisions are pinned in [dataset_builders.py](../../src/uce/benchmarks/dataset_builders.py).
The builder uses seed 42, normalizes whitespace, limits texts to 180 words, and
excludes short or duplicate examples. Math examples must be text-only problems
with one mapped topic. RLHF examples use final assistant responses and preserve
chosen/rejected pairs and shared prompts across splitting.

The builder targets 2,000 examples per category per split, or 10,000 for RLHF.
It reports shortfalls when fewer examples are available. Imported frozen splits
are authoritative for reproducing a particular run; rebuilding from upstream
sources is a separate input set unless the saved hashes match.

Every method uses the same saved train/test CSVs. Validation checks required
columns, nonempty texts, train/test text separation, and RLHF pair integrity.

## Model configurations

Exact revisions and thresholds are in [final.json](../configs/final.json).

- **UCE Gemma and Llama Nemotron UCE:** use their published text loaders and
  preprocessing, with continuous scores (`binary=False`). The concept head ranks
  the top 128 among the released features. No additional F1 filter is applied.
- **UCE Gemini:** uses the published concept head on stable `gemini-embedding-2`
  vectors. Each text is prefixed with `title: none | text: `, passed in its own
  `Content` object, and requested at 3,072 dimensions without a task-type field.
  Vectors are stored as float32 without extra normalization. This follows the
  release README's stable-model example. The checkpoint's historical fidelity
  metadata was measured with preview training embeddings; it is not a new
  validation of this embedding recipe on these datasets.
- **HypotheSAEs:** trains a separate top-k SAE per dataset on the adopted Gemini
  training embeddings. Defaults are 128 features, k=8, seed 42, a group-level
  90/10 train/validation split, batch size 256, learning rate 0.0005, at most
  100 epochs, and patience 3. It retains the stopping-epoch checkpoint, following
  the pinned upstream implementation. Test embeddings are encoded after training.
- **T-SAE:** uses Gemma-2-2B, decoder layer 12, and `trainer_0` from the pinned
  Temporal SAE repository. It applies the learned threshold to per-token
  nonnegative scores, excludes BOS and padding, and max-pools over tokens.
  Descriptions equal after whitespace normalization and lowercasing are merged
  by max-pooling. The shortest description is retained, with original feature ID
  breaking ties. The token limit is 8,192; inference stops after the selected layer.

Published model loaders determine precision and text processing for UCE inference.
The run records environments, source hashes, and activation provenance. T-SAE
records its layer, pooling, token limit, and runtime settings. Hardware and
precision can affect scores near thresholds.

## Training-only selection and interpretation

For each dataset category, select up to 20 concepts ranked by the lower 99%
confidence bound of the category-minus-rest training prevalence difference,
requiring at least 10 activations. Activation uses strict comparison against the
configured method threshold. HypotheSAEs features are active at raw score > 0;
T-SAE features are active at score > 1e-6.

The UCE dictionaries and T-SAE descriptions are fixed. HypotheSAEs interprets each
distinct selected feature using three candidate descriptions. Each candidate
uses up to 10 high-activation and 10 zero-activation training examples. Candidate
scoring uses up to 50 active and 50 inactive training examples, with the same
scoring set across candidates for a feature. Highest training F1 wins; candidate
order breaks ties. The interpretation and scoring models are configured in
`final.json`. Test judgments never choose hypotheses or descriptions.

## Test annotation

The judge checks each distinct selected label against each test text using the
[bundled prompt](../../src/uce/benchmarks/annotation_prompt.txt). The default judge is
`gpt-6-luna` with reasoning effort `none`. A concept selected for several
categories is judged once per text.

Compatible judgments are reused by exact label and frozen text row, not native
concept ID. The full prompt, judge model, reasoning effort, and ordered dataset
must match. See [cache compatibility](cache-formats.md#annotations).

Provider blocks and unparsed responses are saved as unanswered, never converted
to No. Saved attempts resume without repeating those requests. Measurement
requires an attempt for every requested pair. The suite applies no manual
annotation override by default.

## Metrics

| Goal | Reported metric | Definition |
|---|---|---|
| Claim fidelity | Significant correct (%) | Fraction of evaluated category–concept hypotheses with positive test annotation prevalence difference and adjusted p ≤ 0.05 |
| Claim fidelity | Significant incorrect (%) | Fraction with negative difference and adjusted p < 0.05 |
| Label fidelity | Top-50 balanced F1 | Activation predictions versus valid Yes/No judgments on up to 50 highest-scoring active texts and equally many sampled inactive texts |
| Expressivity | CV explained variance (%) | Five-fold OLS predicting category jointly from all selected concept annotations |

Claim tests use two-sided Fisher exact tests and Bonferroni correction for the
configured 20 hypotheses per category. Unanswered judgments are excluded from
prevalence calculations; hypotheses with undefined comparisons are excluded
from metric denominators. Zero effects remain in the denominator.

Label fidelity averages distinct concepts with defined scores. Inactive examples
are sampled with seed 0, and active score ties use text ID order. Concepts without
both active and inactive examples receive an undefined F1 and are counted in
measurement diagnostics.

Expressivity uses out-of-fold predictions from OLS on one-hot category targets,
with equal weight across categories. RLHF groups remain in the same fold.
Under the default complete-case policy, a text with any missing selected judgment
is excluded, together with its paired RLHF response when applicable. Exclusion
counts are reported; missing answers are not imputed.

Overall metrics weight the included datasets equally. LLM annotations can contain
errors. Differences in the tables are descriptive unless a separate statistical
comparison is performed. LaTeX color scales compare performance within each row;
they do not indicate statistical significance.
