# Published-checkpoint benchmark snapshot

This snapshot preserves the existing six-dataset results for UCE Gemma,
Llama Nemotron UCE, UCE Gemini, HypotheSAEs, and T-SAE. It was assembled on
December 21, 2026; packaging did not run inference or request annotations.

## Contents

- `overall.{csv,md,tex}` and `by_dataset.{csv,md,tex}`: comparison tables.
- `config.json`: evaluation settings, including exact model revisions.
- `splits.json`: ordered input-file hashes and row counts for train/test splits.
- `metrics/<method>/<dataset>/metrics.json`: 30 original measurement records
  containing metric values, exclusions, input hashes, runtime versions, and
  source hashes from the producing environment.
- `manifest.json`: SHA-256 checksums of the snapshot's result artifacts.

Overall metrics weight the six datasets equally. Significant correct and
incorrect refer to the category–concept hypothesis tests defined in the
[protocol](../../benchmarks/docs/protocol.md); they are not significance tests
between models. Report colors indicate relative values, not statistical
significance between methods.

Two Llama RLHF Helpful test texts were excluded from regression because their
pair had an incomplete annotation vector. Other method/dataset combinations
report no regression exclusions. Unanswered judgments were not converted to No.

## Reproduction limits

These are historical measurements, not a claim that a fresh API run returns
identical vectors or judgments. Exact replay requires the original frozen
splits, embeddings, activations, and annotations, which are not bundled here.
Rebuilding upstream data is a separate input set unless its hashes match.
Changing the judge, interpreter, or embedding recipe also defines a new run.

The original records identify the analysis-library files used by the producing
environment. That environment's `explorer.py` and `modeling.py` differ from the
source packaged in this repository, and its library included a separate
`risk.py` module. Their recorded hashes and historical package names are retained rather than
rewritten. This release uses the distribution and import name `uce`.
Consult `validation.json` for the offline check of training-hypothesis selection
using the packaged library and original saved inputs. This check does not
rerun inference, annotations, or end-to-end measurement.

Use the [benchmark runner](../../benchmarks/README.md) to produce a new run with
its own provenance. Independently inspect source/runtime differences before
designating this historical snapshot as the exact reproducible result of a
release tag.
