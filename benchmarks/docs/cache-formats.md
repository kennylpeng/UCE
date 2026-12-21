# Cache formats and compatibility

External cache directories are inputs. Compatible files are copied into the
benchmark workspace, and their source paths and hashes are recorded. Cache and
output directories must be disjoint from external input roots.

## Gemini embeddings

Pass an embedding root containing one directory per dataset:

```text
embedding-root/
    news/
        train.embeddings.json
        test.embeddings.json
        train_embeddings/00000000.npy
        train_embeddings/00000032.npy
        ...
        test_embeddings/00000000.npy
        ...
```

The directory for a single dataset is also accepted. Batch filenames identify
the starting CSV row; the final batch may be shorter. The default layout uses
32 rows per batch and 3,072 columns. Arrays must contain finite floating-point
values, in CSV row order.

Each split's manifest identifies its input and recipe, for example:

```json
{
  "source_sha256": "<SHA-256 of the exact train.csv bytes>",
  "embedding_model": "gemini-embedding-2",
  "prefix": "title: none | text: ",
  "task_type": null,
  "dimensions": 3072,
  "normalized": false,
  "batch_size": 32
}
```

An omitted `task_type` metadata key also represents no task-type field.
`normalized: false` means no additional normalization was applied after the API
returned the vectors. The importer also accepts these fields in
`train.encoding.json` / `test.encoding.json` when embeddings and activations were
recorded together.

```bash
python benchmarks/run.py embeddings \
  --embedding-cache /path/to/embedding-root
```

Repeat `--embedding-cache` to search multiple roots in order. Already adopted
local batches win, followed by compatible external batches. Missing batches
require an explicit `--allow-paid` to generate. Shape and finite-value checks
apply to both imported and newly generated batches.

The adopted cache records hashes of the actual batch contents. Equal request
settings do not establish equal vectors: an API may return different outputs
over time. HypotheSAEs training and UCE Gemini inference use the same adopted
vector set in a run. Changing that set invalidates dependent artifacts.

## Annotations

An annotation root can contain dataset directories directly or method/dataset
subdirectories. A single annotation CSV is also accepted:

```text
annotation-root/
    <dataset>/test_annotations.csv
    <dataset>/test_annotations.metadata.json
```

```bash
python benchmarks/run.py reuse-annotations \
  --annotation-cache /path/to/first-root \
  --annotation-cache /path/to/second-root
```

Required CSV columns:

| Column | Meaning |
|---|---|
| `text_id` | Zero-based row index in the corresponding test CSV |
| `concept_id` | Concept ID in the source run |
| `concept_label` | Exact label presented to the judge |
| `decision` | `Yes`, `No`, or an unanswered value |
| `explanation` | Saved explanation, possibly empty |
| `response` | Saved raw response or error record |

The companion metadata must match the destination judge's `model`,
`reasoning_effort`, full `prompt` template, and `dataset_sha256`. The dataset hash
uses the canonical serialization implemented by the annotation runner:

```python
import hashlib
import pandas

frame = pandas.read_csv(test_csv, keep_default_na=False, dtype={"text": str})
dataset_sha256 = hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest()
```

This includes the ordered dataset rows and their columns. Reordered rows are
rejected by this adapter rather than matched using potentially incorrect IDs.
Native concept IDs may differ: exact matching labels are remapped to the
destination IDs. Label case, punctuation, and whitespace are significant because
they form part of the judge's prompt.

Existing destination records take priority. Otherwise, explicit external roots
are searched in their supplied order, followed by other methods' annotations
within the current run. The first compatible answer wins. Reuse is idempotent
and records source hashes, copied counts, and skipped-source reasons in
`test_annotations.reuse.json`.

Unanswered or blocked attempts are preserved and not retried automatically.
They remain excluded from Yes/No metrics. No cache-import operation converts
them to No.

## Model artifacts

Supply a root for each method using `--artifact-cache METHOD=PATH`:

```bash
python benchmarks/run.py import-artifacts --methods hypothesaes tsae \
  --artifact-cache hypothesaes=/path/to/hypothesaes \
  --artifact-cache tsae=/path/to/tsae
```

A model-artifact root contains `<dataset>/train.npz`, `test.npz`, and their
encoding metadata. UCE/T-SAE dictionaries live at the method root;
HypotheSAEs dictionaries are dataset-specific.

For UCE caches, import checks the exact pinned model revision, dictionary,
source split, sparse matrix shape, and continuous-score provenance. UCE Gemini
also checks embedding contents. Different dictionary sizes or reordered model
releases require recomputing activations; remapping a saved sparse top-k matrix
is not equivalent to rerunning top-k selection.

HypotheSAEs import checks its training configuration, checkpoint checksum,
source splits, and original embedding contents. Cached interpretations require
matching interpretation/scoring settings and the source activation hash.
T-SAE import checks both checkpoint revisions, layer, token limit, pooling,
threshold, and dictionary. Imports record provenance in the destination workspace;
a rejected source prints its incompatibility reason.

To compute activations remotely, use the same pinned configuration and frozen
splits on the remote machine. Copy the resulting method directory back and pass
it as an artifact root. Local path names may differ; input and artifact contents
are validated.
