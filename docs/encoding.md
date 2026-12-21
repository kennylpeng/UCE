# Encoding texts and loading cached activations

ConceptExplorer analyzes binary encodings. The upstream UCE package supplies
text encoding and the concept dictionary. Use the same model revision for both.

## Encode with UCE-Gemma

Install the model's dependencies separately from the analysis package:

```bash
pip install -e '.[notebooks]'
```

Download the pinned model package and install its `requirements.txt`:

```python
from huggingface_hub import snapshot_download

revision = '250b1e7efac4fc1ff47532fa998bb753738daa73'
model_dir = snapshot_download('klpeng/uce-gemma', revision=revision)
print(model_dir)  # Then run: pip install -r <model_dir>/requirements.txt
```

Load the model and encode documents:

```python
import sys
import torch
from scipy import sparse
from uce import ConceptExplorer

sys.path.insert(0, model_dir)
from uce_gemma import UCEGemma

device = 'cuda' if torch.cuda.is_available() else (
    'mps' if torch.backends.mps.is_available() else 'cpu'
)
model = UCEGemma.from_pretrained(model_dir, device=device)
texts = ['The election results were announced.', 'A poem about the sea.']
Z = model.encode(texts, batch_size=16, binary=True)
E = ConceptExplorer(Z, texts, model.concept_dict)
sparse.save_npz('uce_gemma_binary.npz', Z)
```

The encoder returns a boolean sparse matrix at its default activation threshold.
ConceptExplorer accepts these binary encodings directly. For older continuous
score caches, apply the appropriate encoder threshold first, for example
`binary = scores > 0.92` for UCE-Gemma-80k; nonbinary values are rejected.
On MPS, start with a small batch size to limit shared-memory use. Larger batches
and long documents can increase padding and memory pressure substantially.

## Load cached activations without model weights

UCE supplies standalone Python modules. Download the dictionary runtime modules,
then load metadata from the same revision as your activations:

```python
import sys
from huggingface_hub import snapshot_download
from scipy import sparse
from uce import ConceptExplorer

repo_id = 'klpeng/uce-gemma'
revision = '250b1e7efac4fc1ff47532fa998bb753738daa73'
runtime_dir = snapshot_download(
    repo_id, revision=revision,
    allow_patterns=['uce_gemma.py', 'concept_metadata.py'],
)
sys.path.insert(0, runtime_dir)
from uce_gemma import load_concept_dict

concept_dict = load_concept_dict(repo_id, revision=revision)
Z = sparse.load_npz('uce_gemma_binary.npz')
# texts must be loaded in exactly the order used for encoding.
E = ConceptExplorer(Z, texts, concept_dict)
```

Dictionary keys identify matrix columns. Historical `feature_id` metadata does
not replace those keys. Optional fidelity fields may be missing or `None`.
The upstream loader supports `include_fidelity=False` and local model directories;
see the [UCE dictionary API](https://huggingface.co/klpeng/uce-gemma#concept-dictionary).

Keep the texts, concept dictionary, model revision, and preprocessing settings
with saved activations. The [benchmark suite](../benchmarks/README.md) provides
shared splitting, batch encoding, and compatible cache imports for six datasets.

## Gemma-2-2B + Temporal SAE

The benchmark runner supports `encode --methods tsae`, using pinned
Gemma-2-2B layer-12 activations and the released T-SAE checkpoint with default
feature labels. It excludes BOS/padding, max-pools token activations, and merges
features with whitespace/case-equivalent labels. Binary document presence uses
`score > 1e-6`, so pass `ConceptExplorer(scores > 1e-6, texts, concept_dict)`
when loading these continuous score caches. See the
[benchmark setup and commands](../benchmarks/README.md) for dependencies,
resumable encoding, and the hypothesis evaluation workflow.
