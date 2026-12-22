# Models, baselines, and datasets

The repository's MIT license covers its code. Downloads and installed
dependencies have separate licenses and access conditions. No model weights or
source dataset texts are bundled in this repository.

## Models and baseline integrations

| Component | Source | Use |
|---|---|---|
| UCE Gemma | [klpeng/uce-gemma](https://huggingface.co/klpeng/uce-gemma) | Published encoder and concept dictionary |
| Llama Nemotron UCE | [klpeng/llama-nemotron-uce](https://huggingface.co/klpeng/llama-nemotron-uce) | Published encoder and concept dictionary |
| UCE Gemini | [klpeng/uce-gemini](https://huggingface.co/klpeng/uce-gemini) | Published concept head and dictionary |
| Gemini embeddings | Google Gemini API | Embeddings used by UCE Gemini and HypotheSAEs |
| HypotheSAEs | [rmovva/HypotheSAEs](https://github.com/rmovva/HypotheSAEs/tree/706d8979c71befe8e3151f51a8d4dbf87d4d7e41) | Installed upstream SAE and interpretation utilities; local orchestration adapter |
| Temporal SAE | [AI4LIFE-GROUP/temporal-saes](https://github.com/AI4LIFE-GROUP/temporal-saes) and [published checkpoints](https://huggingface.co/alex-oesterling/temporal-saes) | Inference equation and checkpoint used by the local adapter |
| Gemma-2-2B | [google/gemma-2-2b](https://huggingface.co/google/gemma-2-2b) | T-SAE backbone |
| Annotation and interpretation | OpenAI API | Independent judgments and HypotheSAEs labels |

Exact model and baseline revisions are recorded in
[benchmarks/configs/final.json](benchmarks/configs/final.json). The benchmark
[protocol](benchmarks/docs/protocol.md) describes preprocessing, pooling,
selection, and API request settings. Consult each upstream source for its
license, model terms, and citation instructions.

## Dataset sources

| Dataset | Source |
|---|---|
| Political tweets | [Jacobvs/PoliticalTweets](https://huggingface.co/datasets/Jacobvs/PoliticalTweets) |
| Math | [ShadenA/MathNet](https://huggingface.co/datasets/ShadenA/MathNet) |
| Rotten Tomatoes | [cornell-movie-review-data/rotten_tomatoes](https://huggingface.co/datasets/cornell-movie-review-data/rotten_tomatoes) |
| RLHF Helpful and Harmless | [Anthropic/hh-rlhf](https://huggingface.co/datasets/Anthropic/hh-rlhf) |
| News benchmarks | [fancyzhx/ag_news](https://huggingface.co/datasets/fancyzhx/ag_news) |
| Headline-only quickstart | [sh0416/ag_news](https://huggingface.co/datasets/sh0416/ag_news), using its separate title field |

Dataset revisions and preprocessing are pinned in
[dataset_builders.py](src/uce/benchmarks/dataset_builders.py). Obtain datasets
from their sources and follow the applicable terms. Any separately distributed
split files, annotations, or activation caches need their own redistribution
review; their availability is not implied by the code license.
