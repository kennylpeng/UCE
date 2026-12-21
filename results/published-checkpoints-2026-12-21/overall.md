| Dataset | Metric | uce-gemma | llama-nemotron-uce | uce-gemini | hypothesaes | tsae |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Overall | Significant correct (%) | 81.0 | 83.1 | 76.9 | 80.0 | 71.9 |
| Overall | Significant incorrect (%) | 0.8 | 1.5 | 4.0 | 3.3 | 4.0 |
| Overall | Top-50 balanced F1 | 0.854 | 0.862 | 0.794 | 0.857 | 0.707 |
| Overall | CV explained variance (%) | 38.46 | 39.22 | 38.30 | 34.91 | 32.93 |

Latest published UCE checkpoints are pinned in config.json. Gemini uses stable embeddings with the retrieval-document prefix and no task-type field. All methods use the same saved splits and train-only hypothesis selection. Overall weights the included datasets equally. Significance uses Fisher tests with Bonferroni correction for 20 hypotheses per category. F1 averages defined distinct-concept scores. Five-fold OLS jointly predicts category from test concept judgments; RLHF pairs stay together. Missing annotations remain unanswered; no historical No override is applied. Regression missing policy: drop_incomplete_groups. Regression exclusions: llama-nemotron-uce/rlhf_helpful: 2 texts excluded. LaTeX gold denotes better values within each row; lower significant incorrect is better. Colors do not indicate statistical significance.
