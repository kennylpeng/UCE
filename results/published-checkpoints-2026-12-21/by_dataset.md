| Dataset | Metric | uce-gemma | llama-nemotron-uce | uce-gemini | hypothesaes | tsae |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Political tweets | Significant correct (%) | 85.0 | 90.0 | 82.5 | 80.0 | 57.5 |
| Political tweets | Significant incorrect (%) | 0.0 | 0.0 | 2.5 | 5.0 | 5.0 |
| Political tweets | Top-50 balanced F1 | 0.924 | 0.911 | 0.914 | 0.840 | 0.689 |
| Political tweets | CV explained variance (%) | 23.71 | 24.17 | 21.05 | 26.26 | 17.59 |
| Math | Significant correct (%) | 95.0 | 95.0 | 93.8 | 95.0 | 77.5 |
| Math | Significant incorrect (%) | 0.0 | 0.0 | 1.2 | 1.2 | 1.2 |
| Math | Top-50 balanced F1 | 0.853 | 0.859 | 0.845 | 0.912 | 0.681 |
| Math | CV explained variance (%) | 70.32 | 71.68 | 72.13 | 69.05 | 52.86 |
| RLHF Harmless | Significant correct (%) | 72.5 | 77.5 | 72.5 | 77.5 | 62.5 |
| RLHF Harmless | Significant incorrect (%) | 0.0 | 5.0 | 2.5 | 2.5 | 10.0 |
| RLHF Harmless | Top-50 balanced F1 | 0.828 | 0.845 | 0.630 | 0.867 | 0.751 |
| RLHF Harmless | CV explained variance (%) | 3.64 | 4.42 | 4.39 | 4.94 | 3.57 |
| Rotten Tomatoes | Significant correct (%) | 75.0 | 67.5 | 60.0 | 67.5 | 57.5 |
| Rotten Tomatoes | Significant incorrect (%) | 0.0 | 2.5 | 7.5 | 5.0 | 2.5 |
| Rotten Tomatoes | Top-50 balanced F1 | 0.761 | 0.784 | 0.807 | 0.809 | 0.603 |
| Rotten Tomatoes | CV explained variance (%) | 69.12 | 69.18 | 67.83 | 55.80 | 57.66 |
| RLHF Helpful | Significant correct (%) | 65.0 | 72.5 | 57.5 | 62.5 | 80.0 |
| RLHF Helpful | Significant incorrect (%) | 2.5 | 0.0 | 7.5 | 5.0 | 2.5 |
| RLHF Helpful | Top-50 balanced F1 | 0.846 | 0.853 | 0.665 | 0.895 | 0.687 |
| RLHF Helpful | CV explained variance (%) | 3.26 | 3.49 | 2.64 | 3.09 | 2.78 |
| News | Significant correct (%) | 93.8 | 96.2 | 95.0 | 97.5 | 96.2 |
| News | Significant incorrect (%) | 2.5 | 1.2 | 2.5 | 1.2 | 2.5 |
| News | Top-50 balanced F1 | 0.915 | 0.923 | 0.900 | 0.822 | 0.831 |
| News | CV explained variance (%) | 60.71 | 62.38 | 61.75 | 50.34 | 63.14 |
| Overall | Significant correct (%) | 81.0 | 83.1 | 76.9 | 80.0 | 71.9 |
| Overall | Significant incorrect (%) | 0.8 | 1.5 | 4.0 | 3.3 | 4.0 |
| Overall | Top-50 balanced F1 | 0.854 | 0.862 | 0.794 | 0.857 | 0.707 |
| Overall | CV explained variance (%) | 38.46 | 39.22 | 38.30 | 34.91 | 32.93 |

Latest published UCE checkpoints are pinned in config.json. Gemini uses stable embeddings with the retrieval-document prefix and no task-type field. All methods use the same saved splits and train-only hypothesis selection. Overall weights the included datasets equally. Significance uses Fisher tests with Bonferroni correction for 20 hypotheses per category. F1 averages defined distinct-concept scores. Five-fold OLS jointly predicts category from test concept judgments; RLHF pairs stay together. Missing annotations remain unanswered; no historical No override is applied. Regression missing policy: drop_incomplete_groups. Regression exclusions: llama-nemotron-uce/rlhf_helpful: 2 texts excluded. LaTeX gold denotes better values within each row; lower significant incorrect is better. Colors do not indicate statistical significance.
