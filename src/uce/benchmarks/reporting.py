"""Export the five-method comparison from provenance-checked measurements."""

import json

import numpy as np
import pandas as pd

from .context import sha256
from .metric_functions import latex_escape, latex_setting_header, metric_colors

METRICS = [
    ("Significant correct (%)", "significant_correct_fraction", 100, 1),
    ("Significant incorrect (%)", "significant_incorrect_fraction", 100, 1),
    ("Top-50 balanced F1", "top50_balanced_f1", 1, 3),
    ("CV explained variance (%)", "explained_variance", 100, 2),
]
LABELS = {
    "political_tweets": "Political tweets",
    "math": "Math",
    "rlhf_harmless": "RLHF Harmless",
    "rotten_tomatoes": "Rotten Tomatoes",
    "rlhf_helpful": "RLHF Helpful",
    "news": "News",
}


def run(ctx):
    rows = []
    exclusions = []
    for method in ctx.methods:
        own = []
        for name in ctx.datasets:
            folder = ctx.folder(method, name)
            record = json.loads((folder / "metrics.json").read_text())
            provenance = record["provenance"]
            files = {
                "test_sha256": ctx.split(name, "test"),
                "selection_sha256": folder / "train_enrichment.csv",
                "annotation_sha256": folder / "test_annotations.csv",
                "scores_sha256": folder / "test.npz",
            }
            if provenance["config"] != ctx.config or any(
                provenance[k] != sha256(p) for k, p in files.items()
            ):
                raise ValueError(f"Stale measurement: {method}/{name}; rerun measure")
            own.append(
                dict(dataset=name, method=method, **{key: record[key] for _, key, _, _ in METRICS})
            )
            if record["n_dropped"]:
                exclusions.append(f"{method}/{name}: {record['n_dropped']} texts excluded")
        rows += own
        rows.append(
            dict(
                dataset="Overall",
                method=method,
                **{key: np.mean([record[key] for record in own]) for _, key, _, _ in METRICS},
            )
        )
    results = pd.DataFrame(rows)
    cfg = ctx.config
    notes = (
        "Latest published UCE checkpoints are pinned in config.json. Gemini uses stable embeddings "
        "with the retrieval-document prefix and no task-type field. All methods use the same saved splits "
        "and train-only hypothesis selection. Overall weights the included datasets equally. "
        "Significance uses Fisher tests with Bonferroni correction for "
        + str(cfg["selection"]["top_n"])
        + " hypotheses per category. F1 averages defined distinct-concept scores. Five-fold OLS jointly "
        "predicts category from test concept judgments; RLHF pairs stay together. Missing annotations "
        "remain unanswered; no historical No override is applied. Regression missing policy: "
        + cfg["regression_missing"]
        + ". "
        + "Regression exclusions: "
        + ("; ".join(exclusions) if exclusions else "none")
        + ". "
        "LaTeX gold denotes better values within each row; lower significant incorrect is better. "
        "Colors do not indicate statistical significance."
    )
    output = ctx.output / "comparison"
    output.mkdir(parents=True, exist_ok=True)
    for basename, scope in [("overall", ["Overall"]), ("by_dataset", [*ctx.datasets, "Overall"])]:
        numeric = []
        formatted = []
        tex = []
        for dataset in scope:
            values = results[results.dataset.eq(dataset)].set_index("method").loc[ctx.methods]
            for label, key, scale, decimals in METRICS:
                scores = values[key].to_numpy() * scale
                cells = [
                    f"{score:.{decimals}f}" if np.isfinite(score) else "--" for score in scores
                ]
                prefix = [LABELS.get(dataset, dataset), label]
                numeric.append([*prefix, *scores])
                formatted.append([*prefix, *cells])
                colors = metric_colors(scores, key == "significant_incorrect_fraction")
                tex.append(
                    " & ".join(
                        [
                            *(latex_escape(x) for x in prefix),
                            *[
                                r"\cellcolor[HTML]{" + color + "}" + value
                                for color, value in zip(colors, cells)
                            ],
                        ]
                    )
                    + r" \\"
                )
        columns = ["Dataset", "Metric", *ctx.methods]
        pd.DataFrame(numeric, columns=columns).to_csv(output / f"{basename}.csv", index=False)
        md = [
            "| " + " | ".join(columns) + " |",
            "| " + " | ".join(["---", "---", *["---:"] * len(ctx.methods)]) + " |",
        ]
        md += ["| " + " | ".join(row) + " |" for row in formatted]
        (output / f"{basename}.md").write_text("\n".join(md) + "\n\n" + notes + "\n")
        lines = [
            r"% Requires xcolor with table option and graphicx.",
            r"\begin{table}[p]",
            r"\centering",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{ll" + "r" * len(ctx.methods) + "}",
            " & ".join(["Dataset", "Metric", *[latex_setting_header(x) for x in ctx.methods]])
            + r" \\",
            r"\hline",
            *tex,
            r"\end{tabular}}",
            r"\caption{" + latex_escape(notes) + "}",
            r"\end{table}",
        ]
        (output / f"{basename}.tex").write_text("\n".join(lines) + "\n")
    print(f"Exported comparison tables: {output}", flush=True)
