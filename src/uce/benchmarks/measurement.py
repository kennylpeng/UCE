"""Measure from saved activations and annotations; never makes API calls."""

import pandas as pd

from . import activations, datasets
from .context import save_json, sha256
from .metric_functions import (
    explained_variance,
    measure_enrichment,
    measure_fidelity,
    prepare_annotations,
    summarize,
)


def run(ctx):
    cfg = ctx.config["selection"]
    from . import metric_functions

    metric_functions.N_HYPOTHESES = cfg["top_n"]
    for method in ctx.methods:
        for name in ctx.datasets:
            from .selection import validate as validate_selection

            validate_selection(ctx, method, name)
            from .annotations import inputs

            frame, concepts, prompt, annotation_file = inputs(ctx, method, name)
            from .annotation_requests import prepare_run

            _, _, attempted = prepare_run(frame, concepts, prompt, annotation_file)
            if len(attempted) != len(frame) * concepts.concept_id.nunique():
                raise ValueError(
                    f"Unattempted annotation pairs remain: {method}/{name}; annotate before measuring"
                )
            folder = ctx.folder(method, name)
            selected = folder / "train_enrichment.csv"
            annotation = folder / "test_annotations.csv"
            source = ctx.split(name, "test")
            if method == "hypothesaes":
                from .methods.hypothesaes import common

                common.configure(ctx, name)
                common.check_run()
                common.record_activations()
            else:
                activations.verify_saved(ctx, method, source)
            enrichment = measure_enrichment(ctx.data / name, selected, annotation)
            fidelity = measure_fidelity(
                ctx.data / name,
                folder,
                ctx.config["methods"][method]["threshold"],
                annotation,
                folder / "test.npz",
            )
            enrichment.to_csv(folder / "test_enrichment.csv", index=False)
            fidelity.to_csv(folder / "test_fidelity.csv", index=False)
            frame = datasets.read(source)
            answers = pd.read_csv(annotation, keep_default_na=False)
            ids = pd.read_csv(selected).concept_id.unique()
            retained, valid = prepare_annotations(
                frame,
                answers,
                ids,
                drop_incomplete=ctx.config["regression_missing"] == "drop_incomplete_groups",
            )
            value = explained_variance(retained, valid, ids)
            result = dict(
                dataset=name,
                method=method,
                **summarize(enrichment, fidelity),
                explained_variance=value,
                n_test=len(frame),
                n_used=len(retained),
                n_dropped=len(frame) - len(retained),
                hypotheses=len(enrichment),
                concepts=len(fidelity),
                undefined_f1=int(fidelity.top50_balanced_f1.isna().sum()),
                valid_annotation_pairs=int(valid.shape[0]),
                provenance=dict(
                    test_sha256=sha256(source),
                    selection_sha256=sha256(selected),
                    annotation_sha256=sha256(annotation),
                    scores_sha256=sha256(folder / "test.npz"),
                    config=ctx.config,
                    environment=ctx.environment(),
                    missing_policy=ctx.config["regression_missing"],
                ),
            )
            save_json(result, folder / "metrics.json")
            print(
                f"{method}/{name}: F1={result['top50_balanced_f1']:.3f}, CV EV={100 * value:.2f}%, excluded={result['n_dropped']}",
                flush=True,
            )
