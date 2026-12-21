"""Select train-only hypotheses with one shared statistical procedure."""

import json

import pandas as pd
from scipy import sparse
from uce import ConceptExplorer

from . import activations, datasets
from .context import same_json, save_json, sha256


def run(ctx, method):
    cfg = ctx.config["selection"]
    threshold = ctx.config["methods"][method]["threshold"]
    for name in ctx.datasets:
        folder = ctx.folder(method, name)
        source = ctx.split(name, "train")
        frame = datasets.read(source)
        scores = sparse.load_npz(folder / "train.npz")
        if method == "hypothesaes":
            from .methods.hypothesaes import common

            common.configure(ctx, name)
            common.check_run()
            common.record_activations()
            dictionary = {i: {"label": f"SAE feature {i}"} for i in range(scores.shape[1])}
            if ctx.dictionary(method, name).exists():
                dictionary.update(activations.dictionary(ctx, method, name))
        else:
            activations.verify_saved(ctx, method, source)
            dictionary = activations.dictionary(ctx, method, name)
        explorer = ConceptExplorer(scores > threshold, frame.text.tolist(), dictionary)
        results = explorer.enrichment(
            frame.category.to_numpy(),
            metric="difference",
            top_n=cfg["top_n"],
            min_count=cfg["min_count"],
            confidence_level=cfg["confidence_level"],
        )
        selected = pd.concat(
            [
                pd.DataFrame(value["data"]).assign(category=category)
                for category, value in results.items()
            ],
            ignore_index=True,
        )
        if selected.empty:
            raise ValueError(f"No eligible hypotheses: {method}/{name}")
        if method == "hypothesaes" and selected.concept_label.str.startswith("SAE feature ").any():
            raise ValueError(
                "HypotheSAEs features need interpretations; run interpret --allow-paid or import compatible interpretations"
            )
        provenance = dict(
            selection=cfg,
            threshold=threshold,
            train_sha256=sha256(source),
            activations_sha256=sha256(folder / "train.npz"),
            dictionary_sha256=sha256(ctx.dictionary(method, name)),
        )
        manifest = folder / "selection.json"
        same_json(provenance, manifest)
        if (folder / "train_enrichment.csv").exists():
            existing = pd.read_csv(folder / "train_enrichment.csv")
            if set(zip(existing.category, existing.concept_id)) != set(
                zip(selected.category, selected.concept_id)
            ):
                raise ValueError("Existing selection differs; choose a new run directory")
        selected.to_csv(folder / "train_enrichment.csv", index=False)
        save_json(provenance, manifest)
        print(f"{method}/{name}: selected {len(selected)} category/concept hypotheses", flush=True)


def validate(ctx, method, name):
    folder = ctx.folder(method, name)
    expected = dict(
        selection=ctx.config["selection"],
        threshold=ctx.config["methods"][method]["threshold"],
        train_sha256=sha256(ctx.split(name, "train")),
        activations_sha256=sha256(folder / "train.npz"),
        dictionary_sha256=sha256(ctx.dictionary(method, name)),
    )
    manifest = folder / "selection.json"
    if not manifest.exists() or json.loads(manifest.read_text()) != expected:
        raise ValueError(f"Missing or stale selection provenance: {method}/{name}; run select")
