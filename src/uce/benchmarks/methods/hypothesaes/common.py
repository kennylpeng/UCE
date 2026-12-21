"""Dataset-scoped HypotheSAEs paths and content-based resume validation."""

import json
import shutil

from scipy import sparse

from ... import datasets, embeddings
from ...context import save_json, sha256

BINARY_THRESHOLD = 0.0
CTX = None


def configure(ctx, name):
    global CTX, DATA, CACHE, OUTPUT, REVISION, M, K, SEED, VALIDATION_FRACTION
    global BATCH_SIZE, N_EPOCHS, LEARNING_RATE, PATIENCE
    CTX = ctx
    DATA = ctx.data / name
    CACHE = ctx.embedding_folder(name)
    OUTPUT = ctx.folder("hypothesaes", name)
    cfg = ctx.config["methods"]["hypothesaes"]
    REVISION = cfg["revision"]
    M = cfg["m"]
    K = cfg["k"]
    SEED = cfg["seed"]
    VALIDATION_FRACTION = cfg["validation_fraction"]
    BATCH_SIZE = cfg["batch_size"]
    N_EPOCHS = cfg["n_epochs"]
    LEARNING_RATE = cfg["learning_rate"]
    PATIENCE = cfg["patience"]


def read_split(split):
    return datasets.read(DATA / f"{split}.csv")


def settings():
    return dict(
        revision=REVISION,
        m=M,
        k=K,
        seed=SEED,
        validation_fraction=VALIDATION_FRACTION,
        batch_size=BATCH_SIZE,
        n_epochs=N_EPOCHS,
        learning_rate=LEARNING_RATE,
        patience=PATIENCE,
        embeddings={
            split: dict(
                recipe=embeddings.metadata(CTX, DATA / f"{split}.csv"),
                content_sha256=embeddings.fingerprint(CTX, DATA / f"{split}.csv"),
            )
            for split in ("train", "test")
        },
    )


def check_run():
    saved = json.loads((OUTPUT / "run.json").read_text())
    if saved["settings"] != settings():
        raise ValueError("HypotheSAEs inputs/training settings changed")
    if saved.get("checkpoint_sha256") != sha256(OUTPUT / "sae.pt"):
        raise ValueError("HypotheSAEs checkpoint changed")
    return saved


def load_embeddings(split):
    return embeddings.load(CTX, DATA / f"{split}.csv")


def link_test_csv():
    # New outputs remain portable; do not create links back into an external run.
    path = OUTPUT / "test.csv"
    source = DATA / "test.csv"
    if path.exists() and sha256(path) != sha256(source):
        raise ValueError("Output test texts changed")
    if not path.exists():
        shutil.copyfile(source, path)


def record_activations():
    from ... import activations

    for split in ("train", "test"):
        path = OUTPUT / f"{split}.npz"
        source = DATA / f"{split}.csv"
        expected = dict(
            schema_version=1,
            source_sha256=sha256(source),
            rows=len(read_split(split)),
            method="hypothesaes",
            method_config=CTX.config["methods"]["hypothesaes"],
            checkpoint_sha256=sha256(OUTPUT / "sae.pt"),
            embedding_sha256=embeddings.fingerprint(CTX, source),
        )
        manifest = OUTPUT / f"{split}.encoding.json"
        if manifest.exists():
            saved = json.loads(manifest.read_text())
            if saved["inputs"] != expected or saved["scores_sha256"] != sha256(path):
                raise ValueError("HypotheSAEs activation provenance changed")
        else:
            save_json(dict(inputs=expected, scores_sha256=sha256(path)), manifest)
        activations.validate(sparse.load_npz(path), expected["rows"], M)


def import_legacy():
    """Adopt a baseline only when its original embedding contents also match."""
    if (OUTPUT / "sae.pt").exists():
        return False
    from ...activations import candidate_folder

    expected = settings()
    for root in CTX.artifact_roots.get("hypothesaes", []):
        folder = candidate_folder(root, DATA.name)
        try:
            saved = json.loads((folder / "run.json").read_text())
            cfg = saved["settings"]
            for key, value in expected.items():
                if key != "embeddings" and cfg.get(key) != value:
                    raise ValueError(f"training setting differs: {key}")
            if saved.get("checkpoint_sha256") != sha256(folder / "sae.pt"):
                raise ValueError("checkpoint checksum differs")
            old_cache = folder.parent.parent / "gemini" / DATA.name
            for split in ("train", "test"):
                source = DATA / f"{split}.csv"
                recipe = embeddings.metadata(CTX, source)
                original = cfg["embeddings"][split]
                if "recipe" in original:
                    if original != expected["embeddings"][split]:
                        raise ValueError("embedding contents differ")
                else:
                    if any(original.get(key) != value for key, value in recipe.items()):
                        raise ValueError("embedding recipe differs")
                    embeddings.compatible_metadata(old_cache, source, recipe)
                    for (a, _), (b, _) in zip(
                        embeddings.batch_paths(CTX, source, old_cache),
                        embeddings.batch_paths(CTX, source),
                    ):
                        if sha256(a) != sha256(b):
                            raise ValueError("original embedding contents differ")
                from ...activations import validate

                validate(sparse.load_npz(folder / f"{split}.npz"), len(read_split(split)), M)
            interpretation = folder / "interpretation.metadata.json"
            if interpretation.exists():
                old = json.loads(interpretation.read_text())
                method = CTX.config["methods"]["hypothesaes"]
                checks = dict(
                    run_sha256=sha256(folder / "run.json"),
                    activations_sha256=sha256(folder / "train.npz"),
                    model=method["interpreter_model"],
                    reasoning_effort=method["interpreter_reasoning"],
                    n_candidates=method["candidates"],
                    n_examples=method["interpretation_examples"],
                    n_scoring_examples=method["scoring_examples"],
                    scoring_model=CTX.config["judge"]["model"],
                    scoring_reasoning_effort=CTX.config["judge"]["reasoning_effort"],
                    seed=SEED,
                    **CTX.config["selection"],
                )
                if any(old.get(key) != value for key, value in checks.items()):
                    raise ValueError("interpretation settings differ")
            if (folder / "concept_dict.json").exists() and not interpretation.exists():
                raise ValueError("interpretations have no provenance")
            OUTPUT.mkdir(parents=True, exist_ok=True)
            for name in [
                "sae.pt",
                "train.npz",
                "test.npz",
                "training_history.csv",
                "concept_dict.json",
                "train_enrichment.csv",
                "interpretation_candidates.csv",
                "fidelity_interp-scoring.json",
            ]:
                source = folder / name
                if source.exists():
                    shutil.copyfile(source, OUTPUT / name)
            save_json(
                dict(settings=expected, checkpoint_sha256=sha256(OUTPUT / "sae.pt")),
                OUTPUT / "run.json",
            )
            if interpretation.exists():
                from .interpret import interpretation_settings

                save_json(interpretation_settings(), OUTPUT / "interpretation.metadata.json")
            save_json(
                dict(source=str(folder), run_sha256=sha256(folder / "run.json")),
                OUTPUT / "import.json",
            )
            record_activations()
            print(f"Imported compatible HypotheSAEs run: {folder}", flush=True)
            return True
        except (FileNotFoundError, ValueError, KeyError) as error:
            print(f"Skipping HypotheSAEs cache {folder}: {error}", flush=True)
    return False
