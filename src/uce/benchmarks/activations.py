"""Pinned UCE/T-SAE inference and validated import of sparse activation caches."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

from . import datasets, embeddings
from .context import identity, same_json, save_json, sha256


def dictionary(ctx, method, name):
    raw = json.loads(ctx.dictionary(method, name).read_text())
    return {int(k): v for k, v in raw.items()}


def validate(scores, rows, columns):
    if scores.shape != (rows, columns) or scores.dtype.kind != "f":
        raise ValueError(
            f"Expected continuous activations of shape {(rows, columns)}, got {scores.shape}/{scores.dtype}"
        )
    if not np.isfinite(scores.data).all() or (scores.data < 0).any():
        raise ValueError("Expected finite nonnegative activations")


def metadata(ctx, method, source, concepts):
    cfg = ctx.config["methods"][method]
    value = dict(
        schema_version=1,
        source_sha256=sha256(source),
        rows=len(datasets.read(source)),
        method=method,
        method_config=cfg,
        dictionary_sha256=identity({str(k): v for k, v in concepts.items()}),
    )
    if method in ("uce-gemini", "hypothesaes"):
        value["embedding_sha256"] = embeddings.fingerprint(ctx, source)
    return value


def verify_saved(ctx, method, source):
    folder = ctx.folder(method, source.parent.name)
    path = folder / f"{source.stem}.npz"
    if not path.exists():
        return False
    concepts = dictionary(ctx, method, source.parent.name)
    expected = metadata(ctx, method, source, concepts)
    manifest = folder / f"{source.stem}.encoding.json"
    if not manifest.exists():
        raise ValueError(f"Activations without provenance: {path}")
    saved = json.loads(manifest.read_text())
    if saved.get("inputs") != expected or saved.get("scores_sha256") != sha256(path):
        raise ValueError(f"Activation inputs or contents changed: {path}")
    validate(sparse.load_npz(path), expected["rows"], ctx.config["methods"][method]["columns"])
    return True


def write_scores(ctx, method, source, scores, concepts, execution):
    folder = ctx.folder(method, source.parent.name)
    folder.mkdir(parents=True, exist_ok=True)
    expected = metadata(ctx, method, source, concepts)
    validate(scores, expected["rows"], ctx.config["methods"][method]["columns"])
    dict_path = ctx.dictionary(method, source.parent.name)
    payload = {str(k): v for k, v in concepts.items()}
    same_json(payload, dict_path)
    save_json(payload, dict_path)
    path = folder / f"{source.stem}.npz"
    if path.exists():
        verify_saved(ctx, method, source)
        return
    temporary = path.with_suffix(".tmp.npz")
    sparse.save_npz(temporary, scores.tocsr())
    temporary.replace(path)
    save_json(
        dict(inputs=expected, scores_sha256=sha256(path), execution=execution),
        folder / f"{source.stem}.encoding.json",
    )


def candidate_folder(root, name):
    return root / name if (root / name).is_dir() else root


def import_cached(ctx, method, source):
    if verify_saved(ctx, method, source):
        return True
    cfg = ctx.config["methods"][method]
    for root in ctx.artifact_roots.get(method, []):
        folder = candidate_folder(root, source.parent.name)
        path = folder / f"{source.stem}.npz"
        manifest = folder / f"{source.stem}.encoding.json"
        if not path.exists() or not manifest.exists():
            continue
        try:
            saved = json.loads(manifest.read_text())
            dp = (
                folder / "concept_dict.json"
                if (folder / "concept_dict.json").exists()
                else folder.parent / "concept_dict.json"
            )
            concepts = json.loads(dp.read_text())
            if len(concepts) != cfg["columns"]:
                raise ValueError("dictionary width differs")
            if "inputs" in saved:
                expected = metadata(ctx, method, source, concepts)
                if saved["inputs"] != expected or saved["scores_sha256"] != sha256(path):
                    raise ValueError("activation provenance differs")
            else:
                source_hash = saved.get("source_sha256", saved.get("input", {}).get("sha256"))
                revision = saved.get("revision", saved.get("uce_revision"))
                model = saved.get("model", saved.get("uce_model"))
                if source_hash != sha256(source):
                    raise ValueError("split hash differs")
                if method == "tsae":
                    expected = dict(
                        model=cfg["backbone"],
                        model_revision=cfg["backbone_revision"],
                        sae=cfg["repo"],
                        sae_revision=cfg["revision"],
                        layer=cfg["layer"],
                        max_length=cfg["max_length"],
                        threshold=cfg["threshold"],
                        exclude_bos=True,
                        pooling=cfg["pooling"],
                    )
                    if any(saved.get(k) != v for k, v in expected.items()):
                        raise ValueError("T-SAE recipe differs")
                    encoded_hash = (
                        __import__("hashlib")
                        .sha256(
                            json.dumps(
                                {int(k): v for k, v in concepts.items()}, sort_keys=True
                            ).encode()
                        )
                        .hexdigest()
                    )
                    if saved.get("concept_dict_sha256") != encoded_hash:
                        raise ValueError("T-SAE dictionary differs")
                else:
                    if model != cfg["repo"] or revision != cfg["revision"]:
                        raise ValueError("checkpoint revision differs; rerun the published model")
                    if saved.get("threshold") != cfg["threshold"]:
                        raise ValueError("threshold differs")
                    if method == "uce-gemini":
                        embeddings.compatible_metadata(
                            folder, source, embeddings.metadata(ctx, source)
                        )
                        # If source embeddings are elsewhere, their contents cannot be established.
                        source_files = list(embeddings.batch_paths(ctx, source, folder))
                        for (original, n), (target, _) in zip(
                            source_files, embeddings.batch_paths(ctx, source)
                        ):
                            if not original.exists() or sha256(original) != sha256(target):
                                raise ValueError(
                                    "source embedding contents differ or are unavailable"
                                )
                    else:
                        if saved.get("binary") is not False:
                            raise ValueError("continuous-score provenance is missing")
                        if saved.get("dictionary_sha256") != sha256(dp):
                            raise ValueError("dictionary hash differs")
            scores = sparse.load_npz(path)
            write_scores(
                ctx,
                method,
                source,
                scores,
                concepts,
                dict(imported_from=str(path), source_manifest_sha256=sha256(manifest)),
            )
            print(f"Imported {method}/{source.parent.name}/{source.stem}", flush=True)
            return True
        except (ValueError, FileNotFoundError, KeyError) as error:
            print(f"Skipping activation source {path}: {error}", flush=True)
    return False


def load_uce(cfg, device):
    from huggingface_hub import snapshot_download

    directory = Path(snapshot_download(cfg["repo"], revision=cfg["revision"]))
    namespace = "_final_benchmark_" + cfg["module"]
    spec = importlib.util.spec_from_file_location(
        namespace, directory / f"{cfg['module']}.py", submodule_search_locations=[str(directory)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[namespace] = module
    spec.loader.exec_module(module)
    return getattr(module, cfg["class"]).from_pretrained(str(directory), device=device)


def encode(ctx, method, device="auto", batch_size=None, dtype="auto"):
    if method == "hypothesaes":
        from .methods.hypothesaes import common, train

        for name in ctx.datasets:
            common.configure(ctx, name)
            common.import_legacy()
            train.main(device=device)
            common.record_activations()
        return
    sources = [ctx.split(name, split) for name in ctx.datasets for split in ("train", "test")]
    if method == "uce-gemini":
        # Check the full embedding cache before downloading/loading model weights.
        for source in sources:
            embeddings.fingerprint(ctx, source)
    missing = [source for source in sources if not import_cached(ctx, method, source)]
    if not missing:
        return
    import torch

    if device == "auto":
        device = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
    cfg = ctx.config["methods"][method]
    if method == "tsae":
        from .methods import temporal_sae as tsae

        tsae.MODEL_ID = cfg["backbone"]
        tsae.MODEL_REVISION = cfg["backbone_revision"]
        tsae.SAE_ID = cfg["repo"]
        tsae.SAE_REVISION = cfg["revision"]
        model = tsae.TemporalSAEEncoder.from_pretrained(
            device=device,
            dtype=dtype,
            token_batch_size=cfg["token_batch_size"],
            max_length=cfg["max_length"],
        )
        batch_size = batch_size or 1
    else:
        model = load_uce(cfg, device)
        batch_size = batch_size or (32 if method in ("uce-gemma", "uce-gemini") else 8)
    concepts = {str(k): v for k, v in model.concept_dict.items()}
    if set(concepts) != {str(i) for i in range(cfg["columns"])}:
        raise ValueError("Published dictionary width/IDs differ from pinned config")
    for source in missing:
        inputs = metadata(ctx, method, source, concepts)
        folder = ctx.folder(method, source.parent.name)
        folder.mkdir(parents=True, exist_ok=True)
        pending = folder / f"{source.stem}.pending.json"
        execution = dict(
            device=device, batch_size=batch_size, dtype=dtype, torch_version=torch.__version__
        )
        same_json(dict(inputs=inputs, execution=execution), pending)
        save_json(dict(inputs=inputs, execution=execution), pending)
        text = datasets.read(source).text.tolist()
        chunks = []
        iterator = (
            list(embeddings.batch_paths(ctx, source))
            if method == "uce-gemini"
            else [
                (start, min(batch_size, len(text) - start))
                for start in range(0, len(text), batch_size)
            ]
        )
        batch_dir = folder / f"{source.stem}_batches"
        batch_dir.mkdir(exist_ok=True)
        for i, (item, n) in enumerate(iterator):
            target = batch_dir / f"{i:08d}.npz"
            if target.exists():
                scores = sparse.load_npz(target)
            else:
                with torch.inference_mode():
                    if method == "uce-gemini":
                        scores = model.encode(
                            embeddings.load_batch(item, n, ctx.config["embeddings"]["dimensions"]),
                            batch_size=batch_size,
                        )
                    elif method == "tsae":
                        scores = model.encode(text[item : item + n], batch_size=batch_size)
                    else:
                        scores = model.encode(
                            text[item : item + n], batch_size=batch_size, binary=False
                        )
                temporary = target.with_suffix(".tmp.npz")
                sparse.save_npz(temporary, scores)
                temporary.replace(target)
            validate(scores, n, cfg["columns"])
            chunks.append(scores)
        write_scores(ctx, method, source, sparse.vstack(chunks, format="csr"), concepts, execution)
        print(f"Encoded {method}/{source.parent.name}/{source.stem}", flush=True)
