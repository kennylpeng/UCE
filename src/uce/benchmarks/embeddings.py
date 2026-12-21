"""Import compatible read-only Gemini caches or request missing batches explicitly."""

import json
import os
import shutil

import numpy as np

from . import datasets
from .context import identity, same_json, save_json, sha256


def metadata(ctx, source):
    cfg = ctx.config["embeddings"]
    return dict(
        source_sha256=sha256(source),
        embedding_model=cfg["model"],
        prefix=cfg["prefix"],
        task_type=cfg["task_type"],
        dimensions=cfg["dimensions"],
        normalized=cfg["normalized"],
        batch_size=cfg["batch_size"],
    )


def load_batch(path, n, dimensions):
    values = np.load(path, allow_pickle=False)
    if values.shape != (n, dimensions) or values.dtype.kind != "f" or not np.isfinite(values).all():
        raise ValueError(f"Invalid embedding batch: {path}")
    return values


def compatible_metadata(folder, source, expected):
    paths = [folder / f"{source.stem}.embeddings.json", folder / f"{source.stem}.encoding.json"]
    found = False
    for path in paths:
        if not path.exists():
            continue
        saved = json.loads(path.read_text())
        found = True
        if any(saved.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Incompatible embedding recipe or inputs: {path}")
    if not found:
        raise FileNotFoundError(f"No embedding manifest: {folder}/{source.stem}")


def batch_paths(ctx, source, folder=None):
    cfg = ctx.config["embeddings"]
    frame = datasets.read(source)
    folder = folder or ctx.embedding_folder(source.parent.name)
    for start in range(0, len(frame), cfg["batch_size"]):
        yield (
            folder / f"{source.stem}_embeddings/{start:08d}.npy",
            min(cfg["batch_size"], len(frame) - start),
        )


def fingerprint(ctx, source):
    folder = ctx.embedding_folder(source.parent.name)
    expected = metadata(ctx, source)
    compatible_metadata(folder, source, expected)
    files = []
    for path, n in batch_paths(ctx, source):
        load_batch(path, n, expected["dimensions"])
        files.append([path.name, sha256(path), n])
    return identity(dict(recipe=expected, batches=files))


def ensure(ctx, allow_paid=False):
    client = None
    try:
        for name in ctx.datasets:
            for split in ("train", "test"):
                source = ctx.split(name, split)
                frame = datasets.read(source)
                expected = metadata(ctx, source)
                folder = ctx.embedding_folder(name)
                manifest = folder / f"{split}.embeddings.json"
                same_json(expected, manifest)
                if not manifest.exists() and any((folder / f"{split}_embeddings").glob("*.npy")):
                    raise ValueError(f"Embedding batches without metadata: {folder}")
                save_json(expected, manifest)
                imports = []
                for root in ctx.embedding_roots:
                    candidate = root / name if (root / name).is_dir() else root
                    try:
                        compatible_metadata(candidate, source, expected)
                    except (ValueError, FileNotFoundError) as error:
                        print(f"Skipping embedding source: {error}", flush=True)
                        continue
                    for (target, n), (original, _) in zip(
                        batch_paths(ctx, source), batch_paths(ctx, source, candidate)
                    ):
                        if target.exists() or not original.exists():
                            continue
                        load_batch(original, n, expected["dimensions"])
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(original, target.with_suffix(".tmp.npy"))
                        target.with_suffix(".tmp.npy").replace(target)
                        imports.append(dict(path=str(original), sha256=sha256(original)))
                for start, (target, n) in enumerate(batch_paths(ctx, source)):
                    if target.exists():
                        load_batch(target, n, expected["dimensions"])
                        continue
                    if not allow_paid:
                        raise FileNotFoundError(
                            f"Missing embedding batch: {target}. Supply a compatible cache or use embeddings --allow-paid."
                        )
                    if client is None:
                        from google import genai
                        from google.genai import types

                        client = genai.Client(
                            api_key=os.environ["GEMINI_API_KEY"],
                            http_options=types.HttpOptions(
                                api_version=ctx.config["embeddings"]["api_version"]
                            ),
                        )
                    from .gemini_requests import request_embeddings

                    batch = frame.text.iloc[
                        start * expected["batch_size"] : start * expected["batch_size"] + n
                    ].tolist()
                    response = request_embeddings(client, batch, recipe=expected)
                    values = np.asarray(
                        [item.values for item in response.embeddings], dtype=np.float32
                    )
                    target.parent.mkdir(parents=True, exist_ok=True)
                    temporary = target.with_suffix(".tmp.npy")
                    np.save(temporary, values)
                    load_batch(temporary, n, expected["dimensions"])
                    temporary.replace(target)
                digest = fingerprint(ctx, source)
                provenance = folder / f"{split}.provenance.json"
                if (
                    provenance.exists()
                    and json.loads(provenance.read_text())["content_sha256"] != digest
                ):
                    raise ValueError(f"Adopted embedding cache contents changed: {folder}/{split}")
                if not provenance.exists():
                    save_json(
                        dict(
                            content_sha256=digest,
                            imports=imports,
                            api_version=ctx.config["embeddings"]["api_version"],
                        ),
                        provenance,
                    )
                print(
                    f"{name}/{split}: embeddings complete, content fingerprint {digest[:12]}",
                    flush=True,
                )
    finally:
        if client is not None:
            client.close()


def load(ctx, source):
    compatible_metadata(ctx.embedding_folder(source.parent.name), source, metadata(ctx, source))
    return np.concatenate(
        [
            load_batch(path, n, ctx.config["embeddings"]["dimensions"])
            for path, n in batch_paths(ctx, source)
        ]
    )
