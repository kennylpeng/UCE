"""Validate/import frozen splits, or rebuild them from pinned dataset sources."""

import shutil

import pandas as pd

from .context import save_json, sha256


def read(path):
    frame = pd.read_csv(path, keep_default_na=False, dtype={"text": str})
    if not {"text", "category", "group_id"} <= set(frame) or frame.empty:
        raise ValueError(f"Expected nonempty text/category/group_id CSV: {path}")
    if not frame.text.map(lambda text: bool(text.strip())).all():
        raise ValueError(f"Empty text: {path}")
    return frame


def validate(ctx):
    records = {}
    for name in ctx.datasets:
        train, test = (read(ctx.split(name, split)) for split in ("train", "test"))
        if set(train.text.str.casefold()) & set(test.text.str.casefold()):
            raise ValueError(f"Train/test text leakage: {name}")
        if name.startswith("rlhf_"):
            if set(train.group_id) & set(test.group_id):
                raise ValueError(f"Train/test pair leakage: {name}")
            for frame in (train, test):
                if any(
                    len(rows) != 2 or set(rows.category) != {"chosen", "rejected"}
                    for _, rows in frame.groupby("group_id")
                ):
                    raise ValueError(f"Invalid RLHF chosen/rejected pairs: {name}")
        records[name] = {
            split: dict(sha256=sha256(ctx.split(name, split)), rows=len(frame))
            for split, frame in [("train", train), ("test", test)]
        }
    return records


def prepare(ctx, source=None, rebuild=False):
    if source and rebuild:
        raise ValueError("Choose a saved source or a rebuild, not both")
    if rebuild:
        from datasets import load_dataset

        from . import dataset_builders as builders

        for name in ctx.datasets:
            repo, _ = builders.DATASETS[name]
            paired = name.startswith("rlhf_")
            options = {"name": "all"} if name == "math" else {}
            if paired:
                options["data_dir"] = name.removeprefix("rlhf_") + "-base"
            records = load_dataset(
                repo,
                revision=builders.SOURCE_REVISIONS[repo],
                split="train",
                streaming=True,
                **options,
            )
            records = records.shuffle(seed=builders.SEED, buffer_size=10000)
            target = builders.RLHF_PER_CLASS if paired else builders.PER_CLASS
            buckets = builders.collect(name, records, target, builders.MAX_WORDS)
            splits = builders.split_buckets(buckets, target, builders.SEED, paired)
            for split, rows in splits.items():
                destination = ctx.split(name, split)
                if destination.exists():
                    raise FileExistsError(destination)
                destination.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(rows).to_csv(destination, index=False)
    elif source:
        from pathlib import Path

        source = Path(source).resolve()
        for name in ctx.datasets:
            for split in ("train", "test"):
                original = source / name / f"{split}.csv"
                destination = ctx.split(name, split)
                read(original)
                if original.resolve() == destination.resolve():
                    continue
                if destination.exists():
                    if sha256(original) != sha256(destination):
                        raise FileExistsError(destination)
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(original, destination)
    manifest = validate(ctx)
    record_manifest(ctx, manifest)
    return manifest


def record_manifest(ctx, records):
    import json

    path = ctx.output / "splits.json"
    previous = json.loads(path.read_text()) if path.exists() else {}
    for name, value in records.items():
        if name in previous and previous[name] != value:
            raise ValueError(f"Frozen splits changed: {name}; choose a new run directory")
        previous[name] = value
    save_json(previous, path)
