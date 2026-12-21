"""Reuse labels across dictionaries with exact texts, prompt, and judge settings."""

import asyncio
import csv
import json
import shutil
import tempfile
from pathlib import Path

import pandas as pd

from . import annotation_requests as requests
from . import datasets
from .context import save_json, sha256

FIELDS = ["text_id", "concept_id", "concept_label", "decision", "explanation", "response"]
KEYS = ["model", "reasoning_effort", "prompt", "dataset_sha256"]


def configure(ctx):
    cfg = ctx.config["judge"]
    requests.MODEL = cfg["model"]
    requests.REASONING_EFFORT = cfg["reasoning_effort"]
    requests.MAX_CONCURRENCY = getattr(ctx, "concurrency", cfg["concurrency"])
    requests.PRICES_PER_MILLION = {cfg["model"]: cfg["prices_per_million"]}


def inputs(ctx, method, name):
    configure(ctx)
    from .selection import validate

    validate(ctx, method, name)
    source = ctx.split(name, "test")
    frame = datasets.read(source)
    concepts = pd.read_csv(
        ctx.folder(method, name) / "train_enrichment.csv",
        keep_default_na=False,
        dtype={"concept_id": str},
    )
    prompt = (Path(__file__).parent / "annotation_prompt.txt").read_text()
    output = ctx.folder(method, name) / "test_annotations.csv"
    return frame, concepts, prompt, output


def source_files(ctx, name, method):
    # Explicit external sources are read-only and have priority in supplied order.
    roots = [*ctx.annotation_roots, *ctx.artifact_roots.get(method, [])]
    paths = []
    for root in roots:
        if root.is_file():
            candidates = [root]
        else:
            candidates = [
                root / name / "test_annotations.csv",
                root / "test_annotations.csv",
                root / "data" / name / "test_annotations.csv",
            ]
            # A supplied results root may contain several method caches.
            candidates += sorted(root.glob(f"*/{name}/test_annotations.csv"))
        for path in candidates:
            if path.exists() and path not in paths:
                paths.append(path)
    for other in ctx.config["methods"]:
        path = ctx.folder(other, name) / "test_annotations.csv"
        if path.exists() and path not in paths:
            paths.append(path)
    return paths


def reuse_one(ctx, method, name):
    frame, concepts, prompt, output = inputs(ctx, method, name)
    concepts, metadata, completed = requests.prepare_run(frame, concepts, prompt, output)
    previously = len(completed)
    labels = {}
    for row in concepts.itertuples(index=False):
        labels.setdefault(row.concept_label, []).append(row.concept_id)
    output.parent.mkdir(parents=True, exist_ok=True)
    sources = []
    skipped = []
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        temporary = Path(staging) / "answers.csv"
        with temporary.open("w", newline="") as saved:
            if output.exists():
                with output.open(newline="") as old:
                    shutil.copyfileobj(old, saved)
            writer = csv.DictWriter(saved, fieldnames=FIELDS)
            if not output.exists() or output.stat().st_size == 0:
                writer.writeheader()
            for source in source_files(ctx, name, method):
                if source.resolve() == output.resolve():
                    continue
                manifest = source.with_suffix(".metadata.json")
                if not manifest.exists():
                    skipped.append(dict(path=str(source), reason="missing judge/input metadata"))
                    continue
                provenance = json.loads(manifest.read_text())
                if any(provenance.get(key) != metadata[key] for key in KEYS):
                    skipped.append(
                        dict(path=str(source), reason="different frozen rows, prompt, or judge")
                    )
                    continue
                count = unanswered = 0
                with source.open(newline="") as original:
                    reader = csv.DictReader(original)
                    if not set(FIELDS) <= set(reader.fieldnames or []):
                        raise ValueError(f"Invalid annotation schema: {source}")
                    for row in reader:
                        ids = labels.get(row["concept_label"])
                        if not ids:
                            continue
                        text_id = int(row["text_id"])
                        if not 0 <= text_id < len(frame):
                            raise ValueError(f"Cached text ID out of bounds: {source}")
                        for concept_id in ids:
                            key = (text_id, concept_id)
                            if key in completed:
                                continue
                            writer.writerow(
                                {
                                    field: concept_id if field == "concept_id" else row[field]
                                    for field in FIELDS
                                }
                            )
                            completed.add(key)
                            count += 1
                            unanswered += row["decision"] not in ("Yes", "No")
                sources.append(
                    dict(
                        path=str(source), sha256=sha256(source), copied=count, unanswered=unanswered
                    )
                )
        save_json(metadata, output.with_suffix(".metadata.json"))
        temporary.replace(output)
    report = dict(
        previously_cached=previously,
        newly_reused=len(completed) - previously,
        remaining=len(frame) * len(concepts) - len(completed),
        sources=sources,
        skipped=skipped,
        policy="exact labels plus identical frozen rows, prompt and judge; existing destination then first source wins",
    )
    path = output.with_suffix(".reuse.json")
    history = json.loads(path.read_text()) if path.exists() else []
    history.append(report)
    save_json(history, path)
    print(
        f"{method}/{name}: {previously:,} cached; {report['newly_reused']:,} newly reused; {report['remaining']:,} remaining",
        flush=True,
    )
    return report


def reuse_all(ctx):
    return {
        (method, name): reuse_one(ctx, method, name)
        for method in ctx.methods
        for name in ctx.datasets
    }


def estimate(ctx):
    estimates = []
    for method in ctx.methods:
        for name in ctx.datasets:
            reuse_one(ctx, method, name)
            frame, concepts, prompt, output = inputs(ctx, method, name)
            result = requests.cost_estimate(
                frame, concepts, prompt, output, ctx.config["judge"]["expected_output_tokens"]
            )
            result["pricing_as_of"] = ctx.config["judge"]["pricing_as_of"]
            estimates.append(dict(method=method, dataset=name, **result))
    save_json(estimates, ctx.output / "annotation_estimate.json")
    summary = dict(
        remaining_requests=sum(row["remaining_requests"] for row in estimates),
        estimated_usd=sum(row["estimated_total_cost_usd"] for row in estimates),
        pricing_as_of=ctx.config["judge"]["pricing_as_of"],
        basis="configured rates; approximate tokens; no API requests",
    )
    print(json.dumps(summary, indent=2))
    return summary


def annotate(ctx, allow_paid=False):
    if not allow_paid:
        raise ValueError("Annotation requests require annotate --allow-paid")

    async def run():
        from httpx2 import Limits
        from openai import AsyncOpenAI, DefaultAioHttpClient

        concurrency = getattr(ctx, "concurrency", ctx.config["judge"]["concurrency"])
        async with AsyncOpenAI(
            max_retries=5,
            timeout=120.0,
            http_client=DefaultAioHttpClient(
                limits=Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
            ),
        ) as client:
            for method in ctx.methods:
                for name in ctx.datasets:
                    # Newly completed answers from earlier methods are visible here.
                    reuse_one(ctx, method, name)
                    frame, concepts, prompt, output = inputs(ctx, method, name)
                    await requests.annotate(client, frame, concepts, prompt, output)

    asyncio.run(run())
