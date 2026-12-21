"""Command-line stages. Only explicit paid commands may make paid requests."""

import argparse
import importlib.metadata
import json
import sys
from pathlib import Path

from .context import Context


def upstream_revision(ctx):
    dist = importlib.metadata.distribution("hypothesaes")
    provenance = json.loads(dist.read_text("direct_url.json") or "{}")
    commit = provenance.get("vcs_info", {}).get("commit_id")
    if commit != ctx.config["methods"]["hypothesaes"]["revision"]:
        raise ValueError(
            "Install the pinned HypotheSAEs Git revision in requirements/hypothesaes.txt"
        )


def configure_interpreter(ctx, name):
    from .methods.hypothesaes import common, interpret

    common.configure(ctx, name)
    cfg = ctx.config["methods"]["hypothesaes"]
    selection = ctx.config["selection"]
    judge = ctx.config["judge"]
    interpret.TOP_N = selection["top_n"]
    interpret.MIN_COUNT = selection["min_count"]
    interpret.CONFIDENCE_LEVEL = selection["confidence_level"]
    interpret.N_CANDIDATES = cfg["candidates"]
    interpret.INTERPRETER_MODEL = cfg["interpreter_model"]
    interpret.REASONING_EFFORT = cfg["interpreter_reasoning"]
    interpret.N_EXAMPLES = cfg["interpretation_examples"]
    interpret.N_SCORING_EXAMPLES = cfg["scoring_examples"]
    interpret.SCORING_MODEL = judge["model"]
    interpret.SCORING_REASONING_EFFORT = judge["reasoning_effort"]
    return common, interpret


def plan(ctx):
    print("No model downloads or API requests. External cache roots are read-only.")
    print(f"Data: {ctx.data}\nWritable cache: {ctx.cache}\nOutputs: {ctx.output}")
    for method in ctx.methods:
        cfg = ctx.config["methods"][method]
        print(
            f"{method}: {cfg.get('repo', 'HypotheSAEs')}@{cfg['revision']}; "
            f"{cfg['columns']} columns; threshold > {cfg['threshold']}"
        )
        for name in ctx.datasets:
            folder = ctx.folder(method, name)
            complete = [
                stage
                for stage, file in [
                    ("train activations", "train.npz"),
                    ("test activations", "test.npz"),
                    ("selection", "train_enrichment.csv"),
                    ("annotations", "test_annotations.csv"),
                    ("measurements", "metrics.json"),
                ]
                if (folder / file).is_file()
            ]
            print(f"  {name}: " + (", ".join(complete) if complete else "not started"))
    print("Embedding sources:", *[str(p) for p in ctx.embedding_roots])
    print("Annotation sources:", *[str(p) for p in ctx.annotation_roots])
    print("Artifact sources:", {k: [str(p) for p in v] for k, v in ctx.artifact_roots.items()})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=[
            "plan",
            "prepare-data",
            "embeddings",
            "import-artifacts",
            "encode",
            "train",
            "interpret",
            "select",
            "reuse-annotations",
            "estimate",
            "annotate",
            "measure",
            "report",
        ],
    )
    parser.add_argument("--config", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--embedding-cache", action="append", default=[], type=Path)
    parser.add_argument("--annotation-cache", action="append", default=[], type=Path)
    parser.add_argument("--artifact-cache", action="append", default=[], metavar="METHOD=PATH")
    parser.add_argument("--source-data", type=Path, help="Saved splits to copy with prepare-data")
    parser.add_argument("--rebuild-from-hub", action="store_true")
    parser.add_argument(
        "--allow-paid",
        action="store_true",
        help="Allow requests only for embeddings, interpret, or annotate",
    )
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument(
        "--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto"
    )
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--concurrency", type=int)
    args = parser.parse_args(argv)
    if args.config is None:
        args.config = Path(__file__).resolve().parents[3] / "benchmarks/configs/final.json"
        if not args.config.exists():
            # Wheel installations carry the pinned config as a data file.
            args.config = Path(sys.prefix) / "share/uce/final.json"
            # Keep writable artifacts in the working directory, outside the environment.
            args.data_dir = args.data_dir or Path.cwd() / "data"
            args.cache_dir = args.cache_dir or Path.cwd() / "cache"
            args.output_dir = args.output_dir or Path.cwd() / "runs/final"
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.concurrency is not None and args.concurrency < 1:
        parser.error("--concurrency must be positive")
    roots = {}
    for item in args.artifact_cache:
        if "=" not in item:
            parser.error("--artifact-cache expects METHOD=PATH")
        method, path = item.split("=", 1)
        roots.setdefault(method, []).append(path)
    try:
        ctx = Context.load(
            args.config,
            data=args.data_dir,
            cache=args.cache_dir,
            output=args.output_dir,
            datasets=args.datasets,
            methods=args.methods,
            embedding_roots=args.embedding_cache,
            annotation_roots=args.annotation_cache,
            artifact_roots=roots,
        )
        if any(method not in ctx.config["methods"] for method in roots):
            raise ValueError("Unknown method in artifact-cache")
        ctx.concurrency = args.concurrency or ctx.config["judge"]["concurrency"]
        if args.command == "plan":
            plan(ctx)
            return
        if args.command in ("train", "interpret") and "hypothesaes" not in ctx.methods:
            raise ValueError("This command requires --methods hypothesaes")
        if args.command in ("interpret", "annotate") and not args.allow_paid:
            raise ValueError(
                f"{args.command} requires --allow-paid; use estimate or reuse-annotations first"
            )
        if args.source_data:
            original = args.source_data.resolve()
            for writable in [ctx.cache, ctx.output]:
                if writable.is_relative_to(original) or original.is_relative_to(writable):
                    raise ValueError(
                        "Writable directories overlap the supplied source-data directory"
                    )
            if ctx.data != original and (
                ctx.data.is_relative_to(original) or original.is_relative_to(ctx.data)
            ):
                raise ValueError(
                    "Destination data directory overlaps the supplied source-data directory"
                )
        ctx.freeze()
        from . import datasets

        if args.command == "prepare-data":
            result = datasets.prepare(ctx, args.source_data, args.rebuild_from_hub)
            print(json.dumps(result, indent=2))
            return
        records = datasets.validate(ctx)
        datasets.record_manifest(ctx, records)
        if args.command == "embeddings":
            from .embeddings import ensure

            ensure(ctx, args.allow_paid)
        elif args.command == "import-artifacts":
            from . import activations

            for method in ctx.methods:
                if method == "hypothesaes":
                    for name in ctx.datasets:
                        common, _ = configure_interpreter(ctx, name)
                        common.import_legacy()
                else:
                    for name in ctx.datasets:
                        for split in ("train", "test"):
                            activations.import_cached(ctx, method, ctx.split(name, split))
        elif args.command in ("encode", "train"):
            from . import activations

            for method in ctx.methods:
                if args.command == "train" and method != "hypothesaes":
                    continue
                if method == "hypothesaes":
                    upstream_revision(ctx)
                activations.encode(ctx, method, args.device, args.batch_size, args.dtype)
        elif args.command == "interpret":
            upstream_revision(ctx)
            for name in ctx.datasets:
                _, interpreter = configure_interpreter(ctx, name)
                interpreter.main(ctx.concurrency)
        elif args.command == "select":
            from .selection import run

            for method in ctx.methods:
                run(ctx, method)
        elif args.command in ("reuse-annotations", "estimate", "annotate"):
            from . import annotations

            if args.command == "reuse-annotations":
                annotations.reuse_all(ctx)
            elif args.command == "estimate":
                annotations.estimate(ctx)
            else:
                annotations.annotate(ctx, args.allow_paid)
        elif args.command == "measure":
            from .measurement import run

            run(ctx)
        elif args.command == "report":
            from .reporting import run

            run(ctx)
    except (ValueError, FileNotFoundError, FileExistsError, KeyError) as error:
        parser.error(str(error))
