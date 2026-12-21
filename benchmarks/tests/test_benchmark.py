import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "src"))

from uce.benchmarks import (  # noqa: E402
    activations,
    annotations,
    datasets,
    embeddings,
    measurement,
    reporting,
    selection,
)
from uce.benchmarks.context import Context, save_json, sha256  # noqa: E402


@pytest.fixture
def ctx(tmp_path):
    cfg = json.loads((ROOT / "configs/final.json").read_text())
    cfg["paths"] = {"data": "data", "cache": "cache", "output": "output"}
    cfg["datasets"] = ["news"]
    cfg["selection"]["min_count"] = 3
    cfg["embeddings"]["dimensions"] = 3
    cfg["methods"]["uce-gemini"]["columns"] = 2
    cfg["methods"]["hypothesaes"].update(columns=2, m=2, k=1)
    path = tmp_path / "config.json"
    save_json(cfg, path)
    value = Context.load(path, methods=["uce-gemini"])
    for split in ["train", "test"]:
        target = value.split("news", split)
        target.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "text": [f"{split} document {i}" for i in range(60)],
                "category": ["A"] * 30 + ["B"] * 30,
                "group_id": range(
                    60 if split == "train" else 100, 120 if split == "train" else 160
                ),
            }
        ).to_csv(target, index=False)
    return value


def cached_embeddings(ctx, root=None):
    root = root or ctx.config_path.parent / "legacy/gemini"
    for split in ["train", "test"]:
        source = ctx.split("news", split)
        folder = root / "news"
        recipe = embeddings.metadata(ctx, source)
        # Legacy manifests omit task_type when no such field was sent.
        recipe.pop("task_type")
        save_json(recipe, folder / f"{split}.embeddings.json")
        for path, n in embeddings.batch_paths(ctx, source, folder):
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, np.full((n, 3), 0.25, np.float32))
    ctx.embedding_roots = [root]
    return root


def scores(ctx):
    matrix = np.zeros((60, 2), np.float32)
    matrix[:30, 0] = 0.95
    matrix[30:, 1] = 0.95
    for split in ["train", "test"]:
        activations.write_scores(
            ctx,
            "uce-gemini",
            ctx.split("news", split),
            sparse.csr_matrix(matrix),
            {"0": {"label": "Property A"}, "1": {"label": "Property B"}},
            {"device": "fake"},
        )
    return matrix


def annotation_source(ctx, root, blank=False, prompt_suffix=""):
    frame = datasets.read(ctx.split("news", "test"))
    selected = pd.read_csv(ctx.folder("uce-gemini", "news") / "train_enrichment.csv")
    prompt = (ROOT.parent / "src/uce/benchmarks/annotation_prompt.txt").read_text() + prompt_suffix
    annotations.configure(ctx)
    destination = root / "news/test_annotations.csv"
    _, meta, _ = annotations.requests.prepare_run(frame, selected, prompt, destination)
    save_json(meta, destination.with_suffix(".metadata.json"))
    rows = []
    for i in range(len(frame)):
        for c, label in [(900, "Property A"), (901, "Property B")]:
            decision = "Yes" if (i < 30) == (c == 900) else "No"
            if blank and i == 0 and c == 900:
                decision = ""
            rows.append(
                dict(
                    text_id=i,
                    concept_id=c,
                    concept_label=label,
                    decision=decision,
                    explanation="Evidence" if decision else "",
                    response=f"{decision}. Evidence",
                )
            )
    pd.DataFrame(rows).to_csv(destination, index=False)
    return destination


def test_split_import_is_exact_and_rejects_leakage(ctx):
    result = datasets.validate(ctx)
    assert result["news"]["test"]["rows"] == 60
    frame = datasets.read(ctx.split("news", "test"))
    frame.loc[0, "text"] = "train document 0"
    frame.to_csv(ctx.split("news", "test"), index=False)
    with pytest.raises(ValueError, match="leakage"):
        datasets.validate(ctx)


def test_cache_import_is_read_only_and_content_fingerprinted(ctx):
    root = cached_embeddings(ctx)
    before = {str(p): sha256(p) for p in root.rglob("*") if p.is_file()}
    embeddings.ensure(ctx)
    assert before == {str(p): sha256(p) for p in root.rglob("*") if p.is_file()}
    old = embeddings.fingerprint(ctx, ctx.split("news", "test"))
    scores(ctx)
    assert activations.verify_saved(ctx, "uce-gemini", ctx.split("news", "test"))
    path = next(embeddings.batch_paths(ctx, ctx.split("news", "test")))[0]
    x = np.load(path)
    x[0, 0] += 1
    np.save(path, x)
    assert embeddings.fingerprint(ctx, ctx.split("news", "test")) != old
    with pytest.raises(ValueError, match="inputs or contents changed"):
        activations.verify_saved(ctx, "uce-gemini", ctx.split("news", "test"))


def test_incompatible_cache_never_requests_embeddings_without_opt_in(ctx, monkeypatch):
    root = cached_embeddings(ctx)
    path = root / "news/train.embeddings.json"
    value = json.loads(path.read_text())
    value["prefix"] = ""
    save_json(value, path)
    monkeypatch.setitem(sys.modules, "google.genai", None)
    with pytest.raises(FileNotFoundError, match="allow-paid"):
        embeddings.ensure(ctx)
    assert json.loads(path.read_text())["prefix"] == ""


def test_reuse_measure_report_roundtrip_and_no_override(ctx):
    cached_embeddings(ctx)
    embeddings.ensure(ctx)
    scores(ctx)
    selection.run(ctx, "uce-gemini")
    root = ctx.config_path.parent / "answers"
    source = annotation_source(ctx, root, blank=True)
    wrong = ctx.config_path.parent / "wrong"
    annotation_source(ctx, wrong, prompt_suffix=" changed")
    ctx.annotation_roots = [wrong, root]
    before = sha256(source)
    first = annotations.reuse_one(ctx, "uce-gemini", "news")
    second = annotations.reuse_one(ctx, "uce-gemini", "news")
    assert first["newly_reused"] == 120 and first["remaining"] == 0
    assert second["newly_reused"] == 0 and second["previously_cached"] == 120
    assert len(first["skipped"]) == 1
    output = ctx.folder("uce-gemini", "news") / "test_annotations.csv"
    answers = pd.read_csv(output, keep_default_na=False)
    assert set(answers.concept_id) == {0, 1}
    assert answers.decision.eq("").sum() == 1
    assert sha256(source) == before
    measurement.run(ctx)
    reporting.run(ctx)
    metrics = json.loads((ctx.folder("uce-gemini", "news") / "metrics.json").read_text())
    assert metrics["n_dropped"] == 1 and metrics["n_used"] == 59
    assert metrics["explained_variance"] == pytest.approx(1)
    assert metrics["top50_balanced_f1"] == pytest.approx(1)
    table = pd.read_csv(ctx.output / "comparison/overall.csv")
    assert len(table) == 4
    assert (ctx.output / "comparison/overall.tex").exists()
    answers.loc[1, "decision"] = ""
    answers.to_csv(output, index=False)
    with pytest.raises(ValueError, match="Stale measurement"):
        reporting.run(ctx)


def test_measure_rejects_unattempted_pairs(ctx):
    cached_embeddings(ctx)
    embeddings.ensure(ctx)
    scores(ctx)
    selection.run(ctx, "uce-gemini")
    annotations.reuse_one(ctx, "uce-gemini", "news")
    with pytest.raises(ValueError, match="Unattempted"):
        measurement.run(ctx)


def test_legacy_checkpoint_revision_mismatch_is_rejected(ctx):
    cached_embeddings(ctx)
    embeddings.ensure(ctx)
    root = ctx.config_path.parent / "old_activations"
    folder = root / "news"
    folder.mkdir(parents=True)
    save_json({"0": {"label": "A"}, "1": {"label": "B"}}, root / "concept_dict.json")
    sparse.save_npz(folder / "test.npz", sparse.csr_matrix(np.ones((60, 2), np.float32)))
    save_json(
        dict(
            source_sha256=sha256(ctx.split("news", "test")),
            uce_model="klpeng/uce-gemini",
            uce_revision="0" * 40,
            threshold=0.05,
        ),
        folder / "test.encoding.json",
    )
    ctx.artifact_roots = {"uce-gemini": [root]}
    assert not activations.import_cached(ctx, "uce-gemini", ctx.split("news", "test"))
    assert not (ctx.folder("uce-gemini", "news") / "test.npz").exists()


def test_new_activation_cache_roundtrip(ctx):
    cached_embeddings(ctx)
    embeddings.ensure(ctx)
    scores(ctx)
    target = Context.load(
        ctx.config_path,
        methods=["uce-gemini"],
        output=ctx.config_path.parent / "second",
        artifact_roots={"uce-gemini": [ctx.output / "uce-gemini"]},
    )
    assert activations.import_cached(target, "uce-gemini", target.split("news", "test"))
    assert activations.verify_saved(target, "uce-gemini", target.split("news", "test"))


def test_pairs_excluded_together_without_reindexing():
    from uce.benchmarks.metric_functions import explained_variance, prepare_annotations

    test = pd.DataFrame(
        {"category": ["chosen", "rejected"] * 30, "group_id": np.repeat(np.arange(30), 2)}
    )
    answers = pd.DataFrame({"text_id": range(60), "concept_id": 0, "decision": ["Yes", "No"] * 30})
    answers.loc[20, "decision"] = ""
    retained, valid = prepare_annotations(test, answers, [0], True)
    assert len(retained) == 58 and 20 not in retained.index and 21 not in retained.index
    assert explained_variance(retained, valid, [0]) == pytest.approx(1)


def test_output_may_not_overlap_external_cache(ctx):
    with pytest.raises(ValueError, match="overlaps"):
        Context.load(
            ctx.config_path,
            output=ctx.config_path.parent / "external/subdir",
            embedding_roots=[ctx.config_path.parent / "external"],
        )


def test_annotation_and_interpretation_commands_require_explicit_paid_flag(ctx):
    from uce.benchmarks.cli import main

    for command in ["annotate", "interpret"]:
        with pytest.raises(SystemExit) as error:
            main([command, "--config", str(ctx.config_path)])
        assert error.value.code == 2
    assert not ctx.output.exists()


def test_suite_can_be_copied_without_legacy_code(tmp_path):
    target = tmp_path / "isolated"
    shutil.copytree(
        ROOT,
        target / "benchmarks",
        ignore=shutil.ignore_patterns(
            "data", "cache", "runs", "__pycache__", ".pytest_cache", "tests"
        ),
    )
    shutil.copytree(
        ROOT.parent / "src/uce",
        target / "src/uce",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    result = subprocess.run(
        [sys.executable, str(target / "benchmarks/run.py"), "plan", "--datasets", "news"],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
        env={**os.environ, "PYTHONPATH": str(target / "src")},
    )
    assert "62311 columns" in result.stdout and "69397 columns" in result.stdout
    for path in (target / "src/uce/benchmarks").rglob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(x.name.split(".")[0] != "evaluation" for x in node.names)
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("evaluation")


@pytest.mark.parametrize("method", ["uce-gemma", "llama-nemotron-uce", "uce-gemini"])
def test_pinned_native_encoding_uses_continuous_scores_and_resumes(ctx, monkeypatch, method):
    pytest.importorskip("torch")
    cached_embeddings(ctx)
    embeddings.ensure(ctx)
    ctx.methods = [method]
    ctx.config["methods"][method]["columns"] = 2
    calls = []

    class Model:
        concept_dict = {0: {"label": "A"}, 1: {"label": "B"}}

        def encode(self, values, **kwargs):
            assert kwargs["batch_size"] == 7
            if method != "uce-gemini":
                assert kwargs["binary"] is False
            else:
                assert "binary" not in kwargs
            calls.append(len(values))
            return sparse.csr_matrix(np.full((len(values), 2), 0.95, np.float32))

    monkeypatch.setattr(activations, "load_uce", lambda cfg, device: Model())
    activations.encode(ctx, method, device="cpu", batch_size=7)
    first = len(calls)
    activations.encode(ctx, method, device="cpu", batch_size=7)
    assert len(calls) == first
    for split in ["train", "test"]:
        assert activations.verify_saved(ctx, method, ctx.split("news", split))
        matrix = sparse.load_npz(ctx.folder(method, "news") / f"{split}.npz")
        assert matrix.shape == (60, 2) and matrix.dtype == np.float32


@pytest.mark.parametrize("different_embeddings", [False, True])
def test_hypothesaes_import_requires_the_original_embedding_contents(ctx, different_embeddings):
    from uce.benchmarks.methods.hypothesaes import common

    root = cached_embeddings(ctx)
    embeddings.ensure(ctx)
    folder = root.parent / "hypothesaes_gemini/news"
    folder.mkdir(parents=True)
    common.configure(ctx, "news")
    current = common.settings()
    old = dict(
        current,
        embeddings={
            split: embeddings.metadata(ctx, ctx.split("news", split)) for split in ["train", "test"]
        },
    )
    (folder / "sae.pt").write_bytes(b"test-only checkpoint, never loaded")
    for split in ["train", "test"]:
        sparse.save_npz(folder / f"{split}.npz", sparse.csr_matrix(np.ones((60, 2), np.float32)))
    save_json(dict(settings=old, checkpoint_sha256=sha256(folder / "sae.pt")), folder / "run.json")
    before = {str(p): sha256(p) for p in folder.rglob("*") if p.is_file()}
    ctx.artifact_roots = {"hypothesaes": [folder.parent]}
    if different_embeddings:
        path = next(embeddings.batch_paths(ctx, ctx.split("news", "train")))[0]
        values = np.load(path)
        values[0, 0] += 1
        np.save(path, values)
    assert common.import_legacy() is not different_embeddings
    assert before == {str(p): sha256(p) for p in folder.rglob("*") if p.is_file()}
    if not different_embeddings:
        common.check_run()
        common.record_activations()
        assert (common.OUTPUT / "train.encoding.json").exists()


@pytest.mark.parametrize("correct_pooling", [True, False])
def test_tsae_cache_import_checks_pooling_and_dictionary(ctx, correct_pooling):
    cfg = ctx.config["methods"]["tsae"]
    cfg["columns"] = 2
    root = ctx.config_path.parent / "temporal"
    folder = root / "news"
    folder.mkdir(parents=True)
    concepts = {0: {"label": "A", "feature_ids": [0]}, 1: {"label": "B", "feature_ids": [1]}}
    save_json({str(k): v for k, v in concepts.items()}, root / "concept_dict.json")
    sparse.save_npz(folder / "test.npz", sparse.csr_matrix(np.ones((60, 2), np.float32)))
    meta = dict(
        source_sha256=sha256(ctx.split("news", "test")),
        rows=60,
        model=cfg["backbone"],
        model_revision=cfg["backbone_revision"],
        sae=cfg["repo"],
        sae_revision=cfg["revision"],
        layer=cfg["layer"],
        max_length=cfg["max_length"],
        threshold=cfg["threshold"],
        exclude_bos=True,
        pooling=cfg["pooling"] if correct_pooling else "different_pooling",
        concept_dict_sha256=hashlib.sha256(
            json.dumps(concepts, sort_keys=True).encode()
        ).hexdigest(),
    )
    save_json(meta, folder / "test.encoding.json")
    ctx.artifact_roots = {"tsae": [root]}
    assert activations.import_cached(ctx, "tsae", ctx.split("news", "test")) is correct_pooling


def test_gemini_serialized_requests_have_prefix_and_no_task_type(monkeypatch):
    genai = pytest.importorskip("google.genai")
    from uce.benchmarks.gemini_requests import request_embeddings

    calls = []

    def request(method, path, body, options):
        assert path.endswith("gemini-embedding-2:batchEmbedContents")
        calls.append(body)
        return SimpleNamespace(
            body=json.dumps({"embeddings": [{"values": [2.0] * 3072} for _ in body["requests"]]}),
            headers={},
        )

    with genai.Client(api_key="unused-offline-test-key") as client:
        monkeypatch.setattr(client._api_client, "request", request)
        response = request_embeddings(client, ["Text with trailing spaces  ", "Second text"])
    assert len(response.embeddings) == 2
    items = calls[0]["requests"]
    assert (
        items[0]["content"]["parts"][0]["text"] == "title: none | text: Text with trailing spaces  "
    )
    assert all("taskType" not in row and "task_type" not in row for row in items)
    assert all(row["outputDimensionality"] == 3072 for row in items)


def test_installed_cli_loads_packaged_config_and_uses_working_directory(
    tmp_path, monkeypatch, capsys
):
    from uce.benchmarks import cli

    prefix = tmp_path / "environment"
    config = prefix / "share/uce/final.json"
    config.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / "configs/final.json", config)
    working = tmp_path / "working"
    working.mkdir()
    monkeypatch.chdir(working)
    monkeypatch.setattr(cli, "__file__", str(prefix / "lib/site-packages/uce/benchmarks/cli.py"))
    monkeypatch.setattr(cli.sys, "prefix", str(prefix))
    cli.main(["plan", "--datasets", "news"])
    out = capsys.readouterr().out
    assert str(working / "data") in out
    assert str(working / "runs/final") in out
    assert not (working / "runs").exists()
