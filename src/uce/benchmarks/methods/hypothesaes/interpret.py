#!/usr/bin/env python3
"""Select 20 SAE features per category and interpret them using training texts."""

import asyncio
import json
import os
from contextlib import AsyncExitStack

import numpy as np
import pandas as pd
from scipy import sparse
from tqdm import tqdm
from uce import ConceptExplorer

from . import common
from .async_interpreter import AsyncInterpreter

TOP_N = 20
MIN_COUNT = 10
CONFIDENCE_LEVEL = 0.99
INTERPRETER_MODEL = "gpt-6-sol"
REASONING_EFFORT = "none"
N_EXAMPLES = 20
N_CANDIDATES = 3
N_SCORING_EXAMPLES = 100
SCORING_MODEL = "gpt-6-luna"
SCORING_REASONING_EFFORT = "none"
METRICS = ["precision", "recall", "f1", "correlation"]
CANDIDATE_COLUMNS = ["concept_id", "candidate_id", "concept_label", *METRICS]
CONCURRENCY = 64


def select_features(frame, scores):
    dictionary = {i: {"label": f"SAE feature {i}"} for i in range(scores.shape[1])}
    explorer = ConceptExplorer(scores > common.BINARY_THRESHOLD, frame.text.tolist(), dictionary)
    results = explorer.enrichment(
        frame.category.to_numpy(),
        metric="difference",
        top_n=TOP_N,
        min_count=MIN_COUNT,
        confidence_level=CONFIDENCE_LEVEL,
    )
    table = pd.concat(
        [
            pd.DataFrame(result["data"]).assign(category=category)
            for category, result in results.items()
        ],
        ignore_index=True,
    )
    if table.empty:
        raise ValueError("No eligible features; check activations and MIN_COUNT")
    return table


def interpretation_settings():
    return dict(
        run_sha256=common.sha256(common.OUTPUT / "run.json"),
        activations_sha256=common.sha256(common.OUTPUT / "train.npz"),
        model=INTERPRETER_MODEL,
        reasoning_effort=REASONING_EFFORT,
        n_examples=N_EXAMPLES,
        seed=common.SEED,
        top_n=TOP_N,
        min_count=MIN_COUNT,
        confidence_level=CONFIDENCE_LEVEL,
        n_candidates=N_CANDIDATES,
        n_scoring_examples=N_SCORING_EXAMPLES,
        scoring_model=SCORING_MODEL,
        scoring_reasoning_effort=SCORING_REASONING_EFFORT,
    )


def save_candidates(candidates):
    path = common.OUTPUT / "interpretation_candidates.csv"
    temporary = path.with_suffix(".tmp.csv")
    candidates.to_csv(temporary, index=False)
    temporary.replace(path)


def initialize_candidates(settings):
    """Resume only candidate caches with exactly matching interpretation settings."""
    metadata = common.OUTPUT / "interpretation.metadata.json"
    dictionary_path = common.OUTPUT / "concept_dict.json"
    path = common.OUTPUT / "interpretation_candidates.csv"
    if metadata.exists():
        if json.loads(metadata.read_text()) != settings:
            raise ValueError("Interpretation settings changed; choose a new output directory")
    elif dictionary_path.exists() or path.exists():
        raise ValueError("Interpretations exist without metadata")
    else:
        common.save_json(settings, metadata)
    candidates = pd.DataFrame(columns=CANDIDATE_COLUMNS)
    if path.exists():
        candidates = pd.read_csv(
            path, keep_default_na=False, dtype={"concept_id": int, "candidate_id": int}
        )
        candidates[METRICS] = candidates[METRICS].replace("", np.nan).astype(float)
        if candidates.duplicated(["concept_id", "candidate_id"]).any():
            raise ValueError("Duplicate interpretation candidates")
    return candidates


def main(concurrency=CONCURRENCY):
    if concurrency < 1:
        raise ValueError("concurrency must be positive")
    if N_CANDIDATES < 2:
        raise ValueError("N_CANDIDATES must be at least 2")
    common.check_run()
    frame = common.read_split("train")
    scores = sparse.load_npz(common.OUTPUT / "train.npz")
    selected = select_features(frame, scores)
    candidates = initialize_candidates(interpretation_settings())
    dictionary_path = common.OUTPUT / "concept_dict.json"
    dictionary = json.loads(dictionary_path.read_text()) if dictionary_path.exists() else {}
    feature_ids = sorted(selected.concept_id.unique())
    values = scores.toarray()
    columns = {int(i): int(i) for i in feature_ids}
    texts = frame.text.tolist()
    asyncio.run(
        interpret_features(
            texts,
            values,
            columns,
            feature_ids,
            candidates,
            dictionary,
            dictionary_path,
            concurrency,
        )
    )
    selected["concept_label"] = selected.concept_id.map(lambda i: dictionary[str(i)]["label"])
    selected["interpretation_f1"] = selected.concept_id.map(lambda i: dictionary[str(i)]["f1"])
    selected.to_csv(common.OUTPUT / "train_enrichment.csv", index=False)
    print(
        f"Saved {len(selected)} category/feature selections ({selected.concept_id.nunique()} distinct features)"
    )


async def interpret_features(
    texts, values, columns, feature_ids, candidates, dictionary, dictionary_path, concurrency
):
    needs_requests = any(
        len(rows := candidates[candidates.concept_id.eq(i)]) < N_CANDIDATES or rows.f1.isna().any()
        for i in feature_ids
    )
    async with AsyncExitStack() as stack:
        interpreter = None
        if needs_requests:
            if not os.environ.get("OPENAI_KEY_SAE"):
                os.environ["OPENAI_KEY_SAE"] = os.environ["OPENAI_API_KEY"]
            from hypothesaes.interpret_neurons import (
                InterpretConfig,
                LLMConfig,
                SamplingConfig,
                ScoringConfig,
            )

            interpreter = await stack.enter_async_context(
                AsyncInterpreter(
                    interpreter_model=INTERPRETER_MODEL,
                    annotator_model=SCORING_MODEL,
                    concurrency=concurrency,
                    cache_name=str((common.OUTPUT / "fidelity").resolve()),
                )
            )
        jobs = iter(feature_ids)
        with tqdm(
            total=len(feature_ids),
            desc=f"Interpreting/scoring {common.DATA.name} features",
            unit="feature",
        ) as progress:

            async def worker():
                for concept_id in jobs:
                    await process_feature(concept_id)
                    progress.update(1)

            async def process_feature(concept_id):
                nonlocal candidates
                concept_id = int(concept_id)
                column = columns[concept_id]
                rows = candidates[candidates.concept_id.eq(concept_id)]
                for candidate_id in range(N_CANDIDATES):
                    if candidate_id in rows.candidate_id.values:
                        continue
                    config = InterpretConfig(
                        sampling=SamplingConfig(
                            n_examples=N_EXAMPLES,
                            random_seed=common.SEED + candidate_id,
                            max_words_per_example=180,
                        ),
                        llm=LLMConfig(reasoning_effort=REASONING_EFFORT),
                        n_candidates=1,
                    )
                    labels = await interpreter.interpret_neurons(texts, values, [column], config)
                    label = labels[column][0]
                    if not isinstance(label, str) or not label.strip():
                        raise RuntimeError(
                            f"Interpretation failed for feature {concept_id}; rerun to resume"
                        )
                    candidates.loc[len(candidates)] = [
                        concept_id,
                        candidate_id,
                        label.strip(),
                        *([np.nan] * len(METRICS)),
                    ]
                    save_candidates(candidates)
                rows = candidates[candidates.concept_id.eq(concept_id)]
                unscored = rows[rows.f1.isna()]
                if not unscored.empty:
                    all_metrics = await interpreter.score_interpretations(
                        texts,
                        values,
                        {column: unscored.concept_label.tolist()},
                        config=ScoringConfig(
                            n_examples=N_SCORING_EXAMPLES, max_words_per_example=180
                        ),
                        reasoning_effort=SCORING_REASONING_EFFORT,
                    )
                    for index, row in unscored.iterrows():
                        score = all_metrics[column][row.concept_label]
                        if not np.isfinite(score["f1"]):
                            raise ValueError(f"Invalid fidelity for feature {concept_id}")
                        candidates.loc[index, METRICS] = [score[key] for key in METRICS]
                    save_candidates(candidates)
                rows = candidates[candidates.concept_id.eq(concept_id)]
                best = rows.sort_values(["f1", "candidate_id"], ascending=[False, True]).iloc[0]
                dictionary[str(concept_id)] = dict(
                    label=best.concept_label,
                    candidate_id=int(best.candidate_id),
                    **{key: float(best[key]) for key in METRICS},
                )
                common.save_json(dictionary, dictionary_path)

            tasks = [
                asyncio.create_task(worker()) for _ in range(min(concurrency, len(feature_ids)))
            ]
            try:
                await asyncio.gather(*tasks)
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
