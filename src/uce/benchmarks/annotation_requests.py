"""Annotation requests and resume handling; no requests at import time."""

import asyncio
import csv
import hashlib
import json
import random
import re
from time import perf_counter

from tqdm import tqdm

MODEL = "gpt-6-luna"
REASONING_EFFORT = "none"
MAX_CONCURRENCY = 32
PRICES_PER_MILLION = {"gpt-6-luna": {"input": 0.10, "output": 0.50}}


def parse_response(text):
    """Preserve malformed answers as unparsed, never silently turn them into No."""
    match = re.fullmatch(r"\s*(Yes|No)(?:[.!:,]\s*|\s+)(\S.*)", text, re.IGNORECASE | re.DOTALL)
    return (match[1].title(), match[2].strip()) if match else ("", "")


def prepare_run(dataset, concepts, prompt, output_path):
    """Validate inputs and read resume state without writing files or calling APIs."""
    if "text" not in dataset:
        raise ValueError("Dataset CSV must have a text column")
    if not {"concept_id", "concept_label"} <= set(concepts.columns):
        raise ValueError("Concept CSV must have concept_id and concept_label columns")
    concepts = concepts[["concept_id", "concept_label"]].copy()
    concepts["concept_id"] = concepts.concept_id.astype(str)
    concepts = concepts.drop_duplicates()
    if concepts.concept_id.duplicated().any():
        raise ValueError("Each concept_id must have exactly one concept_label")
    for texts in (dataset.text, concepts.concept_label):
        if not all(isinstance(text, str) and text.strip() for text in texts):
            raise ValueError("Texts and concept labels must be nonempty strings")
    # Validate placeholders before any paid requests.
    prompt.format(hypothesis="example property", text="example text")
    if "{hypothesis}" not in prompt or "{text}" not in prompt:
        raise ValueError("Prompt must contain {hypothesis} and {text}")

    metadata = {
        "model": MODEL,
        "reasoning_effort": REASONING_EFFORT,
        "prompt": prompt,
        "dataset_sha256": hashlib.sha256(dataset.to_csv(index=False).encode()).hexdigest(),
        "concepts_sha256": hashlib.sha256(concepts.to_csv(index=False).encode()).hexdigest(),
    }
    metadata_path = output_path.with_suffix(".metadata.json")
    completed = set()
    if output_path.exists():
        previous = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
        # The annotation cache can grow to include another encoder's concepts.
        # Existing rows remain valid only for the same texts, prompt and judge.
        settings = ["model", "reasoning_effort", "prompt", "dataset_sha256"]
        if any(previous.get(key) != metadata[key] for key in settings):
            raise ValueError(
                "Existing annotations use different inputs, prompt, or model settings; choose another OUTPUT_PATH"
            )
        requested = dict(zip(concepts.concept_id, concepts.concept_label))
        with output_path.open(newline="") as saved:
            for row in csv.DictReader(saved):
                concept_id = row["concept_id"]
                if concept_id in requested:
                    if row["concept_label"] != requested[concept_id]:
                        raise ValueError(f"Saved label differs for concept {concept_id}")
                    completed.add((int(row["text_id"]), concept_id))
    return concepts, metadata, completed


def pending_pairs(dataset, concepts, completed):
    concept_rows = list(concepts.itertuples(index=False))
    for text_id, text in enumerate(dataset.text):
        for concept in concept_rows:
            if (text_id, str(concept.concept_id)) not in completed:
                yield text_id, text, concept


def cost_estimate(dataset, concepts, prompt, output_path, expected_output_tokens=30):
    """Estimate remaining uncached Standard cost; makes no API requests."""
    import tiktoken

    if (
        isinstance(expected_output_tokens, bool)
        or not isinstance(expected_output_tokens, int)
        or expected_output_tokens < 0
    ):
        raise ValueError("expected_output_tokens must be a nonnegative integer")
    if MODEL not in PRICES_PER_MILLION:
        raise ValueError(f"Add pricing for {MODEL} to PRICES_PER_MILLION first")
    concepts, _, completed = prepare_run(dataset, concepts, prompt, output_path)
    total = len(dataset) * len(concepts)
    remaining = total - len(completed)
    try:
        encoding = tiktoken.encoding_for_model(MODEL)
        model_tokenizer_available = True
    except KeyError:
        encoding = tiktoken.get_encoding("o200k_base")
        model_tokenizer_available = False

    # Sample across remaining pairs, without constructing every prompt or task.
    sample_size = min(1000, remaining)
    positions = iter(sorted(random.Random(42).sample(range(remaining), sample_size)))
    target = next(positions, None)
    sampled_tokens = 0
    if sample_size:
        for index, (_, text, concept) in enumerate(pending_pairs(dataset, concepts, completed)):
            if index == target:
                rendered = prompt.format(hypothesis=concept.concept_label, text=text)
                sampled_tokens += len(encoding.encode_ordinary(rendered))
                target = next(positions, None)
                if target is None:
                    break
    input_tokens = round(remaining * sampled_tokens / sample_size) if sample_size else 0
    output_tokens = remaining * expected_output_tokens
    prices = PRICES_PER_MILLION[MODEL]
    input_cost = input_tokens * prices["input"] / 1_000_000
    output_cost = output_tokens * prices["output"] / 1_000_000
    return {
        "model": MODEL,
        "reasoning_effort": REASONING_EFFORT,
        "total_pairs": total,
        "completed_pairs": len(completed),
        "remaining_requests": remaining,
        "sampled_prompts": sample_size,
        "tokenizer": encoding.name,
        "model_tokenizer_available": model_tokenizer_available,
        "estimated_input_tokens": input_tokens,
        "estimated_output_tokens": output_tokens,
        "expected_output_tokens_per_request": expected_output_tokens,
        "usd_per_million_tokens": dict(prices),
        "pricing_as_of": "2026-11-11",
        "estimated_input_cost_usd": input_cost,
        "estimated_output_cost_usd": output_cost,
        "estimated_total_cost_usd": input_cost + output_cost,
        "assumptions": "Uncached Standard rates; excludes API framing, cache writes/discounts, "
        "and retries. Output length (including any hidden tokens) is an assumption. "
        "Local tokenization and sampling are approximate, not a billing quote.",
    }


def policy_rejection(error):
    """Recognize explicit provider blocks, not arbitrary bad requests."""
    try:
        from openai import BadRequestError
    except ImportError:
        return False
    if not isinstance(error, BadRequestError):
        return False
    message = str(error).lower()
    # Some provider responses contain only this short rejection message,
    # without a policy code or explanation. Do not infer a specific cause.
    blocked = message.strip().rstrip(".") in (
        "request blocked",
        "error code: 400 - request blocked",
    )
    return (
        getattr(error, "code", None) == "content_policy_violation"
        or blocked
        or "flagged as potentially violating our usage policy" in message
        or "limited access to this content for safety reasons" in message
    )


async def annotate(client, dataset, concepts, prompt, output_path):
    """Write one row per pair, resuming only when inputs, prompt, and model match."""
    if (
        isinstance(MAX_CONCURRENCY, bool)
        or not isinstance(MAX_CONCURRENCY, int)
        or MAX_CONCURRENCY < 1
    ):
        raise ValueError("MAX_CONCURRENCY must be a positive integer")
    concepts, metadata, completed = prepare_run(dataset, concepts, prompt, output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.with_suffix(".metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    fields = ["text_id", "concept_id", "concept_label", "decision", "explanation", "response"]
    needs_header = not output_path.exists() or output_path.stat().st_size == 0
    total = len(dataset) * len(concepts)
    with (
        output_path.open("a", newline="") as saved,
        tqdm(
            total=total,
            initial=len(completed),
            desc="Annotating",
            unit="pair",
        ) as progress,
    ):
        writer = csv.DictWriter(saved, fieldnames=fields)
        if needs_header:
            writer.writeheader()
        jobs = pending_pairs(dataset, concepts, completed)
        requests_done, total_latency, policy_blocks = 0, 0.0, 0

        async def worker():
            nonlocal requests_done, total_latency, policy_blocks
            # Workers share one lazy iterator; only MAX_CONCURRENCY requests
            # can be in flight, regardless of the dataset size.
            for text_id, text, concept in jobs:
                request_started = perf_counter()
                try:
                    response = await client.responses.create(
                        model=MODEL,
                        store=False,
                        reasoning={"effort": REASONING_EFFORT},
                        input=prompt.format(hypothesis=concept.concept_label, text=text),
                    )
                except Exception as error:
                    if not policy_rejection(error):
                        raise
                    # Save as unanswered; never convert a policy block into No
                    # or retry the rejected pair when resuming.
                    answer = json.dumps(
                        {
                            "error": {
                                "type": type(error).__name__,
                                "code": getattr(error, "code", None),
                                "message": str(error),
                                "status_code": error.status_code,
                                "request_id": getattr(error, "request_id", None),
                            }
                        }
                    )
                    decision, explanation = "", ""
                    policy_blocks += 1
                    progress.write(
                        f"Provider rejection recorded: text_id={text_id}, "
                        f"concept_id={concept.concept_id}"
                    )
                else:
                    answer = response.output_text.strip() or response.model_dump_json()
                    decision, explanation = parse_response(answer)
                total_latency += perf_counter() - request_started
                requests_done += 1
                writer.writerow(
                    dict(
                        text_id=text_id,
                        concept_id=concept.concept_id,
                        concept_label=concept.concept_label,
                        decision=decision,
                        explanation=explanation,
                        response=answer,
                    )
                )
                saved.flush()
                if requests_done % 100 == 0:
                    progress.set_postfix(
                        avg_request=f"{total_latency / requests_done:.2f}s",
                        workers=MAX_CONCURRENCY,
                        refresh=False,
                    )
                progress.update(1)

        workers = [
            asyncio.create_task(worker())
            for _ in range(min(MAX_CONCURRENCY, total - len(completed)))
        ]
        try:
            await asyncio.gather(*workers)
        finally:
            # Close workers before the output file and HTTP client, including
            # when an API error or interruption stops the run.
            for task in workers:
                task.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
        if policy_blocks:
            print(
                f"Recorded {policy_blocks} provider-blocked pairs with blank decisions; "
                "excluded from Yes/No metrics.",
                flush=True,
            )
