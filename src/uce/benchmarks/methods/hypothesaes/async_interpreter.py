"""Async requests with the pinned HypotheSAEs prompts, samples, and fidelity metrics."""

import asyncio
import json
import os
from pathlib import Path

import numpy as np

from . import common


class AsyncInterpreter:
    def __init__(self, interpreter_model, annotator_model, concurrency, cache_name):
        from httpx2 import Limits
        from hypothesaes.interpret_neurons import NeuronInterpreter
        from openai import AsyncOpenAI, DefaultAioHttpClient

        self.native = NeuronInterpreter(
            interpreter_model=interpreter_model, annotator_model=annotator_model
        )
        self.interpreter_model = interpreter_model
        self.annotator_model = annotator_model
        self.semaphore = asyncio.Semaphore(concurrency)
        self.cache_path = Path(f"{cache_name}_interp-scoring.json")
        self.cache = json.loads(self.cache_path.read_text()) if self.cache_path.exists() else {}
        self.pending = {}
        self.unsaved = 0
        http = DefaultAioHttpClient(
            limits=Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
        )
        self.client = AsyncOpenAI(
            api_key=os.environ["OPENAI_KEY_SAE"], http_client=http, max_retries=5, timeout=120.0
        )

    async def __aenter__(self):
        await self.client.__aenter__()
        return self

    async def __aexit__(self, *exc):
        tasks = list(self.pending.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        try:
            self.flush_cache()
        finally:
            await self.client.__aexit__(*exc)

    def flush_cache(self):
        if self.unsaved:
            common.save_json(self.cache, self.cache_path)
            self.unsaved = 0

    async def completion(self, model, prompt, reasoning_effort):
        async with self.semaphore:
            response = await self.client.responses.create(
                model=model, input=prompt, reasoning={"effort": reasoning_effort}, store=False
            )
        return response.output_text

    async def interpret_neurons(self, texts, values, ids, config):
        column = ids[0]
        # Build prompts synchronously: upstream samplers set NumPy's global seed.
        prompt = self.native._build_interpretation_prompt(texts, values, column, 0, config)
        if prompt is None:
            return {column: [None]}
        response = await self.completion(
            self.interpreter_model, prompt, config.llm.reasoning_effort
        )
        return {column: [self.native._parse_interpretation(response)]}

    async def annotation(self, text, label, reasoning_effort):
        from hypothesaes.annotate import generate_cache_key, parse_completion
        from hypothesaes.utils import load_prompt

        key = generate_cache_key(label, text)
        if key in self.cache:
            return self.cache[key]
        if key not in self.pending:

            async def request():
                prompt = load_prompt("annotate").format(hypothesis=label, text=text)
                for _ in range(3):
                    response = await self.completion(self.annotator_model, prompt, reasoning_effort)
                    answer = parse_completion(response.strip().lower())
                    if answer is not None:
                        self.cache[key] = int(answer)
                        self.unsaved += 1
                        if self.unsaved >= 100:
                            self.flush_cache()
                        return int(answer)
                raise RuntimeError("Could not parse fidelity annotation; rerun to resume")

            self.pending[key] = asyncio.create_task(request())
        task = self.pending[key]
        try:
            return await task
        finally:
            if task.done():
                self.pending.pop(key, None)

    async def score_interpretations(self, texts, values, interpretations, config, reasoning_effort):
        result = {}
        for column, labels in interpretations.items():
            examples = config.sampling_function(
                texts=texts,
                activations=values,
                neuron_idx=column,
                n_examples=config.n_examples,
                max_words_per_example=config.max_words_per_example,
                random_seed=column,
                **config.sampling_kwargs,
            )
            samples = examples["positive_texts"] + examples["negative_texts"]
            binary = np.r_[
                np.ones(len(examples["positive_texts"])), np.zeros(len(examples["negative_texts"]))
            ]
            raw = np.array(examples["positive_activations"] + examples["negative_activations"])
            # Same sample for every candidate; requests share a global concurrency cap.
            answers = await asyncio.gather(
                *(
                    self.annotation(text, label, reasoning_effort)
                    for label in labels
                    for text in samples
                )
            )
            answers = np.asarray(answers).reshape(len(labels), len(samples))
            result[column] = {
                label: self.native._compute_metrics(annotations, binary, raw)
                for label, annotations in zip(labels, answers)
            }
        self.flush_cache()
        return result
