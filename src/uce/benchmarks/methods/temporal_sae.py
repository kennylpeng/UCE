"""Inference-only Gemma-2-2B/T-SAE adapter with Carlson's document pooling.

The thresholded encoder equation follows AI4LIFE-GROUP/temporal-saes,
dictionary_learning/trainers/temporal_sequence_top_k.py. No training code or
decoder weights are needed at inference. Model dependencies are loaded lazily.
"""

import json

import numpy as np
from scipy import sparse

MODEL_ID = "google/gemma-2-2b"
MODEL_REVISION = "c5ebcd40d208330abc697524c919956e692655cf"
SAE_ID = "alex-oesterling/temporal-saes"
SAE_REVISION = "d37599750af4e10c1f7100fa2b6f6508dc1d19a1"
ACTIVATION_EPS = 1e-6


def concept_groups(explanations, width):
    """Match Carlson's whitespace/case dedup; omit features without labels.

    Contiguous output IDs follow ascending minimum original feature ID. Preserve
    the shortest original label and the original feature IDs as metadata.
    """
    buckets = {}
    for key, label in sorted(explanations.items(), key=lambda item: int(item[0])):
        feature = int(key)
        if not 0 <= feature < width:
            raise ValueError(f"Feature ID outside SAE width: {feature}")
        if not isinstance(label, str) or not label.strip():
            continue
        buckets.setdefault(" ".join(label.split()).lower(), []).append((feature, label))
    return {
        i: {
            "label": min(items, key=lambda item: (len(item[1]), item[0]))[1],
            "feature_ids": [feature for feature, _ in items],
        }
        for i, items in enumerate(buckets.values())
    }


class TemporalSAEEncoder:
    def __init__(
        self,
        model,
        tokenizer,
        weights,
        concept_dict,
        *,
        layer=12,
        device="cpu",
        token_batch_size=128,
        max_length=8192,
    ):
        import torch

        if token_batch_size < 1 or max_length < 2:
            raise ValueError("token_batch_size must be positive; max_length must be >= 2")
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.device = device
        self.layer = layer
        self.token_batch_size = token_batch_size
        self.max_length = max_length
        self.concept_dict = concept_dict
        self.weights = {
            key: weights[key].detach().to(device=device, dtype=torch.float32)
            for key in ("W_enc", "b_enc", "b_dec", "threshold")
        }
        self.width = self.weights["W_enc"].shape[1]
        threshold = self.weights["threshold"]
        if threshold.numel() != 1 or not torch.isfinite(threshold).all() or threshold.item() < 0:
            raise ValueError("T-SAE requires a calibrated nonnegative inference threshold")
        self.feature_to_concept = np.full(self.width, -1, dtype=np.int64)
        for concept_id, record in concept_dict.items():
            self.feature_to_concept[record["feature_ids"]] = concept_id

    @classmethod
    def from_pretrained(cls, *, device="auto", dtype="auto", **kwargs):
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if device == "auto":
            device = (
                "cuda"
                if torch.cuda.is_available()
                else "mps"
                if torch.backends.mps.is_available()
                else "cpu"
            )
        if dtype == "auto":
            dtype = "float32" if device == "cpu" else "float16"
        files = {
            name: hf_hub_download(SAE_ID, f"trainer_0/{name}", revision=SAE_REVISION)
            for name in ("config.json", "explanations.json", "ae.pt")
        }
        config = json.loads(open(files["config.json"]).read())["trainer"]
        if config["lm_name"] != MODEL_ID or config["layer"] != 12:
            raise ValueError("Unexpected T-SAE backbone/layer")
        weights = torch.load(files["ae.pt"], map_location="cpu", weights_only=True)
        if tuple(weights["W_enc"].shape) != (config["activation_dim"], config["dict_size"]):
            raise ValueError("T-SAE weights do not match configuration")
        concepts = concept_groups(
            json.loads(open(files["explanations.json"]).read()), config["dict_size"]
        )
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            revision=MODEL_REVISION,
            dtype=getattr(torch, dtype),
            attn_implementation="eager",
        ).to(device)
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
        return cls(
            model, tokenizer, weights, concepts, layer=config["layer"], device=device, **kwargs
        )

    def pool(self, hidden, valid_tokens):
        """Max over non-BOS, non-padding tokens, then max over duplicate labels."""
        import torch

        rows = []
        w = self.weights
        for document, mask in zip(hidden, valid_tokens):
            tokens = document[mask]
            maxima = torch.zeros(self.width, device=self.device, dtype=torch.float32)
            for chunk in tokens.split(self.token_batch_size):
                if not len(chunk):
                    continue
                activations = torch.relu((chunk.float() - w["b_dec"]) @ w["W_enc"] + w["b_enc"])
                activations *= activations > w["threshold"]
                maxima = torch.maximum(maxima, activations.amax(dim=0))
            raw = maxima.cpu().numpy()
            pooled = np.zeros(len(self.concept_dict), dtype=np.float32)
            features = np.flatnonzero(self.feature_to_concept >= 0)
            np.maximum.at(pooled, self.feature_to_concept[features], raw[features])
            rows.append(sparse.csr_matrix(pooled.reshape(1, -1)))
        return sparse.vstack(rows, format="csr")

    def encode(self, texts, batch_size=1):
        """Return sparse max strengths; document presence is score > 1e-6.

        Stop the backbone immediately after the selected decoder block: later
        layers and vocabulary logits cannot affect this SAE's input.
        """
        import torch

        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        chunks = []

        class CapturedLayer(Exception):
            pass

        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                inputs = self.tokenizer(
                    texts[start : start + batch_size],
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(self.device)
                mask = inputs["attention_mask"].bool()
                # Carlson drops the first token (Gemma's automatically added BOS).
                first = mask.to(torch.int32).argmax(dim=1)
                if not (
                    inputs["input_ids"][torch.arange(len(mask), device=self.device), first]
                    == self.tokenizer.bos_token_id
                ).all():
                    raise ValueError("Expected Gemma BOS as the first non-padding token")
                mask[torch.arange(len(mask), device=self.device), first] = False

                def capture(module, args, output):
                    hidden = output[0] if isinstance(output, tuple) else output
                    chunks.append(self.pool(hidden, mask))
                    raise CapturedLayer

                handle = self.model.model.layers[self.layer].register_forward_hook(capture)
                try:
                    self.model.model(**inputs, use_cache=False)
                except CapturedLayer:
                    pass
                else:
                    raise RuntimeError("Gemma did not execute the selected SAE layer")
                finally:
                    handle.remove()
        return (
            sparse.vstack(chunks, format="csr")
            if chunks
            else sparse.csr_matrix((0, len(self.concept_dict)), dtype=np.float32)
        )
