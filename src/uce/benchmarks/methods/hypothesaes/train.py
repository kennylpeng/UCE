#!/usr/bin/env python3
"""Train a dataset-specific SAE on cached Gemini embeddings, then encode train and test."""

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.model_selection import GroupShuffleSplit

from . import common


def validation_split(frame):
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=common.VALIDATION_FRACTION, random_state=common.SEED
    )
    return next(splitter.split(frame, groups=frame.group_id))


def main(device="auto"):
    import torch
    from hypothesaes.sae import SparseAutoencoder

    if not 1 <= common.K <= common.M:
        raise ValueError("Require 1 <= K <= M")
    expected = common.settings()
    # Fail on incomplete embedding caches before starting training.
    values = {split: common.load_embeddings(split) for split in ("train", "test")}
    if device == "auto":
        device = (
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
    print(f"{common.DATA.name} SAE: M={common.M}, K={common.K}, device={device}", flush=True)
    np.random.seed(common.SEED)
    torch.manual_seed(common.SEED)
    model = SparseAutoencoder(
        input_dim=values["train"].shape[1],
        m_total_neurons=common.M,
        k_active_neurons=common.K,
        device=device,
    )
    common.OUTPUT.mkdir(parents=True, exist_ok=True)
    checkpoint = common.OUTPUT / "sae.pt"
    if checkpoint.exists():
        common.check_run()
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        print("Reusing saved SAE checkpoint")
    else:
        if any(common.OUTPUT.glob("*.npz")) or (common.OUTPUT / "concept_dict.json").exists():
            raise ValueError(
                "Baseline outputs exist without a checkpoint; choose a new OUTPUT directory"
            )
        fit, validation = validation_split(common.read_split("train"))
        print(f"Training on {len(fit)} texts; validating on {len(validation)}")
        history = model.fit(
            torch.from_numpy(values["train"][fit]),
            X_val=torch.from_numpy(values["train"][validation]),
            batch_size=common.BATCH_SIZE,
            learning_rate=common.LEARNING_RATE,
            n_epochs=common.N_EPOCHS,
            patience=common.PATIENCE,
        )
        pd.DataFrame(history).to_csv(common.OUTPUT / "training_history.csv", index=False)
        temporary = checkpoint.with_suffix(".tmp.pt")
        torch.save(model.state_dict(), temporary)
        temporary.replace(checkpoint)
        common.save_json(
            dict(settings=expected, checkpoint_sha256=common.sha256(checkpoint)),
            common.OUTPUT / "run.json",
        )
    common.link_test_csv()
    for split, matrix in values.items():
        destination = common.OUTPUT / f"{split}.npz"
        if destination.exists():
            existing = sparse.load_npz(destination)
            if existing.shape != (len(matrix), common.M):
                raise ValueError(f"Invalid activation shape: {destination}")
            continue
        activations = model.get_activations(matrix, batch_size=common.BATCH_SIZE)
        temporary = destination.with_suffix(".tmp.npz")
        sparse.save_npz(temporary, sparse.csr_matrix(activations))
        temporary.replace(destination)
        print(f"Saved {destination}")
