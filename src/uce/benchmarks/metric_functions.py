"""Shared measurement definitions, with no model or API dependencies."""

from textwrap import wrap

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import fisher_exact
from sklearn.linear_model import LinearRegression
from sklearn.metrics import explained_variance_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

N_HYPOTHESES = 20


def measure_enrichment(folder, concepts_path=None, annotations_path=None):
    test = pd.read_csv(folder / "test.csv", keep_default_na=False)
    concepts = pd.read_csv(
        concepts_path or folder / "train_enrichment.csv", dtype={"concept_id": str}
    )
    answers = pd.read_csv(
        annotations_path or folder / "test_annotations.csv",
        keep_default_na=False,
        usecols=["text_id", "concept_id", "decision"],
        dtype={"concept_id": str},
    )
    if answers.duplicated(["text_id", "concept_id"]).any():
        raise ValueError("Annotations contain duplicate text/concept pairs")
    if not answers.text_id.isin(test.index).all():
        raise ValueError("Annotation text_id is outside the test dataset")
    answers = answers[answers.decision.isin(["Yes", "No"])].copy()
    answers["category"] = answers.text_id.map(test.category)
    answers["active"] = answers.decision.eq("Yes")
    groups = {concept_id: rows for concept_id, rows in answers.groupby("concept_id")}
    rows = []
    for concept in concepts.itertuples(index=False):
        observed = groups.get(concept.concept_id, answers.iloc[:0])
        inside = observed.loc[observed.category.eq(concept.category), "active"]
        outside = observed.loc[observed.category.ne(concept.category), "active"]
        p1, p0 = inside.mean(), outside.mean()
        effect = p1 - p0
        p_value = np.nan
        if len(inside) and len(outside):
            yes1, yes0 = int(inside.sum()), int(outside.sum())
            p_value = fisher_exact(
                [[yes1, len(inside) - yes1], [yes0, len(outside) - yes0]], alternative="two-sided"
            ).pvalue
        adjusted_p_value = np.minimum(1, N_HYPOTHESES * p_value)
        rows.append(
            dict(
                concept_id=concept.concept_id,
                concept_label=concept.concept_label,
                category=concept.category,
                category_size=len(inside),
                reference_size=len(outside),
                category_mean=p1,
                reference_mean=p0,
                effect=effect,
                p_value=p_value,
                adjusted_p_value=adjusted_p_value,
            )
        )
    return pd.DataFrame(rows)


def top50_balanced_fidelity(actual, predicted, values):
    """Use the top 50 active scores and equally many seed-0 sampled inactive rows."""
    active, inactive = np.flatnonzero(predicted), np.flatnonzero(~predicted)
    size = min(50, len(active), len(inactive))
    if not size:
        return dict(top50_balanced_n=0, top50_balanced_f1=np.nan)
    active = active[np.argsort(-values[active], kind="stable")[:size]]
    inactive = np.random.default_rng(0).choice(inactive, size=size, replace=False)
    tp = int(actual[active].sum())
    fp = size - tp
    fn = int(actual[inactive].sum())
    return dict(top50_balanced_n=2 * size, top50_balanced_f1=2 * tp / (2 * tp + fp + fn))


def measure_fidelity(dataset, folder, threshold, annotations_path=None, scores_path=None):
    test = pd.read_csv(dataset / "test.csv", keep_default_na=False)
    scores = sparse.load_npz(scores_path or folder / "test.npz").tocsc()
    if scores.shape[0] != len(test):
        raise ValueError("Activation rows do not match test.csv")
    concepts = pd.read_csv(folder / "train_enrichment.csv", dtype={"concept_id": str})
    concepts = concepts.drop_duplicates("concept_id")
    answers = pd.read_csv(
        annotations_path or dataset / "test_annotations.csv",
        keep_default_na=False,
        usecols=["text_id", "concept_id", "decision"],
        dtype={"concept_id": str},
    )
    if answers.duplicated(["text_id", "concept_id"]).any():
        raise ValueError("Annotations contain duplicate text/concept pairs")
    if not answers.text_id.isin(test.index).all():
        raise ValueError("Annotation text_id is outside the test dataset")
    answers = answers[answers.decision.isin(["Yes", "No"])]
    groups = {concept_id: rows for concept_id, rows in answers.groupby("concept_id")}
    rows = []
    for concept in concepts.itertuples(index=False):
        column = int(concept.concept_id)
        if not 0 <= column < scores.shape[1]:
            raise ValueError(f"Concept ID outside activation columns: {concept.concept_id}")
        observed = groups.get(concept.concept_id, answers.iloc[:0]).sort_values("text_id")
        values = scores.getcol(column).toarray().ravel()[observed.text_id.to_numpy(dtype=int)]
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite scores for concept {concept.concept_id}")
        actual = observed.decision.eq("Yes").to_numpy()
        predicted = values > threshold
        rows.append(
            dict(
                concept_id=concept.concept_id,
                concept_label=concept.concept_label,
                threshold=threshold,
                **top50_balanced_fidelity(actual, predicted, values),
            )
        )
    return pd.DataFrame(rows)


def annotation_matrix(test, answers, concept_ids):
    answers = answers[answers.concept_id.isin(concept_ids)]
    if answers.duplicated(["text_id", "concept_id"]).any():
        raise ValueError("Duplicate annotation text/concept pairs")
    if not answers.decision.isin(["Yes", "No"]).all():
        raise ValueError("Regression requires valid Yes/No annotations")
    if not answers.text_id.isin(test.index).all():
        raise ValueError("Annotation text_id is outside test.csv")
    x = (
        answers.assign(value=answers.decision.eq("Yes").astype(float))
        .pivot(index="text_id", columns="concept_id", values="value")
        .reindex(index=test.index, columns=sorted(concept_ids))
    )
    if x.isna().any().any():
        raise ValueError("Regression requires complete annotations for selected concepts")
    return x.to_numpy()


def explained_variance(test, answers, concept_ids):
    """Five-fold OLS; all selected Yes/No annotations jointly predict category."""
    x = annotation_matrix(test, answers, concept_ids)
    y = pd.get_dummies(test.category).to_numpy(dtype=float)
    if test.category.nunique() < 2:
        raise ValueError("At least two categories are required")
    if set(test.category) == {"chosen", "rejected"}:
        folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(
            x, test.category, test.group_id
        )
    else:
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(x, test.category)
    predictions = np.empty_like(y)
    for train, held_out in folds:
        predictions[held_out] = LinearRegression().fit(x[train], y[train]).predict(x[held_out])
    return explained_variance_score(y, predictions, multioutput="uniform_average")


def metric_colors(values, lower_is_better=False):
    """White-to-gold row scale; missing and all-equal rows stay white."""
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    colors = ["FFFFFF"] * len(values)
    if not finite.any() or np.ptp(values[finite]) == 0:
        return colors
    relative = (values[finite] - values[finite].min()) / np.ptp(values[finite])
    if lower_is_better:
        relative = 1 - relative
    white = np.array([255, 255, 255])
    gold = np.array([255, 217, 102])
    for index, score in zip(np.flatnonzero(finite), relative):
        rgb = np.rint(white + score * (gold - white)).astype(int)
        colors[index] = "".join(f"{channel:02X}" for channel in rgb)
    return colors


def summarize(enrichment, fidelity):
    valid = enrichment.dropna(subset=["effect", "adjusted_p_value"])
    return dict(
        significant_correct_fraction=(valid.effect.gt(0) & valid.adjusted_p_value.le(0.05)).mean(),
        significant_incorrect_fraction=(
            valid.effect.lt(0) & valid.adjusted_p_value.lt(0.05)
        ).mean(),
        top50_balanced_f1=fidelity.top50_balanced_f1.mean(),
    )


def latex_escape(value):
    return "".join(
        {"%": r"\%", "&": r"\&", "_": r"\_", "#": r"\#", ">": r"\textgreater{}"}.get(char, char)
        for char in str(value)
    )


def latex_setting_header(label):
    name, separator, qualifier = label.partition(" (")
    lines = wrap(name, width=16, break_long_words=False, break_on_hyphens=False)
    if separator:
        lines.append("(" + qualifier)
    return r"\shortstack{" + r"\\".join(latex_escape(line) for line in lines) + "}"


def prepare_annotations(test, answers, concept_ids, drop_incomplete=False):
    """Keep original text IDs; optionally exclude incomplete texts or RLHF pairs."""
    answers = answers[answers.concept_id.isin(concept_ids)].copy()
    if answers.duplicated(["text_id", "concept_id"]).any():
        raise ValueError("Duplicate annotation text/concept pairs")
    if not answers.text_id.isin(test.index).all():
        raise ValueError("Annotation text_id is outside test.csv")
    valid = answers[answers.decision.isin(["Yes", "No"])]
    counts = valid.groupby("text_id").size().reindex(test.index, fill_value=0)
    incomplete = counts.ne(len(concept_ids))
    if incomplete.any() and not drop_incomplete:
        raise ValueError(
            f"{incomplete.sum()} texts have missing or unanswered annotations; "
            "use --drop-incomplete to exclude them (whole pairs for RLHF)"
        )
    if set(test.category) == {"chosen", "rejected"}:
        incomplete = test.group_id.isin(test.loc[incomplete, "group_id"])
    retained = test.loc[~incomplete]
    if retained.empty:
        raise ValueError("No complete texts remain")
    return retained, valid[valid.text_id.isin(retained.index)]
