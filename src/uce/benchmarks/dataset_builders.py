"""Pinned dataset sources and deterministic preprocessing."""

import random
import warnings

PER_CLASS = 2000

RLHF_PER_CLASS = 10000

MAX_WORDS = 180

SEED = 42

DATASETS = {
    "political_tweets": ("Jacobvs/PoliticalTweets", ["Democrat", "Republican"]),
    "math": ("ShadenA/MathNet", ["algebra", "geometry", "number_theory", "discrete_math"]),
    "rotten_tomatoes": ("cornell-movie-review-data/rotten_tomatoes", ["negative", "positive"]),
    "rlhf_helpful": ("Anthropic/hh-rlhf", ["chosen", "rejected"]),
    "rlhf_harmless": ("Anthropic/hh-rlhf", ["chosen", "rejected"]),
    "news": ("fancyzhx/ag_news", ["World", "Sports", "Business", "Sci/Tech"]),
}

SOURCE_REVISIONS = {
    "Jacobvs/PoliticalTweets": "1ddaa14beed79edda621fdd72ad22fd654d760b3",
    "ShadenA/MathNet": "33e6b3bc254e6f0f0c1479b4252f5e9dd551d56c",
    "cornell-movie-review-data/rotten_tomatoes": "aa13bc287fa6fcab6daf52f0dfb9994269ffea28",
    "Anthropic/hh-rlhf": "09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa",
    "fancyzhx/ag_news": "eb185aade064a813bc0b7f42de02595523103ca4",
}

TOPICS = {
    "algebra": "algebra",
    "geometry": "geometry",
    "number theory": "number_theory",
    "discrete mathematics": "discrete_math",
    "combinatorics": "discrete_math",
}


def clean(text, max_words):
    """Match notebook preprocessing: normalize whitespace and limit length."""
    return " ".join(text.split()[:max_words]) if isinstance(text, str) else ""


def parse_math_problem(row):
    """Keep text-only problems belonging to one mapped topic, in any language."""
    text = row.get("problem_markdown", "") or ""
    if row.get("images") or "![" in text or "attached_image_" in text:
        return "", None
    topics = {t.split(">", 1)[0].strip().lower() for t in (row.get("topics_flat") or [])}
    categories = {TOPICS[t] for t in topics if t in TOPICS}
    return (text, categories.pop()) if len(categories) == 1 else ("", None)


def collect(name, records, per_class, max_words):
    """Collect up to twice the split target, excluding duplicate texts."""
    classes = DATASETS[name][1]
    buckets = {category: [] for category in classes}
    seen_texts = set()
    seen_prompts = set()

    for row_number, row in enumerate(records):
        if name.startswith("rlhf_"):
            # Split pairs as a unit; encode only the final assistant replies.
            prompt, separator, chosen = row["chosen"].rpartition("\n\nAssistant:")
            other_prompt, other_separator, rejected = row["rejected"].rpartition("\n\nAssistant:")
            if (
                not separator
                or not other_separator
                or prompt != other_prompt
                or prompt in seen_prompts
            ):
                continue
            examples = [
                ("chosen", clean(chosen, max_words)),
                ("rejected", clean(rejected, max_words)),
            ]
        else:
            if name == "math":
                text, category = parse_math_problem(row)
            elif name == "political_tweets":
                text, category = row["text"], row["party"]
            else:
                text, category = row["text"], classes[row["label"]]
            if category not in buckets or len(buckets[category]) >= 2 * per_class:
                continue
            examples = [(category, clean(text, max_words))]

        keys = [text.casefold() for _, text in examples]
        if (
            any(len(text) < 15 for _, text in examples)
            or len(set(keys)) != len(keys)
            or any(key in seen_texts for key in keys)
        ):
            continue
        seen_texts.update(keys)
        if name.startswith("rlhf_"):
            seen_prompts.add(prompt)
        for category, text in examples:
            buckets[category].append({"text": text, "category": category, "group_id": row_number})
        if all(len(rows) >= 2 * per_class for rows in buckets.values()):
            break
    return buckets


def split_buckets(buckets, per_class, seed, paired=False):
    """Split each class independently; identical shuffles keep RLHF pairs together."""
    result = {"train": [], "test": []}
    for index, (category, rows) in enumerate(buckets.items()):
        count = min(per_class, len(rows) // 2)
        if count < 1:
            raise ValueError(f"Need at least two usable examples for {category}")
        if count < per_class:
            warnings.warn(
                f"{category}: requested {per_class} per split; using {count}.", stacklevel=2
            )
        rows = rows.copy()
        random.Random(seed if paired else seed + index).shuffle(rows)
        result["train"].extend(rows[:count])
        result["test"].extend(rows[count : 2 * count])
    for rows in result.values():
        random.Random(seed).shuffle(rows)
    return result
