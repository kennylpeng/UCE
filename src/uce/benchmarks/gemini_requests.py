"""Stable Gemini embedding API requests; task_type is omitted by default."""

from random import uniform
from time import monotonic, sleep

from tqdm import tqdm

DIMENSIONS = 3072
PREFIX = "title: none | text: "
EMBEDDING_MODEL = "gemini-embedding-2"
REQUEST_INTERVAL = 0.0
MAX_QUOTA_ATTEMPTS = 8
_last_request_at = 0.0


def request_embeddings(client, batch, recipe=None):
    """Retry minute-level quotas without discarding already cached batches."""
    from google.genai import errors, types

    global _last_request_at
    recipe = recipe or {}
    config = types.EmbedContentConfig(
        output_dimensionality=recipe.get("dimensions", DIMENSIONS),
        **({"task_type": recipe["task_type"]} if recipe.get("task_type") else {}),
        # Handle 429 here so waits are visible; retain SDK retries for server errors.
        http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(
                http_status_codes=[408, 500, 502, 503, 504],
            )
        ),
    )
    contents = [
        types.Content(parts=[types.Part(text=recipe.get("prefix", PREFIX) + text)])
        for text in batch
    ]
    for attempt in range(MAX_QUOTA_ATTEMPTS):
        wait = REQUEST_INTERVAL - (monotonic() - _last_request_at)
        if wait > 0:
            sleep(wait)
        _last_request_at = monotonic()
        try:
            return client.models.embed_content(
                model=recipe.get("embedding_model", EMBEDDING_MODEL),
                contents=contents,
                config=config,
            )
        except errors.ClientError as error:
            if error.code != 429 or attempt == MAX_QUOTA_ATTEMPTS - 1:
                raise
            # Daily/zero-allocation quotas need a reset or account change.
            message = str(error).lower()
            if any(
                term in message for term in ("perday", "per day", "per_day", "daily", "limit: 0")
            ):
                raise
            delay = min(300, 60 * 2**attempt)
            headers = getattr(error.response, "headers", {})
            try:
                delay = max(delay, float(headers.get("retry-after", 0)))
            except (TypeError, ValueError):
                pass
            for detail in error.details.get("error", {}).get("details", []):
                if detail.get("@type", "").endswith("RetryInfo"):
                    try:
                        delay = max(delay, float(detail["retryDelay"].removesuffix("s")))
                    except (KeyError, TypeError, ValueError, AttributeError):
                        pass
            delay += uniform(0, 1)
            tqdm.write(str(error))
            tqdm.write(
                f"Gemini quota limit: waiting {delay:.1f}s before retry {attempt + 2}/{MAX_QUOTA_ATTEMPTS}"
            )
            sleep(delay)
