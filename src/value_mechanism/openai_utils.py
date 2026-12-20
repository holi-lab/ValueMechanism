"""Minimal OpenAI chat helper: retries, optional structured output, thread-pool batching."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from tqdm import tqdm

_CLIENT = None


def get_client() -> Any:
    """Lazily create a shared OpenAI client (reads OPENAI_API_KEY / OPENAI_BASE_URL from env)."""
    global _CLIENT
    if _CLIENT is None:
        from openai import OpenAI

        _CLIENT = OpenAI()
    return _CLIENT


def chat(
    messages: list[dict[str, str]],
    model: str,
    temperature: float | None = 0.0,
    response_format: Any = None,
    max_retries: int = 5,
    **kwargs: Any,
) -> Any:
    """One chat completion. `response_format` may be a pydantic model (parsed object returned),
    a dict such as {"type": "json_object"} (raw text returned), or None (raw text)."""
    client = get_client()
    params: dict[str, Any] = {"model": model, "messages": messages, **kwargs}
    if temperature is not None:
        params["temperature"] = temperature
    for attempt in range(max_retries):
        try:
            if isinstance(response_format, type):
                resp = client.beta.chat.completions.parse(response_format=response_format, **params)
                return resp.choices[0].message.parsed
            if response_format is not None:
                params["response_format"] = response_format
            resp = client.chat.completions.create(**params)
            return resp.choices[0].message.content
        except Exception:  # noqa: BLE001 - retry any API/network error
            if attempt == max_retries - 1:
                raise
            time.sleep(min(2**attempt, 30))


def batch_map(fn: Callable[[Any], Any], items: Sequence[Any], workers: int = 16,
              desc: str | None = None) -> list[Any]:
    """Apply `fn` to every item concurrently (order preserved)."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(tqdm(pool.map(fn, items), total=len(items), desc=desc, disable=desc is None))
