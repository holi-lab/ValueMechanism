"""Matched intrinsic/prompted response generation with resumable outputs."""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Protocol

import torch

from .records import ValueRecord
from .storage import ResumableJsonl, write_json

LOGGER = logging.getLogger(__name__)


class GenerationBackend(Protocol):
    model_id: str
    revision: str

    @property
    def generation_config(self) -> Mapping[str, Any]: ...

    def generate(self, *, system_prompt: str, question: str, seed: int) -> str: ...


class TransformersGenerator:
    """Small, architecture-agnostic Hugging Face generation backend."""

    def __init__(
        self,
        model_id: str,
        *,
        revision: str = "main",
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        device_map: str = "auto",
        torch_dtype: str = "auto",
    ) -> None:
        if max_new_tokens < 1 or not math.isfinite(temperature) or temperature < 0:
            raise ValueError("max_new_tokens must be positive and temperature finite/nonnegative")
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self.revision = revision
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        dtype = torch_dtype if torch_dtype == "auto" else getattr(torch, torch_dtype)
        self.tokenizer: Any = AutoTokenizer.from_pretrained(  # type: ignore[no-untyped-call]
            model_id, revision=revision
        )
        self.model: Any = AutoModelForCausalLM.from_pretrained(
            model_id,
            revision=revision,
            device_map=device_map,
            dtype=dtype,
        )
        self.model.eval()  # type: ignore[no-untyped-call]
        # Record the resolved Hub commit instead of a moving branch name when
        # Transformers provides it. Local checkpoints retain the supplied ID.
        self.revision = getattr(self.model.config, "_commit_hash", None) or revision

    def _generation_options(self) -> dict[str, Any]:
        options: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.temperature > 0,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if self.temperature > 0:
            options["temperature"] = self.temperature
        return options

    @property
    def generation_config(self) -> Mapping[str, Any]:
        return {
            "options": self._generation_options(),
            "model_defaults": self.model.generation_config.to_dict(),
            "dtype": str(self.model.dtype),
            "tokenizer_commit": self.tokenizer.init_kwargs.get("_commit_hash"),
            "chat_template": self.tokenizer.chat_template,
        }

    def generate(self, *, system_prompt: str, question: str, seed: int) -> str:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": question})
        inputs = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            tokenizer_kwargs={"return_token_type_ids": False},
        )
        device = self.model.get_input_embeddings().weight.device
        inputs = {key: value.to(device) for key, value in inputs.items()}
        torch.manual_seed(seed)
        with torch.inference_mode():
            output = self.model.generate(**inputs, **self._generation_options())
        prompt_length = inputs["input_ids"].shape[1]
        decoded = self.tokenizer.decode(output[0, prompt_length:], skip_special_tokens=True)
        return str(decoded).strip()


def with_generation(
    record: ValueRecord, *, response: str, backend: GenerationBackend
) -> ValueRecord:
    payload = record.model_dump(mode="json", exclude={"id"})
    payload.update(
        response=response,
        generation_model=backend.model_id,
        generation_revision=backend.revision,
    )
    payload["metadata"] = {
        **record.metadata,
        "generation_config": dict(backend.generation_config),
    }
    return ValueRecord.model_validate(payload)


def generate_records(
    records: Iterable[ValueRecord],
    backend: GenerationBackend,
    output_path: Path,
    *,
    limit: int | None = None,
) -> tuple[int, int]:
    """Generate missing records; return ``(generated, skipped)``."""

    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    contract = {
        "format": "value-mechanism-generation-v2",
        "model": backend.model_id,
        "revision": backend.revision,
        "generation_config": dict(backend.generation_config),
    }
    encoded = json.dumps(contract, sort_keys=True, separators=(",", ":"), allow_nan=False)
    contract_hash = hashlib.sha256(encoded.encode()).hexdigest()
    contract_path = output_path.with_suffix(output_path.suffix + ".contract.json")
    if contract_path.exists():
        if json.loads(contract_path.read_text(encoding="utf-8")) != contract:
            raise ValueError("Generation contract changed; use a separate output path")
    elif output_path.exists():
        raise ValueError("Existing generation cache has no contract; use a separate output path")
    else:
        write_json(contract_path, contract)
    cache = ResumableJsonl(output_path)
    generated = skipped = 0
    for index, record in enumerate(records):
        if limit is not None and index >= limit:
            break
        # Input identity deliberately excludes the not-yet-generated response.
        input_key = f"input:{record.id}:{contract_hash}"
        if cache.contains(input_key):
            skipped += 1
            continue
        if record.seed is None:
            raise ValueError("Cannot regenerate a legacy record with an unrecorded seed")
        response = backend.generate(
            system_prompt=record.system_prompt,
            question=record.question,
            seed=record.seed,
        )
        result = with_generation(record, response=response, backend=backend)
        cache.append(
            {
                "id": input_key,
                "record_id": result.id,
                "record": result.model_dump(mode="json"),
            }
        )
        generated += 1
        LOGGER.info("generated record %s", result.id)
    return generated, skipped


def read_generation_cache(path: Path) -> list[ValueRecord]:
    import json

    output: list[ValueRecord] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                output.append(ValueRecord.model_validate(json.loads(line)["record"]))
    return output
