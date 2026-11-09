"""Factory for visual-prefill backends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .base import PrefillBackend
from .dry_run import DryRunPrefillBackend
from .internvl import InternVLHFPrefillBackend
from .openai import OpenAIPrefillBackend
from .qwen import QwenHFPrefillBackend


@dataclass(frozen=True)
class BackendSpec:
    name: str
    default_model_name: str
    builder: Callable[[str, int], PrefillBackend]


BACKEND_SPECS = {
    "dry_run": BackendSpec(
        name="dry_run",
        default_model_name="dry_run",
        builder=lambda model_name, max_new_tokens: DryRunPrefillBackend(
            model_name=model_name
        ),
    ),
    "qwen_hf": BackendSpec(
        name="qwen_hf",
        default_model_name="Qwen/Qwen3-VL-2B-Instruct",
        builder=lambda model_name, max_new_tokens: QwenHFPrefillBackend(
            model_name=model_name,
            max_new_tokens=max_new_tokens,
        ),
    ),
    "internvl_hf": BackendSpec(
        name="internvl_hf",
        default_model_name="OpenGVLab/InternVL3_5-2B-HF",
        builder=lambda model_name, max_new_tokens: InternVLHFPrefillBackend(
            model_name=model_name,
            max_new_tokens=max_new_tokens,
        ),
    ),
    "openai": BackendSpec(
        name="openai",
        default_model_name="gpt-5.4-mini",
        builder=lambda model_name, max_new_tokens: OpenAIPrefillBackend(
            model_name=model_name,
            max_new_tokens=max_new_tokens,
        ),
    ),
}

BACKEND_CHOICES = tuple(BACKEND_SPECS)


def build_prefill_backend(
    backend: str,
    model_name: str,
    max_new_tokens: int,
) -> PrefillBackend:
    try:
        spec = BACKEND_SPECS[backend]
    except KeyError as exc:
        raise ValueError(f"Unsupported VLM prefill backend: {backend}") from exc
    resolved_model_name = model_name or spec.default_model_name
    return spec.builder(resolved_model_name, max_new_tokens)
