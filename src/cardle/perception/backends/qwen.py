"""Qwen visual-prefill backend."""

from __future__ import annotations

from .base import HFAutoImageTextToTextBackend


class QwenHFPrefillBackend(HFAutoImageTextToTextBackend):
    """Hugging Face backend for local Qwen vision-language models."""

    model_label = "qwen_hf"
