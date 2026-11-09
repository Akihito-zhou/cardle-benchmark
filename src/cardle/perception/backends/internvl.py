"""InternVL visual-prefill backend."""

from __future__ import annotations

from typing import Dict

from .base import HFAutoImageTextToTextBackend


class InternVLHFPrefillBackend(HFAutoImageTextToTextBackend):
    """Hugging Face backend for InternVL3.5 HF-format VLMs."""

    model_label = "internvl_hf"

    def model_load_kwargs(self) -> Dict[str, object]:
        return {
            "low_cpu_mem_usage": True,
        }
