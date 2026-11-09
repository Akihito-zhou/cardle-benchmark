"""Visual-prefill backend registry."""

from .factory import BACKEND_CHOICES, BACKEND_SPECS, build_prefill_backend

__all__ = ["BACKEND_CHOICES", "BACKEND_SPECS", "build_prefill_backend"]
