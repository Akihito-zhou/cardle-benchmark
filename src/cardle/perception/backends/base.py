"""Shared helpers for visual-prefill model backends."""

from __future__ import annotations

from typing import Dict, Protocol

from cardle.perception.parsing import parse_json_object
from cardle.perception.schema import FRONT_TRIPLET


class PrefillBackend(Protocol):
    """Interface implemented by visual-prefill backends."""

    def generate(self, sample: Dict[str, object], prompt: str) -> Dict[str, object]:
        """Generate and parse a prefill prediction for one sample."""


class HFAutoImageTextToTextBackend:
    """Common Transformers image-text-to-text inference implementation."""

    model_label = "hf_auto_image_text_to_text"

    def __init__(self, model_name: str, max_new_tokens: int) -> None:
        try:
            import torch
            from PIL import Image
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as exc:
            raise RuntimeError(
                f"{self.model_label} backend requires torch, pillow, and transformers. "
                "Install them in the active environment before running real inference."
            ) from exc

        self.torch = torch
        self.Image = Image
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_name,
            torch_dtype=self._select_model_dtype(),
            device_map="auto",
            trust_remote_code=True,
            **self.model_load_kwargs(),
        ).eval()
        self.input_device = self._infer_input_device()

    def model_load_kwargs(self) -> Dict[str, object]:
        """Additional model-specific load kwargs."""

        return {}

    def _select_model_dtype(self):
        if not self.torch.cuda.is_available():
            return self.torch.float32
        major, _minor = self.torch.cuda.get_device_capability(0)
        if major >= 8:
            return self.torch.bfloat16
        return self.torch.float16

    def _infer_input_device(self):
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return "cuda" if self.torch.cuda.is_available() else "cpu"

    def generate(self, sample: Dict[str, object], prompt: str) -> Dict[str, object]:
        images = self._load_front_triplet_images(sample)
        messages = self.build_messages(images=images, prompt=prompt)
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.processor(
            text=[text],
            images=images,
            return_tensors="pt",
        ).to(self.input_device)
        generated_ids = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
        )
        generated_ids = generated_ids[:, inputs.input_ids.shape[1] :]
        raw_output = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        parsed, parse_error = parse_json_object(raw_output)
        return {
            "raw_output": raw_output,
            "parsed_prefill": parsed,
            "parse_error": parse_error,
        }

    def build_messages(self, images, prompt: str):
        return [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": images[0]},
                    {"type": "image", "image": images[1]},
                    {"type": "image", "image": images[2]},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

    def _load_front_triplet_images(self, sample: Dict[str, object]):
        return [
            self.Image.open(sample["sensor_paths"][channel]).convert("RGB")
            for channel in FRONT_TRIPLET
        ]
