"""OpenAI API backend for front-triplet visual prefill."""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict

from cardle.perception.parsing import parse_json_object
from cardle.perception.schema import FRONT_TRIPLET


class OpenAIPrefillBackend:
    """Call an OpenAI vision model through the Chat Completions API."""

    model_label = "openai"

    def __init__(self, model_name: str, max_new_tokens: int) -> None:
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.api_key = _load_openai_api_key()
        self.base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")

    def generate(self, sample: Dict[str, object], prompt: str) -> Dict[str, object]:
        raw_output = self._chat_completion(sample=sample, prompt=prompt)
        parsed, parse_error = parse_json_object(raw_output)
        return {
            "raw_output": raw_output,
            "parsed_prefill": parsed,
            "parse_error": parse_error,
        }

    def _chat_completion(self, sample: Dict[str, object], prompt: str) -> str:
        content = [{"type": "text", "text": prompt}]
        for channel in FRONT_TRIPLET:
            image_url = _path_to_data_url(Path(str(sample["sensor_paths"][channel])))
            content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": image_url,
                        "detail": "low",
                    },
                }
            )

        payload = {
            "model": self.model_name,
            "messages": [
                {
                    "role": "user",
                    "content": content,
                }
            ],
            "max_completion_tokens": self.max_new_tokens,
            "temperature": 0,
            "response_format": {"type": "json_object"},
        }
        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=data,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        response_payload = _urlopen_with_retries(request)

        try:
            return str(response_payload["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"Unexpected OpenAI API response: {response_payload}") from exc


def _load_openai_api_key() -> str:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if api_key:
        return api_key

    env_path = Path.cwd() / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8-sig").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            key, value = stripped.split("=", 1)
            if key.strip() == "OPENAI_API_KEY":
                api_key = value.strip().strip('"').strip("'")
                if api_key:
                    os.environ["OPENAI_API_KEY"] = api_key
                    return api_key

    raise RuntimeError(
        "OPENAI_API_KEY is not set. Put it in the environment or in the project .env file."
    )


def _path_to_data_url(path: Path) -> str:
    mime_type, _encoding = mimetypes.guess_type(path.name)
    if not mime_type:
        mime_type = "image/jpeg"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def _urlopen_with_retries(
    request: urllib.request.Request,
    max_attempts: int = 8,
) -> Dict[str, object]:
    for attempt in range(max_attempts):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")
            if exc.code != 429 or attempt == max_attempts - 1:
                raise RuntimeError(
                    f"OpenAI API request failed: {exc.code} {error_body}"
                ) from exc
            retry_after = _retry_after_seconds(exc, attempt)
            print(
                f"OpenAI rate limit hit; retrying in {retry_after:.1f}s "
                f"(attempt {attempt + 1}/{max_attempts})",
                flush=True,
            )
            time.sleep(retry_after)
        except urllib.error.URLError as exc:
            raise RuntimeError(f"OpenAI API request failed: {exc}") from exc
    raise RuntimeError("OpenAI API request failed after retries.")


def _retry_after_seconds(exc: urllib.error.HTTPError, attempt: int) -> float:
    retry_after = exc.headers.get("retry-after")
    if retry_after:
        try:
            return max(1.0, float(retry_after))
        except ValueError:
            pass
    return min(30.0, 2.0 * (attempt + 1))
