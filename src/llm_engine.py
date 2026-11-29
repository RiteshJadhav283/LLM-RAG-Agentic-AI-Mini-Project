"""
Local Ollama LLM client for Case Study 86.
Communicates with the local Ollama server (llama3.2:3b) over HTTP REST API.
"""

import time
from dataclasses import dataclass
import requests

from src.config import settings


class OllamaError(RuntimeError):
    """Raised when the local Ollama server is unreachable or returns an error."""


@dataclass
class LLMResponse:
    text: str
    model: str
    latency_ms: float


class OllamaClient:
    """Simple, lightweight client for local Ollama inference."""

    def __init__(self, base_url: str | None = None, model: str | None = None, timeout: int | None = None):
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self.model = model or settings.ollama_model
        self.timeout = timeout or settings.ollama_timeout_sec

    def health_check(self) -> bool:
        """Check whether Ollama is running and the configured model is pulled."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=3)
            if resp.status_code != 200:
                return False
            models = [m.get("name", "") for m in resp.json().get("models", [])]
            return any(self.model in m for m in models)
        except requests.RequestException:
            return False

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        temp = settings.llm_temperature if temperature is None else temperature
        tokens = settings.max_tokens if max_tokens is None else max_tokens

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {
                "temperature": temp,
                "num_ctx": 4096,
                "num_predict": tokens,
            },
        }

        t0 = time.perf_counter()
        try:
            resp = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout)
        except requests.RequestException as exc:
            raise OllamaError(f"Ollama connection/timeout error: {exc}") from exc

        if resp.status_code != 200:
            raise OllamaError(f"Ollama HTTP {resp.status_code}: {resp.text[:200]}")

        content = resp.json().get("message", {}).get("content", "").strip()
        if not content:
            raise OllamaError("Ollama returned an empty response.")

        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        return LLMResponse(text=content, model=self.model, latency_ms=latency_ms)
