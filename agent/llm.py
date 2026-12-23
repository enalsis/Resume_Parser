"""Pluggable local LLM backends. Both are open-source friendly and need no API key.

* OllamaLLM            - Ollama (default, http://localhost:11434)
* OpenAICompatLLM      - any OpenAI-compatible local server: LM Studio, llama.cpp `llama-server`, vLLM, LocalAI...
"""
from __future__ import annotations

import json
import re

import requests


class LLMError(RuntimeError):
    pass


def _loads(text: str) -> dict:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            return json.loads(m.group(0))
        raise


class BaseLLM:
    name = "base"
    model: str
    host: str

    def status(self) -> tuple[bool, str]:  # (ok, message)
        raise NotImplementedError

    def list_models(self) -> list[str]:
        return []

    def chat(self, system: str, user: str, schema: dict | None = None, temperature: float = 0.0) -> str:
        raise NotImplementedError

    def json(self, system: str, user: str, schema: dict | None = None, retries: int = 1) -> dict:
        last = ""
        for _ in range(retries + 1):
            last = self.chat(system, user, schema=schema or {"type": "object"})
            try:
                result = _loads(last)
                if isinstance(result, dict):
                    return result
            except (json.JSONDecodeError, ValueError):
                continue
        raise LLMError("Model did not return a JSON object.")


class OllamaLLM(BaseLLM):
    name = "Ollama"

    def __init__(self, model: str = "qwen3.5:9b", host: str = "http://localhost:11434",
                 num_ctx: int = 8192, timeout: int = 300):
        self.model, self.host, self.num_ctx, self.timeout = model, host.rstrip("/"), num_ctx, timeout

    def list_models(self) -> list[str]:
        try:
            r = requests.get(f"{self.host}/api/tags", timeout=3)
            r.raise_for_status()
            return sorted(m["name"] for m in r.json().get("models", []))
        except Exception:  # noqa: BLE001
            return []

    def status(self) -> tuple[bool, str]:
        try:
            requests.get(f"{self.host}/api/tags", timeout=3).raise_for_status()
        except Exception as e:  # noqa: BLE001
            return False, f"Ollama not reachable at {self.host} ({e.__class__.__name__}). Start it with `ollama serve`."
        names = self.list_models()
        if not any(n == self.model or n.split(":")[0] == self.model for n in names):
            return False, f"Model '{self.model}' is not installed. Run: ollama pull {self.model}"
        return True, "ready"

    def chat(self, system, user, schema=None, temperature=0.0) -> str:
        body = {"model": self.model, "stream": False,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "options": {"temperature": temperature, "num_ctx": self.num_ctx}}
        if schema is not None:
            if self.model.startswith("qwen3.5"):
                body["think"] = False
            body["format"] = schema
        try:
            r = requests.post(f"{self.host}/api/chat", json=body, timeout=self.timeout)
            if r.status_code == 400 and schema is not None:  # older Ollama: no schema support
                body["format"] = "json"
                r = requests.post(f"{self.host}/api/chat", json=body, timeout=self.timeout)
            r.raise_for_status()
        except requests.RequestException as e:
            raise LLMError(str(e)) from e
        return r.json()["message"]["content"]


class OpenAICompatLLM(BaseLLM):
    name = "OpenAI-compatible"

    def __init__(self, model: str = "", host: str = "http://localhost:1234/v1", api_key: str = "", timeout: int = 180):
        self.model, self.host, self.timeout = model, host.rstrip("/"), timeout
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    def list_models(self) -> list[str]:
        try:
            r = requests.get(f"{self.host}/models", headers=self.headers, timeout=3)
            r.raise_for_status()
            return sorted(m["id"] for m in r.json().get("data", []))
        except Exception:  # noqa: BLE001
            return []

    def status(self) -> tuple[bool, str]:
        try:
            requests.get(f"{self.host}/models", headers=self.headers, timeout=3).raise_for_status()
        except Exception as e:  # noqa: BLE001
            return False, f"No server at {self.host} ({e.__class__.__name__}). Start LM Studio / llama-server / vLLM."
        if not self.model:
            return False, "Choose a model."
        return True, "ready"

    def chat(self, system, user, schema=None, temperature=0.1) -> str:
        if schema is not None:
            user += "\n\nReply with ONLY a JSON object matching this JSON schema:\n" + json.dumps(schema)
        body = {"model": self.model, "temperature": temperature, "stream": False,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        formats = ([{"type": "json_schema", "json_schema": {"name": "out", "schema": schema}},
                    {"type": "json_object"}, None] if schema is not None else [None])
        err: Exception | None = None
        for rf in formats:                       # servers differ in what they accept; degrade gracefully
            b = dict(body)
            if rf:
                b["response_format"] = rf
            try:
                r = requests.post(f"{self.host}/chat/completions", json=b, headers=self.headers, timeout=self.timeout)
                if r.status_code == 400:
                    err = LLMError(r.text[:200])
                    continue
                r.raise_for_status()
                return r.json()["choices"][0]["message"]["content"]
            except requests.RequestException as e:
                raise LLMError(str(e)) from e
        raise err or LLMError("Request failed")


PROVIDERS = {
    "Ollama": (OllamaLLM, "http://localhost:11434"),
    "OpenAI-compatible (LM Studio, llama.cpp, vLLM)": (OpenAICompatLLM, "http://localhost:1234/v1"),
}
# Prefer an installed local model suitable for a 12 GB GPU.
RECOMMENDED = {
    "qwen3.5:9b": "Recommended for this 12 GB GPU",
    "qwen3.5:4b": "Smaller option for limited memory",
    "qwen2.5:14b": "Legacy larger model",
    "qwen2.5:7b": "Compatible fallback",
    "qwen2.5:3b": "Lightweight fallback",
}
SUGGESTED_MODELS = list(RECOMMENDED)


def make_llm(provider: str, model: str, host: str) -> BaseLLM:
    cls, _ = PROVIDERS[provider]
    return cls(model=model, host=host)
