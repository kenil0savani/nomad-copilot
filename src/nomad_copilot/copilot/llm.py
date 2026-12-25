"""Small clients for a local Ollama server (no extra Python packages needed).

Ollama runs on http://localhost:11434 after installing it. Pull the models first:
    ollama pull qwen3.5:2b
    ollama pull nomic-embed-text
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

import numpy as np


class OllamaError(RuntimeError):
    pass


@dataclass
class LLMResult:
    text: str
    prompt_tokens: int
    output_tokens: int
    seconds: float


class OllamaClient:
    def __init__(self, model: str, host: str = "http://localhost:11434", num_ctx: int = 2048,
                 num_predict: int = 300, temperature: float = 0.0, keep_alive: str = "30m",
                 timeout: float = 900.0, think: bool = False):
        self.model, self.host = model, host.rstrip("/")
        self.options = {"num_ctx": num_ctx, "num_predict": num_predict, "temperature": temperature}
        self.keep_alive, self.timeout, self.think = keep_alive, timeout, think
        self._send_think = True

    # ---------------------------------------------------------------- http
    def _post(self, path: str, payload: dict) -> dict:
        req = urllib.request.Request(self.host + path, data=json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raise OllamaError(f"Ollama {path} failed ({e.code}): {e.read().decode('utf-8', 'replace')}") from e
        except urllib.error.URLError as e:
            raise OllamaError(f"Cannot reach Ollama at {self.host}. Is it running? "
                              f"Start the Ollama app or run 'ollama serve'. ({e.reason})") from e

    def check(self, *models: str) -> None:
        """Fail early with a clear message if the server or a model is missing."""
        try:
            with urllib.request.urlopen(self.host + "/api/tags", timeout=10) as r:
                tags = json.loads(r.read().decode("utf-8"))
        except urllib.error.URLError as e:
            raise OllamaError(f"Cannot reach Ollama at {self.host}. Start the Ollama app first. ({e.reason})") from e
        have = {m["name"] for m in tags.get("models", [])}
        have |= {n.split(":")[0] for n in have if n.endswith(":latest")}
        for m in models or (self.model,):
            if m not in have:
                raise OllamaError(f"Model '{m}' is not installed. Run:  ollama pull {m}")

    # ---------------------------------------------------------------- chat
    def chat(self, system: str, user: str, schema: dict | None = None) -> LLMResult:
        payload = {"model": self.model, "stream": False, "keep_alive": self.keep_alive,
                   "options": self.options,
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if schema is not None:
            payload["format"] = schema          # structured output: the answer must follow this JSON schema
        if self._send_think:
            payload["think"] = self.think       # thinking off: ~10x fewer tokens on a laptop CPU
        t = time.time()
        try:
            out = self._post("/api/chat", payload)
        except OllamaError as e:
            if "think" in str(e).lower() and self._send_think:   # older server or model without thinking
                self._send_think = False
                payload.pop("think")
                out = self._post("/api/chat", payload)
            else:
                raise
        return LLMResult(text=out.get("message", {}).get("content", ""),
                         prompt_tokens=int(out.get("prompt_eval_count", 0)),
                         output_tokens=int(out.get("eval_count", 0)),
                         seconds=time.time() - t)


class OllamaEmbedder:
    """Text embeddings from Ollama (nomic-embed-text needs the task prefixes below)."""

    def __init__(self, model: str = "nomic-embed-text", host: str = "http://localhost:11434"):
        self.model = model
        self.client = OllamaClient(model, host)
        self.name = f"ollama:{model}"

    def _embed(self, texts: list[str]) -> np.ndarray:
        out = self.client._post("/api/embed", {"model": self.model, "input": texts, "keep_alive": "30m"})
        return np.asarray(out["embeddings"], dtype=np.float32)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        prefix = "search_document: " if "nomic" in self.model else ""
        return self._embed([prefix + t for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        prefix = "search_query: " if "nomic" in self.model else ""
        return self._embed([prefix + text])[0]


class FakeLLM:
    """Offline stand-in for tests: a few simple rules, always valid JSON."""

    model = "fake"

    def chat(self, system: str, user: str, schema: dict | None = None) -> LLMResult:
        notes = re.findall(r"\[(N\d+)\]", user)
        m = re.search(r"peak ([\d.]+)x", user)
        peak = float(m.group(1)) if m else 1.0
        attack = peak >= 2.0
        ans = {"verdict": "attack" if attack else "false_alarm",
               "attack_type": "unknown" if attack else "none",
               "risk": "high" if attack else "low",
               "explanation": f"The score peaks at {peak:.1f}x the threshold.",
               "notes_used": notes[:1],
               "next_steps": ["Watch the device"]}
        return LLMResult(json.dumps(ans), len(user) // 4, 60, 0.0)
