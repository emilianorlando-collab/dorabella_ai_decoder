"""Unified zero-dependency LLM client for local Ollama and optional Gemini API.

Designed to run smoothly on Apple Silicon Macs (including 8 GB RAM systems) by:
- using Python stdlib `urllib.request` (no extra pip dependencies required);
- serializing local GPU inference via a thread lock so Ollama never thrashes RAM;
- caching identical prompts within a run to avoid redundant inference;
- gracefully degrading to offline mode if no provider is configured.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class LLMConfig:
    provider: str = "none"  # "none" | "ollama" | "gemini"
    model: str = "qwen2.5:3b"
    ollama_url: str = "http://127.0.0.1:11434"
    temperature: float = 0.25
    timeout_sec: float = 45.0


class LLMClient:
    """Thread-safe, cached LLM interface shared by semantic agents."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self._gpu_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._cache: dict[str, str] = {}
        self.call_count = 0
        self.cache_hits = 0
        self.error_count = 0

    @property
    def enabled(self) -> bool:
        if self.config.provider == "ollama":
            return True
        if self.config.provider == "gemini":
            return bool(os.environ.get("GEMINI_API_KEY", "").strip())
        return False

    def ping(self) -> tuple[bool, str]:
        """Verify connectivity to the configured LLM provider."""
        if self.config.provider == "none":
            return False, "offline mode"
        if self.config.provider == "ollama":
            url = f"{self.config.ollama_url.rstrip('/')}/api/tags"
            try:
                with urllib.request.urlopen(url, timeout=5.0) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                models = [m.get("name", "") for m in data.get("models", [])]
                if any(m == self.config.model or m.startswith(self.config.model + ":") for m in models):
                    return True, f"Ollama ready ({self.config.model})"
                return True, f"Ollama reachable; installed models: {', '.join(models[:5])}"
            except Exception as exc:
                return False, f"Ollama unreachable at {self.config.ollama_url}: {exc}"
        if self.config.provider == "gemini":
            if not os.environ.get("GEMINI_API_KEY", "").strip():
                return False, "GEMINI_API_KEY not set"
            return True, f"Gemini configured ({self.config.model})"
        return False, f"Unknown provider: {self.config.provider}"

    def generate(
        self,
        prompt: str,
        *,
        system: str = "",
        expect_json: bool = False,
        temperature: float | None = None,
        max_tokens: int = 320,
    ) -> str | None:
        """Generate text from the configured LLM provider with caching and GPU lock."""
        if not self.enabled:
            return None

        temp = self.config.temperature if temperature is None else temperature
        cache_key = hashlib.sha256(
            f"{self.config.provider}|{self.config.model}|{expect_json}|{temp:.2f}|{system}|{prompt}".encode("utf-8")
        ).hexdigest()

        with self._cache_lock:
            cached = self._cache.get(cache_key)
            if cached is not None:
                self.cache_hits += 1
                return cached

        reply: str | None = None
        if self.config.provider == "ollama":
            reply = self._call_ollama(prompt, system=system, expect_json=expect_json, temperature=temp, max_tokens=max_tokens)
        elif self.config.provider == "gemini":
            reply = self._call_gemini(prompt, system=system, expect_json=expect_json, temperature=temp, max_tokens=max_tokens)

        if reply is not None:
            with self._cache_lock:
                self._cache[cache_key] = reply
        return reply

    def generate_json(
        self,
        prompt: str,
        *,
        system: str = "",
        temperature: float = 0.1,
        max_tokens: int = 320,
    ) -> dict[str, Any] | None:
        """Request strict JSON output and robustly extract the JSON object."""
        raw = self.generate(
            prompt,
            system=system,
            expect_json=True,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        if not raw:
            return None
        # Direct parse first
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
        # Fallback: extract first {...} block
        match = re.search(r"\{.*\}", raw, flags=re.S)
        if match:
            try:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                pass
        return None

    def _call_ollama(
        self,
        prompt: str,
        *,
        system: str,
        expect_json: bool,
        temperature: float,
        max_tokens: int,
    ) -> str | None:
        url = f"{self.config.ollama_url.rstrip('/')}/api/generate"
        payload: dict[str, Any] = {
            "model": self.config.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        if system:
            payload["system"] = system
        if expect_json:
            payload["format"] = "json"

        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        with self._gpu_lock:
            self.call_count += 1
            try:
                with urllib.request.urlopen(req, timeout=self.config.timeout_sec) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                return str(data.get("response", "")).strip() or None
            except Exception:
                self.error_count += 1
                return None

    def _call_gemini(
        self,
        prompt: str,
        *,
        system: str,
        expect_json: bool,
        temperature: float,
        max_tokens: int,
    ) -> str | None:
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            return None
        model = self.config.model if "gemini" in self.config.model else "gemini-2.5-flash"
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        full_prompt = f"{system}\n\n{prompt}" if system else prompt
        gen_cfg: dict[str, Any] = {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
        }
        if expect_json:
            gen_cfg["responseMimeType"] = "application/json"
        payload = {
            "contents": [{"parts": [{"text": full_prompt}]}],
            "generationConfig": gen_cfg,
        }
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        with self._gpu_lock:
            self.call_count += 1
            try:
                with urllib.request.urlopen(req, timeout=self.config.timeout_sec) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                return data["candidates"][0]["content"]["parts"][0]["text"].strip()
            except Exception:
                self.error_count += 1
                return None

    def stats(self) -> dict[str, Any]:
        return {
            "provider": self.config.provider,
            "model": self.config.model,
            "enabled": self.enabled,
            "calls": self.call_count,
            "cache_hits": self.cache_hits,
            "errors": self.error_count,
        }
