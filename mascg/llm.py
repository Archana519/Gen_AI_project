"""LLM backends with exact token accounting.

Two backends share one interface, ``LLM.chat(messages, max_tokens) -> (text, usage)``:

* ``local``  - a GGUF model run in-process with llama.cpp (CPU only, no API key).
* ``openai`` - any OpenAI-compatible endpoint: Ollama, Groq, Google Gemini
               (``https://generativelanguage.googleapis.com/v1beta/openai/``),
               OpenRouter, vLLM, OpenAI itself.

Every call is recorded in a ``Budget`` so that all systems are compared at an
identical total-token budget (prompt + completion tokens).
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

DEFAULT_GGUF = os.environ.get(
    "MASCG_GGUF", "/root/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf"
)


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0

    @property
    def total(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class BudgetExceeded(Exception):
    pass


@dataclass
class Budget:
    """Token budget shared by every agent working on one task."""

    limit: int
    used: Usage = field(default_factory=Usage)
    calls: list = field(default_factory=list)

    @property
    def remaining(self) -> int:
        return self.limit - self.used.total

    def charge(self, role: str, u: Usage) -> None:
        self.used.prompt_tokens += u.prompt_tokens
        self.used.completion_tokens += u.completion_tokens
        self.used.seconds += u.seconds
        self.calls.append({"role": role, "prompt": u.prompt_tokens,
                           "completion": u.completion_tokens,
                           "cumulative": self.used.total,
                           "seconds": round(u.seconds, 2)})


class LLM:
    def __init__(self, backend: str = "local", model: str | None = None,
                 base_url: str | None = None, api_key: str | None = None,
                 temperature: float = 0.0, n_ctx: int = 8192, threads: int | None = None):
        self.backend = backend
        self.temperature = temperature
        if backend == "local":
            from llama_cpp import Llama
            path = model or DEFAULT_GGUF
            self.model_name = os.path.basename(path)
            self._llm = Llama(path, n_ctx=n_ctx, n_threads=threads or os.cpu_count(),
                              n_batch=512, verbose=False, seed=0)
        elif backend == "openai":
            from openai import OpenAI
            self.model_name = model or os.environ.get("MASCG_MODEL", "gemini-2.0-flash")
            self._client = OpenAI(
                base_url=base_url or os.environ.get(
                    "MASCG_BASE_URL",
                    "https://generativelanguage.googleapis.com/v1beta/openai/"),
                api_key=api_key or os.environ.get("MASCG_API_KEY", "ollama"))
        else:
            raise ValueError(f"unknown backend {backend}")

    def chat(self, messages: list[dict], max_tokens: int) -> tuple[str, Usage]:
        t = time.time()
        if self.backend == "local":
            r = self._llm.create_chat_completion(messages, max_tokens=max_tokens,
                                                 temperature=self.temperature, seed=0)
            text = r["choices"][0]["message"]["content"] or ""
            u = Usage(r["usage"]["prompt_tokens"], r["usage"]["completion_tokens"])
        else:
            for attempt in range(6):
                try:
                    r = self._client.chat.completions.create(
                        model=self.model_name, messages=messages,
                        max_tokens=max_tokens, temperature=self.temperature)
                    break
                except Exception as e:  # rate limits on free tiers
                    if attempt == 5:
                        raise
                    time.sleep(min(60, 5 * 2 ** attempt))
                    print("retrying after API error:", str(e)[:120])
            text = r.choices[0].message.content or ""
            u = Usage(r.usage.prompt_tokens, r.usage.completion_tokens)
        u.seconds = time.time() - t
        return text, u

    def call(self, budget: Budget, role: str, messages: list[dict], max_tokens: int) -> str:
        """Call the model and charge the shared budget.

        A call is refused (``BudgetExceeded``) once the budget is spent, so a
        system can never use more tokens than the limit plus one call's cap.
        """
        if budget.remaining <= 0:
            raise BudgetExceeded()
        text, u = self.chat(messages, max_tokens)
        budget.charge(role, u)
        return text
