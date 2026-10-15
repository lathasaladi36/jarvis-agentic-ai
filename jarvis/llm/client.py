"""
JARVIS — Unified LLM Client
=============================
Single client that routes requests to the correct LLM engine.

Primary  : Google Gemini 1.5 Flash (live API)
Fallback : Ollama llama3.2:3b     (local, no internet needed)

Routing logic:
    1. If LLM_ENGINE=gemini AND GEMINI_API_KEY is set → use Gemini
    2. If Gemini fails OR not configured AND LLM_FALLBACK_ENABLED=true → use Ollama
    3. If both fail → return a graceful error response (never crash the agent)

Usage:
    from jarvis.llm.client import llm_client

    response = llm_client.chat([
        {"role": "user", "content": "What are my urgent tasks today?"}
    ])
    print(response.content)
    print(f"Engine used: {response.engine}")
"""

import time
from dataclasses import dataclass, field
from typing import Any, Optional

from config import config


# ------------------------------------------------------------------ #
#  Response Dataclass
# ------------------------------------------------------------------ #

@dataclass
class LLMResponse:
    """Structured response from whichever LLM engine handled the request."""

    content:         str                       # The assistant's text response
    engine:          str                       # 'gemini' | 'ollama' | 'error'
    model:           str                       # Exact model name used
    tool_calls:      list[dict] = field(default_factory=list)
    prompt_tokens:   int   = 0
    response_tokens: int   = 0
    total_tokens:    int   = 0
    duration_ms:     float = 0.0
    raw:             Optional[Any] = None

    @property
    def has_tool_calls(self) -> bool:
        return len(self.tool_calls) > 0

    @property
    def is_error(self) -> bool:
        return self.engine == "error"

    def __str__(self) -> str:
        return self.content


class MockLLMProvider:
    """Offline scripted provider for deterministic tests and demonstrations."""

    def __init__(self, responses: list[str | LLMResponse]):
        self._responses = list(responses)
        self.calls = 0

    def chat(self, messages, tools=None, temperature=0.7, force_engine=None) -> LLMResponse:
        if not self._responses:
            raise RuntimeError("Mock provider has no scripted responses remaining")
        self.calls += 1
        response = self._responses.pop(0)
        if isinstance(response, LLMResponse):
            return response
        return LLMResponse(content=response, engine="mock", model="scripted")


# ------------------------------------------------------------------ #
#  Gemini Client (Primary)
# ------------------------------------------------------------------ #

class GeminiClient:
    """
    Calls Google Gemini 1.5 Flash via the google-generativeai SDK.
    Handles system instructions, multi-turn chat, and tool calls.
    """

    def __init__(self):
        self._model_name = config.GEMINI_MODEL
        self._api_key    = config.GEMINI_API_KEY
        self._client     = None   # Lazily initialised

    def _get_client(self):
        if self._client is None:
            try:
                import google.generativeai as genai  # type: ignore
                genai.configure(api_key=self._api_key)
                self._client = genai
            except ImportError:
                raise RuntimeError(
                    "The 'google-generativeai' package is not installed.\n"
                    "Run: pip install google-generativeai"
                )
        return self._client

    def is_configured(self) -> bool:
        return bool(self._api_key)

    def ping(self) -> bool:
        """Check if Gemini API key is configured and reachable."""
        if not self.is_configured():
            print("[Gemini] ⚠️  GEMINI_API_KEY is not set in .env")
            return False
        try:
            genai = self._get_client()
            genai.list_models()
            print("[Gemini] ✅ Connected to Gemini API.")
            return True
        except Exception as e:
            print(f"[Gemini] ❌ Connection failed: {e}")
            return False

    def chat(
        self,
        messages:    list[dict],
        tools:       Optional[list[dict]] = None,
        temperature: float = 0.7,
    ) -> LLMResponse:
        """
        Send a multi-turn conversation to Gemini.

        Gemini uses 'user' and 'model' roles (not 'assistant').
        System messages are passed as system_instruction.
        """
        genai = self._get_client()

        # ── Separate system instruction from conversation ─────────────
        system_instruction = None
        conversation       = []
        for msg in messages:
            role    = msg["role"]
            content = msg["content"]
            if role == "system":
                system_instruction = content
            elif role == "assistant":
                conversation.append({"role": "model", "parts": [content]})
            elif role == "tool":
                # Tool results fed back as user turn with clear label
                conversation.append({"role": "user", "parts": [content]})
            else:
                conversation.append({"role": "user", "parts": [content]})

        # ── Build the model with system instruction ───────────────────
        model_kwargs = {
            "model_name":       self._model_name,
            "generation_config": genai.GenerationConfig(
                temperature=temperature,
                max_output_tokens=4096,
            ),
        }
        if system_instruction:
            model_kwargs["system_instruction"] = system_instruction

        model = genai.GenerativeModel(**model_kwargs)

        # ── Start chat with history (all but last message) ────────────
        history = conversation[:-1] if len(conversation) > 1 else []
        chat    = model.start_chat(history=history)

        # ── Send the last message ─────────────────────────────────────
        last_msg = conversation[-1]["parts"][0] if conversation else ""
        t0       = time.time()
        response = chat.send_message(last_msg)
        duration = (time.time() - t0) * 1000

        # ── Extract text ──────────────────────────────────────────────
        text = response.text if hasattr(response, "text") else ""

        # ── Token counts ──────────────────────────────────────────────
        usage = getattr(response, "usage_metadata", None)
        prompt_tokens   = getattr(usage, "prompt_token_count",     0) if usage else 0
        response_tokens = getattr(usage, "candidates_token_count", 0) if usage else 0

        return LLMResponse(
            content=text,
            engine="gemini",
            model=self._model_name,
            prompt_tokens=prompt_tokens,
            response_tokens=response_tokens,
            total_tokens=prompt_tokens + response_tokens,
            duration_ms=duration,
            raw=response,
        )


# ------------------------------------------------------------------ #
#  Ollama Client (Fallback)
# ------------------------------------------------------------------ #

class OllamaFallbackClient:
    """
    Falls back to local Ollama (llama3.2:3b) when Gemini is unavailable.
    Only activated when LLM_FALLBACK_ENABLED=true in .env.
    """

    def __init__(self):
        self._model      = config.OLLAMA_MODEL
        self._base_url   = config.OLLAMA_BASE_URL
        self._max_retries = config.OLLAMA_MAX_RETRIES
        self._client     = None

    def _get_client(self):
        if self._client is None:
            try:
                import ollama
                self._client = ollama.Client(host=self._base_url)
            except ImportError:
                raise RuntimeError(
                    "The 'ollama' package is not installed.\n"
                    "Run: pip install ollama"
                )
        return self._client

    def is_available(self) -> bool:
        """Check if Ollama is running locally."""
        try:
            client = self._get_client()
            client.list()
            return True
        except Exception:
            return False

    def chat(
        self,
        messages:    list[dict],
        tools:       Optional[list[dict]] = None,
        temperature: float = 0.7,
    ) -> LLMResponse:
        """Send a chat request to local Ollama."""
        client = self._get_client()
        kwargs = {
            "model":    self._model,
            "messages": messages,
            "options":  {"temperature": temperature},
            "stream":   False,
        }
        if tools:
            kwargs["tools"] = tools

        t0  = time.time()
        raw = client.chat(**kwargs)
        duration = (time.time() - t0) * 1000

        msg        = raw.message
        tool_calls = []
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            for tc in msg.tool_calls:
                tool_calls.append({
                    "name":      tc.function.name,
                    "arguments": dict(tc.function.arguments),
                })

        return LLMResponse(
            content=msg.content or "",
            engine="ollama",
            model=self._model,
            tool_calls=tool_calls,
            prompt_tokens=getattr(raw, "prompt_eval_count", 0) or 0,
            response_tokens=getattr(raw, "eval_count", 0) or 0,
            total_tokens=(getattr(raw, "prompt_eval_count", 0) or 0)
                       + (getattr(raw, "eval_count", 0) or 0),
            duration_ms=duration,
            raw=raw,
        )


# ------------------------------------------------------------------ #
#  Unified JARVIS LLM Client
# ------------------------------------------------------------------ #

class JARVISLLMClient:
    """
    The single LLM entry point for all of JARVIS.

    Routes requests to Gemini (primary) or Ollama (fallback)
    based on config. Never crashes the agent — always returns
    an LLMResponse even on complete failure.
    """

    def __init__(self):
        self._gemini = GeminiClient()
        self._ollama = OllamaFallbackClient()

    def ping(self) -> dict:
        """Check which engines are available right now."""
        gemini_ok = self._gemini.ping() if self._gemini.is_configured() else False
        ollama_ok = self._ollama.is_available() if config.LLM_FALLBACK_ENABLED else False

        print("\n┌────────────────────────────────────┐")
        print("│   JARVIS — LLM Engine Status       │")
        print("├────────────────────────────────────┤")
        print(f"│  Primary   : Gemini 1.5 Flash      │")
        print(f"│  Status    : {'✅ Ready' if gemini_ok else '❌ Not available':<26}│")
        print(f"│  Fallback  : Ollama llama3.2:3b    │")
        print(f"│  Status    : {'✅ Running' if ollama_ok else '⚠️  Not running':<26}│")
        print("└────────────────────────────────────┘\n")
        return {"gemini": gemini_ok, "ollama": ollama_ok}

    def chat(
        self,
        messages:    list[dict],
        tools:       Optional[list[dict]] = None,
        temperature: float = 0.7,
        force_engine: Optional[str] = None,
    ) -> LLMResponse:
        """
        Send a chat request to the best available engine.

        Args:
            messages:     List of {'role', 'content'} message dicts.
                          Roles: 'system' | 'user' | 'assistant' | 'tool'
            tools:        Optional tool definitions (used by Ollama; Gemini
                          uses text-based tool calls via the agent prompt).
            temperature:  Sampling temperature (0.0 = precise, 1.0 = creative).
            force_engine: Force a specific engine: 'gemini' | 'ollama'

        Returns:
            LLMResponse — always. Never raises an exception.
        """
        engine = force_engine or config.LLM_ENGINE

        # ── Try Gemini first ──────────────────────────────────────────
        if engine == "gemini":
            if not self._gemini.is_configured():
                print("[LLMClient] ⚠️  Gemini not configured — add GEMINI_API_KEY to .env")
            else:
                try:
                    response = self._gemini.chat(messages, tools, temperature)
                    return response
                except Exception as e:
                    print(f"[LLMClient] ⚠️  Gemini failed ({type(e).__name__}: {e})")

            # ── Fall back to Ollama ───────────────────────────────────
            if config.LLM_FALLBACK_ENABLED:
                print("[LLMClient] 🔄 Falling back to Ollama...")
                return self._try_ollama(messages, tools, temperature)

        # ── Ollama forced or as primary ───────────────────────────────
        elif engine == "ollama":
            return self._try_ollama(messages, tools, temperature)

        # ── Total failure ─────────────────────────────────────────────
        return LLMResponse(
            content=(
                "[JARVIS ERROR] No LLM engine is available.\n"
                "→ Configure Gemini when you are ready, or explicitly enable the optional Ollama fallback."
            ),
            engine="error",
            model="none",
        )

    def _try_ollama(
        self,
        messages:    list[dict],
        tools:       Optional[list[dict]],
        temperature: float,
    ) -> LLMResponse:
        """Attempt Ollama with retry. Returns error response on failure."""
        for attempt in range(1, self._ollama._max_retries + 1):
            try:
                return self._ollama.chat(messages, tools, temperature)
            except Exception as e:
                if attempt < self._ollama._max_retries:
                    wait = 2 ** attempt
                    print(f"[LLMClient] ⚠️  Ollama attempt {attempt} failed. Retrying in {wait}s...")
                    time.sleep(wait)
                else:
                    print(f"[LLMClient] ❌ Ollama unavailable after {self._ollama._max_retries} attempts: {e}")

        return LLMResponse(
            content=(
                "[JARVIS ERROR] Ollama is not reachable.\n"
                "→ Start it with: ollama serve\n"
                "→ Gemini remains the configured primary provider."
            ),
            engine="error",
            model="none",
        )


# ------------------------------------------------------------------ #
#  Module-level singleton — used throughout JARVIS
# ------------------------------------------------------------------ #

llm_client = JARVISLLMClient()


# ------------------------------------------------------------------ #
#  Quick test when run directly
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    status = llm_client.ping()
    if status["gemini"] or status["ollama"]:
        response = llm_client.chat([
            {"role": "user", "content": "In one sentence, what is a university assignment deadline?"}
        ])
        print(f"\nEngine : {response.engine} ({response.model})")
        print(f"Reply  : {response.content}")
        print(f"Tokens : {response.total_tokens}")
        print(f"Time   : {response.duration_ms:.0f}ms")
