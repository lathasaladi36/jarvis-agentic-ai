"""
JARVIS — Gemini API Adapter
=============================
Base code for using Google Gemini as an alternative or supplementary LLM.

Current state: BASE CODE READY — no credentials mapped.
Activate by adding to .env:
    GEMINI_API_KEY=your_api_key
    GEMINI_MODEL=gemini-1.5-flash    (or gemini-1.5-pro, gemini-2.0-flash)

No OAuth required — Gemini uses a simple API key.
Get your API key free at: https://aistudio.google.com/apikey

Planned use cases within JARVIS:
    - generate_plan()        → Use Gemini to generate a daily study plan
    - summarise_content()    → Summarise lecture notes or assignment descriptions
    - explain_concept()      → Explain a difficult academic concept
    - compare_with_ollama()  → Run the same prompt on both Gemini & Ollama for comparison
    - generate_email_draft() → Draft a polished email (complementing Gmail adapter)
"""

import json
import urllib.request
from typing import Optional

from config import config


class GeminiAdapter:
    """
    Gemini API adapter for JARVIS.

    Provides access to Google Gemini as an alternative LLM alongside local Ollama.
    Uses the Gemini REST API with API key authentication.
    """

    GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"

    def __init__(self):
        self._model = config.GEMINI_MODEL
        self._api_key = config.GEMINI_API_KEY

    # ── Status ────────────────────────────────────────────────────────

    def is_available(self) -> bool:
        return config.is_gemini_configured

    def status(self) -> dict:
        if not config.is_gemini_configured:
            return {
                "status":  "not_configured",
                "message": (
                    "Add GEMINI_API_KEY to .env to activate. "
                    "Get a free key at https://aistudio.google.com/apikey"
                ),
            }
        return {
            "status":  "ready",
            "message": f"Gemini adapter active. Model: {self._model}",
        }

    # ── Generate Plan ─────────────────────────────────────────────────

    def generate_plan(
        self,
        prompt: str,
        system_context: str = "",
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> dict:
        """
        Generate a study/task plan using Gemini.

        Args:
            prompt:         The user prompt describing what to plan.
            system_context: Optional system-level context (role, instructions).
            temperature:    Creativity level 0.0 (precise) to 1.0 (creative).
            max_tokens:     Maximum response length in tokens.

        Returns:
            dict with 'status' and 'text' (generated plan).
        """
        guard = self._check_availability()
        if guard:
            return guard

        full_prompt = f"{system_context}\n\n{prompt}".strip() if system_context else prompt

        try:
            result = self._generate(full_prompt, temperature, max_tokens)
            return {"status": "success", "model": self._model, "text": result}
        except Exception as e:
            return {"status": "error", "message": str(e)}

    # ── Summarise Content ─────────────────────────────────────────────

    def summarise_content(self, content: str, max_sentences: int = 5) -> dict:
        """
        Summarise lecture notes, assignment descriptions, or announcements.

        Args:
            content:       The text to summarise.
            max_sentences: Target summary length.

        Returns:
            dict with 'status' and 'summary'.
        """
        guard = self._check_availability()
        if guard:
            return guard

        prompt = (
            f"Summarise the following academic content in {max_sentences} clear sentences. "
            f"Focus on the key tasks, deadlines, and important information.\n\n"
            f"Content:\n{content}"
        )
        try:
            result = self._generate(prompt, temperature=0.3, max_tokens=512)
            return {"status": "success", "summary": result}
        except Exception as e:
            return {"status": "error", "message": str(e)}

    # ── Explain Concept ───────────────────────────────────────────────

    def explain_concept(self, concept: str, level: str = "undergraduate") -> dict:
        """
        Explain a difficult academic concept clearly.

        Args:
            concept: The concept to explain (e.g. 'Pumping Lemma', 'Deadlock').
            level:   Target explanation level: 'beginner' | 'undergraduate' | 'advanced'.

        Returns:
            dict with 'status' and 'explanation'.
        """
        guard = self._check_availability()
        if guard:
            return guard

        prompt = (
            f"Explain the concept of '{concept}' at {level} level. "
            f"Use clear language, a real-world analogy, and a simple example. "
            f"Keep the explanation concise (under 300 words)."
        )
        try:
            result = self._generate(prompt, temperature=0.5, max_tokens=600)
            return {"status": "success", "concept": concept, "explanation": result}
        except Exception as e:
            return {"status": "error", "message": str(e)}

    # ── Generate Email Draft ──────────────────────────────────────────

    def generate_email_draft(
        self,
        context: str,
        tone:    str = "professional",
        to:      str = "",
    ) -> dict:
        """
        Draft a polished email based on context.

        Args:
            context: Description of what the email should say.
            tone:    Email tone: 'professional' | 'friendly' | 'formal'.
            to:      Optional recipient description for context.

        Returns:
            dict with 'status', 'subject', and 'body'.
        """
        guard = self._check_availability()
        if guard:
            return guard

        recipient_context = f"The email is addressed to: {to}." if to else ""
        prompt = (
            f"Write a {tone} email for a university student. {recipient_context}\n"
            f"Context: {context}\n\n"
            f"Respond with exactly this format:\n"
            f"Subject: <subject line>\n\n"
            f"<email body>"
        )
        try:
            result = self._generate(prompt, temperature=0.6, max_tokens=512)
            lines  = result.strip().split("\n", 2)
            subject = lines[0].replace("Subject:", "").strip() if lines else "No subject"
            body    = "\n".join(lines[2:]).strip() if len(lines) > 2 else result
            return {
                "status":  "success",
                "subject": subject,
                "body":    body,
                "model":   self._model,
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}

    # ── Compare with Ollama ───────────────────────────────────────────

    def compare_with_ollama(self, prompt: str, ollama_response: str) -> dict:
        """
        Run the same prompt on Gemini and compare with an Ollama response.

        Args:
            prompt:          The prompt to send to Gemini.
            ollama_response: The response already received from Ollama.

        Returns:
            dict with both responses for side-by-side comparison.
        """
        guard = self._check_availability()
        if guard:
            return {**guard, "ollama_response": ollama_response}

        try:
            gemini_response = self._generate(prompt, temperature=0.7, max_tokens=1024)
            return {
                "status":          "success",
                "prompt":          prompt,
                "ollama_response": ollama_response,
                "gemini_response": gemini_response,
                "model_ollama":    "llama3.2:3b",
                "model_gemini":    self._model,
            }
        except Exception as e:
            return {
                "status":          "error",
                "message":         str(e),
                "ollama_response": ollama_response,
            }

    # ── Private Helpers ───────────────────────────────────────────────

    def _check_availability(self) -> Optional[dict]:
        s = self.status()
        return None if s["status"] == "ready" else s

    def _generate(
        self,
        prompt:      str,
        temperature: float = 0.7,
        max_tokens:  int   = 2048,
    ) -> str:
        """
        Send a prompt to the Gemini generateContent endpoint and return the text.
        """
        url     = f"{self.GEMINI_API_BASE}/models/{self._model}:generateContent?key={self._api_key}"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature":     temperature,
                "maxOutputTokens": max_tokens,
            },
        }
        data = json.dumps(payload).encode("utf-8")
        req  = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            result = json.loads(resp.read().decode("utf-8"))

        # Extract text from Gemini response structure
        candidates = result.get("candidates", [])
        if not candidates:
            raise ValueError("No candidates returned from Gemini API")
        content = candidates[0].get("content", {})
        parts   = content.get("parts", [])
        if not parts:
            raise ValueError("No parts in Gemini response")
        return parts[0].get("text", "")


# ── Module-level singleton ────────────────────────────────────────────
gemini = GeminiAdapter()

if __name__ == "__main__":
    print(gemini.status())
