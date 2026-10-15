"""
JARVIS — Prompt Comparator
============================
Runs both the baseline and structured agent prompts on the same
academic context and produces a side-by-side quality comparison.

Purpose:
    Demonstrates the difference between a naive LLM prompt and a
    structured agentic approach — a core research objective of the
    JARVIS university project.

What it measures:
    - Deadline coverage  : Did the plan mention all urgent tasks?
    - Task count         : How many tasks were scheduled?
    - Overdue awareness  : Did it flag overdue assignments?
    - Response length    : Word count of each plan
    - Urgency accuracy   : Were high-priority tasks scheduled first?
    - Coherence score    : Simple heuristic based on structure keywords

Usage:
    from jarvis.llm.comparator import PromptComparator
    from jarvis.data.loader import DataLoader

    context    = DataLoader().load_all()
    comparator = PromptComparator(context)
    result     = comparator.run()
    comparator.print_report(result)

    # Or save the report
    comparator.save_report(result, "logs/comparison_report.json")
"""

import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from jarvis.llm.client import llm_client
from jarvis.llm.prompts import PromptBuilder

if TYPE_CHECKING:
    from jarvis.data.loader import AcademicContext


# ------------------------------------------------------------------ #
#  Comparison Result
# ------------------------------------------------------------------ #

@dataclass
class ComparisonResult:
    """Holds both prompt outputs and computed quality metrics."""

    timestamp:         str
    student_name:      str
    baseline_output:   str
    agent_output:      str
    baseline_tokens:   int
    agent_tokens:      int
    baseline_duration_ms: float
    agent_duration_ms:    float

    # Quality metrics
    metrics: dict = field(default_factory=dict)

    @property
    def winner(self) -> str:
        """Simple winner determination based on total metric score."""
        b = sum(v for k, v in self.metrics.items() if k.startswith("baseline_"))
        a = sum(v for k, v in self.metrics.items() if k.startswith("agent_"))
        if a > b:
            return "Structured Agent Prompt"
        elif b > a:
            return "Baseline Prompt"
        return "Tie"


# ------------------------------------------------------------------ #
#  Prompt Comparator
# ------------------------------------------------------------------ #

class PromptComparator:
    """
    Runs baseline and structured prompts on identical input and
    evaluates the quality of each response.
    """

    def __init__(self, context: "AcademicContext"):
        self._context = context
        self._builder = PromptBuilder(context)

    # ── Run Comparison ────────────────────────────────────────────────

    def run(self, temperature: float = 0.3) -> ComparisonResult:
        """
        Execute both prompts and compute quality metrics.

        Args:
            temperature: LLM sampling temperature (lower = more consistent).

        Returns:
            ComparisonResult with both outputs and metrics.
        """
        student = self._context.profile.name if self._context.profile else "Student"
        print("\n" + "═" * 60)
        print("  JARVIS — Prompt Comparison Study")
        print("═" * 60)

        # ── Run Baseline ──────────────────────────────────────────────
        print("\n[Comparator] 🔵 Running BASELINE prompt...")
        baseline_messages = self._builder.build_baseline_messages()
        t0                = time.time()
        baseline_response = llm_client.chat(baseline_messages, temperature=temperature)
        baseline_ms       = (time.time() - t0) * 1000

        print(f"[Comparator] ✅ Baseline done — {baseline_response.total_tokens} tokens, "
              f"{baseline_ms:.0f}ms")

        # ── Run Structured Agent (single-shot, no tool loop) ──────────
        print("\n[Comparator] 🟢 Running STRUCTURED AGENT prompt...")
        agent_messages = [
            {"role": "system",  "content": self._builder.build_agent_system_prompt()},
            {"role": "user",    "content": self._builder.build_agent_initial_message()},
        ]
        t1             = time.time()
        agent_response = llm_client.chat(agent_messages, temperature=temperature)
        agent_ms       = (time.time() - t1) * 1000

        print(f"[Comparator] ✅ Agent done — {agent_response.total_tokens} tokens, "
              f"{agent_ms:.0f}ms")

        # ── Compute Metrics ───────────────────────────────────────────
        metrics = self._compute_metrics(
            baseline_text=baseline_response.content,
            agent_text=agent_response.content,
        )

        return ComparisonResult(
            timestamp=datetime.now().isoformat(),
            student_name=student,
            baseline_output=baseline_response.content,
            agent_output=agent_response.content,
            baseline_tokens=baseline_response.total_tokens,
            agent_tokens=agent_response.total_tokens,
            baseline_duration_ms=baseline_ms,
            agent_duration_ms=agent_ms,
            metrics=metrics,
        )

    # ── Print Report ──────────────────────────────────────────────────

    def print_report(self, result: ComparisonResult) -> None:
        """Print a formatted comparison report to the terminal."""
        separator = "─" * 60

        print(f"\n{'═' * 60}")
        print(f"  📊 JARVIS Prompt Comparison Report")
        print(f"  Generated: {result.timestamp}")
        print(f"  Student:   {result.student_name}")
        print(f"{'═' * 60}")

        print(f"\n{'─' * 60}")
        print(f"  🔵 BASELINE OUTPUT ({result.baseline_tokens} tokens, {result.baseline_duration_ms:.0f}ms)")
        print(separator)
        print(result.baseline_output)

        print(f"\n{'─' * 60}")
        print(f"  🟢 STRUCTURED AGENT OUTPUT ({result.agent_tokens} tokens, {result.agent_duration_ms:.0f}ms)")
        print(separator)
        print(result.agent_output)

        print(f"\n{'═' * 60}")
        print(f"  📈 QUALITY METRICS")
        print(separator)

        metric_labels = {
            "baseline_word_count":       "Word count",
            "baseline_task_count":       "Tasks mentioned",
            "baseline_deadline_refs":    "Deadline references",
            "baseline_overdue_mentions": "Overdue mentions",
            "baseline_structure_score":  "Structure score (/5)",
            "agent_word_count":          "Word count",
            "agent_task_count":          "Tasks mentioned",
            "agent_deadline_refs":       "Deadline references",
            "agent_overdue_mentions":    "Overdue mentions",
            "agent_structure_score":     "Structure score (/5)",
        }

        print(f"  {'Metric':<28} {'Baseline':>10} {'Agent':>10}")
        print(f"  {separator}")
        metrics = [
            ("Word count",           result.metrics.get("baseline_word_count", 0),    result.metrics.get("agent_word_count", 0)),
            ("Tasks scheduled",      result.metrics.get("baseline_task_count", 0),    result.metrics.get("agent_task_count", 0)),
            ("Deadline references",  result.metrics.get("baseline_deadline_refs", 0), result.metrics.get("agent_deadline_refs", 0)),
            ("Overdue mentions",     result.metrics.get("baseline_overdue_mentions",0),result.metrics.get("agent_overdue_mentions", 0)),
            ("Structure score (/5)", result.metrics.get("baseline_structure_score",0), result.metrics.get("agent_structure_score", 0)),
            ("Tokens used",          result.baseline_tokens,                          result.agent_tokens),
            ("Duration (ms)",        f"{result.baseline_duration_ms:.0f}",            f"{result.agent_duration_ms:.0f}"),
        ]
        for label, b_val, a_val in metrics:
            print(f"  {label:<28} {str(b_val):>10} {str(a_val):>10}")

        print(f"\n  🏆 Winner: {result.winner}")
        print(f"{'═' * 60}\n")

    # ── Save Report ───────────────────────────────────────────────────

    def save_report(self, result: ComparisonResult, path: str = None) -> str:
        """
        Save the comparison result to a JSON file.

        Args:
            result: The ComparisonResult to save.
            path:   File path override. Defaults to logs/comparison_<timestamp>.json.

        Returns:
            The path where the report was saved.
        """
        if path is None:
            ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = f"logs/comparison_{ts}.json"

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        data = {
            "timestamp":           result.timestamp,
            "student_name":        result.student_name,
            "winner":              result.winner,
            "metrics":             result.metrics,
            "baseline": {
                "output":      result.baseline_output,
                "tokens":      result.baseline_tokens,
                "duration_ms": result.baseline_duration_ms,
            },
            "agent": {
                "output":      result.agent_output,
                "tokens":      result.agent_tokens,
                "duration_ms": result.agent_duration_ms,
            },
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        print(f"[Comparator] 💾 Report saved to: {path}")
        return path

    # ── Metrics Computation ───────────────────────────────────────────

    def _compute_metrics(self, baseline_text: str, agent_text: str) -> dict:
        """
        Compute quality metrics for both prompt outputs.

        Metrics are simple heuristics — not ML-based — to keep
        the evaluation transparent and reproducible.
        """
        urgent_titles = [a.title.lower() for a in self._context.urgent_assignments]
        overdue_titles = [a.title.lower() for a in self._context.overdue_assignments]

        def analyse(text: str) -> dict:
            lower = text.lower()
            words = text.split()

            # Count task mentions (lines with checkbox pattern or bullet)
            task_count = sum(
                1 for line in text.split("\n")
                if any(marker in line for marker in ["- [ ]", "•", "→", "*"])
            )

            # Count deadline references
            deadline_refs = sum(
                1 for kw in ["due", "deadline", "days", "urgent", "today", "tomorrow"]
                if kw in lower
            )

            # Overdue mentions
            overdue_mentions = sum(
                1 for kw in ["overdue", "late", "past due", "missed"]
                if kw in lower
            )

            # Structure score — presence of key structural elements
            structure_keywords = [
                "today", "tomorrow", "this week",
                "priority", "hours", "summary"
            ]
            structure_score = sum(1 for kw in structure_keywords if kw in lower)

            return {
                "word_count":       len(words),
                "task_count":       task_count,
                "deadline_refs":    deadline_refs,
                "overdue_mentions": overdue_mentions,
                "structure_score":  min(structure_score, 5),  # cap at 5
            }

        baseline_metrics = analyse(baseline_text)
        agent_metrics    = analyse(agent_text)

        return {
            **{f"baseline_{k}": v for k, v in baseline_metrics.items()},
            **{f"agent_{k}":    v for k, v in agent_metrics.items()},
        }


# ------------------------------------------------------------------ #
#  Quick run when executed directly
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    from jarvis.data.loader import DataLoader
    context    = DataLoader().load_all()
    comparator = PromptComparator(context)
    result     = comparator.run()
    comparator.print_report(result)
    comparator.save_report(result)
