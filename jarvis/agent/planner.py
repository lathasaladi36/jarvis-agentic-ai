"""
JARVIS — Planner
=================
Formats the agent's Final Answer into a clean, structured daily plan.

The planner takes the raw text output from the LLM and:
    1. Parses it into sections (Today / Tomorrow / This Week)
    2. Extracts individual tasks with metadata
    3. Displays a formatted terminal view
    4. Prepares a clean email-ready HTML version for Gmail

Usage:
    from jarvis.agent.planner import Planner

    planner  = Planner(context)
    plan     = planner.format(final_answer_text, warnings=[])
    planner.print_plan(plan)

    # Get HTML for Gmail summary email
    html = planner.to_html(plan)
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from jarvis.data.loader import AcademicContext


# ------------------------------------------------------------------ #
#  Plan Data Structures
# ------------------------------------------------------------------ #

@dataclass
class PlanSection:
    """A time-grouped section of the study plan."""
    label:  str          # e.g. "TODAY", "TOMORROW", "THIS WEEK"
    tasks:  list[str] = field(default_factory=list)  # Raw task lines


@dataclass
class FormattedPlan:
    """The complete formatted output of the JARVIS agent."""
    generated_at:  str
    student_name:  str
    raw_text:      str            # Original LLM output
    sections:      list[PlanSection] = field(default_factory=list)
    warnings:      list[str]         = field(default_factory=list)
    summary_stats: dict              = field(default_factory=dict)


# ------------------------------------------------------------------ #
#  Planner
# ------------------------------------------------------------------ #

class Planner:
    """
    Formats and presents the agent's final study plan.

    Works with both raw LLM text and structured section parsing.
    Falls back to displaying raw text if parsing fails.
    """

    SECTION_MARKERS = {
        "today":      "📅 TODAY",
        "tomorrow":   "📅 TOMORROW",
        "this week":  "📅 THIS WEEK",
        "week":       "📅 THIS WEEK",
    }

    def __init__(self, context: "AcademicContext"):
        self._context = context
        self._student = (
            context.profile.name if context.profile else "Student"
        )

    # ── Format ────────────────────────────────────────────────────────

    def format(self, raw_text: str, warnings: list[str] = None) -> FormattedPlan:
        """
        Parse the raw LLM Final Answer into a FormattedPlan.

        Args:
            raw_text:  The complete Final Answer text from the LLM.
            warnings:  Pre-collected warnings from the verifier.

        Returns:
            FormattedPlan with sections, warnings, and stats.
        """
        warnings = warnings or []
        sections = self._parse_sections(raw_text)
        stats    = self._compute_stats(sections, raw_text)

        return FormattedPlan(
            generated_at=datetime.now().strftime("%Y-%m-%d %H:%M"),
            student_name=self._student,
            raw_text=raw_text,
            sections=sections,
            warnings=warnings,
            summary_stats=stats,
        )

    # ── Print ─────────────────────────────────────────────────────────

    def print_plan(self, plan: FormattedPlan) -> None:
        """
        Print the formatted study plan to the terminal.

        Uses plain Unicode box-drawing for maximum compatibility.
        """
        width = 64
        border = "═" * width

        print(f"\n╔{border}╗")
        print(f"║{'  JARVIS — Daily Study Plan':^{width}}║")
        print(f"║{'  ' + plan.generated_at + ' · ' + plan.student_name:^{width}}║")
        print(f"╠{border}╣")

        # ── Warnings ─────────────────────────────────────────────────
        if plan.warnings:
            print(f"║{'  ⚠️  ALERTS':^{width}}║")
            for w in plan.warnings:
                for line in self._wrap(w, width - 4):
                    print(f"║  {line:<{width - 2}}║")
            print(f"╠{border}╣")

        # ── Sections ─────────────────────────────────────────────────
        if plan.sections:
            for section in plan.sections:
                print(f"║  {section.label:<{width - 2}}║")
                if section.tasks:
                    for task in section.tasks:
                        for line in self._wrap(task, width - 6):
                            print(f"║    {line:<{width - 4}}║")
                else:
                    print(f"║    {'(no tasks scheduled)':>{width - 5}}║")
                print(f"╠{border}╣")
        else:
            # Fallback: print raw text
            for line in plan.raw_text.split("\n"):
                for wrapped in self._wrap(line, width - 4):
                    print(f"║  {wrapped:<{width - 2}}║")
            print(f"╠{border}╣")

        # ── Stats ─────────────────────────────────────────────────────
        stats = plan.summary_stats
        print(f"║  📊 Summary{'':<{width - 12}}║")
        print(f"║    Tasks scheduled : {stats.get('task_count', 0):<{width - 24}}║")
        print(f"║    Sections        : {stats.get('section_count', 0):<{width - 24}}║")
        print(f"║    Urgent addressed: {stats.get('urgent_addressed', 0):<{width - 24}}║")
        print(f"╚{border}╝\n")

    # ── HTML for Gmail ────────────────────────────────────────────────

    def to_html(self, plan: FormattedPlan) -> str:
        """
        Render the plan as clean HTML for sending as a Gmail summary email.

        Returns:
            HTML string ready to pass to gmail_adapter.send_summary().
        """
        rows = []

        # Warnings block
        if plan.warnings:
            warn_html = "".join(f"<li>{w}</li>" for w in plan.warnings)
            rows.append(f"<h3>⚠️ Alerts</h3><ul>{warn_html}</ul>")

        # Sections
        if plan.sections:
            for section in plan.sections:
                tasks_html = "".join(
                    f"<li>{t}</li>" for t in section.tasks
                ) if section.tasks else "<li><em>No tasks scheduled</em></li>"
                rows.append(
                    f"<h3>{section.label}</h3><ul>{tasks_html}</ul>"
                )
        else:
            # Fallback
            rows.append(f"<pre>{plan.raw_text}</pre>")

        # Stats
        s = plan.summary_stats
        rows.append(
            f"<h3>📊 Summary</h3>"
            f"<p>Tasks scheduled: <strong>{s.get('task_count', 0)}</strong> | "
            f"Sections: <strong>{s.get('section_count', 0)}</strong></p>"
        )

        body = "\n".join(rows)
        return f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <style>
    body   {{ font-family: Arial, sans-serif; max-width: 600px; margin: 0 auto; padding: 20px; }}
    h2     {{ color: #1a73e8; border-bottom: 2px solid #1a73e8; padding-bottom: 8px; }}
    h3     {{ color: #333; margin-top: 20px; }}
    li     {{ margin: 6px 0; line-height: 1.5; }}
    footer {{ color: #888; font-size: 12px; margin-top: 30px; border-top: 1px solid #eee; padding-top: 10px; }}
  </style>
</head>
<body>
  <h2>📋 JARVIS Study Plan — {plan.generated_at}</h2>
  <p>Student: <strong>{plan.student_name}</strong></p>
  {body}
  <footer>Generated by JARVIS &mdash; Your Personal Academic AI Assistant</footer>
</body>
</html>"""

    def to_plain_text(self, plan: FormattedPlan) -> str:
        """
        Render the plan as plain text for Gmail send_summary body_text.

        Returns:
            Plain text string.
        """
        lines = [
            f"JARVIS Study Plan — {plan.generated_at}",
            f"Student: {plan.student_name}",
            "=" * 50,
        ]
        if plan.warnings:
            lines.append("\n⚠️ ALERTS:")
            lines.extend(f"  {w}" for w in plan.warnings)

        for section in plan.sections:
            lines.append(f"\n{section.label}")
            lines.extend(f"  {t}" for t in section.tasks)

        s = plan.summary_stats
        lines += [
            "\n📊 SUMMARY",
            f"  Tasks scheduled: {s.get('task_count', 0)}",
        ]
        return "\n".join(lines)

    # ── Private Helpers ───────────────────────────────────────────────

    def _parse_sections(self, text: str) -> list[PlanSection]:
        """
        Parse the LLM's Final Answer into named sections.

        Looks for TODAY / TOMORROW / THIS WEEK header markers.
        """
        sections:  list[PlanSection] = []
        current:   PlanSection | None = None
        lower_text = text.lower()

        for line in text.split("\n"):
            stripped = line.strip()
            lower    = stripped.lower()

            # Detect section headers
            matched_label = None
            for key, label in self.SECTION_MARKERS.items():
                if key in lower and (
                    stripped.startswith("#") or stripped.startswith("**") or
                    stripped.startswith("📅") or stripped.isupper()
                ):
                    matched_label = label
                    break

            if matched_label:
                if current:
                    sections.append(current)
                current = PlanSection(label=matched_label)
            elif current and stripped and not stripped.startswith("#"):
                # Task lines — keep meaningful ones
                if any(marker in stripped for marker in ["- [ ]", "- [x]", "•", "→", "*", "↳"]):
                    current.tasks.append(stripped)

        if current:
            sections.append(current)

        return sections

    def _compute_stats(self, sections: list[PlanSection], raw_text: str) -> dict:
        """Compute simple stats for the plan summary."""
        task_count = sum(len(s.tasks) for s in sections)
        urgent     = self._context.urgent_assignments
        overdue    = self._context.overdue_assignments

        # Count how many urgent/overdue assignments appear in the plan
        addressed = sum(
            1 for a in urgent + overdue
            if a.title.lower()[:20] in raw_text.lower()
        )

        return {
            "task_count":       task_count,
            "section_count":    len(sections),
            "urgent_addressed": addressed,
            "total_urgent":     len(urgent),
            "total_overdue":    len(overdue),
        }

    def _wrap(self, text: str, width: int) -> list[str]:
        """Wrap a line of text to fit within terminal width."""
        words  = text.split()
        lines  = []
        line   = ""
        for word in words:
            if len(line) + len(word) + 1 <= width:
                line = f"{line} {word}".strip()
            else:
                if line:
                    lines.append(line)
                line = word
        if line:
            lines.append(line)
        return lines if lines else [""]
