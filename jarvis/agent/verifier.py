"""
JARVIS — Verifier
==================
Checks stopping conditions after each ReAct iteration.

The verifier answers one question per iteration:
    "Should the agent loop stop — or keep going?"

Stopping conditions (any one triggers a stop):
    1. LLM produced a Final Answer
    2. Maximum iterations reached (default 10)
    3. All urgent/overdue assignments addressed in the plan
    4. LLM is stuck in a tool loop (registry handles this separately)
    5. Two consecutive iterations produced no meaningful tool call

The verifier also validates the quality of a Final Answer before
accepting it — ensuring the plan is not empty or malformed.

Usage:
    from jarvis.agent.verifier import Verifier

    verifier = Verifier(context, max_iterations=10)
    result   = verifier.check(iteration=3, step=current_step)

    if result.should_stop:
        print(result.reason)
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from jarvis.data.loader import AcademicContext


# ------------------------------------------------------------------ #
#  Verification Result
# ------------------------------------------------------------------ #

@dataclass
class VerificationResult:
    """Result of a single verification check."""

    should_stop:  bool    # If True, the agent loop must stop
    reason:       str     # Human-readable explanation
    is_success:   bool    # True if stopped due to a valid Final Answer
    quality_ok:   bool    # True if the final plan meets quality thresholds
    warnings:     list[str]   # Non-fatal issues to include in the plan


# ------------------------------------------------------------------ #
#  Verifier
# ------------------------------------------------------------------ #

class Verifier:
    """
    Evaluates stopping conditions and plan quality after each agent step.

    Designed to be called once per ReAct iteration by the agent loop.
    """

    # Minimum quality thresholds for a Final Answer to be accepted
    MIN_PLAN_LENGTH  = 100    # characters
    MIN_TASK_LINES   =   1    # at least one task line

    def __init__(
        self,
        context:        "AcademicContext",
        max_iterations: int = 10,
    ):
        self._context        = context
        self._max_iterations = max_iterations
        self._idle_count     = 0   # Consecutive iterations without a tool call

    # ── Main Check ────────────────────────────────────────────────────

    def check(
        self,
        iteration:     int,
        is_final:      bool,
        final_text:    Optional[str] = None,
        tool_called:   Optional[str] = None,
    ) -> VerificationResult:
        """
        Evaluate whether the agent should stop after this iteration.

        Args:
            iteration:   Current iteration number (1-indexed).
            is_final:    True if the LLM produced a Final Answer this step.
            final_text:  The final answer text (if is_final).
            tool_called: Name of the tool called this step (None if no tool).

        Returns:
            VerificationResult with should_stop flag and explanation.
        """
        warnings = self._collect_warnings()

        # The iteration limit applies even when the provider returns an
        # incomplete or low-quality final answer on the last allowed turn.
        if iteration >= self._max_iterations and not (is_final and final_text and
                self._check_plan_quality(final_text)["ok"]):
            return VerificationResult(
                should_stop=True,
                reason=f"Max iterations ({self._max_iterations}) reached without a verified plan.",
                is_success=False,
                quality_ok=False,
                warnings=warnings,
            )

        # ── Condition 1: Valid Final Answer ───────────────────────────
        if is_final and final_text:
            quality = self._check_plan_quality(final_text)
            if quality["ok"]:
                return VerificationResult(
                    should_stop=True,
                    reason=f"✅ Final Answer produced at iteration {iteration}.",
                    is_success=True,
                    quality_ok=True,
                    warnings=warnings,
                )
            else:
                # Plan exists but is low quality — nudge agent to try again
                return VerificationResult(
                    should_stop=False,
                    reason=(
                        f"⚠️  Final Answer at iteration {iteration} failed quality check: "
                        f"{quality['issue']}. Asking LLM to improve."
                    ),
                    is_success=False,
                    quality_ok=False,
                    warnings=warnings,
                )

        # ── Condition 2: Max iterations reached ───────────────────────
        if iteration >= self._max_iterations:
            return VerificationResult(
                should_stop=True,
                reason=(
                    f"⏹️  Max iterations ({self._max_iterations}) reached. "
                    f"Stopping to prevent infinite loop."
                ),
                is_success=False,
                quality_ok=False,
                warnings=warnings,
            )

        # ── Condition 3: Idle loop — no tool called twice in a row ────
        if tool_called is None:
            self._idle_count += 1
        else:
            self._idle_count = 0

        if self._idle_count >= 2:
            return VerificationResult(
                should_stop=True,
                reason=(
                    f"⏹️  Agent produced no tool calls for 2 consecutive iterations. "
                    f"Stopping to prevent idle loop."
                ),
                is_success=False,
                quality_ok=False,
                warnings=warnings,
            )

        # ── Continue ──────────────────────────────────────────────────
        return VerificationResult(
            should_stop=False,
            reason=f"▶️  Iteration {iteration} complete. Continuing...",
            is_success=False,
            quality_ok=False,
            warnings=warnings,
        )

    # ── Quality Check ─────────────────────────────────────────────────

    def _check_plan_quality(self, plan_text: str) -> dict:
        """
        Validate that a Final Answer meets minimum quality standards.

        Returns:
            Dict with 'ok' flag and 'issue' description if failed.
        """
        if not plan_text or len(plan_text.strip()) < self.MIN_PLAN_LENGTH:
            return {"ok": False, "issue": "Plan is too short or empty."}

        lower = plan_text.lower()

        # Must contain at least one task marker
        has_tasks = any(
            marker in plan_text
            for marker in ["- [ ]", "•", "→", "*", "1."]
        )
        if not has_tasks:
            return {"ok": False, "issue": "No tasks found in the plan."}

        # Must reference dates or time
        has_time = any(
            kw in lower
            for kw in ["today", "tomorrow", "this week", "monday", "tuesday",
                        "wednesday", "thursday", "friday", "saturday", "sunday"]
        )
        if not has_time:
            return {"ok": False, "issue": "Plan does not reference any dates or days."}

        return {"ok": True, "issue": ""}

    # ── Warning Collection ────────────────────────────────────────────

    def _collect_warnings(self) -> list[str]:
        """
        Gather non-fatal warnings about the student's academic situation.
        These are included in the final plan as alerts.
        """
        warnings = []

        # Overdue assignments
        overdue = self._context.overdue_assignments
        if overdue:
            titles = ", ".join(a.title[:40] for a in overdue[:3])
            warnings.append(
                f"🔴 {len(overdue)} overdue assignment(s): {titles}"
                + (" (and more...)" if len(overdue) > 3 else "")
            )

        # Very heavy workload today
        urgent   = self._context.urgent_assignments
        tot_hrs  = sum(a.estimated_hours for a in urgent)
        if tot_hrs > 10:
            warnings.append(
                f"⚠️  {tot_hrs}h of urgent work due in ≤3 days — consider seeking extensions."
            )

        # No announcements loaded
        if not self._context.announcements:
            warnings.append("ℹ️  No course announcements loaded — deadline changes may be missed.")

        return warnings

    def reset(self) -> None:
        """Reset idle counter for a new session."""
        self._idle_count = 0
