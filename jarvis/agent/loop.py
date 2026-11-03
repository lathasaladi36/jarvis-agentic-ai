"""
JARVIS — ReAct Agent Loop
==========================
The core reasoning engine of JARVIS.

Implements the ReAct (Reason + Act) agent pattern:

    OBSERVE  → Load student's academic context
    REASON   → LLM analyses situation, decides next tool to call
    ACT      → Execute tool via registry, get observation
    OBSERVE  → Feed observation back to LLM
    (repeat)
    VERIFY   → Check if plan is complete / stopping condition met
    STOP     → Output final prioritised daily study plan

Key behaviours:
    - Parses LLM text output for Thought / Action / Final Answer markers
    - Works with both Gemini (text-based ReAct) and Ollama (native tool calls)
    - All steps recorded in JSONL action log
    - Safe: never crashes — errors returned as observations to LLM
    - Loop detection: registry warns if same tool called 3× identically

Usage:
    from jarvis.agent.loop import AgentLoop
    from jarvis.data.loader import DataLoader

    context = DataLoader().load_all()
    loop    = AgentLoop(context)
    plan    = loop.run()
"""

import json
import re
import hashlib
from dataclasses import dataclass
from typing import Optional, TYPE_CHECKING

from config import config
from jarvis.llm.client import llm_client
from jarvis.llm.prompts import PromptBuilder
from jarvis.tools.registry import registry
from jarvis.agent.verifier import Verifier
from jarvis.agent.planner import Planner
from jarvis.agent.academic_verifier import AcademicVerifier
from jarvis.logging.action_log import ActionLog

# Import all tool modules so their @register decorators fire
import jarvis.tools.assignment_tools          # noqa: F401
import jarvis.tools.deadline_tools            # noqa: F401
import jarvis.tools.calendar_tools            # noqa: F401
import jarvis.tools.search_tools              # noqa: F401
import jarvis.tools.academic_decision_tools   # noqa: F401

if TYPE_CHECKING:
    from jarvis.data.loader import AcademicContext


# ------------------------------------------------------------------ #
#  Agent Step (one ReAct iteration result)
# ------------------------------------------------------------------ #

@dataclass
class AgentStep:
    """Represents the result of one full ReAct iteration."""
    iteration:   int
    thought:     str
    action:      Optional[str]     # Tool name chosen by LLM
    action_args: dict              # Arguments for the tool
    observation: Optional[str]    # Tool result (or None if final)
    is_final:    bool              # True if LLM produced Final Answer
    final_text:  Optional[str]    # The final plan text (if is_final)
    llm_engine:  str
    tokens_used: int
    duration_ms: float


@dataclass
class AgentState:
    observations: list[dict]
    action_signatures: set[str]
    unresolved_issues: list[str]
    status: str = "running"


# ------------------------------------------------------------------ #
#  Agent Loop
# ------------------------------------------------------------------ #

class AgentLoop:
    """
    The JARVIS ReAct agent loop.

    Orchestrates the full Observe → Reason → Act → Verify cycle
    until a stopping condition is met or max_iterations is reached.
    """

    # ReAct text markers parsed from LLM output
    THOUGHT_MARKER       = "thought:"
    ACTION_MARKER        = "action:"
    ACTION_INPUT_MARKER  = "action input:"
    FINAL_ANSWER_MARKER  = "final answer:"

    def __init__(
        self,
        context:        "AcademicContext",
        max_iterations: int = None,
        scenario:       Optional[str] = None,
        provider=None,
        tool_registry=None,
        action_log=None,
        approval_handler=None,
    ):
        self._context        = context
        self._max_iterations = max_iterations or config.AGENT_MAX_ITERATIONS
        self._scenario       = scenario
        self._provider = provider or llm_client
        self._registry = tool_registry or registry
        self._approval_handler = approval_handler
        self._academic_verifier = AcademicVerifier()
        self.state = AgentState([], set(), self._academic_verifier.inspect(context))

        # Component initialisation
        self._builder  = PromptBuilder(context)
        self._verifier = Verifier(context, max_iterations=self._max_iterations)
        self._planner  = Planner(context)
        self._log      = action_log or ActionLog()

        # Bind tools to the loaded context
        self._registry.bind_context(context)
        self._registry.reset_session()

        # Conversation history (grows with each ReAct turn)
        self._messages: list[dict] = []

    # ── Run ───────────────────────────────────────────────────────────

    def run(self) -> "FormattedPlan":  # type: ignore
        """
        Execute the full ReAct agent loop.

        Returns:
            FormattedPlan — the agent's final output, always.
            Even on failure, a best-effort plan is returned.
        """
        print("\n" + "▶" * 64)
        print("  JARVIS Agent Starting...")
        print("▶" * 64 + "\n")

        # ── OBSERVE: Load context ─────────────────────────────────────
        summary = self._context.summary()
        self._log.log_observe(summary)
        print(f"[OBSERVE] Context loaded:\n{summary}\n")

        # ── Build initial message list ────────────────────────────────
        self._messages = self._builder.build_messages()
        if self.state.unresolved_issues:
            self._messages.append({"role": "user", "content": "Known issues to resolve or disclose in your plan:\n- " + "\n- ".join(self.state.unresolved_issues)})

        final_text    = None
        last_step     = None

        # ── ReAct Loop ────────────────────────────────────────────────
        for iteration in range(1, self._max_iterations + 1):
            print(f"\n{'─' * 64}")
            print(f"  Iteration {iteration}/{self._max_iterations}")
            print(f"{'─' * 64}")

            # ── REASON: Call LLM ──────────────────────────────────────
            try:
                response = self._provider.chat(
                    messages=self._messages,
                    tools=self._registry.get_definitions(),
                    temperature=0.3,
                )
            except Exception as exc:
                self.state.status = "failed"
                self.state.unresolved_issues.append(f"Provider failed: {type(exc).__name__}: {exc}")
                self._log.log_error(str(exc), context="LLM provider")
                break

            raw_text   = response.content
            llm_engine = response.engine
            tokens     = response.total_tokens
            duration   = response.duration_ms

            print(f"[REASON] Engine: {llm_engine} | Tokens: {tokens} | {duration:.0f}ms")
            print(f"[REASON] Output:\n{raw_text[:500]}{'...' if len(raw_text) > 500 else ''}")

            # ── Parse LLM output ──────────────────────────────────────
            if response.is_error:
                self.state.status = "failed"
                self.state.unresolved_issues.append(raw_text)
                self._log.log_error(raw_text, context="LLM unavailable")
                break
            if response.has_tool_calls:
                call = response.tool_calls[0]
                thought, action, action_args, is_final, final_ans = "", call["name"], call.get("arguments", {}), False, None
            else:
                thought, action, action_args, is_final, final_ans = self._parse_response(raw_text)

            if is_final:
                plan_issues = self._academic_verifier.inspect(self._context, final_ans or "")
                if plan_issues:
                    self.state.unresolved_issues = list(dict.fromkeys(self.state.unresolved_issues + plan_issues))
                    is_final = False
                    final_ans = None
                    self._messages.append({"role": "user", "content": "Your draft omitted required academic checks. Revise the plan and explicitly disclose these issues:\n- " + "\n- ".join(plan_issues)})

            self._log.log_reason(
                iteration=iteration,
                thought=thought,
                action=action,
                is_final=is_final,
                llm_engine=llm_engine,
                tokens=tokens,
                duration_ms=duration,
            )

            # ── VERIFY: Check stopping condition ─────────────────────
            ver = self._verifier.check(
                iteration=iteration,
                is_final=is_final,
                final_text=final_ans,
                tool_called=action,
            )
            self._log.log_verify(
                iteration=iteration,
                passed=ver.quality_ok if is_final else True,
                reason=ver.reason,
                stop=ver.should_stop,
            )
            print(f"[VERIFY] {ver.reason}")

            if ver.should_stop:
                final_text = final_ans
                self.state.status = "completed" if ver.is_success else "stopped"
                last_step  = AgentStep(
                    iteration=iteration,
                    thought=thought,
                    action=action,
                    action_args=action_args,
                    observation=None,
                    is_final=True,
                    final_text=final_text,
                    llm_engine=llm_engine,
                    tokens_used=tokens,
                    duration_ms=duration,
                )
                break

            # ── If low-quality Final Answer — nudge LLM ───────────────
            if is_final and not ver.quality_ok:
                self._messages.append({
                    "role":    "user",
                    "content": (
                        "Your plan needs improvement. "
                        "Please use tools to gather more specific information "
                        "and produce a more detailed plan with concrete tasks, "
                        "dates, and time allocations."
                    ),
                })
                continue

            # ── ACT: Dispatch tool call ───────────────────────────────
            if action:
                print(f"[ACT] Calling tool: {action}({action_args})")
                signature = hashlib.sha256(json.dumps([action, action_args], sort_keys=True, default=str).encode()).hexdigest()
                tool_info = self._registry.get_tool(action)
                if signature in self.state.action_signatures:
                    result = {"status": "error", "message": "Duplicate action blocked for this session."}
                elif tool_info is None:
                    result = {"status": "error", "message": f"Unknown tool: {action}"}
                elif tool_info.get("sensitive"):
                    try:
                        approved = bool(self._approval_handler and self._approval_handler(action, action_args))
                    except Exception as exc:
                        approved = False
                        self._log.log_error(str(exc), context=f"Approval hook for {action}")
                    if approved:
                        self.state.action_signatures.add(signature)
                        result = self._registry.dispatch(action, action_args)
                    else:
                        result = {"status": "approval_required", "tool": action}
                        self.state.status = "approval_required"
                else:
                    self.state.action_signatures.add(signature)
                    result = self._registry.dispatch(action, action_args)
                is_error = (
                    isinstance(result, str) and result.startswith(("Error", "Warning:"))
                ) or (isinstance(result, dict) and result.get("status") in {
                    "error", "not_configured", "session_expired", "approval_required"
                })
                self.state.observations.append({"tool": action, "arguments": action_args,
                                                "result": result, "verified": not is_error})
                if is_error:
                    self.state.unresolved_issues.append(f"{action}: {result}")

                self._log.log_act(
                    iteration=iteration,
                    tool_name=action,
                    args=action_args,
                    result=result,
                    is_error=is_error,
                    sensitive=bool(tool_info and tool_info.get("sensitive")),
                )
                self._log.log_verify(iteration, passed=not is_error,
                                     reason="Tool result verified." if not is_error else "Tool result is an error or unavailable.")

                result_str = (
                    json.dumps(result, indent=2, default=str)
                    if not isinstance(result, str)
                    else result
                )
                print(f"[ACT] Result: {result_str[:300]}{'...' if len(result_str) > 300 else ''}")

                # Feed observation back into conversation
                obs_msg = self._builder.build_tool_result_message(action, result)
                self._messages.append({"role": "assistant", "content": raw_text})
                self._messages.append(obs_msg)

                last_step = AgentStep(
                    iteration=iteration,
                    thought=thought,
                    action=action,
                    action_args=action_args,
                    observation=result_str,
                    is_final=False,
                    final_text=None,
                    llm_engine=llm_engine,
                    tokens_used=tokens,
                    duration_ms=duration,
                )
                if self.state.status == "approval_required":
                    break
            else:
                # No tool and no final answer — add a nudge
                self._messages.append({"role": "assistant", "content": raw_text})
                self._messages.append({
                    "role":    "user",
                    "content": (
                        "Please continue. Either call a tool to gather more information "
                        "or provide your Final Answer if you have enough data."
                    ),
                })

        # ── Format and return the plan ────────────────────────────────
        plan_text = final_text or self._extract_best_effort(last_step)
        if self.state.status == "running":
            self.state.status = "iteration_limit"
        if self.state.status == "completed" and self.state.unresolved_issues:
            self.state.status = "completed_with_warnings"
        self._log.log_final_plan(plan_text, iteration=last_step.iteration if last_step else 0)

        warnings = self._verifier._collect_warnings() + self.state.unresolved_issues
        plan = self._planner.format(plan_text, warnings=warnings)
        self._planner.print_plan(plan)

        print(f"\n[JARVIS] 🏁 Done. Log saved: {self._log.log_path}")
        self._log.close()
        return plan

    # ── LLM Response Parser ───────────────────────────────────────────

    def _parse_response(
        self,
        text: str,
    ) -> tuple[str, Optional[str], dict, bool, Optional[str]]:
        """
        Parse a raw LLM text response for ReAct format markers.

        Handles:
          - Gemini text-based ReAct (Thought / Action / Action Input / Final Answer)
          - Ollama native tool_calls (handled separately in client)
          - Malformed or partial outputs (graceful degradation)

        Returns:
            (thought, action, action_args, is_final, final_text)
        """
        lower      = text.lower()
        thought    = ""
        action     = None
        args       = {}
        is_final   = False
        final_text = None

        # ── Final Answer check (highest priority) ─────────────────────
        fa_idx = lower.find(self.FINAL_ANSWER_MARKER)
        if fa_idx != -1:
            final_text = text[fa_idx + len(self.FINAL_ANSWER_MARKER):].strip()
            is_final   = True
            # Extract thought before Final Answer
            thought = text[:fa_idx].strip()
            return thought, None, {}, True, final_text

        # ── Thought extraction ────────────────────────────────────────
        t_idx = lower.find(self.THOUGHT_MARKER)
        a_idx = lower.find(self.ACTION_MARKER)
        if t_idx != -1:
            end = a_idx if a_idx > t_idx else len(text)
            thought = text[t_idx + len(self.THOUGHT_MARKER): end].strip()

        # ── Action extraction ─────────────────────────────────────────
        ai_idx = lower.find(self.ACTION_INPUT_MARKER)
        if a_idx != -1:
            end    = ai_idx if ai_idx > a_idx else len(text)
            action = text[a_idx + len(self.ACTION_MARKER): end].strip()
            # Clean up markdown formatting
            action = re.sub(r"[`*\[\]]", "", action).strip()
            # Take only first word/line if LLM included extra text
            action = action.split("\n")[0].split("(")[0].strip()

        # ── Action Input (arguments) ──────────────────────────────────
        if ai_idx != -1:
            raw_args = text[ai_idx + len(self.ACTION_INPUT_MARKER):].strip()
            # Take up to next blank line or Thought marker
            raw_args = raw_args.split("\n\n")[0].strip()
            args = self._safe_parse_json(raw_args)

        return thought, action, args, is_final, None

    def _safe_parse_json(self, text: str) -> dict:
        """
        Safely parse JSON from LLM-generated text.

        Handles:
          - Valid JSON objects
          - JSON wrapped in markdown code blocks
          - Completely malformed → returns empty dict
        """
        # Strip markdown code fences
        text = re.sub(r"```(?:json)?", "", text).strip().rstrip("```").strip()

        # Try direct parse
        try:
            result = json.loads(text)
            return result if isinstance(result, dict) else {}
        except json.JSONDecodeError:
            pass

        # Try to find JSON object within the text
        match = re.search(r"\{[^{}]*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass

        return {}

    def _extract_best_effort(self, last_step: Optional[AgentStep]) -> str:
        """
        Produce a best-effort plan if the loop exits without a Final Answer.
        Uses the last observation or a fallback message.
        """
        if last_step and last_step.observation:
            return (
                f"### 📋 JARVIS Study Plan (best effort — loop ended early)\n\n"
                f"The agent reached the iteration limit. "
                f"Here is the last known information:\n\n"
                f"{last_step.observation}"
            )

        urgent = self._context.urgent_assignments
        lines  = ["### 📋 JARVIS Study Plan (fallback — no LLM plan produced)\n"]
        lines.append("**📅 TODAY (most urgent)**")
        for a in urgent[:5]:
            lines.append(f"- [ ] {a.title} | {a.course_name} | {a.estimated_hours}h")
        return "\n".join(lines)
