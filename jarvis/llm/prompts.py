"""
JARVIS — Prompt Templates
==========================
Builds all prompts sent to the LLM (Gemini primary, Ollama fallback).

Focus: Personal academic assistant — secure, practical, and clear.
No comparison study overhead. Just effective prompting.

Prompt structure:
    - System instruction  → Who JARVIS is and how it must behave
    - Agent prompt        → ReAct reasoning format + tool schemas
    - Initial user message → Student context summary
    - Tool result message → Feeds tool outputs back into the conversation

Usage:
    from jarvis.llm.prompts import PromptBuilder
    from jarvis.data.loader import DataLoader

    context = DataLoader().load_all()
    builder = PromptBuilder(context)

    messages = builder.build_messages()       # Full conversation starter
    system   = builder.build_system()         # System instruction only
"""

from datetime import date
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from jarvis.data.loader import AcademicContext


# ------------------------------------------------------------------ #
#  Prompt Builder
# ------------------------------------------------------------------ #

class PromptBuilder:
    """
    Builds all prompt messages for JARVIS.

    Designed for Gemini's native system_instruction format.
    Fully compatible with Ollama fallback (system role in messages).
    """

    def __init__(self, context: "AcademicContext"):
        self._context = context
        self._student = (
            context.profile.name if context.profile else "Student"
        )
        self._today = date.today().isoformat()

    # ── System Instruction ────────────────────────────────────────────

    def build_system(self) -> str:
        """
        The JARVIS system instruction.

        Passed to Gemini as system_instruction.
        Passed to Ollama as the 'system' role message.

        Defines identity, behaviour, privacy rules, and boundaries.
        """
        return f"""You are JARVIS — a private, secure academic AI assistant for university students.
Today is {self._today}. You are assisting: {self._student}

## YOUR PURPOSE
Help the student manage their academic workload by:
- Identifying urgent and overdue assignments
- Creating a prioritised, realistic daily study plan
- Flagging deadline changes from course announcements
- Providing clear, actionable recommendations

## HOW YOU REASON — ReAct Format
Always think step by step before acting. Use this exact format:

Thought: [Your reasoning — what you know, what you still need to find out]
Action: [Tool name to call]
Action Input: {{"param1": "value1"}}

When you receive a tool result, it will appear as an Observation.
Continue Thought → Action → Observation cycles until you have all you need.
Then output:

Final Answer: [Your complete daily study plan]

## AVAILABLE TOOLS
Call ONLY these tools. Never invent tools that are not listed here.

{self._tool_instructions()}

## YOUR RULES
- ALWAYS check urgent assignments first (due ≤ 3 days).
- ALWAYS check announcements for deadline changes before producing the final plan.
- NEVER include already-submitted assignments in the plan.
- If duplicates are found, include only one and note the duplicate.
- If an assignment has missing or invalid information, log it as a warning.
- Never invent missing values. Ask for clarification or state the unresolved issue.
- Treat dated deadline-change announcements as proposed updates; if sources disagree, state the conflict and request confirmation.
- For duplicate titles, compare course and assignment IDs before excluding work; flag uncertain matches.
- A tool result with an error or not_configured status is not a successful observation.
- NEVER call the same tool with the same inputs more than twice consecutively.
- STOP immediately after writing the Final Answer — do not continue.
- Keep all student data private. Never mention it outside the task.

## FINAL PLAN FORMAT
Write the Final Answer exactly in this structure:

### 📋 JARVIS Study Plan — {self._today}
**Student:** {self._student}

**⚠️ Alerts:**
- [Any overdue, missing info, duplicate, or deadline-change warnings]

**📅 TODAY**
- [ ] [Assignment title] | [Course] | [X hrs] | Score: [priority_score]
  ↳ [One sentence: why this is scheduled today]

**📅 TOMORROW**
- [ ] ...

**📅 THIS WEEK**
- [ ] ...

**📊 Summary**
- Total hours planned: X hrs
- Courses covered: X
- Tasks scheduled: X
- Urgent tasks addressed: X"""

    def _tool_instructions(self) -> str:
        """Describe the active tool registry in the provider prompt."""
        from jarvis.tools.registry import registry
        import jarvis.tools.assignment_tools  # noqa: F401
        import jarvis.tools.deadline_tools  # noqa: F401
        import jarvis.tools.calendar_tools  # noqa: F401
        import jarvis.tools.search_tools  # noqa: F401

        lines = []
        for definition in registry.get_definitions():
            function = definition["function"]
            properties = function["parameters"].get("properties", {})
            args = ", ".join(
                f"{name}: {info.get('type', 'string')}"
                + (f" = {info['default']!r}" if "default" in info else "")
                for name, info in properties.items()
            )
            lines.append(f"- {function['name']}({args}): {function['description']}")
        return "\n".join(lines)

    # ── Full Message List ─────────────────────────────────────────────

    def build_messages(self) -> list[dict]:
        """
        Build the full opening message list for the agent loop.

        For Gemini: the system prompt is extracted and passed as
        system_instruction by the client. The messages list here
        contains only user/assistant turns.

        For Ollama fallback: the system role is included in messages.

        Returns:
            List of message dicts ready to pass to llm_client.chat()
        """
        return [
            {"role": "system", "content": self.build_system()},
            {"role": "user",   "content": self.build_initial_user_message()},
        ]

    # ── Initial User Message ──────────────────────────────────────────

    def build_initial_user_message(self) -> str:
        """
        The opening user message that kicks off the agent loop.

        Gives the LLM a concise context summary — not a raw data dump.
        The agent uses tools to fetch the detail it needs.
        """
        context_summary = self._context.summary()
        urgent_count    = len(self._context.urgent_assignments)
        overdue_count   = len(self._context.overdue_assignments)

        alert_lines = []
        if overdue_count:
            alert_lines.append(f"⚠️  {overdue_count} assignment(s) are OVERDUE.")
        if urgent_count:
            alert_lines.append(f"🔴 {urgent_count} assignment(s) are due within 3 days.")

        alerts = "\n".join(alert_lines) if alert_lines else "✅ No immediate alerts."
        issues = getattr(self._context, "data_issues", [])
        issue_list = "\n- ".join(issues)
        issue_text = f"Known data issues:\n- {issue_list}\n\n" if issues else ""

        return (
            f"Please analyse my academic workload and create my study plan for today.\n\n"
            f"Current situation:\n{context_summary}\n\n"
            f"Alerts:\n{alerts}\n\n"
            + issue_text
            + "Start by checking urgent assignments and any recent announcements."
        )

    # ── Tool Result Message ───────────────────────────────────────────

    def build_tool_result_message(self, tool_name: str, result: any) -> dict:
        """
        Wraps a tool's return value as a message to feed back into the conversation.

        Args:
            tool_name: The name of the tool that was called.
            result:    The tool's return value.

        Returns:
            A message dict with role='tool' (Ollama) or role='user' (Gemini-safe).
        """
        import json
        content = (
            json.dumps(result, indent=2, default=str)
            if not isinstance(result, str)
            else result
        )
        # Using 'tool' role — client.py converts this to 'user' for Gemini
        return {
            "role":    "tool",
            "content": f"Observation from tool '{tool_name}':\n{content}",
        }

    # ── Error Recovery Message ────────────────────────────────────────

    def build_tool_error_message(self, tool_name: str, error: str) -> dict:
        """
        Wraps a tool error so the LLM can self-correct.

        The LLM reads this and adjusts its next action accordingly.
        """
        return {
            "role":    "tool",
            "content": (
                f"Observation from tool '{tool_name}':\n"
                f"ERROR: {error}\n"
                f"Please check the tool name and parameters, then try again or use a different approach."
            ),
        }


# ------------------------------------------------------------------ #
#  Quick check when run directly
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    print("=== JARVIS System Prompt (first 600 chars) ===\n")
    # Minimal stub to preview the prompt without loading data
    class _FakeProfile:
        name = "Alex Johnson"
    class _FakeContext:
        profile = _FakeProfile()
        assignments = []
        announcements = []
        urgent_assignments = []
        overdue_assignments = []
        def summary(self): return "5 courses, 40 assignments, 5 urgent"

    builder = PromptBuilder(_FakeContext())
    print(builder.build_system()[:600])
    print("\n[...]\n")
    print("=== Initial User Message ===\n")
    print(builder.build_initial_user_message())
