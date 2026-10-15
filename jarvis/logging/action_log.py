"""
JARVIS — Action Logger
=======================
Append-only JSONL action log for the entire agent session.

Every step of the ReAct loop is recorded:
    OBSERVE  → Student context loaded
    REASON   → LLM thought and chosen action
    ACT      → Tool name, arguments, result
    VERIFY   → Stopping condition check
    PLAN     → Final daily plan output
    ERROR    → Any errors or warnings

Each log entry is one JSON line — easy to parse, audit, and replay.

Session files: logs/session_YYYYMMDD_HHMMSS.jsonl

Usage:
    from jarvis.logging.action_log import ActionLog

    log = ActionLog()
    log.log_observe(context_summary)
    log.log_reason(iteration=1, thought="Check urgent tasks first", action="get_urgent_assignments")
    log.log_act(tool_name="get_urgent_assignments", args={"threshold_days": 3}, result={...})
    log.log_final_plan(plan_text)
    log.close()
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from config import config


# ------------------------------------------------------------------ #
#  Log Entry Types
# ------------------------------------------------------------------ #

LOG_OBSERVE = "OBSERVE"
LOG_REASON  = "REASON"
LOG_ACT     = "ACT"
LOG_VERIFY  = "VERIFY"
LOG_PLAN    = "FINAL_PLAN"
LOG_ERROR   = "ERROR"
LOG_SESSION = "SESSION"


# ------------------------------------------------------------------ #
#  Action Logger
# ------------------------------------------------------------------ #

class ActionLog:
    """
    Append-only JSONL session logger for the JARVIS agent.

    One log file is created per agent run, named by timestamp.
    Each line is a complete, self-contained JSON object.

    Thread-safe for single-session use (no concurrent writes).
    """

    def __init__(self, session_id: Optional[str] = None):
        self._session_id  = session_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        self._log_dir     = Path(config.LOG_DIR)
        self._log_path    = self._log_dir / f"session_{self._session_id}.jsonl"
        self._entry_count = 0
        self._start_time  = datetime.now()
        self._file        = None
        self._open()

    # ── Lifecycle ─────────────────────────────────────────────────────

    def _open(self) -> None:
        """Create log directory and open the JSONL file for appending."""
        self._log_dir.mkdir(parents=True, exist_ok=True)
        self._file = open(self._log_path, "a", encoding="utf-8")
        self._write({
            "type":       LOG_SESSION,
            "event":      "start",
            "session_id": self._session_id,
            "log_file":   str(self._log_path),
        })
        print(f"[ActionLog] 📝 Session started → {self._log_path}")

    def close(self) -> None:
        """Write session summary and close the log file."""
        duration_s = (datetime.now() - self._start_time).total_seconds()
        self._write({
            "type":          LOG_SESSION,
            "event":         "end",
            "session_id":    self._session_id,
            "total_entries": self._entry_count,
            "duration_s":    round(duration_s, 2),
        })
        if self._file:
            self._file.close()
            self._file = None
        print(f"[ActionLog] ✅ Session closed — {self._entry_count} entries in {duration_s:.1f}s")

    # ── Log Methods ───────────────────────────────────────────────────

    def log_observe(self, context_summary: str) -> None:
        """
        Log the initial observation — student context loaded.

        Args:
            context_summary: Human-readable summary of loaded academic context.
        """
        self._write({
            "type":            LOG_OBSERVE,
            "context_summary": context_summary,
        })

    def log_reason(
        self,
        iteration:  int,
        thought:    str,
        action:     Optional[str] = None,
        is_final:   bool = False,
        llm_engine: str = "",
        tokens:     int = 0,
        duration_ms: float = 0.0,
    ) -> None:
        """
        Log a REASON step — the LLM's thought and chosen next action.

        Args:
            iteration:   Current ReAct iteration number.
            thought:     The LLM's reasoning text.
            action:      The tool the LLM decided to call (None if final answer).
            is_final:    True if LLM produced a Final Answer.
            llm_engine:  Which engine responded ('gemini' | 'ollama').
            tokens:      Total tokens used in this call.
            duration_ms: LLM response time in milliseconds.
        """
        self._write({
            "type":        LOG_REASON,
            "iteration":   iteration,
            "thought":     thought,
            "action":      action,
            "is_final":    is_final,
            "llm_engine":  llm_engine,
            "tokens":      tokens,
            "duration_ms": round(duration_ms, 1),
        })

    def log_act(
        self,
        iteration: int,
        tool_name: str,
        args:      dict,
        result:    Any,
        is_error:  bool = False,
        sensitive: bool = False,
    ) -> None:
        """
        Log an ACT step — tool name, arguments, and result.

        Args:
            iteration: Current ReAct iteration number.
            tool_name: Name of the tool called.
            args:      Arguments passed to the tool.
            result:    Tool return value.
            is_error:  True if the result is an error string.
        """
        # Truncate large results to keep log files manageable
        result_str = "[REDACTED]" if sensitive else json.dumps(result, default=str)
        if len(result_str) > 2000:
            result_str = result_str[:2000] + "... [truncated]"

        self._write({
            "type":      LOG_ACT,
            "iteration": iteration,
            "tool":      tool_name,
            "args":      {key: "[REDACTED]" for key in args} if sensitive else args,
            "result":    result_str,
            "is_error":  is_error,
        })

    def log_verify(
        self,
        iteration:  int,
        passed:     bool,
        reason:     str,
        stop:       bool = False,
    ) -> None:
        """
        Log a VERIFY step — stopping condition check.

        Args:
            iteration: Current ReAct iteration number.
            passed:    True if verification passed.
            reason:    Explanation of the check result.
            stop:      True if the loop should stop after this.
        """
        self._write({
            "type":      LOG_VERIFY,
            "iteration": iteration,
            "passed":    passed,
            "reason":    reason,
            "stop":      stop,
        })

    def log_final_plan(self, plan_text: str, iteration: int) -> None:
        """
        Log the final study plan produced by the agent.

        Args:
            plan_text:  The complete formatted plan text.
            iteration:  Which iteration produced the final answer.
        """
        self._write({
            "type":      LOG_PLAN,
            "iteration": iteration,
            "plan":      plan_text,
        })

    def log_error(self, message: str, context: Optional[str] = None) -> None:
        """
        Log a warning or error that occurred during the session.

        Args:
            message: Error description.
            context: Optional additional context (e.g. which tool failed).
        """
        self._write({
            "type":    LOG_ERROR,
            "message": message,
            "context": context,
        })

    # ── Helpers ───────────────────────────────────────────────────────

    def _write(self, entry: dict) -> None:
        """Append a log entry to the JSONL file."""
        entry["timestamp"]   = datetime.now().isoformat()
        entry["session_id"]  = self._session_id
        entry["entry_index"] = self._entry_count

        if self._file and not self._file.closed:
            self._file.write(json.dumps(entry, ensure_ascii=False) + "\n")
            self._file.flush()   # Ensure every entry is written immediately
            self._entry_count += 1

    @property
    def log_path(self) -> Path:
        return self._log_path

    @property
    def session_id(self) -> str:
        return self._session_id

    def __repr__(self) -> str:
        return f"ActionLog(session={self._session_id}, entries={self._entry_count})"

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
