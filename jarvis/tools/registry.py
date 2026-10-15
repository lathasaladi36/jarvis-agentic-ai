"""
JARVIS — Tool Registry
=======================
Central registry for all tools available to the JARVIS agent.

Responsibilities:
    - Register tools with name, description, and auto-generated JSON schema
    - Dispatch tool calls from the LLM safely (validation + error handling)
    - Export tool definitions compatible with Gemini and Ollama
    - Track call counts per tool to detect infinite loops

Design:
    - Decorator pattern: @registry.register(description="...")
    - Schema auto-generated from Python type hints (no manual JSON)
    - Context injection: tools that need academic data receive it automatically
    - Safe dispatch: tool errors never crash the agent loop

Usage:
    from jarvis.tools.registry import registry
    from jarvis.data.loader import DataLoader

    # Bind data context at agent startup
    context = DataLoader().load_all()
    registry.bind_context(context)

    # Get tool definitions to pass to LLM
    tools = registry.get_definitions()

    # Dispatch a tool call from the LLM
    result = registry.dispatch("list_assignments", {"status": "not_started"})
"""

import inspect
import json
from typing import Any, Callable, Optional, get_type_hints


# ------------------------------------------------------------------ #
#  Tool Registry
# ------------------------------------------------------------------ #

class ToolRegistry:
    """
    Central store for all JARVIS agent tools.

    Tools are registered via the @registry.register() decorator.
    The registry auto-generates JSON schemas from Python type hints.
    """

    def __init__(self):
        self._tools:         dict[str, dict] = {}
        self._context:       Any             = None   # AcademicContext, set at runtime
        self._call_counts:   dict[str, int]  = {}     # Loop detection per tool
        self._call_history:  list[tuple]     = []     # (tool_name, args_hash) pairs

    # ── Context Binding ───────────────────────────────────────────────

    def bind_context(self, context: Any) -> None:
        """
        Bind the loaded AcademicContext to the registry.
        Must be called before any tool dispatch.

        Args:
            context: AcademicContext from DataLoader.load_all()
        """
        self._context = context
        self._call_counts  = {}
        self._call_history = []
        print(f"[ToolRegistry] ✅ Context bound — {len(self._tools)} tools ready.")

    # ── Registration ──────────────────────────────────────────────────

    def register(
        self,
        name:        Optional[str] = None,
        description: str = "",
        needs_context: bool = False,
        sensitive: bool = False,
    ) -> Callable:
        """
        Decorator to register a function as an agent tool.

        Args:
            name:          Tool name (defaults to function name).
            description:   Human-readable description for the LLM.
            needs_context: If True, the AcademicContext is injected as
                           first argument automatically.

        Example:
            @registry.register(description="List all assignments by status")
            def list_assignments(status: str = "all") -> list:
                ...
        """
        def decorator(func: Callable) -> Callable:
            tool_name = name or func.__name__
            tool_desc = description or inspect.getdoc(func) or "No description."
            schema    = self._build_schema(func)

            self._tools[tool_name] = {
                "name":          tool_name,
                "description":   tool_desc,
                "parameters":    schema,
                "callable":      func,
                "needs_context": needs_context,
                "sensitive": sensitive,
            }
            return func
        return decorator

    # ── Tool Definitions Export ───────────────────────────────────────

    def get_definitions(self) -> list[dict]:
        """
        Export all tool definitions in OpenAI/Ollama function-calling format.

        Used to pass tools to the LLM so it knows what is available.
        """
        return [
            {
                "type": "function",
                "function": {
                    "name":        data["name"],
                    "description": data["description"],
                    "parameters":  data["parameters"],
                },
            }
            for data in self._tools.values()
        ]

    def get_names(self) -> list[str]:
        """Return list of all registered tool names."""
        return list(self._tools.keys())

    def get_tool(self, name: str) -> Optional[dict]:
        """Return safe tool metadata without exposing its callable."""
        tool = self._tools.get(name)
        return {key: value for key, value in tool.items() if key != "callable"} if tool else None

    # ── Dispatch ──────────────────────────────────────────────────────

    def dispatch(self, tool_name: str, arguments: dict) -> Any:
        """
        Safely execute a tool by name with the given arguments.

        Features:
            - Validates tool exists
            - Detects infinite loop (same tool + args called 3× in a row)
            - Injects AcademicContext if tool needs it
            - Catches ALL exceptions and returns error string
              so the agent can self-correct

        Args:
            tool_name:  The registered tool name.
            arguments:  Dict of keyword arguments from the LLM.

        Returns:
            Tool result (any type) or an error string.
        """
        # ── Guard: tool not found ─────────────────────────────────────
        if tool_name not in self._tools:
            available = ", ".join(self.get_names())
            return (
                f"Error: Tool '{tool_name}' does not exist.\n"
                f"Available tools: {available}"
            )

        # ── Guard: context not bound ──────────────────────────────────
        tool = self._tools[tool_name]
        if tool["needs_context"] and self._context is None:
            return "Error: No data context loaded. Call registry.bind_context() first."

        # ── Loop detection ────────────────────────────────────────────
        args_hash = hash(json.dumps(arguments, sort_keys=True, default=str))
        call_sig  = (tool_name, args_hash)

        if len(self._call_history) >= 3:
            last_three = self._call_history[-3:]
            if all(sig == call_sig for sig in last_three):
                return (
                    f"Warning: Tool '{tool_name}' has been called with identical "
                    f"arguments 3 times in a row. Please try a different approach "
                    f"or use a different tool."
                )

        self._call_history.append(call_sig)
        self._call_counts[tool_name] = self._call_counts.get(tool_name, 0) + 1

        # ── Execute ───────────────────────────────────────────────────
        try:
            fn = tool["callable"]
            if tool["needs_context"]:
                return fn(self._context, **arguments)
            return fn(**arguments)
        except TypeError as e:
            return (
                f"Error calling tool '{tool_name}': invalid arguments — {e}\n"
                f"Expected parameters: {list(tool['parameters'].get('properties', {}).keys())}"
            )
        except Exception as e:
            return f"Error in tool '{tool_name}': {type(e).__name__}: {e}"

    # ── Stats ─────────────────────────────────────────────────────────

    def get_call_stats(self) -> dict:
        """Return how many times each tool was called this session."""
        return dict(self._call_counts)

    def reset_session(self) -> None:
        """Reset call counts and history for a new agent session."""
        self._call_counts  = {}
        self._call_history = []

    # ── Schema Builder ────────────────────────────────────────────────

    def _build_schema(self, func: Callable) -> dict:
        """
        Auto-generate a JSON Schema from a function's type hints and defaults.

        Supports: str, int, float, bool — defaults to 'string' for others.
        """
        sig        = inspect.signature(func)
        try:
            hints  = get_type_hints(func)
        except Exception:
            hints  = {}

        type_map = {
            str:   "string",
            int:   "integer",
            float: "number",
            bool:  "boolean",
            list:  "array",
            dict:  "object",
        }

        properties: dict = {}
        required:   list = []

        for param_name, param in sig.parameters.items():
            # Skip 'context' — it's injected, not from the LLM
            if param_name in ("self", "cls", "context"):
                continue

            raw_type   = hints.get(param_name, str)
            # Handle Optional[X] → X
            origin = getattr(raw_type, "__origin__", None)
            args   = getattr(raw_type, "__args__", ())
            if origin is type(None):
                raw_type = str
            elif origin is not None and args:
                raw_type = args[0]

            json_type  = type_map.get(raw_type, "string")
            properties[param_name] = {
                "type":        json_type,
                "description": f"Parameter '{param_name}'",
            }

            # Add default value as example if present
            if param.default is not inspect.Parameter.empty:
                properties[param_name]["default"] = param.default
            else:
                required.append(param_name)

        return {
            "type":       "object",
            "properties": properties,
            "required":   required,
        }

    def __repr__(self) -> str:
        return f"ToolRegistry({len(self._tools)} tools: {self.get_names()})"


# ------------------------------------------------------------------ #
#  Module-level singleton — shared across all tool modules
# ------------------------------------------------------------------ #

registry = ToolRegistry()
