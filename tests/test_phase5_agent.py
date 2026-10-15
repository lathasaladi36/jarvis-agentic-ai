import contextlib
import io
import unittest
from datetime import date, datetime, timedelta

from jarvis.agent.academic_verifier import AcademicVerifier
from jarvis.agent.loop import AgentLoop
from jarvis.data.loader import AcademicContext
from jarvis.data.schema import (
    Announcement, AnnouncementType, Assignment, Course, Priority,
    StudentProfile, SubmissionStatus,
)
from jarvis.llm.client import MockLLMProvider
from jarvis.tools.registry import ToolRegistry


def context(assignments=None, announcements=None, data_issues=None):
    course = Course(course_id="C1", name="Computing", code="C1", lecturer="Dr A",
                    credits=15, semester="Fall 2026")
    profile = StudentProfile(student_id="S1", name="Demo Student", email="demo@example.test")
    return AcademicContext([course], assignments or [], announcements or [], profile, data_issues)


def assignment(assignment_id="C1-A1", title="Build a parser", due=None):
    return Assignment(
        assignment_id=assignment_id, course_id="C1", course_name="Computing",
        title=title, due_date=due or date.today() + timedelta(days=5),
        estimated_hours=2, priority=Priority.HIGH,
        submission_status=SubmissionStatus.NOT_STARTED, weight=20,
    )


class MemoryLog:
    log_path = "memory"
    def log_observe(self, *a, **k): pass
    def log_reason(self, *a, **k): pass
    def log_act(self, *a, **k): pass
    def log_verify(self, *a, **k): pass
    def log_final_plan(self, *a, **k): pass
    def log_error(self, *a, **k): pass
    def close(self): pass


VALID_PLAN = (
    "Final Answer: Today, study the parser assignment and check its requirements.\n"
    "- [ ] Build a parser | Computing | 2 hours\n"
    "Tomorrow, review the implementation, run the examples, and prepare a short summary. "
    "This week, confirm the next course deadline and keep time available for revisions."
)


class Phase5Tests(unittest.TestCase):
    def run_agent(self, provider, tool_registry=None, ctx=None, max_iterations=5,
                  approval_handler=None):
        agent = AgentLoop(
            ctx or context([assignment()]), max_iterations=max_iterations,
            provider=provider, tool_registry=tool_registry or ToolRegistry(),
            action_log=MemoryLog(), approval_handler=approval_handler,
        )
        with contextlib.redirect_stdout(io.StringIO()):
            plan = agent.run()
        return agent, plan

    def test_mock_provider_successful_tool_workflow(self):
        tools = ToolRegistry()
        calls = []
        @tools.register(description="A local read-only test action")
        def inspect_context():
            calls.append("called")
            return {"status": "success", "count": 1}

        provider = MockLLMProvider([
            'Thought: Inspect the context.\nAction: inspect_context\nAction Input: {}',
            VALID_PLAN,
        ])
        agent, plan = self.run_agent(provider, tools)
        self.assertEqual(calls, ["called"])
        self.assertEqual(agent.state.status, "completed")
        self.assertEqual(len(agent.state.observations), 1)
        self.assertIn("Build a parser", plan.raw_text)

    def test_missing_information_is_reported(self):
        ctx = context([assignment()], data_issues=["Assignment C1-A1 has no estimated hours."])
        issues = AcademicVerifier().inspect(ctx)
        self.assertTrue(any("estimated hours" in issue for issue in issues))
        self.assertTrue(any("incomplete" in issue.lower() for issue in AcademicVerifier().inspect(ctx, VALID_PLAN)))

    def test_duplicate_assignment_must_be_scheduled_once_and_disclosed(self):
        first = assignment()
        second = assignment("C1-A1-COPY")
        ctx = context([first, second])
        verifier = AcademicVerifier()
        self.assertTrue(any("Duplicate assignment records" in issue for issue in verifier.inspect(ctx)))
        compliant = VALID_PLAN + "\nDuplicate source record detected; scheduled once."
        self.assertEqual(verifier.inspect(ctx, compliant), [])
        duplicated_plan = VALID_PLAN.replace("Tomorrow,", "- [ ] Build a parser | Computing | 2 hours\nTomorrow,")
        self.assertTrue(verifier.inspect(ctx, duplicated_plan))

    def test_conflicting_deadlines_are_flagged_and_must_be_disclosed(self):
        due = date.today() + timedelta(days=5)
        item = assignment(due=due)
        announcement = Announcement(
            announcement_id="ANN1", course_id="C1", course_name="Computing",
            type=AnnouncementType.DEADLINE_CHANGE, title="Deadline update",
            body="Due date changed", posted_at=datetime.now(),
            affects_assignment=item.assignment_id, new_due_date=due + timedelta(days=3),
        )
        ctx = context([item], [announcement])
        self.assertTrue(any("Deadline conflict" in issue for issue in AcademicVerifier().inspect(ctx)))
        disclosed = VALID_PLAN + f"\nDeadline conflict: verify {due} against {due + timedelta(days=3)}."
        self.assertEqual(AcademicVerifier().inspect(ctx, disclosed), [])
        self.assertTrue(AcademicVerifier().inspect(ctx, VALID_PLAN))

    def test_failed_tool_execution_is_logged_as_unresolved(self):
        tools = ToolRegistry()
        @tools.register(description="Fails in this test")
        def fail():
            raise RuntimeError("synthetic failure")
        agent, _ = self.run_agent(MockLLMProvider([
            'Thought: Run test action.\nAction: fail\nAction Input: {}', VALID_PLAN,
        ]), tools)
        self.assertEqual(agent.state.status, "completed_with_warnings")
        self.assertTrue(any("Error in tool" in issue for issue in agent.state.unresolved_issues))
        self.assertFalse(agent.state.observations[0]["verified"])

    def test_identical_action_is_not_executed_twice(self):
        tools = ToolRegistry()
        calls = []
        @tools.register(description="Counted test action")
        def count():
            calls.append(1)
            return {"status": "success"}
        action = 'Thought: Count.\nAction: count\nAction Input: {}'
        agent, _ = self.run_agent(MockLLMProvider([action, action, VALID_PLAN]), tools)
        self.assertEqual(calls, [1])
        self.assertTrue(any("Duplicate action blocked" in str(x["result"]) for x in agent.state.observations))

    def test_sensitive_tool_requires_explicit_approval(self):
        tools = ToolRegistry()
        calls = []
        @tools.register(description="Sensitive test action", sensitive=True)
        def sensitive_action():
            calls.append(True)
            return {"status": "success"}
        agent, _ = self.run_agent(MockLLMProvider([
            'Thought: Execute.\nAction: sensitive_action\nAction Input: {}',
        ]), tools, max_iterations=3)
        self.assertEqual(calls, [])
        self.assertEqual(agent.state.status, "approval_required")


if __name__ == "__main__":
    unittest.main()
