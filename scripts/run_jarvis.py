"""Run the JARVIS agent with either the student-trained LoRA model (--provider lora) or the offline scripted mock provider (--provider mock, [SIMULATED])."""

import argparse
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.generate_synthetic_data import (
    COURSES, build_assignments, build_announcements, build_student_profile,
)
from jarvis.agent.loop import AgentLoop
from jarvis.data.loader import AcademicContext
from jarvis.data.schema import Announcement, Assignment, Course, StudentProfile
from jarvis.llm.client import LocalLoRAProvider, MockLLMProvider


def build_demo_context():
    assignments = build_assignments()
    return AcademicContext(
        courses=[Course(**item) for item in COURSES],
        assignments=[Assignment(**item) for item in assignments],
        announcements=[Announcement(**item) for item in build_announcements(assignments)],
        profile=StudentProfile(**build_student_profile()),
    )


def main():
    parser = argparse.ArgumentParser(description="Run JARVIS offline with synthetic academic data")
    parser.add_argument("--provider", choices=("mock", "lora"), default="mock")
    parser.add_argument("--base-model", default=None, help="Optional HF base model override for --provider lora")
    parser.add_argument("--adapter-dir", default=None, help="Optional LoRA adapter directory override")
    args = parser.parse_args()
    context = build_demo_context()

    if args.provider == "lora":
        print("[LIVE LOCAL MODEL] Running JARVIS with student-trained LoRA adapter.")
        provider = LocalLoRAProvider(
            base_model=args.base_model,
            adapter_dir=args.adapter_dir,
            use_adapter=True,
        )
        agent = AgentLoop(context, provider=provider)
        agent.run()
        return

    print("[SIMULATED] Running JARVIS with scripted MockLLMProvider (not model evaluation).")
    pending = [a for a in context.pending_assignments if a.submission_status != "submitted"][:5]
    task_lines = "\n".join(
        f"- [ ] {item.title} | {item.course_name} | {item.estimated_hours} hours | due {item.due_date}"
        for item in pending
    ) or "- [ ] Review course materials | General | 1 hour"
    conflicts = []
    for announcement in context.announcements:
        item = next((a for a in context.assignments if a.assignment_id == announcement.affects_assignment), None)
        if item and announcement.new_due_date and item.due_date != announcement.new_due_date:
            conflicts.append(f"Deadline conflict for {item.assignment_id}: verify {item.due_date} against {announcement.new_due_date}.")
    final = (
        f"Final Answer: Study plan for today, {date.today().isoformat()}.\n"
        f"**TODAY**\n{task_lines}\n"
        "**TOMORROW**\n- [ ] Review today's work and check announcements.\n"
        "**THIS WEEK**\n- [ ] Confirm upcoming deadlines before scheduling additional work.\n"
        + "\n".join(conflicts)
    )
    provider = MockLLMProvider([
        'Thought: Check current announcements before finalizing.\nAction: list_announcements\nAction Input: {}',
        final,
    ])
    agent = AgentLoop(context, provider=provider)
    agent.run()


if __name__ == "__main__":
    main()
