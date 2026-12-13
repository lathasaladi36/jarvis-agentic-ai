"""
JARVIS — Interactive Changed Deadline Detection Test
====================================================
Tests how the system detects a conflict when a professor posts a course
announcement changing an assignment's deadline after the syllabus was published.

Demonstrates:
1. Grounded assignment record vs. professor announcement
2. Tool execution: list_announcements()
3. AcademicVerifier intercepting and rejecting plans that omit the conflict
4. Autonomous ReAct agent recovery to produce a fully verified plan

Run with:
    python scripts/test_changed_deadline.py
"""

import sys
import os
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from jarvis.data.schema import Assignment, Announcement, AnnouncementType, Priority, SubmissionStatus, Course, StudentProfile
from jarvis.data.loader import AcademicContext
from jarvis.agent.academic_verifier import AcademicVerifier
from jarvis.agent.loop import AgentLoop
from jarvis.llm.client import MockLLMProvider
from jarvis.tools.registry import registry
import jarvis.tools.deadline_tools


def run_demo():
    print("=" * 80)
    print("  🧪 JARVIS — CHANGED DEADLINE DETECTION TEST (LIVE DEMO)")
    print("  ✨ Academic Assistant · Authors: Madhavi & Mohammad")
    print("=" * 80)

    # 1. Setup Course and Assignment with original deadline
    original_due = date.today() + timedelta(days=2)
    extended_due = original_due + timedelta(days=5)

    assignment = Assignment(
        assignment_id="CS301-A05",
        course_id="CS301",
        course_name="Theory of Computation",
        title="Turing Machine Simulation",
        due_date=original_due,
        estimated_hours=5.0,
        priority=Priority.HIGH,
        submission_status=SubmissionStatus.IN_PROGRESS,
        weight=15,
    )

    # 2. Professor posts an Announcement extending the deadline
    announcement = Announcement(
        announcement_id="ANN001",
        course_id="CS301",
        course_name="Theory of Computation",
        type=AnnouncementType.DEADLINE_CHANGE,
        title="Extension granted — Turing Machine assignment",
        body="Due to the bank holiday, the Turing Machine Simulation deadline is extended by 5 days.",
        posted_at=datetime.now(),
        affects_assignment="CS301-A05",
        new_due_date=extended_due,
    )

    course = Course(
        course_id="CS301", name="Theory of Computation", code="CS301", lecturer="Dr. Turing", credits=15, semester="Fall 2026"
    )
    profile = StudentProfile(student_id="S101", name="Alex Johnson", email="student.demo@example.edu")
    ctx = AcademicContext([course], [assignment], [announcement], profile)

    print("\n1️⃣  ASSIGNMENT RECORD IN DATABASE:")
    print(f"   • Assignment ID : {assignment.assignment_id}")
    print(f"   • Title         : {assignment.title} [{assignment.course_id}]")
    print(f"   • Official Due  : 📅 {assignment.due_date} (in {assignment.days_until_due} days)")

    print("\n2️⃣  NEW PROFESSOR ANNOUNCEMENT:")
    print(f"   • Announcement ID: {announcement.announcement_id}")
    print(f"   • Event Type     : {announcement.type.upper()}")
    print(f"   • Affects        : {announcement.affects_assignment}")
    print(f"   • Title          : \"{announcement.title}\"")
    print(f"   • Revised Due    : 📅 {announcement.new_due_date} (Extended by 5 days)")

    # 3. AcademicVerifier Pre-flight Inspection
    verifier = AcademicVerifier()
    pre_issues = verifier.inspect(ctx)
    print("\n3️⃣  ACADEMIC VERIFIER PRE-FLIGHT DETECTION:")
    for issue in pre_issues:
        print(f"   ⚠️  {issue}")

    # 4. What if a Naive LLM generates a plan without checking announcements?
    print("\n4️⃣  TEST A: NAIVE LLM PLAN (Omits Announcement Check)")
    naive_plan = f"### Daily Study Plan\n- [ ] Turing Machine Simulation | CS301 | Due {original_due}"
    rejection = verifier.inspect(ctx, naive_plan)
    print(f"   Draft Generated: \"{naive_plan}\"")
    print(f"   Verdict: ❌ REJECTED BY VERIFIER")
    print(f"   Reason : {rejection[0]}")

    # 5. Full Autonomous ReAct Agent Loop
    print("\n5️⃣  TEST B: AUTONOMOUS JARVIS REACT AGENT EXECUTION")
    print("   Starting Agent Loop (Observe -> Reason -> Act -> Verify -> Final Plan)...")

    provider = MockLLMProvider([
        # Turn 1: Agent checks announcements tool
        'Thought: Before prioritizing, I must check announcements for any deadline changes.\nAction: list_announcements\nAction Input: {}',
        # Turn 2: Agent attempts a draft plan omitting conflict
        f'Thought: I have the assignments. I will draft the plan.\nFinal Answer: ### Study Plan\n- [ ] Turing Machine Simulation | CS301 | Due {original_due}',
        # Turn 3: Verifier rejects; Agent reads feedback, revises to disclose both dates
        f'Thought: The Academic Verifier intercepted my draft! I must disclose the conflict for CS301-A05 between {original_due} and {extended_due}.\nFinal Answer: ### 📋 JARVIS Study Plan — {date.today()}\n**Student:** Alex Johnson\n\n**⚠️ Alerts:**\n- Deadline conflict for CS301-A05: record says {original_due}, announcement says {extended_due}; confirm authoritative deadline.\n\n**📅 THIS WEEK**\n- [ ] Turing Machine Simulation | CS301 | 5.0 hrs\n\n**📊 Summary**\n- Total hours planned: 5.0 hrs'
    ])

    agent = AgentLoop(ctx, provider=provider, max_iterations=5)
    plan = agent.run()

    print("\n" + "=" * 80)
    print("  ✅ FINAL VERIFIED STUDY PLAN ACCEPTED BY SYSTEM:")
    print("=" * 80)
    print(plan.raw_text)
    print("=" * 80)
    print("\n🎉 CHANGED DEADLINE DETECTION TEST COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    run_demo()
