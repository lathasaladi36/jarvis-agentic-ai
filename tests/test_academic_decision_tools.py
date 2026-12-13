"""
Unit tests for JARVIS Academic Decision & Problem-Solving Tools
"""

import unittest
from jarvis.tools.academic_decision_tools import (
    schedule_study_blocks,
    request_deadline_extension,
    execute_approved_action,
    optimize_finals_knapsack,
    audit_assignment_completeness,
    audit_visa_sponsorship,
)


class TestAcademicDecisionTools(unittest.TestCase):

    # 1. Environmental Actuation: Calendar Write-Back
    def test_schedule_study_blocks(self):
        res = schedule_study_blocks(
            title="Operating Systems Simulation",
            target_date="2026-11-04",
            start_hour=14.0,
            duration_hours=2.5,
            course_code="CS303"
        )
        self.assertEqual(res["status"], "success")
        self.assertIn("CS303", res["title"])
        self.assertEqual(res["duration_hours"], 2.5)

    def test_schedule_study_blocks_collision_detection(self):
        from unittest.mock import patch
        mock_conflict = [{
            "id": "conf_123",
            "title": "🎯 Deep Work: Study Session: Operating Systems [CS303]",
            "start": "2026-11-13T14:00:00-06:00",
            "end": "2026-11-13T16:00:00-06:00",
        }]
        with patch("jarvis.adapters.gcal_adapter.gcal.is_available", return_value=True):
            with patch("jarvis.adapters.gcal_adapter.gcal.get_conflicts", return_value=mock_conflict):
                res = schedule_study_blocks(
                    title="Operating Systems Study Block",
                    target_date="2026-11-13",
                    start_hour=14.0,
                    duration_hours=2.0,
                    course_code="CS303"
                )
                self.assertEqual(res["status"], "conflict_prevented")
                self.assertIn("Duplicate booking was prevented", res["message"])
                self.assertEqual(res["conflicting_event"], mock_conflict[0]["title"])

    # 2. Human-in-the-Loop: Extension Request
    def test_request_deadline_extension_requires_approval(self):
        res = request_deadline_extension(
            course_code="CS304",
            assignment_title="Requirements Engineering Report",
            reason="severe flu and high fever",
            requested_due_date="2026-11-04",
            student_name="Alex Johnson",
        )
        self.assertEqual(res["status"], "awaiting_human_approval")
        self.assertTrue(res["requires_human_approval"])
        self.assertEqual(res["action_type"], "email_professor")
        self.assertIn("Requirements Engineering Report", res["subject"])
        self.assertIn("Dr. Liam Chen", res["draft_body"])

    # 3. Human-in-the-Loop Execution
    def test_execute_approved_action(self):
        res = execute_approved_action(
            action_id="ext_req_001",
            action_type="email_professor",
            recipient="instructor.demo@example.edu",
            subject="Extension Request",
            body="Dear Dr. Chen...",
        )
        self.assertIn(res["status"], {"executed", "simulation_executed"})
        self.assertEqual(res["recipient"], "instructor.demo@example.edu")

    # 4. Knapsack Optimization
    def test_optimize_finals_knapsack(self):
        res = optimize_finals_knapsack(
            available_hours=12.0,
            courses_to_optimize=["CS303", "CS304", "CS305"]
        )
        self.assertEqual(res["status"], "optimized")
        self.assertEqual(res["available_hours"], 12.0)
        self.assertEqual(len(res["allocations"]), 3)
        # Verify CS304 (Software Engineering: 45% capstone) gets top allocation
        self.assertEqual(res["allocations"][0]["course"], "CS304")
        self.assertTrue(res["allocations"][0]["allocated_hours"] > 4.0)

    # 5. Missing Info & Ambiguity Audit
    def test_audit_assignment_completeness_missing_dataset(self):
        prompt_with_missing_data = "Complete the Dijkstra shortest path simulation on the dataset in Appendix B."
        res = audit_assignment_completeness("CS302", "Shortest Path Lab", prompt_with_missing_data)
        self.assertFalse(res["is_complete"])
        self.assertTrue(res["requires_human_approval"])
        self.assertIn("Missing Dataset", res["detected_gaps"][0])

    def test_audit_assignment_completeness_valid(self):
        complete_prompt = "Submit your PDF report and code in a ZIP file based on the attached dataset at https://canvas.edu/data. Grading rubric: 50% correctness, 50% complexity."
        res = audit_assignment_completeness("CS301", "DFA Report", complete_prompt)
        self.assertTrue(res["is_complete"])
        self.assertEqual(res["issues_count"], 0)

    # 6. Visa Sponsorship Policy Grounding
    def test_audit_visa_sponsorship_disqualified(self):
        desc = "Senior Cloud Architect. Must be US Citizen. Active DoD Top Secret security clearance required."
        res = audit_visa_sponsorship("Cloud Architect", "GovTech", desc)
        self.assertEqual(res["status"], "not_eligible")

    def test_audit_visa_sponsorship_friendly(self):
        desc = "Software Engineer. We offer H1B sponsorship and welcome F-1 STEM OPT candidates."
        res = audit_visa_sponsorship("SWE", "TechCorp", desc)
        self.assertEqual(res["status"], "eligible")

    def test_audit_visa_sponsorship_ambiguous(self):
        desc = "Software Engineer - Full Stack. Requirements: Python, React, PostgreSQL. Competitive salary and benefits."
        res = audit_visa_sponsorship("SWE", "StartupXYZ", desc)
        self.assertEqual(res["status"], "ambiguous_policy")
        self.assertTrue(res["requires_human_approval"])
        self.assertIn("36 months", res["draft_inquiry"])
        self.assertIn("F-1 OPT", res["draft_inquiry"])


if __name__ == "__main__":
    unittest.main()
