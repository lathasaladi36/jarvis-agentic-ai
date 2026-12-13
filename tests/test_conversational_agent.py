"""
Unit tests for JARVIS Conversational ReAct Agent
"""

import unittest
from jarvis.agent.conversational_agent import ConversationalAgent


class TestConversationalAgent(unittest.TestCase):

    def setUp(self):
        self.agent = ConversationalAgent()

    def test_scenario_1_schedule_study_blocks(self):
        query = "JARVIS, schedule a 2.5-hour study block for CS303 on my Google Calendar for tomorrow."
        res = self.agent.chat(query)
        self.assertIn("scheduled your study session", res["response"])
        self.assertEqual(len(res["react_steps"]), 1)
        self.assertEqual(res["react_steps"][0]["action"], "schedule_study_blocks")

    def test_scenario_1_collision_prevention(self):
        from unittest.mock import patch
        mock_conflict = [{
            "id": "conf_123",
            "title": "🎯 Deep Work: Study Session: Operating Systems [CS303]",
            "start": "2026-11-13T14:00:00-06:00",
            "end": "2026-11-13T16:00:00-06:00",
        }]
        with patch("jarvis.adapters.gcal_adapter.gcal.is_available", return_value=True):
            with patch("jarvis.adapters.gcal_adapter.gcal.get_conflicts", return_value=mock_conflict):
                query = "JARVIS, schedule a 2.0-hour study block for CS303 on my Google Calendar for tomorrow at 2pm."
                res = self.agent.chat(query)
                self.assertIn("Scheduling Conflict Detected", res["response"])
                self.assertIn("no duplicate was added", res["response"])

    def test_scenario_2_medical_emergency_hitl(self):
        query = "JARVIS, I woke up with a high fever and migraine. Draft an extension request for tonight's CS304 report."
        res = self.agent.chat(query)
        self.assertIn("Emergency Extension Request Prepared", res["response"])
        self.assertIsNotNone(res["pending_action"])
        self.assertEqual(res["pending_action"]["action_type"], "email_professor")
        # Test approval execution
        action_id = res["pending_action"]["action_id"]
        approval_res = self.agent.approve_action(action_id)
        self.assertIn(approval_res["status"], {"executed", "simulation_executed"})

    def test_scenario_3_finals_crunch_knapsack(self):
        query = "JARVIS, finals crunch mode: I only have 12 hours of total study time before Friday. Optimize my study plan based on syllabus weights."
        res = self.agent.chat(query)
        self.assertIn("Smart Study Allocation", res["response"])
        self.assertEqual(res["react_steps"][0]["action"], "optimize_finals_knapsack")
        self.assertIn("CS304", res["response"])

    def test_scenario_4_missing_dataset_audit(self):
        query = "JARVIS, audit my CS302 assignment description for missing datasets and broken dependencies."
        res = self.agent.chat(query)
        self.assertIn("Assignment Completeness Audit", res["response"])
        self.assertEqual(res["react_steps"][0]["action"], "audit_assignment_completeness")

    def test_scenario_5_visa_sponsorship_audit(self):
        query = "JARVIS, analyze this software engineering job posting for international student F-1 OPT and H-1B visa policy."
        res = self.agent.chat(query)
        self.assertIn("Work Authorization Analysis", res["response"])
        self.assertEqual(res["react_steps"][0]["action"], "audit_visa_sponsorship")
        self.assertIn("STEM OPT", res["response"])

    def test_scenario_5_audit_genesis10_adzuna_alert(self):
        query = "JARVIS, audit my Genesis10 for international student F-1 OPT and H-1B visa policy."
        res = self.agent.chat(query)
        self.assertIn("Work Authorization Analysis", res["response"])
        self.assertIn("Genesis10", res["response"])
        self.assertIn("Full Stack Java Developer", res["response"])
        self.assertEqual(res["react_steps"][0]["action"], "audit_visa_sponsorship")
        self.assertEqual(res["react_steps"][0]["action_args"]["employer"], "Genesis10")

    def test_scenario_5_audit_company_not_in_alerts(self):
        query = "JARVIS, audit my NonExistentCompanyXYZ for international student F-1 OPT and H-1B visa policy."
        res = self.agent.chat(query)
        self.assertIn("Not Found", res["response"])
        self.assertIn("NonExistentCompanyXYZ", res["response"])
        self.assertIn("Active Employers & Roles Found in Your Adzuna Alerts:", res["response"])


if __name__ == "__main__":
    unittest.main()
