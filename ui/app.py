"""
JARVIS — Academic Executive Assistant Web Chatbot
=================================================
Interactive Streamlit interface demonstrating the 5 core Agentic AI capabilities:
    1. Autonomous Schedule Synthesis & Live Google Calendar Write-Back
    2. Academic Emergency & Human-in-the-Loop Extension Negotiation
    3. Bounded Knapsack Optimization under Severe Time Scarcity
    4. Information Completeness & Ambiguity Audit for Course Prompts
    5. F-1 OPT / STEM OPT / H-1B Visa Grounding & Recruiter Inquiries
"""

import json
import os
import sys
import importlib
from pathlib import Path
from datetime import datetime

# Set up project root
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
import jarvis.adapters.gcal_adapter
importlib.reload(jarvis.adapters.gcal_adapter)
import jarvis.tools.academic_decision_tools
importlib.reload(jarvis.tools.academic_decision_tools)
import jarvis.agent.conversational_agent
importlib.reload(jarvis.agent.conversational_agent)
from jarvis.agent.conversational_agent import ConversationalAgent
from jarvis.adapters.gcal_adapter import gcal
from jarvis.adapters.gmail_adapter import gmail
from config import config

# Page configuration
st.set_page_config(
    page_title="JARVIS — Academic Executive Co-Pilot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: #0f172a;
        margin-bottom: 0px;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #475569;
        margin-bottom: 24px;
    }
    .badge-react {
        background-color: #0ea5e9;
        color: white;
        padding: 4px 8px;
        border-radius: 4px;
        font-weight: 700;
        font-size: 0.75rem;
    }
    .hitl-card {
        background-color: #fffbeb;
        border: 2px solid #f59e0b;
        border-left: 6px solid #d97706;
        border-radius: 8px;
        padding: 16px;
        margin-top: 12px;
        margin-bottom: 12px;
    }
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ #
#  Scenario Metadata & Themes
# ------------------------------------------------------------------ #

SCENARIOS = {
    "schedule": {
        "icon": "🎯",
        "title": "Autonomous Study Block Scheduler",
        "desc": "Chart is empty — no events have been booked. Enter your course, duration, and time below to reserve focus time on Google Calendar.",
        "example": "Schedule 2 hours for CS303 tomorrow at 2 PM",
        "demo_prompt": "JARVIS, schedule a 2.5-hour deep work study block for Operating Systems (CS303) on my Google Calendar for tomorrow.",
        "bg_gradient": "linear-gradient(135deg, #eff6ff 0%, #f5f3ff 100%)",
        "border": "#bfdbfe",
        "title_color": "#1e3a8a",
        "badge_border": "#93c5fd",
        "badge_color": "#1d4ed8",
    },
    "emergency": {
        "icon": "🩺",
        "title": "Medical Emergency & Extension Policy Assistant",
        "desc": "Ready to assist — describe your medical situation or course deadline below. JARVIS will verify course policies and prepare a formal extension request for your review.",
        "example": "I woke up with a high fever and migraine. Draft an extension request for tonight's CS304 report.",
        "demo_prompt": "JARVIS, I woke up with a high fever and migraine today. Please draft an extension request for tonight's CS304 report.",
        "bg_gradient": "linear-gradient(135deg, #fffbeb 0%, #fef2f2 100%)",
        "border": "#fde68a",
        "title_color": "#92400e",
        "badge_border": "#fcd34d",
        "badge_color": "#b45309",
    },
    "knapsack": {
        "icon": "📊",
        "title": "Finals Crunch & GPA Study Optimizer",
        "desc": "Optimizer ready — enter your total study hours available before exams. JARVIS solves the bounded knapsack optimization to prioritize your highest-yield courses.",
        "example": "I only have 12 hours of study time before Friday. Optimize my study plan based on syllabus weights.",
        "demo_prompt": "JARVIS, I only have 12 hours of total study time before Friday. Optimize my study plan based on syllabus weights to protect my GPA.",
        "bg_gradient": "linear-gradient(135deg, #f0fdf4 0%, #ecfdf5 100%)",
        "border": "#a7f3d0",
        "title_color": "#065f46",
        "badge_border": "#6ee7b7",
        "badge_color": "#047857",
    },
    "audit": {
        "icon": "🔍",
        "title": "Assignment Completeness & Rubric Audit",
        "desc": "Audit engine ready — paste your assignment description below. JARVIS inspects for missing starter code, broken dataset links, and undisclosed rubrics.",
        "example": "Audit my CS302 assignment description for missing datasets and broken dependencies.",
        "demo_prompt": "JARVIS, audit my CS302 assignment description for missing datasets and broken dependencies.",
        "bg_gradient": "linear-gradient(135deg, #eef2ff 0%, #f0f9ff 100%)",
        "border": "#c7d2fe",
        "title_color": "#3730a3",
        "badge_border": "#a5b4fc",
        "badge_color": "#4338ca",
    },
    "visa": {
        "icon": "🛂",
        "title": "International Student Visa & Work Authorization",
        "desc": "Policy engine ready — paste a job description or company name below. JARVIS evaluates F-1 STEM OPT eligibility, CPT, and H-1B visa sponsorship policies.",
        "example": "Audit my latest Adzuna job alert for international student F-1 OPT and H-1B visa policy.",
        "demo_prompt": "JARVIS, audit my latest Adzuna job alert for international student F-1 OPT and H-1B visa policy.",
        "bg_gradient": "linear-gradient(135deg, #faf5ff 0%, #fdf4ff 100%)",
        "border": "#e9d5ff",
        "title_color": "#6b21a8",
        "badge_border": "#d8b4fe",
        "badge_color": "#7e22ce",
    },
    "digest": {
        "icon": "📬",
        "title": "Daily Digest & Executive Academic Briefing",
        "desc": "Briefing system ready — request your personalized digest briefing synthesized from live calendar events, canvas deadlines, and priority alerts.",
        "example": "Send me my daily digest email briefing with today's schedule and deliverables.",
        "demo_prompt": "JARVIS, send me my daily digest email briefing with today's schedule and deliverables.",
        "bg_gradient": "linear-gradient(135deg, #ecfeff 0%, #eff6ff 100%)",
        "border": "#a5f3fc",
        "title_color": "#155e75",
        "badge_border": "#67e8f9",
        "badge_color": "#0e7490",
    },
    "announcements": {
        "icon": "📢",
        "title": "Professor & Course Announcement Stream",
        "desc": "Announcement stream ready — review recent notifications, syllabus changes, and emergency classroom alerts across all enrolled courses.",
        "example": "What are the latest announcements from my professors across enrolled courses?",
        "demo_prompt": "JARVIS, what are the latest announcements from my professors across enrolled courses?",
        "bg_gradient": "linear-gradient(135deg, #fff7ed 0%, #fffbeb 100%)",
        "border": "#fed7aa",
        "title_color": "#9a3412",
        "badge_border": "#fdba74",
        "badge_color": "#c2410c",
    },
}

# Initialize / Refresh Agent with latest code
pending = st.session_state.agent.pending_actions if "agent" in st.session_state and hasattr(st.session_state.agent, "pending_actions") else {}
history = st.session_state.agent.history if "agent" in st.session_state and hasattr(st.session_state.agent, "history") else []

agent = ConversationalAgent()
agent.pending_actions = pending
agent.history = history
st.session_state.agent = agent

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "👋 **Hello! I am JARVIS**, your Academic Co-Pilot.\n\n"
                "I help you schedule study sessions on your Google Calendar, request deadline extensions when emergencies happen, "
                "prioritize your study hours before exams, and check job postings for visa sponsorship.\n\n"
                "**Try one of the quick scenario buttons in the sidebar or ask me anything below!**"
            ),
            "react_steps": [],
            "pending_action": None,
        }
    ]


# ------------------------------------------------------------------ #
#  Sidebar: System Telemetry & Quick Scenario Demos
# ------------------------------------------------------------------ #

with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/artificial-intelligence.png", width=64)
    st.markdown("### 🤖 JARVIS Status")
    st.caption("Personal Academic Co-Pilot")

    # Live Integration Badges
    gcal_ready = gcal and hasattr(gcal, "is_available") and gcal.is_available()
    gmail_ready = config.is_gmail_configured

    st.markdown("---")
    st.markdown("**Connected Accounts & Services:**")
    st.markdown(f"{'🟢' if gcal_ready else '🟡'} **Google Calendar:** {'Connected (Live Sync)' if gcal_ready else 'Simulated Mode'}")
    st.markdown(f"{'🟢' if gmail_ready else '🟡'} **Gmail:** {'Connected (' + config.GMAIL_SUMMARY_RECIPIENT + ')' if gmail_ready else 'Not Connected'}")
    st.markdown(f"🗓️ **Timezone:** `{config.DIGEST_TIMEZONE}`")
    st.markdown(f"📚 **Enrolled:** 5 Courses (CS301 – CS305)")

    st.markdown("---")
    st.markdown("### 🚀 One-Click Scenario Demos")
    st.caption("Click to trigger the core course scenarios:")

    if st.button("🎯 1. Auto-Schedule Study Block", use_container_width=True):
        st.session_state.messages = []
        st.session_state.agent = ConversationalAgent()
        st.session_state.active_scenario = "schedule"
        st.rerun()

    if st.button("🩺 2. Medical Emergency & Extension", use_container_width=True):
        st.session_state.messages = []
        st.session_state.agent = ConversationalAgent()
        st.session_state.active_scenario = "emergency"
        st.rerun()

    if st.button("📊 3. Smart Study Time Allocator", use_container_width=True):
        st.session_state.messages = []
        st.session_state.agent = ConversationalAgent()
        st.session_state.active_scenario = "knapsack"
        st.rerun()

    if st.button("🔍 4. Missing Dataset & Ambiguity Audit", use_container_width=True):
        st.session_state.messages = []
        st.session_state.agent = ConversationalAgent()
        st.session_state.active_scenario = "audit"
        st.rerun()

    if st.button("🛂 5. F-1 OPT / H-1B Visa Policy Audit", use_container_width=True):
        st.session_state.messages = []
        st.session_state.agent = ConversationalAgent()
        st.session_state.active_scenario = "visa"
        st.rerun()

    if st.button("📬 6. Daily Digest & Morning Briefing", use_container_width=True):
        st.session_state.messages = []
        st.session_state.agent = ConversationalAgent()
        st.session_state.active_scenario = "digest"
        st.rerun()

    if st.button("📢 7. Latest Course Announcements", use_container_width=True):
        st.session_state.messages = []
        st.session_state.agent = ConversationalAgent()
        st.session_state.active_scenario = "announcements"
        st.rerun()

    st.markdown("---")
    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.agent = ConversationalAgent()
        st.rerun()


# ------------------------------------------------------------------ #
#  Main Chat Interface
# ------------------------------------------------------------------ #

col_h1, col_h2 = st.columns([5, 1])
with col_h1:
    st.markdown('<div class="main-title">🤖 JARVIS Academic Co-Pilot</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Your personal AI partner for smarter scheduling, exam prep, and stress-free academics.</div>', unsafe_allow_html=True)
with col_h2:
    if st.button("🔄 New Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.agent = ConversationalAgent()
        st.rerun()

# Render Chat History or Empty State Chart
if not st.session_state.messages:
    scenario_key = st.session_state.get("active_scenario")
    if scenario_key and scenario_key in SCENARIOS:
        s = SCENARIOS[scenario_key]
        st.markdown(f"""
        <div style="background: {s['bg_gradient']}; border: 1.5px solid {s['border']}; border-radius: 14px; padding: 26px 22px; text-align: center; margin: 18px 0; box-shadow: 0 4px 14px rgba(0, 0, 0, 0.04);">
            <div style="font-size: 38px; margin-bottom: 8px;">{s['icon']}</div>
            <h3 style="color: {s['title_color']}; margin: 0 0 8px 0; font-weight: 700; font-size: 1.3rem; letter-spacing: -0.01em;">{s['title']}</h3>
            <p style="color: #334155; font-size: 14.5px; max-width: 580px; margin: 0 auto 16px auto; line-height: 1.5;">
                {s['desc']}
            </p>
            <div style="display: inline-block; background: #ffffff; padding: 8px 18px; border-radius: 8px; border: 1.5px solid {s['badge_border']}; font-family: monospace; color: {s['badge_color']}; font-weight: 600; font-size: 13px; box-shadow: 0 2px 6px rgba(0, 0, 0, 0.04);">
                💡 Example: "{s['example']}"
            </div>
        </div>
        """, unsafe_allow_html=True)

        col_s1, col_s2, col_s3 = st.columns([1, 2, 1])
        with col_s2:
            if st.button(f"💬 Send Sample Question to JARVIS", key=f"btn_{scenario_key}", use_container_width=True):
                st.session_state.next_prompt = s["demo_prompt"]
                st.rerun()
    else:
        st.info("💬 Chat is empty. Select a scenario from the sidebar or ask JARVIS anything below.")

for idx, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        # Display Interactive Human-in-the-Loop Approval Card
        pending = msg.get("pending_action")
        if pending and pending.get("action_id") in st.session_state.agent.pending_actions:
            action_id = pending["action_id"]
            st.markdown('<div class="hitl-card">', unsafe_allow_html=True)
            st.markdown("#### 🛡️ Human-in-the-Loop Authorization Required")
            st.caption("Because dispatching emails to professors or recruiters is an irreversible sensitive action, student authorization is required.")

            st.write(f"**Target Recipient:** `{pending['recipient']}`")
            st.write(f"**Subject:** `{pending['subject']}`")

            col1, col2 = st.columns([1, 4])
            with col1:
                if st.button("✅ Approve & Send", key=f"app_{action_id}"):
                    exec_res = st.session_state.agent.approve_action(action_id)
                    st.success(exec_res.get("confirmation", "Action executed."))
                    st.rerun()
            with col2:
                if st.button("❌ Reject / Cancel", key=f"rej_{action_id}"):
                    if action_id in st.session_state.agent.pending_actions:
                        del st.session_state.agent.pending_actions[action_id]
                    st.warning("Action cancelled by student.")
                    st.rerun()

            st.markdown('</div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ #
#  Handle User Input & Execution
# ------------------------------------------------------------------ #

# Check if prompt was triggered via sidebar button
scenario_obj = SCENARIOS.get(st.session_state.get("active_scenario", ""))
placeholder_text = (
    f"Type your request (e.g. \"{scenario_obj['example']}\")..."
    if scenario_obj
    else "Ask JARVIS anything about your schedule, deadlines, or emergencies..."
)
user_query = st.session_state.pop("next_prompt", None) or st.chat_input(placeholder_text)

if user_query:
    st.session_state.active_scenario = None
    # Display user message
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    # Process message through ReAct agent
    with st.spinner("🤖 JARVIS is reasoning and evaluating constraints..."):
        result = st.session_state.agent.chat(user_query)

    # Append assistant response
    st.session_state.messages.append({
        "role": "assistant",
        "content": result["response"],
        "react_steps": result.get("react_steps", []),
        "pending_action": result.get("pending_action"),
    })

    # Rerun to render updated state cleanly
    st.rerun()
