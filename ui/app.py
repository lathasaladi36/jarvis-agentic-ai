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
        st.session_state.next_prompt = "JARVIS, schedule a 2.5-hour deep work study block for Operating Systems (CS303) on my Google Calendar for tomorrow."
        st.rerun()

    if st.button("🩺 2. Medical Emergency & Extension", use_container_width=True):
        st.session_state.next_prompt = "JARVIS, I woke up with a high fever and migraine today. Please draft an extension request for tonight's CS304 report."
        st.rerun()

    if st.button("📊 3. Smart Study Time Allocator", use_container_width=True):
        st.session_state.next_prompt = "JARVIS, I only have 12 hours of total study time before Friday. Optimize my study plan based on syllabus weights to protect my GPA."
        st.rerun()

    if st.button("🔍 4. Missing Dataset & Ambiguity Audit", use_container_width=True):
        st.session_state.next_prompt = "JARVIS, audit my CS302 assignment description for missing datasets and broken dependencies."
        st.rerun()

    if st.button("🛂 5. F-1 OPT / H-1B Visa Policy Audit", use_container_width=True):
        st.session_state.next_prompt = "JARVIS, audit my latest Adzuna job alert for international student F-1 OPT and H-1B visa policy."
        st.rerun()

    if st.button("📬 6. Daily Digest & Morning Briefing", use_container_width=True):
        st.session_state.next_prompt = "JARVIS, send me my daily digest email briefing with today's schedule and deliverables."
        st.rerun()

    if st.button("📢 7. Latest Course Announcements", use_container_width=True):
        st.session_state.next_prompt = "JARVIS, what are the latest announcements from my professors across enrolled courses?"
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

# Render Chat History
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
user_query = st.session_state.pop("next_prompt", None) or st.chat_input("Ask JARVIS anything about your schedule, deadlines, or emergencies...")

if user_query:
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
