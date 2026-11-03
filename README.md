# JARVIS — Hybrid Agentic AI Assistant
### A Python-Based Academic & Daily Task Management System

> **University Project** | Python · Gemini primary · ReAct Agent Loop · Google Calendar & Daily Digest
> **Authors**: Madhavi & Mohammad | **Repository**: [https://github.com/lathasaladi36/jarvis-agentic-ai](https://github.com/lathasaladi36/jarvis-agentic-ai)

---

## ⚡ Quick Start & Verification (For Grader / Reviewer)

### 1. View the Executed Demonstration Notebook
Open [`JARVIS_Academic_Demonstration.ipynb`](JARVIS_Academic_Demonstration.ipynb) directly on GitHub or in VS Code. All 19 cells are pre-executed with outputs demonstrating data models, tool dispatch, the 5 core academic behaviors, benchmark scorecards, advanced agent actuation scenarios, and the unified daily digest pipeline.

### 2. Launch the Interactive Web Chatbot (Streamlit UI)
```bash
streamlit run ui/app.py
```
*(Opens the browser-based chat interface at `http://localhost:8501` featuring live ReAct thought traces, one-click scenario triggers, and Human-in-the-Loop email approval cards).*

### 3. Run All Unit Tests (Offline, ~0.15s)
```bash
python3 -m unittest discover -s tests -v
```
*(All 44 unit tests pass independently without requiring credentials or network access).*

### 4. Run Academic Model Evaluation Benchmark (Baseline vs. JARVIS Agent)
```bash
python3 scripts/benchmark_academic_models.py --offline
```
*(Runs the 5 standardized academic scenarios and prints the side-by-side scorecard).*

---

## 📌 Overview

JARVIS is an agentic AI assistant that helps university students:
- 📚 Organise academic assignments and track deadlines
- 🎯 Prioritise tasks using an intelligent scoring system
- 📋 Generate structured daily to-do lists automatically
- 📧 Send summary emails and draft messages *(future)*
- 💼 Search for relevant job listings via Adzuna *(future)*

JARVIS is designed for Gemini as its primary LLM. Ollama with `llama3.2:3b` is an optional fallback and is disabled by default. The scripted mock provider supports offline development and tests without credentials.

---

## 🏗️ Architecture

```
JARVIS/
├── config.py                          # Central config (reads .env)
├── jarvis/
│   ├── auth/
│   │   ├── session_manager.py         # OAuth access-token refresh lifecycle
│   │   └── oauth_flow.py              # Google OAuth 2.0 flow (stub → future)
│   ├── data/
│   │   ├── schema.py                  # Pydantic models (Course, Assignment)
│   │   └── loader.py                  # Loads synthetic JSON data
│   ├── llm/
│   │   ├── client.py                  # Ollama SDK wrapper
│   │   ├── prompts.py                 # Baseline + structured agent prompts
│   │   └── comparator.py              # Prompt A vs Prompt B comparison
│   ├── tools/
│   │   ├── registry.py                # Tool dispatcher with JSON schema
│   │   ├── assignment_tools.py        # Filter/sort/query assignments
│   │   ├── deadline_tools.py          # Urgency scoring & deadline calc
│   │   ├── calendar_tools.py          # Google Calendar stub
│   │   └── search_tools.py            # Adzuna job search stub
│   ├── agent/
│   │   ├── loop.py                    # ReAct loop (Observe→Reason→Act→Verify)
│   │   ├── planner.py                 # Daily to-do list generator
│   │   └── verifier.py                # Stopping conditions & loop detection
│   ├── logging/
│   │   └── action_log.py              # Append-only JSONL action logger
│   └── adapters/
│       ├── gmail_adapter.py           # Gmail Send + Draft (base code)
│       ├── gcal_adapter.py            # Google Calendar (base code)
│       ├── gclassroom_adapter.py      # Google Classroom (OAuth, read-only)
│       ├── moodle_adapter.py          # Moodle Web Services (token, read-only)
│       ├── adzuna_adapter.py          # Adzuna Jobs (base code)
│       └── gemini_adapter.py          # Gemini API (base code)
├── data/
│   ├── generate_synthetic_data.py     # Generates academic dataset from LyTOC
│   └── synthetic/                     # Generated JSON data files
├── scripts/run_jarvis.py              # Offline synthetic-data demo
└── tests/test_phase5_agent.py         # Offline agent workflow tests
```

---

## ⚙️ Agent Workflow (ReAct Loop)

```
OBSERVE  → Load student context (assignments, deadlines, announcements)
REASON   → LLM decides which tool to call next
ACT      → Execute tool via registry; log to action_log.jsonl
OBSERVE  → Feed result back to LLM
 ↑___________|  (repeat, max 10 iterations)
VERIFY   → Check output completeness & stopping conditions
STOP     → Output final prioritised daily plan
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- Install the dependencies in `requirements.txt` for Gemini or the optional Ollama provider.

### Installation

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd JARVIS

# 2. Create a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Copy the environment template (provider defaults to Gemini; fallback is off)
cp .env.example .env
# Edit .env if needed (Ollama settings are pre-configured)
```

### Run JARVIS

```bash
# Run an offline ReAct demonstration using synthetic data and a mock provider
python scripts/run_jarvis.py

# Run tests without network access or provider credentials
python -m unittest discover -s tests -v

# Run the daily digest worker after OAuth and digest settings are configured
python scripts/run_daily_digest.py --daemon
```

### Generate Synthetic Data

```bash
python data/generate_synthetic_data.py
```

### Check Config Status

```bash
python config.py
```

---

## 🔐 Security

| What | How |
|---|---|
| Secrets | Stored in `.env` (gitignored — never committed) |
| OAuth tokens | Stored in permission-restricted `token.json` (gitignored — never committed) |
| Access token expiry | Access tokens are refreshed on demand using the OAuth refresh token |
| Gmail access | Read-only inbox access plus Gmail send/draft scopes; Classroom scopes remain read-only |
| Digest state | Only the last successful local send date and message ID are saved in an ignored state file |
| Git safety | `.gitignore` protects all credential files from day one |

---

## ✉️ Daily Digest

JARVIS can collect all Inbox mail from the previous 24 hours and Classroom coursework, create one summary, and send it to `GMAIL_SUMMARY_RECIPIENT`. The Gmail search is limited to the Inbox and the selected time window. Email contents are not written to the action log. When Gemini is configured, message and assignment text is sent to Gemini for summarization; without Gemini, JARVIS uses a local summary format.

Set the digest options in `.env` after configuring the chosen Gmail sign-in mode and recipient:

```env
DIGEST_ENABLED=true
DIGEST_TIME=08:00
DIGEST_TIMEZONE=America/Chicago
DIGEST_LOOKBACK_HOURS=24
DIGEST_MAX_EMAILS=100
```

With `GMAIL_AUTH_MODE=oauth`, authorize Gmail and Classroom with `python -m jarvis.auth.oauth_flow`. With `GMAIL_AUTH_MODE=imap_smtp`, configure `GMAIL_ADDRESS` and `GMAIL_IMAP_PASSWORD`; Google may require an app password, and a normal Gmail password may be rejected. IMAP/SMTP mode supports Inbox reading and digest sending only; draft management and Classroom still require OAuth. Then start the daily worker with `python scripts/run_daily_digest.py --daemon`. The worker uses the configured local time and retries a failed run every 15 minutes. Keep it running for scheduled delivery. To send one immediate digest, use `python scripts/run_daily_digest.py --once`; it still requires `DIGEST_ENABLED=true` and a configured Gmail sign-in mode.

OAuth consent includes Gmail read-only, Gmail send/compose, and Classroom read-only permissions. Access tokens expire; a stored refresh token lets JARVIS renew them without prompting each day. Revoked or invalid refresh tokens stop the run safely. In IMAP/SMTP mode Gmail credentials are used only for Gmail protocols; this does not grant Classroom access. Adzuna alert emails are included as ordinary Gmail messages; Adzuna API credentials are not required for this workflow.

To use a Moodle sandbox instead of Google Classroom, set `ACADEMIC_SOURCE=moodle`, `MOODLE_BASE_URL` to the site origin, and `MOODLE_TOKEN` to a read-only Moodle Web Services token. The Moodle site must enable REST web services and include `core_webservice_get_site_info`, `core_enrol_get_users_courses`, and `mod_assign_get_assignments` in the token's service. JARVIS only reads these APIs; it does not create accounts, courses, or assignments. The endpoint and token are local settings and are never committed.

---

## 🔌 Integrations

Adapters are preserved. Offline agent and digest tests use mocks and synthetic fixtures, so they need no account access. The live daily digest requires Google OAuth credentials and your approval; Adzuna API credentials are optional when JARVIS reads Adzuna alerts from Gmail.

| Service | Auth Type | Status |
|---|---|---|
| Gmail (Inbox read + send + draft) | OAuth 2.0 | Ready for local setup and authorization |
| Gmail (Inbox read + digest send) | IMAP/SMTP SSL | Optional; Google may require an app password; draft tools are not supported |
| Google Classroom | OAuth 2.0 | Read-only adapter retained; password-based IMAP/SMTP does not grant access |
| Moodle | Web Services token | Optional read-only adapter; the site administrator must enable REST access and required functions |
| Adzuna Jobs API | App ID + key | Optional; not used when reading Adzuna alert emails |
| Gemini API | API Key | Primary provider; local digest summary used when unavailable |
| Google Calendar | OAuth 2.0 | 🔮 Future phase |

---

## 🗄️ Dataset

Academic data is sourced from the
[Zecyel/LyTOC](https://huggingface.co/datasets/Zecyel/LyTOC) Hugging Face dataset
(*Lenguajes y Teoría de la Computación* — Languages & Theory of Computation).

LyTOC provides real university homework topics which are used to seed the
synthetic assignment generator, producing realistic course data with deadlines,
priorities, and submission statuses.

---

## 🧪 Testing

The Phase 5 test suite uses Python's built-in `unittest`, synthetic fixtures, and a mock provider. It does not contact external services.

---

## 📄 License

This project is developed for academic purposes.

---

*Built with 🤖 Gemini · optional Ollama · Python · ReAct Agent Pattern*
