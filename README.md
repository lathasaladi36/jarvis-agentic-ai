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

### 3. Run All Unit Tests (Offline, Zero Credentials)
```bash
python3 -m unittest discover -s tests -v
```
*(Runs all unit tests including LoRA data-split leakage checks, scoring logic, ReAct agent loop, daily digest, and OAuth refresh tests without requiring credentials or network access).*

### 4. Student-Trained LoRA Pipeline & Real Evaluation
```bash
# 1. Generate strictly disjoint train (300) / val (50) / test (60) ReAct splits
python3 training/generate_training_data.py

# 2. Fine-tune Qwen/Qwen2.5-1.5B-Instruct with PEFT LoRA (run locally or via JARVIS_LoRA_Training_Colab.ipynb on free Colab T4)
python3 training/train_lora.py --base-model Qwen/Qwen2.5-1.5B-Instruct --epochs 3

# 3. Compare unmodified Pretrained Base Model vs. Student-Trained LoRA Adapter on test.jsonl
python3 training/evaluate_models.py --base-model Qwen/Qwen2.5-1.5B-Instruct --adapter-dir models/jarvis_lora_adapter
```

#### Verified Real Colab T4 Results (`Qwen/Qwen2.5-1.5B-Instruct`, `r=16, alpha=32`, `0.2815%` trainable params, `333.97s`)
- **Validation Loss Convergence ([`logs/training_metrics.json`](logs/training_metrics.json)):** `1.6910` (Epoch 0) → `0.5527` (Epoch 1) → `0.1460` (Epoch 2) → **`0.1065`** (Epoch 3)
- **Held-Out 60-Case Comparison ([`logs/real_model_comparison.json`](logs/real_model_comparison.json), `is_simulated: false`):**

| Model (60 Unseen Test Cases) | Format Validity | Tool / Action Accuracy | Task Grounding | Composite Score |
| :--- | :---: | :---: | :---: | :---: |
| **Pretrained Base (`Qwen2.5-1.5B-Instruct`)** | `11.67%` | `56.67%` | `36.67%` | `43.02 / 100` |
| **Student-Trained JARVIS LoRA (`models/jarvis_lora_adapter`)** | **`100.0%`** | **`95.00%`** | **`86.67%`** | **`95.28 / 100`** |

- **Saved Evidence:** [`models/jarvis_lora_adapter/`](models/jarvis_lora_adapter), [`logs/training_loss_curve.png`](logs/training_loss_curve.png), [`logs/pretrained_vs_lora_comparison.png`](logs/pretrained_vs_lora_comparison.png), [`logs/real_model_predictions.jsonl`](logs/real_model_predictions.jsonl), [`logs/session_20261212_221557.jsonl`](logs/session_20261212_221557.jsonl), and [`JARVIS_LoRA_Training_Colab_Results.pdf`](JARVIS_LoRA_Training_Colab_Results.pdf).

### 5. [SIMULATED] Offline Workflow Smoke Test
```bash
python3 scripts/benchmark_academic_models.py --offline
```
*(Runs scripted `MockLLMProvider` fixtures strictly to verify tool/verifier wiring — NOT an empirical model evaluation).*

---

## 📌 Overview

JARVIS is an agentic AI assistant that helps university students:
- 📚 Organise academic assignments and track deadlines
- 🎯 Prioritise tasks using an intelligent scoring system
- 📋 Generate structured daily to-do lists automatically
- 📧 Send daily priority summary emails via SMTP / Gmail with Human-in-the-Loop approval
- 💼 Ingest and audit Adzuna career job alerts for international student visa compliance (F-1 OPT & H-1B)
- 🗓️ Schedule focus sessions directly onto Google Calendar via API actuation

JARVIS is designed for Gemini as its primary LLM. Ollama with `llama3.2:3b` is an optional fallback and is disabled by default. The scripted mock provider supports offline development and tests without credentials.

---

## 🏗️ Architecture

```
JARVIS/
├── config.py                          # Central config (reads .env)
├── jarvis/
│   ├── auth/
│   │   ├── session_manager.py         # OAuth access-token refresh lifecycle
│   │   └── oauth_flow.py              # Google OAuth 2.0 flow & authentication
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

## 🔐 Security & Credential Management

| Security Control | Implementation Mechanism |
|---|---|
| **Environment Secrets** | Local environment configuration (`.env` template provided via `.env.example`) |
| **OAuth 2.0 Credentials** | Managed locally via `token.json` under restricted filesystem permissions |
| **Token Refresh Lifecycle** | Automated on-demand token renewal using OAuth 2.0 refresh flow |
| **Least-Privilege Scopes** | Read-only Google Classroom and Gmail query access; explicit authorization for dispatches |
| **Source Control Protection** | Full repository `.gitignore` isolating local configurations, state files, and credentials |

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

---

## 🔌 Integrations & Credential Requirements

Adapters, tests, LoRA training, and synthetic workflows run **without any API keys or user credentials**. Only live external integrations require populating `.env` from `.env.example`:

| Service | Credential Variables in `.env` | Required for Offline/Training? | Mode Label |
|---|---|---|---|
| **Synthetic Data & Unit Tests** | None | Core default | `[Simulated / Offline]` |
| **Student-Trained LoRA (`Qwen2.5`)** | None (open-weights Hugging Face model) | Core training & evaluation | `[Live Local / Colab Inference]` |
| **Ollama Local LLM (Optional)** | `OLLAMA_BASE_URL`, `OLLAMA_MODEL` | Optional local fallback | `[Live Local]` |
| **Gemini API** | `GEMINI_API_KEY`, `GEMINI_MODEL` | Optional live cloud LLM | `[Live API]` |
| **Gmail & Daily Digest** | `GMAIL_CLIENT_ID`, `GMAIL_CLIENT_SECRET` (OAuth) or `GMAIL_ADDRESS`, `GMAIL_IMAP_PASSWORD` (IMAP/SMTP) | Optional live email | `[Live API]` |
| **Google Calendar** | `token.json` via `python -m jarvis.auth.oauth_flow` | Optional live calendar sync; falls back to simulated block booking | `[Live API]` / `[Simulated Fallback]` |
| **Google Classroom** | `GCLASSROOM_CLIENT_ID`, `GCLASSROOM_CLIENT_SECRET` | Optional live course ingestion | `[Live API]` |
| **Adzuna Jobs API** | `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | Optional live search; reads synthetic or Gmail alerts otherwise | `[Live API]` / `[Simulated Fallback]` |

---

## 🧪 Simulated vs. Live Workflow Distinction

- **`[Simulated]`**: `scripts/run_jarvis.py --provider mock`, `scripts/benchmark_academic_models.py --offline`, `tests/`, and `ui/app.py` calendar/email actions when `token.json` / `.env` are not configured.
- **`[Live]`**: `training/train_lora.py`, `training/evaluate_models.py`, `scripts/run_jarvis.py --provider lora` (real open-weights inference), and Gmail/Calendar/Gemini workflows when valid credentials are supplied in `.env`.

---

## 👥 Team Contributions

| Contributor | Modules & Functions | Tests & Experiments |
|---|---|---|
| **Madhavi** | `config.py`, `.env.example`, `jarvis/auth/` (`oauth_flow.py`, `session_manager.py`), `jarvis/llm/` (`client.py` incl. `LocalLoRAProvider`, `prompts.py`, `comparator.py`), `jarvis/tools/registry.py`, `assignment_tools.py`, `deadline_tools.py`, `jarvis/agent/loop.py`, `planner.py`, `verifier.py`, `academic_verifier.py`, `jarvis/logging/action_log.py`, `training/` (`generate_training_data.py`, `train_lora.py`, `evaluate_models.py`), `JARVIS_LoRA_Training_Colab.ipynb` | `tests/test_phase5_agent.py`, `tests/test_google_oauth_refresh.py`, `tests/test_training_pipeline.py`, LoRA fine-tuning & Pretrained-vs-LoRA evaluation pipeline, credential anonymization & resubmission cleanup |
| **Mohammad** *(to be confirmed when reachable)* | `jarvis/agent/conversational_agent.py`, `jarvis/tools/academic_decision_tools.py`, `jarvis/digest/` (`service.py`, `scheduler.py`), `jarvis/adapters/`, `scripts/run_daily_digest.py`, `scripts/sync_assignments_to_calendar.py`, `ui/app.py` | `tests/test_daily_digest.py`, `tests/test_academic_decision_tools.py`, `tests/test_conversational_agent.py`, `tests/test_moodle_adapter.py`, Streamlit UI & calendar actuation demos |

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
