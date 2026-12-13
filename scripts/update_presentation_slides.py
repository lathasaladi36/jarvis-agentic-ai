"""
Update JARVIS_Final_Presentation_New.pptx (and sync JARVIS_Final_Presentation.pptx)
so every slide matches the actual codebase, saved LoRA adapter, and real
60-case Pretrained vs. LoRA evaluation results.
"""

from copy import deepcopy
from pathlib import Path
import shutil

from pptx import Presentation
from pptx.util import Inches, Pt


def set_simple_text(shape, text: str) -> None:
    """Replace text on a single-style shape while preserving first paragraph/run styling."""
    tf = shape.text_frame
    p0 = tf.paragraphs[0]
    r0 = p0.runs[0] if p0.runs else None
    font_name = r0.font.name if r0 else None
    font_size = r0.font.size if r0 else None
    font_bold = r0.font.bold if r0 else None
    font_color = r0.font.color.rgb if (r0 and r0.font.color and r0.font.color.type == 1) else None

    lines = text.split("\n")
    for idx in range(len(tf.paragraphs) - 1, 0, -1):
        p_el = tf.paragraphs[idx]._p
        p_el.getparent().remove(p_el)

    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.clear()
        run = p.add_run()
        run.text = line
        if font_name:
            run.font.name = font_name
        if font_size:
            run.font.size = font_size
        if font_bold is not None:
            run.font.bold = font_bold
        if font_color:
            run.font.color.rgb = font_color


def set_card_paragraphs(shape, header: str, bullets: list[tuple[str, str]], font_pt: float = 11.5) -> None:
    """Populate a card with a styled header line plus bold-prefix bullet paragraphs."""
    tf = shape.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    h_run = p0.runs[0] if p0.runs else None
    h_font = h_run.font.name if h_run else "Calibri"
    h_size = h_run.font.size if (h_run and h_run.font.size) else Pt(14)
    h_color = h_run.font.color.rgb if (h_run and h_run.font.color and h_run.font.color.type == 1) else None

    # Sample bullet run styles if present
    b_p = tf.paragraphs[1] if len(tf.paragraphs) > 1 else None
    prefix_color = None
    body_color = None
    if b_p and len(b_p.runs) >= 2:
        if b_p.runs[0].font.color and b_p.runs[0].font.color.type == 1:
            prefix_color = b_p.runs[0].font.color.rgb
        if b_p.runs[1].font.color and b_p.runs[1].font.color.type == 1:
            body_color = b_p.runs[1].font.color.rgb

    for idx in range(len(tf.paragraphs) - 1, 0, -1):
        p_el = tf.paragraphs[idx]._p
        p_el.getparent().remove(p_el)

    p0.clear()
    hr = p0.add_run()
    hr.text = header
    if h_font:
        hr.font.name = h_font
    hr.font.size = h_size
    hr.font.bold = True
    if h_color:
        hr.font.color.rgb = h_color

    for title, desc in bullets:
        p = tf.add_paragraph()
        p.space_before = Pt(4)
        p.space_after = Pt(2)
        r1 = p.add_run()
        r1.text = f"{title}: " if title else ""
        r1.font.bold = True
        r1.font.size = Pt(font_pt)
        if prefix_color:
            r1.font.color.rgb = prefix_color

        r2 = p.add_run()
        r2.text = desc
        r2.font.bold = False
        r2.font.size = Pt(font_pt)
        if body_color:
            r2.font.color.rgb = body_color


def set_bullets_only(shape, bullets: list[tuple[str, str]], font_pt: float = 11.5) -> None:
    """Populate a text frame whose paragraphs are all bold-prefix bullets (no top header)."""
    tf = shape.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    prefix_color = None
    body_color = None
    if len(p0.runs) >= 2:
        if p0.runs[0].font.color and p0.runs[0].font.color.type == 1:
            prefix_color = p0.runs[0].font.color.rgb
        if p0.runs[1].font.color and p0.runs[1].font.color.type == 1:
            body_color = p0.runs[1].font.color.rgb

    for idx in range(len(tf.paragraphs) - 1, 0, -1):
        p_el = tf.paragraphs[idx]._p
        p_el.getparent().remove(p_el)

    for i, (title, desc) in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.clear()
        p.space_before = Pt(4)
        p.space_after = Pt(2)
        r1 = p.add_run()
        r1.text = f"{title}: " if title else ""
        r1.font.bold = True
        r1.font.size = Pt(font_pt)
        if prefix_color:
            r1.font.color.rgb = prefix_color

        r2 = p.add_run()
        r2.text = desc
        r2.font.bold = False
        r2.font.size = Pt(font_pt)
        if body_color:
            r2.font.color.rgb = body_color


def set_title_and_subtitle(shape, title: str, subtitle: str) -> None:
    tf = shape.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    r0 = p0.runs[0] if p0.runs else None
    t_size = r0.font.size if (r0 and r0.font.size) else Pt(24)
    t_color = r0.font.color.rgb if (r0 and r0.font.color and r0.font.color.type == 1) else None
    p1 = tf.paragraphs[1] if len(tf.paragraphs) > 1 else None
    r1 = p1.runs[0] if (p1 and p1.runs) else None
    s_size = r1.font.size if (r1 and r1.font.size) else Pt(13)
    s_color = r1.font.color.rgb if (r1 and r1.font.color and r1.font.color.type == 1) else None

    for idx in range(len(tf.paragraphs) - 1, 0, -1):
        p_el = tf.paragraphs[idx]._p
        p_el.getparent().remove(p_el)

    p0.clear()
    rt = p0.add_run()
    rt.text = title
    rt.font.bold = True
    rt.font.size = t_size
    if t_color:
        rt.font.color.rgb = t_color

    ps = tf.add_paragraph()
    rs = ps.add_run()
    rs.text = subtitle
    rs.font.size = s_size
    if s_color:
        rs.font.color.rgb = s_color


def update_presentation(pptx_path: Path, sync_path: Path | None = None) -> None:
    prs = Presentation(str(pptx_path))

    # ── Slide 4: Unified Architecture (match actual codebase) ─────────
    s4 = prs.slides[3]
    set_simple_text(s4.shapes[1], "Madhavi's Agentic Core & LoRA Pipeline + Mohammad's Digest, Tools & Streamlit UI")
    set_simple_text(s4.shapes[10], "Layer 2: Adapters, Digest & Streamlit UI")
    set_bullets_only(s4.shapes[11], [
        ("Streamlit Web Chatbot (ui/app.py)", "Interactive dashboard showing live ReAct Reasoning steps, 1-click scenarios, and approval cards."),
        ("JSON & JSONL Persistence", "Synthetic academic datasets (data/synthetic/), digest ledger (daily_digest_state.json), and ActionLog traces."),
        ("Hybrid LLM & LoRA Router", "Gemini 1.5 Flash primary, optional Ollama fallback, plus Student-Trained Qwen2.5-1.5B LoRA (LocalLoRAProvider)."),
        ("Google APIs & Daily Digest", "OAuth 2.0 / IMAP-SMTP morning digest, Google Calendar study blocks, and Adzuna visa audits."),
    ], font_pt=12.0)

    # ── Slide 7: Student-Trained LoRA Adapter ─────────────────────────
    s7 = prs.slides[6]
    set_simple_text(s7.shapes[1], "🎓 Course Requirement: Student-Trained PEFT LoRA Adapter")
    set_title_and_subtitle(
        s7.shapes[2],
        "Student-Trained LoRA Model: Qwen2.5-1.5B-Instruct",
        "4,358,144 Trainable Parameters (0.2815%) for Academic ReAct Reasoning & Tool Selection",
    )
    set_card_paragraphs(s7.shapes[4], "🧠 LoRA Architecture & Disjoint Dataset Splits", [
        ("Base Foundation Model", "Qwen/Qwen2.5-1.5B-Instruct (1.548B total parameters; open-weights, zero API key needed)."),
        ("PEFT LoRA Configuration", "Rank r=16, lora_alpha=32, dropout=0.05 on attention modules (q_proj, k_proj, v_proj, o_proj)."),
        ("Saved Adapter Weights", "4,358,144 trainable weights (0.2815%) persisted in models/jarvis_lora_adapter/adapter_model.safetensors."),
        ("Zero-Leakage Splits", "300 Train / 50 Val / 60 Held-Out Test examples across 5 scenarios with disjoint courses, titles, and dates."),
        ("5 Academic Tools Trained", "get_urgent_assignments, list_announcements, find_duplicates, list_assignments, get_assignment_details."),
    ], font_pt=11.5)
    set_card_paragraphs(s7.shapes[6], "⚙️ Training Protocol & Runtime Integration", [
        ("Hardware & Optimization", "Google Colab Tesla T4 GPU (float16), AdamW (lr=2e-4), cosine schedule, effective batch 16, 3 epochs (57 steps, 333.97s)."),
        ("Completion-Only Masking", "Prompt tokens masked (-100) so cross-entropy trains strictly on Thought / Action / Final Answer completions."),
        ("Loss Convergence", "Validation loss dropped from 1.6910 (Epoch 0) → 0.5527 (Ep 1) → 0.1460 (Ep 2) → 0.1065 (Ep 3)."),
        ("Live Runtime Provider", "Integrated into jarvis/llm/client.py (LocalLoRAProvider) and scripts/run_jarvis.py --provider lora."),
        ("Safety Boundaries Preserved", "Tool execution remains guarded by ToolRegistry, 3-repeat Loop Guard, and Human-in-the-Loop approvals."),
    ], font_pt=11.5)
    set_simple_text(
        s7.shapes[7],
        "🛡️ Real Model Training: Weight updates verified with saved LoRA adapter weights, training loss logs, and real held-out inference (zero mocks).",
    )

    # ── Slide 8: Training Curve + Overall Empirical Benchmark ─────────
    s8 = prs.slides[7]
    set_simple_text(s8.shapes[1], "📊 Empirical Validation: 60 Held-Out Unseen Cases (is_simulated = false)")
    set_title_and_subtitle(
        s8.shapes[2],
        "Training Loss Curve & Pretrained-vs-LoRA Held-Out Results",
        "Real Greedy-Decoded Inference (temperature = 0.0, No Mocks) Comparing Unmodified Base vs. Student LoRA",
    )
    set_card_paragraphs(s8.shapes[4], "📈 Training Convergence & Held-Out Summary", [
        ("Epoch 0 → Epoch 3 Loss", "Val loss fell 1.6910 → 0.1065 (mean train loss 1.1095 → 0.0707) across 57 optimizer steps."),
        ("Pretrained Base (60 cases)", "43.02 / 100 composite | 11.67% format validity | 56.67% tool accuracy | 36.67% task grounding."),
        ("Student-Trained LoRA (60)", "95.28 / 100 composite | 100.0% format validity | 95.00% tool accuracy | 86.67% task grounding."),
        ("Net Improvement (+52.26)", "LoRA gained +88.33% ReAct format validity, +38.33% tool selection accuracy, and +50.00% grounding."),
        ("Saved Proof Artifacts", "logs/training_metrics.json, logs/real_model_comparison.json, logs/real_model_predictions.jsonl."),
    ], font_pt=11.5)
    # Replace right card text frames [6], [7], [8] with clean header + embedded real loss curve image
    set_simple_text(s8.shapes[6], "📉 Real Colab T4 Training & Validation Loss Curve")
    set_simple_text(s8.shapes[7], "")
    set_simple_text(s8.shapes[8], "")
    loss_img = Path("logs/training_loss_curve.png")
    if loss_img.exists():
        s8.shapes.add_picture(str(loss_img), Inches(6.90), Inches(2.25), width=Inches(5.68))
    set_simple_text(
        s8.shapes[9],
        "🔍 Authentic Evaluation: Pretrained and LoRA models were run sequentially on identical held-out test prompts (873.55s real GPU evaluation).",
    )

    # ── Slide 9: Per-Scenario Breakdown + Comparison Chart + Live Trace ─
    s9 = prs.slides[8]
    set_simple_text(s9.shapes[1], "⚡ Per-Scenario Test Breakdown & Live LoRA Agent Run")
    set_title_and_subtitle(
        s9.shapes[2],
        "Pretrained vs. LoRA Across 5 Scenarios + Live AgentLoop Trace",
        "Held-Out Scenario Scores (60 Cases) & Live --provider lora Execution (session_20261212_221557.jsonl)",
    )
    set_simple_text(s9.shapes[4], "📊 Pretrained vs. Student-Trained LoRA (60 Test Cases)")
    comp_img = Path("logs/pretrained_vs_lora_comparison.png")
    if comp_img.exists():
        s9.shapes.add_picture(str(comp_img), Inches(0.75), Inches(2.22), width=Inches(5.65))
    set_card_paragraphs(s9.shapes[6], "🧪 Per-Scenario Scores & Live LoRA Recovery", [
        ("Changed Deadlines (12)", "Pretrained 30.62 → LoRA 100.0 / 100 (100% conflict disclosure)."),
        ("Deadline Collisions (12)", "Pretrained 63.65 → LoRA 100.0 / 100 (100% workload staggering)."),
        ("Standard Prioritization (12)", "Pretrained 45.83 → LoRA 99.03 / 100 (100% tool accuracy)."),
        ("Missing Info Recovery (12)", "Pretrained 34.58 → LoRA 97.08 / 100 (refuses to guess hours)."),
        ("Duplicate Deduplication (12)", "Pretrained 40.42 → LoRA 80.31 / 100 (honest gap: 3/12 missed tool name)."),
        ("Live Colab AgentLoop Run", "--provider lora ran 10 iterations (89.6s), handled unknown-tool error & duplicate block cleanly."),
    ], font_pt=11.0)
    set_simple_text(
        s9.shapes[7],
        "🎯 Transparent Labeling: Above scores are real GPU inference (is_simulated=false). Scripted MockLLMProvider tests are explicitly labeled [SIMULATED].",
    )

    # ── Slide 11: Replace scripted 9->100 benchmark with real 60-case eval ─
    s11 = prs.slides[10]
    set_simple_text(s11.shapes[0], "The Proof: Real Evaluation on 60 Held-Out Cases")
    set_simple_text(
        s11.shapes[1],
        "Pretrained Base (43.0/100) vs. Student-Trained LoRA (95.3/100) — Real Inference (No Mocks)",
    )
    table = s11.shapes[2].table
    new_rows = [
        ["Academic Test Category (12 each)", "Pretrained Base", "Student LoRA", "Score Gain"],
        ["1. Changed Deadlines & Conflicts", "30.6 / 100", "100.0 / 100", "+69.4 pts"],
        ["2. Deadline Collisions & Staggering", "63.7 / 100", "100.0 / 100", "+36.3 pts"],
        ["3. Standard Workload Prioritization", "45.8 / 100", "99.0 / 100", "+53.2 pts"],
        ["4. Missing Info & Error Recovery", "34.6 / 100", "97.1 / 100", "+62.5 pts"],
        ["5. Duplicate Assignment Deduplication", "40.4 / 100", "80.3 / 100", "+39.9 pts"],
        ["OVERALL (60 Unseen Test Cases)", "43.02 / 100", "95.28 / 100", "+52.26 pts"],
    ]
    for r_i, row_vals in enumerate(new_rows):
        for c_i, val in enumerate(row_vals):
            cell = table.cell(r_i, c_i)
            p = cell.text_frame.paragraphs[0]
            if p.runs:
                p.runs[0].text = val
                for extra in p.runs[1:]:
                    extra.text = ""
            else:
                cell.text = val
    set_simple_text(s11.shapes[4], "COMPOSITE SCORE")
    set_simple_text(s11.shapes[5], "43 → 95")
    set_simple_text(s11.shapes[6], "Pretrained vs Student LoRA (/100)")
    set_simple_text(s11.shapes[7], "+52.3")
    set_simple_text(s11.shapes[8], "points across 60 unseen cases")
    set_simple_text(
        s11.shapes[10],
        "Pretrained Qwen2.5-1.5B scored 43.0/100 because only 11.7% of responses followed ReAct JSON formatting and 36.7% grounded facts.\n"
        "Student-Trained LoRA scored 95.3/100 (100% format validity, 95% tool accuracy); offline MockLLMProvider smoke tests are labeled [SIMULATED].",
    )

    # ── Slide 16: Remove unsubmitted Tailscale mention ────────────────
    s16 = prs.slides[15]
    if s16.shapes[6].has_text_frame and "Tailscale" in s16.shapes[6].text:
        set_simple_text(
            s16.shapes[6],
            s16.shapes[6].text.replace(
                "Accessible on your phone via Tailscale.",
                "Delivered directly via Gmail Daily Digest & Streamlit UI.",
            ),
        )

    # ── Slide 19: Privacy, Safety & Responsible AI (actual codebase) ───
    s19 = prs.slides[18]
    set_simple_text(s19.shapes[1], "Zero-Secret Packaging, OAuth Hygiene, Loop Guardrails & Simulated-vs-Live Separation")
    set_simple_text(s19.shapes[5], "Zero-Secret & Local Open-Weights")
    set_bullets_only(s19.shapes[6], [
        ("Clean Config Isolation", ".env and token.json excluded from Git & submission ZIP; .env.example uses safe placeholders."),
        ("Anonymized Synthetic Data", "All test emails anonymized (example.edu) with zero personal student records in the archive."),
        ("Local LoRA & Ollama Option", "Qwen2.5-1.5B LoRA and optional Llama 3.2 run without external API keys."),
    ], font_pt=12.0)
    set_simple_text(s19.shapes[10], "OAuth & Human-in-the-Loop")
    set_bullets_only(s19.shapes[11], [
        ("Session TTL & 0600 Tokens", "SessionManager enforces 1-hour access-token TTL, auto-refresh, and POSIX 0600 file permissions."),
        ("Least-Privilege Scopes", "Read-only Google Classroom; Gmail/Calendar actions isolated behind explicit user approval."),
        ("Mandatory Approval Cards", "Extension requests and recruiter emails require explicit 1-click user confirmation before dispatch."),
    ], font_pt=12.0)
    set_bullets_only(s19.shapes[16], [
        ("10-Iteration Hard Cap", "AGENT_MAX_ITERATIONS=10 prevents infinite loops and bounds inference time."),
        ("3-Repeat Loop Guard", "ToolRegistry hashes tool+args and blocks identical calls repeated 3 times consecutively."),
        ("AcademicVerifier Checks", "Flags deadline conflicts, duplicates, and refuses to fabricate missing assignment hours."),
    ], font_pt=12.0)

    # ── Slide 20: Accurate Team Contributions ───────────────────────────
    s20 = prs.slides[19]
    set_bullets_only(s20.shapes[6], [
        ("Security, Config & OAuth (config.py, jarvis/auth/)", "Placeholder .env.example, SessionManager (1-hr TTL, 0600 perms), OAuth refresh tests."),
        ("LLM Router & LoRA Provider (jarvis/llm/client.py)", "Gemini primary, Ollama fallback, PromptBuilder, and LocalLoRAProvider integration."),
        ("ReAct Engine & Guardrails (jarvis/agent/, registry.py)", "AgentLoop, Planner, Verifier, AcademicVerifier, ToolRegistry (3-repeat loop guard), ActionLog."),
        ("LoRA Training & Eval Pipeline (training/)", "300/50/60 zero-leakage splits, PEFT LoRA training (1.69→0.11 loss), 60-case Pretrained vs LoRA eval (43.0→95.3), Colab PDF, & ZIP cleanup."),
        ("Unit & Pipeline Tests", "test_phase5_agent.py, test_google_oauth_refresh.py, test_training_pipeline.py."),
    ], font_pt=11.0)
    set_bullets_only(s20.shapes[11], [
        ("Conversational Agent & Decision Tools", "conversational_agent.py and academic_decision_tools.py (Knapsack optimizer, visa audit, ambiguity audit, HITL drafts)."),
        ("Adapters & Daily Digest Pipeline", "jarvis/adapters/ (Gmail, GCal, Classroom, Moodle, Adzuna) and jarvis/digest/ deduplicated morning mailer."),
        ("Streamlit Dashboard & Demo Scripts (ui/app.py)", "Interactive web chatbot UI, lifestyle/assignment calendar sync scripts, and visual demo assets."),
        ("Adapter & Feature Tests", "test_daily_digest.py, test_academic_decision_tools.py, test_conversational_agent.py, test_moodle_adapter.py."),
    ], font_pt=11.0)
    set_simple_text(s20.shapes[13], "49")
    set_simple_text(
        s20.shapes[14],
        "49 Passing Offline Unit Tests (python3 -m unittest discover -s tests)  •  60 Real Held-Out LoRA Test Cases Evaluated",
    )

    # ── Slide 21: Conclusions & Roadmap ───────────────────────────────
    s21 = prs.slides[20]
    set_bullets_only(s21.shapes[6], [
        ("Real Student-Trained LoRA Gain", "Qwen2.5-1.5B LoRA lifted held-out test score from 43.02 to 95.28 / 100 (100% format validity)."),
        ("Verified Tool & Digest Pipeline", "Google Calendar sync, Gmail Daily Digest deduplication, and Human-in-the-Loop approvals."),
        ("Honest Simulated-vs-Live Audit", "MockLLMProvider checks clearly labeled [SIMULATED]; real GPU logs & weights archived in ZIP."),
        ("49/49 Passing Unit Tests", "Full offline test suite verifying agent loop, OAuth refresh, digest, tools, and LoRA splits."),
    ], font_pt=11.5)
    set_bullets_only(s21.shapes[11], [
        ("Cross-Turn Duplicate Tool Tuning", "Expand training variations for find_duplicates to raise scenario score from 80.3 toward 95+."),
        ("Persistent Multi-Semester Memory", "Add lightweight SQLite/vector history for long-term student workload velocity tracking."),
        ("Local Quantized GGUF Export", "Merge LoRA adapter into Qwen2.5 GGUF for one-click offline execution inside Ollama."),
    ], font_pt=11.5)

    prs.save(str(pptx_path))
    if sync_path and sync_path != pptx_path:
        shutil.copy2(pptx_path, sync_path)
    print(f"Updated presentation saved -> {pptx_path}")
    if sync_path:
        print(f"Synced presentation copy   -> {sync_path}")


if __name__ == "__main__":
    update_presentation(
        Path("JARVIS_Final_Presentation_New.pptx"),
        sync_path=Path("JARVIS_Final_Presentation.pptx"),
    )
