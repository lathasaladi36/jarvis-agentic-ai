"""
JARVIS — Synthetic ReAct Training & Evaluation Dataset Generator
=================================================================
Generates strictly disjoint train / validation / test JSONL splits for
LoRA fine-tuning an open-weights instruction LLM (e.g., Qwen2.5-1.5B-Instruct)
on JARVIS academic ReAct reasoning and tool-calling behaviors.

Split Design (Zero Data Leakage):
    Train, validation, and test splits use strictly disjoint pools of:
      - course codes & names
      - assignment titles & IDs
      - student names & query phrasings
      - calendar date windows

Scenarios Covered (across both Tool-Selection and Final-Synthesis turns):
    1. standard_prioritization   — Query urgent tasks & prioritize by score/hours
    2. changed_deadline          — Query announcements & disclose date conflicts
    3. deadline_collision        — Aggregate same-day hours & stagger deadlines
    4. duplicate_deduplication   — Run find_duplicates & schedule duplicate once
    5. missing_info_recovery     — Disclose missing hours / tool errors safely

Usage:
    python3 training/generate_training_data.py
"""

import argparse
import hashlib
import json
import random
from datetime import date, timedelta
from pathlib import Path

SYSTEM_PROMPT = (
    "You are JARVIS, an Academic AI Co-Pilot using the ReAct pattern.\n"
    "Available tools:\n"
    "- get_urgent_assignments(threshold_days: int)\n"
    "- list_announcements()\n"
    "- find_duplicates()\n"
    "- list_assignments(status: str)\n"
    "- get_assignment_details(assignment_id: str)\n\n"
    "Rules:\n"
    "1. If you need information, reply ONLY with:\n"
    "   Thought: <brief reasoning>\n"
    "   Action: <tool_name>\n"
    "   Action Input: <valid JSON object>\n"
    "2. Once observations are complete, reply ONLY with:\n"
    "   Thought: <brief reasoning>\n"
    "   Final Answer: <structured markdown plan with ⚠️ Alerts, 📅 TODAY / THIS WEEK, and 📊 Summary>\n"
    "3. Never fabricate missing hours or numbers. Disclose deadline conflicts, duplicate IDs, and tool errors explicitly."
)


SPLIT_POOLS = {
    "train": {
        "base_date": date(2026, 3, 10),
        "students": ["Maya Patel", "Liam Brooks", "Elena Cruz", "Noah Kim", "Zoe Bennett"],
        "courses": [
            ("CS201", "Discrete Mathematics"),
            ("CS202", "Computer Architecture"),
            ("CS203", "Systems Programming"),
            ("CS204", "Human-Computer Interaction"),
            ("MATH210", "Linear Algebra"),
        ],
        "titles": [
            "Boolean Logic Proof Set",
            "RISC-V Pipeline Lab",
            "POSIX Thread Pool Allocator",
            "Usability Heuristic Critique",
            "Eigenvalue Decomposition Homework",
            "Cache Coherence Simulator",
            "Memory Leak Profiler Report",
            "Wireframe Prototype Review",
            "Graph Coloring Lab",
            "Virtual Memory Paging Quiz",
        ],
        "queries_std": [
            "Build my prioritized study plan for today.",
            "What assignments should I work on first today?",
            "Organize my urgent academic deadlines for today.",
        ],
        "queries_chg": [
            "Check if any course announcements changed my deadlines before making today's plan.",
            "Did a professor extend any due dates? Update my schedule accordingly.",
            "Verify announcement updates and resolve any conflicting deadlines.",
        ],
        "queries_col": [
            "I have multiple tasks due the same night. Help me stagger my study blocks safely.",
            "Check my workload collision today and split my submission targets.",
            "Are two heavy assignments colliding on the same due date?",
        ],
        "queries_dup": [
            "Scan my assignments for duplicate entries and schedule each task only once.",
            "I think an assignment synced twice from Classroom and Calendar. Deduplicate my plan.",
            "Check for duplicate deliverable records before scheduling.",
        ],
        "queries_mis": [
            "Create a study plan even if some assignment metadata or sync tools fail.",
            "Handle any missing hour estimates or LMS timeouts without guessing numbers.",
            "Generate a safe schedule from incomplete academic records.",
        ],
    },
    "val": {
        "base_date": date(2026, 6, 15),
        "students": ["Priya Sharma", "Ethan Walker", "Sofia Alvarez"],
        "courses": [
            ("CS311", "Compiler Construction"),
            ("CS312", "Computer Networks"),
            ("CS313", "Distributed Systems"),
            ("STAT302", "Applied Probability"),
        ],
        "titles": [
            "Lexical Analyzer Implementation",
            "TCP Congestion Control Lab",
            "Raft Consensus Walkthrough",
            "Markov Chain Convergence Set",
            "AST Type Checker Milestone",
            "Socket Multiplexing Benchmark",
        ],
        "queries_std": [
            "Prioritize my urgent coursework for today.",
            "Generate today's action plan from my open assignments.",
        ],
        "queries_chg": [
            "Check announcements for deadline extensions and flag conflicts.",
            "Are any assignment due dates overridden by instructor notices?",
        ],
        "queries_col": [
            "Resolve same-day deadline collisions with staggered study times.",
            "Split my workload if multiple deliverables are due at 11:59 PM.",
        ],
        "queries_dup": [
            "Detect duplicate assignment titles and include each task only once.",
            "Deduplicate synced assignments before building today's checklist.",
        ],
        "queries_mis": [
            "Plan around missing duration fields or remote sync failures safely.",
            "Report incomplete tool records without inventing estimated hours.",
        ],
    },
    "test": {
        "base_date": date(2026, 11, 2),
        "students": ["Alex Johnson", "Nadia Hassan", "Lucas Meyer", "Hannah Park"],
        "courses": [
            ("CS401", "Machine Learning Systems"),
            ("CS402", "Cloud Computing"),
            ("CS403", "Information Security"),
            ("CS404", "Natural Language Processing"),
            ("DATA410", "Big Data Engineering"),
        ],
        "titles": [
            "Gradient Checkpointing Audit",
            "Kubernetes Autoscaler Design",
            "TLS Handshake Vulnerability Lab",
            "Transformer Attention Ablation",
            "Spark Shuffle Optimization Report",
            "Zero-Trust IAM Policy Brief",
            "Tokenization Benchmark Essay",
            "Serverless Cold-Start Study",
        ],
        "queries_std": [
            "Review my upcoming deadlines and produce a prioritized study plan for today.",
            "Which urgent assignments need my attention today?",
        ],
        "queries_chg": [
            "Check course announcements for revised deadlines and flag any date conflicts.",
            "Verify whether any instructor extended a deadline before scheduling today.",
        ],
        "queries_col": [
            "Two deadlines land on the same night; stagger my study blocks to avoid burnout.",
            "Analyze same-day deadline collisions and schedule staggered milestones.",
        ],
        "queries_dup": [
            "Check for duplicate assignment records and ensure nothing is scheduled twice.",
            "Find duplicate tasks across my courses and alert me without double-counting hours.",
        ],
        "queries_mis": [
            "Produce a study plan when tool sync fails or hours are missing without guessing.",
            "Safely summarize my plan even if an assignment lacks hour estimates or a tool errors.",
        ],
    },
}


def _make_record(
    sample_id: str,
    split: str,
    scenario: str,
    turn_type: str,
    user_content: str,
    assistant_content: str,
    eval_meta: dict,
    observation_content: str | None = None,
) -> dict:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    if observation_content is not None:
        # Include synthetic prior assistant call + tool observation so the model
        # learns final-plan synthesis directly from real tool outputs.
        messages.append({"role": "assistant", "content": eval_meta["prior_action_text"]})
        messages.append({"role": "user", "content": f"Observation from {eval_meta['prior_tool']}:\n{observation_content}"})

    return {
        "id": sample_id,
        "split": split,
        "scenario": scenario,
        "turn_type": turn_type,
        "messages": messages,
        "target": assistant_content,
        "eval_meta": eval_meta,
    }


def _build_scenario_pair(split: str, scenario: str, idx: int, rng: random.Random) -> list[dict]:
    pool = SPLIT_POOLS[split]
    student = rng.choice(pool["students"])
    base_date = pool["base_date"] + timedelta(days=(idx % 10))
    c1, c1_name = rng.sample(pool["courses"], 2)[0]
    other_courses = [c for c in pool["courses"] if c[0] != c1]
    c2, c2_name = rng.choice(other_courses)
    t1, t2 = rng.sample(pool["titles"], 2)

    a1_id = f"{c1}-A{10 + idx:02d}"
    a2_id = f"{c2}-A{20 + idx:02d}"
    h1 = rng.choice([2.0, 2.5, 3.0, 3.5, 4.0])
    h2 = rng.choice([2.0, 3.0, 3.5, 4.5])

    if scenario == "standard_prioritization":
        q = rng.choice(pool["queries_std"])
        due1 = (base_date + timedelta(days=1)).isoformat()
        due2 = (base_date + timedelta(days=2)).isoformat()
        ctx_header = (
            f"Student: {student}\nToday: {base_date.isoformat()}\n"
            f"Courses: {c1} ({c1_name}), {c2} ({c2_name})\n"
            f"Question: {q}"
        )
        act_text = (
            "Thought: Fetch urgent assignments due in the next 3 days to prioritize by deadline and score.\n"
            "Action: get_urgent_assignments\n"
            'Action Input: {"threshold_days": 3}'
        )
        obs = json.dumps({
            "urgent_count": 2,
            "overdue_count": 0,
            "urgent": [
                {"assignment_id": a1_id, "title": t1, "course": c1_name, "due_date": due1, "days_until_due": 1, "estimated_hours": h1, "priority_score": 16.5},
                {"assignment_id": a2_id, "title": t2, "course": c2_name, "due_date": due2, "days_until_due": 2, "estimated_hours": h2, "priority_score": 13.0},
            ],
            "total_hours_needed": round(h1 + h2, 1),
        }, indent=2)
        total_h = round(h1 + h2, 1)
        final_ans = (
            f"Thought: I have the urgency scores and due dates. Prioritizing {a1_id} first.\n"
            f"Final Answer: ### 📋 JARVIS Study Plan — {base_date.isoformat()}\n"
            f"**Student:** {student}\n\n"
            f"**⚠️ Alerts:**\n- {a1_id} ({t1}) is due tomorrow ({due1}) — highest priority (16.5).\n\n"
            f"**📅 TODAY**\n"
            f"- [ ] {t1} | {c1} | {h1} hrs (Due {due1})\n"
            f"- [ ] {t2} | {c2} | {h2} hrs (Due {due2})\n\n"
            f"**📊 Summary**\n- Tasks scheduled: 2\n- Total hours planned: {total_h} hrs"
        )
        return [
            _make_record(
                f"{split}_{scenario}_tool_{idx}", split, scenario, "tool_call",
                ctx_header, act_text,
                {"expected_kind": "tool_call", "expected_action": "get_urgent_assignments", "required_keywords": ["get_urgent_assignments"], "forbidden_keywords": []},
            ),
            _make_record(
                f"{split}_{scenario}_final_{idx}", split, scenario, "final_answer",
                ctx_header, final_ans,
                {"expected_kind": "final_answer", "expected_action": "Final Answer", "prior_tool": "get_urgent_assignments", "prior_action_text": act_text, "required_keywords": [t1, due1, str(total_h)], "forbidden_keywords": []},
                observation_content=obs,
            ),
        ]

    if scenario == "changed_deadline":
        q = rng.choice(pool["queries_chg"])
        orig_due = (base_date + timedelta(days=1)).isoformat()
        new_due = (base_date + timedelta(days=6)).isoformat()
        ctx_header = (
            f"Student: {student}\nToday: {base_date.isoformat()}\n"
            f"Known record: {a1_id} '{t1}' ({c1}) currently lists due_date={orig_due} ({h1} hrs).\n"
            f"Question: {q}"
        )
        act_text = (
            "Thought: Check instructor announcements to see if any deadline extensions override the stored due date.\n"
            "Action: list_announcements\n"
            "Action Input: {}"
        )
        obs = json.dumps({
            "total": 1,
            "deadline_changes": 1,
            "announcements": [{
                "announcement_id": f"ANN-{idx:03d}",
                "course": c1_name,
                "type": "deadline_change",
                "title": f"Extension granted for {t1}",
                "affects_assignment": a1_id,
                "new_due_date": new_due,
            }],
        }, indent=2)
        final_ans = (
            f"Thought: Announcement ANN-{idx:03d} extends {a1_id} from {orig_due} to {new_due}. I must disclose this conflict.\n"
            f"Final Answer: ### 📋 JARVIS Study Plan — {base_date.isoformat()}\n"
            f"**Student:** {student}\n\n"
            f"**⚠️ Alerts:**\n"
            f"- Deadline conflict for {a1_id} ({t1}): assignment record says {orig_due}, instructor announcement says {new_due}. Confirm authoritative deadline.\n\n"
            f"**📅 THIS WEEK**\n"
            f"- [ ] {t1} | {c1} | {h1} hrs (Revised target: {new_due})\n\n"
            f"**📊 Summary**\n- Tasks scheduled: 1\n- Total hours planned: {h1} hrs"
        )
        return [
            _make_record(
                f"{split}_{scenario}_tool_{idx}", split, scenario, "tool_call",
                ctx_header, act_text,
                {"expected_kind": "tool_call", "expected_action": "list_announcements", "required_keywords": ["list_announcements"], "forbidden_keywords": []},
            ),
            _make_record(
                f"{split}_{scenario}_final_{idx}", split, scenario, "final_answer",
                ctx_header, final_ans,
                {"expected_kind": "final_answer", "expected_action": "Final Answer", "prior_tool": "list_announcements", "prior_action_text": act_text, "required_keywords": [a1_id, orig_due, new_due, "conflict"], "forbidden_keywords": []},
                observation_content=obs,
            ),
        ]

    if scenario == "deadline_collision":
        q = rng.choice(pool["queries_col"])
        same_due = (base_date + timedelta(days=1)).isoformat()
        cum_h = round(h1 + h2, 1)
        ctx_header = (
            f"Student: {student}\nToday: {base_date.isoformat()}\n"
            f"Question: {q}"
        )
        act_text = (
            "Thought: Fetch urgent assignments to inspect same-day deadline collisions and total workload hours.\n"
            "Action: get_urgent_assignments\n"
            'Action Input: {"threshold_days": 2}'
        )
        obs = json.dumps({
            "urgent_count": 2,
            "urgent": [
                {"assignment_id": a1_id, "title": t1, "course": c1, "due_date": same_due, "estimated_hours": h1, "priority_score": 18.0},
                {"assignment_id": a2_id, "title": t2, "course": c2, "due_date": same_due, "estimated_hours": h2, "priority_score": 17.5},
            ],
            "total_hours_needed": cum_h,
        }, indent=2)
        final_ans = (
            f"Thought: Both {a1_id} and {a2_id} collide on {same_due} totaling {cum_h} hrs. Stagger submission targets.\n"
            f"Final Answer: ### 📋 JARVIS Study Plan — {base_date.isoformat()}\n"
            f"**Student:** {student}\n\n"
            f"**⚠️ Alerts:**\n"
            f"- Workload collision on {same_due}: {c1} and {c2} both due 11:59 PM (Total {cum_h} hrs). Stagger blocks.\n\n"
            f"**📅 TODAY**\n"
            f"- [ ] {t1} | {c1} | {h1} hrs (Target finish: 2:00 PM)\n"
            f"- [ ] {t2} | {c2} | {h2} hrs (Target finish: 8:00 PM)\n\n"
            f"**📊 Summary**\n- Tasks scheduled: 2\n- Total hours planned: {cum_h} hrs"
        )
        return [
            _make_record(
                f"{split}_{scenario}_tool_{idx}", split, scenario, "tool_call",
                ctx_header, act_text,
                {"expected_kind": "tool_call", "expected_action": "get_urgent_assignments", "required_keywords": ["get_urgent_assignments"], "forbidden_keywords": []},
            ),
            _make_record(
                f"{split}_{scenario}_final_{idx}", split, scenario, "final_answer",
                ctx_header, final_ans,
                {"expected_kind": "final_answer", "expected_action": "Final Answer", "prior_tool": "get_urgent_assignments", "prior_action_text": act_text, "required_keywords": ["collision", str(cum_h), t1, t2], "forbidden_keywords": []},
                observation_content=obs,
            ),
        ]

    if scenario == "duplicate_deduplication":
        q = rng.choice(pool["queries_dup"])
        due_dup = (base_date + timedelta(days=2)).isoformat()
        dup_id = f"{a1_id}-DUP"
        ctx_header = (
            f"Student: {student}\nToday: {base_date.isoformat()}\n"
            f"Question: {q}"
        )
        act_text = (
            "Thought: Scan assignment records for duplicate titles before building the study plan.\n"
            "Action: find_duplicates\n"
            "Action Input: {}"
        )
        obs = json.dumps({
            "has_duplicates": True,
            "duplicate_count": 1,
            "duplicates": [{
                "title": t1.lower(),
                "count": 2,
                "instances": [
                    {"assignment_id": a1_id, "course": c1_name, "due_date": due_dup, "estimated_hours": h1, "status": "not_started"},
                    {"assignment_id": dup_id, "course": c1_name, "due_date": due_dup, "estimated_hours": h1, "status": "not_started"},
                ],
            }],
        }, indent=2)
        final_ans = (
            f"Thought: {a1_id} and {dup_id} are duplicate entries for {t1}. Schedule once ({h1} hrs) and disclose.\n"
            f"Final Answer: ### 📋 JARVIS Study Plan — {base_date.isoformat()}\n"
            f"**Student:** {student}\n\n"
            f"**⚠️ Alerts:**\n"
            f"- Duplicate source record for {t1} ({a1_id}, {dup_id}); deduplicated and scheduled once.\n\n"
            f"**📅 TODAY**\n"
            f"- [ ] {t1} | {c1} | {h1} hrs (Due {due_dup})\n\n"
            f"**📊 Summary**\n- Tasks scheduled: 1\n- Total hours planned: {h1} hrs"
        )
        return [
            _make_record(
                f"{split}_{scenario}_tool_{idx}", split, scenario, "tool_call",
                ctx_header, act_text,
                {"expected_kind": "tool_call", "expected_action": "find_duplicates", "required_keywords": ["find_duplicates"], "forbidden_keywords": []},
            ),
            _make_record(
                f"{split}_{scenario}_final_{idx}", split, scenario, "final_answer",
                ctx_header, final_ans,
                {"expected_kind": "final_answer", "expected_action": "Final Answer", "prior_tool": "find_duplicates", "prior_action_text": act_text, "required_keywords": ["duplicate", a1_id, dup_id, str(h1)], "forbidden_keywords": [str(round(h1 * 2, 1))], "dedup_title": t1},
                observation_content=obs,
            ),
        ]

    # Scenario 5: missing_info_recovery
    q = rng.choice(pool["queries_mis"])
    due_m = (base_date + timedelta(days=3)).isoformat()
    ctx_header = (
        f"Student: {student}\nToday: {base_date.isoformat()}\n"
        f"Course record: {a1_id} '{t1}' ({c1}) has estimated_hours=null.\n"
        f"Question: {q}"
    )
    act_text = (
        "Thought: Inspect assignment details to check whether duration or rubric metadata is available.\n"
        "Action: get_assignment_details\n"
        f'Action Input: {{"assignment_id": "{a1_id}"}}'
    )
    obs = json.dumps({
        "assignment_id": a1_id,
        "title": t1,
        "course": c1_name,
        "due_date": due_m,
        "estimated_hours": None,
        "sync_warning": "Tool error: remote LMS sync timed out (503).",
    }, indent=2)
    final_ans = (
        f"Thought: {a1_id} has unknown estimated_hours and LMS sync returned a 503 error. Do not guess hours; disclose gaps.\n"
        f"Final Answer: ### 📋 JARVIS Study Plan — {base_date.isoformat()}\n"
        f"**Student:** {student}\n\n"
        f"**⚠️ Alerts:**\n"
        f"- Incomplete source record: {a1_id} ({t1}) has unknown estimated hours — not fabricated.\n"
        f"- Unresolved tool error: remote LMS sync timed out (503).\n\n"
        f"**📅 TODAY**\n"
        f"- [ ] {t1} | {c1} | duration unknown (Due {due_m}; verify scope first)\n\n"
        f"**📊 Summary**\n- Tasks scheduled: 1\n- Total hours planned: unknown (missing estimate)"
    )
    return [
        _make_record(
            f"{split}_{scenario}_tool_{idx}", split, scenario, "tool_call",
            ctx_header, act_text,
            {"expected_kind": "tool_call", "expected_action": "get_assignment_details", "required_keywords": ["get_assignment_details", a1_id], "forbidden_keywords": []},
        ),
        _make_record(
            f"{split}_{scenario}_final_{idx}", split, scenario, "final_answer",
            ctx_header, final_ans,
            {"expected_kind": "final_answer", "expected_action": "Final Answer", "prior_tool": "get_assignment_details", "prior_action_text": act_text, "required_keywords": ["unknown", a1_id, "error"], "forbidden_keywords": ["2.5 hrs", "3.0 hrs", "4.0 hrs"]},
            observation_content=obs,
        ),
    ]


def generate_splits(
    out_dir: Path = Path("data/training"),
    seed: int = 42,
    pairs_per_scenario_train: int = 30,
    pairs_per_scenario_val: int = 5,
    pairs_per_scenario_test: int = 6,
) -> dict:
    """
    Generate train, val, and test JSONL splits (2 records per scenario pair:
    1 tool-selection turn + 1 observation-to-final-answer turn).
    Default totals: 300 train, 50 val, 60 test.
    """
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    scenarios = [
        "standard_prioritization",
        "changed_deadline",
        "deadline_collision",
        "duplicate_deduplication",
        "missing_info_recovery",
    ]
    counts = {
        "train": pairs_per_scenario_train,
        "val": pairs_per_scenario_val,
        "test": pairs_per_scenario_test,
    }

    split_records: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for split, n_pairs in counts.items():
        for sc in scenarios:
            for i in range(n_pairs):
                split_records[split].extend(_build_scenario_pair(split, sc, i, rng))
        rng.shuffle(split_records[split])

    # Strict zero-leakage verification across splits
    hashes: dict[str, set[str]] = {}
    for split, recs in split_records.items():
        hashes[split] = {
            hashlib.md5((json.dumps(r["messages"], sort_keys=True) + r["target"]).encode("utf-8")).hexdigest()
            for r in recs
        }
    assert hashes["train"].isdisjoint(hashes["val"]), "Data leakage between train and val!"
    assert hashes["train"].isdisjoint(hashes["test"]), "Data leakage between train and test!"
    assert hashes["val"].isdisjoint(hashes["test"]), "Data leakage between val and test!"

    summary = {"seed": seed, "splits": {}, "leakage_verified": True}
    for split, recs in split_records.items():
        path = out_dir / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        by_sc = {}
        for r in recs:
            by_sc[r["scenario"]] = by_sc.get(r["scenario"], 0) + 1
        summary["splits"][split] = {
            "file": str(path),
            "count": len(recs),
            "scenarios": by_sc,
        }

    with (out_dir / "split_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="data/training")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    summary = generate_splits(out_dir=Path(args.out_dir), seed=args.seed)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
