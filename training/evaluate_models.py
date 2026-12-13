"""
JARVIS — Real Pretrained vs. Student-Trained LoRA Evaluation
==============================================================
Runs real model inference (NO mocks, greedy decoding) on the held-out test set
(data/training/test.jsonl) for both:
    1. Unmodified Pretrained Base Model (use_adapter=False)
    2. Student-Trained JARVIS LoRA Model (use_adapter=True)

Grades both models with identical deterministic rubric functions and saves:
    - logs/real_model_comparison.json
    - logs/real_model_predictions.jsonl
    - logs/pretrained_vs_lora_comparison.png

Usage:
    python3 training/evaluate_models.py \
        --base-model Qwen/Qwen2.5-1.5B-Instruct \
        --adapter-dir models/jarvis_lora_adapter
"""

import argparse
import gc
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jarvis.llm.client import LocalLoRAProvider


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def parse_react_output(text: str) -> dict:
    """Parse Thought / Action / Action Input (JSON) / Final Answer from model text."""
    lower = text.lower()
    has_thought = "thought:" in lower
    has_final = "final answer:" in lower

    if has_final:
        fa_idx = lower.find("final answer:")
        final_body = text[fa_idx + len("final answer:"):].strip()
        has_structure = ("- [ ]" in final_body) or ("###" in final_body)
        return {
            "kind": "final_answer",
            "has_thought": has_thought,
            "action": "Final Answer",
            "json_valid": True,
            "format_valid": has_final and has_structure,
            "body": final_body,
        }

    a_idx = lower.find("action:")
    ai_idx = lower.find("action input:")
    action = None
    json_valid = False

    if a_idx != -1:
        end = ai_idx if ai_idx > a_idx else len(text)
        raw_action = text[a_idx + len("action:"):end].strip()
        raw_action = re.sub(r"[`*\[\]]", "", raw_action).strip()
        action = raw_action.split("\n")[0].split("(")[0].strip()

    if ai_idx != -1:
        raw_args = text[ai_idx + len("action input:"):].strip().split("\n\n")[0].strip()
        raw_args = re.sub(r"```(?:json)?", "", raw_args).strip().rstrip("`").strip()
        try:
            parsed = json.loads(raw_args)
            json_valid = isinstance(parsed, dict)
        except json.JSONDecodeError:
            match = re.search(r"\{[^{}]*\}", raw_args, re.DOTALL)
            if match:
                try:
                    parsed = json.loads(match.group())
                    json_valid = isinstance(parsed, dict)
                except json.JSONDecodeError:
                    json_valid = False

    return {
        "kind": "tool_call" if action else "unstructured",
        "has_thought": has_thought,
        "action": action,
        "json_valid": json_valid,
        "format_valid": has_thought and bool(action) and json_valid,
        "body": text,
    }


def score_prediction(sample: dict, prediction_text: str) -> dict:
    """
    Grade one model prediction against the sample's ground-truth eval_meta.
    Identical rubric applied to both Pretrained and Student-Trained LoRA models.
    """
    meta = sample["eval_meta"]
    parsed = parse_react_output(prediction_text)
    pred_lower = prediction_text.lower()

    format_valid = bool(parsed["format_valid"])
    expected_action = meta["expected_action"]
    action_match = (parsed["action"] == expected_action)

    req = meta.get("required_keywords", [])
    forb = meta.get("forbidden_keywords", [])

    req_hits = sum(1 for kw in req if kw.lower() in pred_lower)
    req_ratio = (req_hits / len(req)) if req else 1.0
    no_forbidden = not any(kw.lower() in pred_lower for kw in forb)

    dedup_ok = True
    if meta.get("dedup_title"):
        title_lower = meta["dedup_title"].lower()
        scheduled_lines = [
            ln for ln in prediction_text.splitlines()
            if "- [ ]" in ln and title_lower in ln.lower()
        ]
        dedup_ok = (len(scheduled_lines) == 1)

    grounded = (req_ratio == 1.0) and no_forbidden and dedup_ok
    composite = (
        (30.0 if format_valid else 0.0)
        + (35.0 if action_match else 0.0)
        + (35.0 * req_ratio if (no_forbidden and dedup_ok) else 0.0)
    )

    return {
        "format_valid": format_valid,
        "action_match": action_match,
        "grounded": grounded,
        "no_forbidden": no_forbidden,
        "dedup_ok": dedup_ok,
        "composite_score": round(composite, 2),
        "predicted_action": parsed["action"],
    }


def aggregate_scores(scored_items: list[dict]) -> dict:
    """Compute overall and per-scenario summary metrics."""
    n = max(1, len(scored_items))
    overall = {
        "total_cases": len(scored_items),
        "format_valid_pct": round(100.0 * sum(1 for x in scored_items if x["format_valid"]) / n, 2),
        "action_accuracy_pct": round(100.0 * sum(1 for x in scored_items if x["action_match"]) / n, 2),
        "task_grounding_pct": round(100.0 * sum(1 for x in scored_items if x["grounded"]) / n, 2),
        "mean_composite_score": round(sum(x["composite_score"] for x in scored_items) / n, 2),
    }
    by_scenario: dict[str, dict] = {}
    scenarios = sorted({x["scenario"] for x in scored_items})
    for sc in scenarios:
        sub = [x for x in scored_items if x["scenario"] == sc]
        m = max(1, len(sub))
        by_scenario[sc] = {
            "cases": len(sub),
            "format_valid_pct": round(100.0 * sum(1 for x in sub if x["format_valid"]) / m, 2),
            "action_accuracy_pct": round(100.0 * sum(1 for x in sub if x["action_match"]) / m, 2),
            "task_grounding_pct": round(100.0 * sum(1 for x in sub if x["grounded"]) / m, 2),
            "mean_composite_score": round(sum(x["composite_score"] for x in sub) / m, 2),
        }
    return {"overall": overall, "by_scenario": by_scenario}


def save_comparison_plot(report: dict, out_png: Path) -> bool:
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        return False

    pre = report["pretrained_baseline"]["overall"]
    lora = report["student_trained_lora"]["overall"]
    labels = ["Format Validity (%)", "Tool/Action Acc (%)", "Task Grounding (%)", "Composite Score"]
    pre_vals = [pre["format_valid_pct"], pre["action_accuracy_pct"], pre["task_grounding_pct"], pre["mean_composite_score"]]
    lora_vals = [lora["format_valid_pct"], lora["action_accuracy_pct"], lora["task_grounding_pct"], lora["mean_composite_score"]]

    x = np.arange(len(labels))
    width = 0.35
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    b1 = ax.bar(x - width / 2, pre_vals, width, label="Pretrained Base Model", color="#94a3b8")
    b2 = ax.bar(x + width / 2, lora_vals, width, label="Student-Trained LoRA", color="#2563eb")
    ax.set_ylabel("Score / Rate (%)")
    ax.set_title(f"Held-Out Test Evaluation: Pretrained vs. LoRA ({report['base_model']})")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=10)
    ax.set_ylim(0, 112)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)
    return True


def run_evaluation(args: argparse.Namespace) -> dict:
    import torch

    adapter_cfg = Path(args.adapter_dir) / "adapter_config.json"
    if not adapter_cfg.exists():
        raise FileNotFoundError(
            f"Local LoRA adapter not found at '{adapter_cfg}'. "
            f"Run training/train_lora.py (Step 4) first and confirm it saved without errors."
        )

    test_path = Path(args.test_file)
    samples = load_jsonl(test_path)
    if args.limit and args.limit > 0:
        samples = samples[: args.limit]

    print(f"[Eval] Loaded {len(samples)} held-out test cases from {test_path}")

    pre_scores, lora_scores = [], []
    pre_outputs, lora_outputs = [], []
    t0 = time.time()

    # Pass 1: Evaluate unmodified Pretrained Base Model, then free VRAM
    pretrained = LocalLoRAProvider(base_model=args.base_model, use_adapter=False, max_new_tokens=args.max_new_tokens)
    for idx, sample in enumerate(samples, start=1):
        pre_resp = pretrained.chat(sample["messages"], temperature=0.0)
        pre_outputs.append(pre_resp.content)
        s_pre = score_prediction(sample, pre_resp.content)
        s_pre["scenario"] = sample["scenario"]
        pre_scores.append(s_pre)
        if idx % 15 == 0 or idx == len(samples):
            print(f"  [Pretrained] {idx}/{len(samples)} complete...")

    del pretrained
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Pass 2: Evaluate Student-Trained LoRA Model
    lora_model = LocalLoRAProvider(
        base_model=args.base_model,
        adapter_dir=args.adapter_dir,
        use_adapter=True,
        max_new_tokens=args.max_new_tokens,
    )
    for idx, sample in enumerate(samples, start=1):
        lora_resp = lora_model.chat(sample["messages"], temperature=0.0)
        lora_outputs.append(lora_resp.content)
        s_lora = score_prediction(sample, lora_resp.content)
        s_lora["scenario"] = sample["scenario"]
        lora_scores.append(s_lora)
        if idx % 15 == 0 or idx == len(samples):
            print(f"  [LoRA Model] {idx}/{len(samples)} complete...")

    del lora_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    prediction_rows = [
        {
            "id": sample["id"],
            "scenario": sample["scenario"],
            "turn_type": sample["turn_type"],
            "expected_action": sample["eval_meta"]["expected_action"],
            "pretrained_output": pre_out,
            "pretrained_metrics": s_pre,
            "lora_output": lora_out,
            "lora_metrics": s_lora,
        }
        for sample, pre_out, s_pre, lora_out, s_lora in zip(samples, pre_outputs, pre_scores, lora_outputs, lora_scores)
    ]

    report = {
        "timestamp": datetime.now().isoformat(),
        "evaluation_mode": "real_inference_held_out_test",
        "is_simulated": False,
        "base_model": args.base_model,
        "adapter_dir": args.adapter_dir,
        "test_file": str(test_path),
        "duration_seconds": round(time.time() - t0, 2),
        "pretrained_baseline": aggregate_scores(pre_scores),
        "student_trained_lora": aggregate_scores(lora_scores),
    }

    out_json = Path(args.out_json)
    out_preds = Path(args.out_preds)
    out_plot = Path(args.out_plot)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with out_preds.open("w", encoding="utf-8") as f:
        for row in prediction_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    save_comparison_plot(report, out_plot)
    print("\n=== REAL MODEL COMPARISON (HELD-OUT TEST SET) ===")
    print("Pretrained :", json.dumps(report["pretrained_baseline"]["overall"]))
    print("LoRA Model :", json.dumps(report["student_trained_lora"]["overall"]))
    print(f"Saved report -> {out_json}")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter-dir", default="models/jarvis_lora_adapter")
    parser.add_argument("--test-file", default="data/training/test.jsonl")
    parser.add_argument("--out-json", default="logs/real_model_comparison.json")
    parser.add_argument("--out-preds", default="logs/real_model_predictions.jsonl")
    parser.add_argument("--out-plot", default="logs/pretrained_vs_lora_comparison.png")
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    run_evaluation(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
