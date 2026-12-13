"""
JARVIS — Student LoRA Fine-Tuning Script
=========================================
Fine-tunes a compact open-weights instruction LLM (default: Qwen/Qwen2.5-1.5B-Instruct)
using PEFT LoRA on the JARVIS synthetic academic ReAct dataset.

Key Properties:
    - Standard PyTorch + Hugging Face Transformers + PEFT (works on Colab T4 CUDA,
      Apple Silicon MPS, or CPU).
    - Computes supervised fine-tuning loss ONLY on assistant ReAct completions
      (prompt tokens masked with -100).
    - Logs hyperparameters, step-level training loss, per-epoch validation loss,
      and runtime metadata to logs/training_metrics.json and
      models/jarvis_lora_adapter/training_config.json.
    - Generates logs/training_loss_curve.png when matplotlib is available.

Usage:
    # Full training run (recommended on Google Colab T4 GPU):
    python3 training/train_lora.py --base-model Qwen/Qwen2.5-1.5B-Instruct --epochs 3

    # Lighter local run on 16GB Apple Silicon Mac:
    python3 training/train_lora.py --base-model Qwen/Qwen2.5-0.5B-Instruct --epochs 3

    # Data/config validation without downloading weights:
    python3 training/train_lora.py --dry-run
"""

import argparse
import gc
import json
import os
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def load_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def build_supervised_tokens(record: dict, tokenizer: Any, max_length: int) -> dict:
    """
    Tokenize a ReAct sample and mask prompt tokens (-100) so cross-entropy loss
    trains exclusively on the assistant target completion.
    """
    prompt_text = tokenizer.apply_chat_template(
        record["messages"], tokenize=False, add_generation_prompt=True
    )
    full_messages = record["messages"] + [{"role": "assistant", "content": record["target"]}]
    full_text = tokenizer.apply_chat_template(
        full_messages, tokenize=False, add_generation_prompt=False
    )

    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_enc = tokenizer(
        full_text,
        truncation=True,
        max_length=max_length,
        add_special_tokens=False,
    )
    input_ids = full_enc["input_ids"]
    attention_mask = full_enc["attention_mask"]

    prompt_len = min(len(prompt_ids), len(input_ids))
    labels = [-100] * prompt_len + input_ids[prompt_len:]
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def save_loss_plot(metrics: dict, out_png: Path) -> bool:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    step_logs = metrics.get("step_losses", [])
    epoch_logs = metrics.get("epoch_summaries", [])
    if not step_logs:
        return False

    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 4.5))
    steps = [x["step"] for x in step_logs]
    losses = [x["train_loss"] for x in step_logs]
    plt.plot(steps, losses, label="Train Loss (per step)", color="#2563eb", linewidth=1.8)

    if epoch_logs:
        val_steps = [e["end_step"] for e in epoch_logs if e.get("val_loss") is not None]
        val_losses = [e["val_loss"] for e in epoch_logs if e.get("val_loss") is not None]
        if val_steps:
            plt.plot(val_steps, val_losses, "o-", label="Validation Loss (epoch)", color="#dc2626", linewidth=2.2)

    plt.title(f"JARVIS LoRA Training Curve ({metrics.get('base_model', '')})")
    plt.xlabel("Optimizer Step")
    plt.ylabel("Cross-Entropy Loss")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()
    return True


def train(args: argparse.Namespace) -> dict:
    train_path = Path(args.train_file)
    val_path = Path(args.val_file)
    output_dir = Path(args.output_dir)
    metrics_path = Path(args.metrics_file)
    plot_path = Path(args.plot_file)

    train_records = load_jsonl(train_path)
    val_records = load_jsonl(val_path)

    run_config = {
        "timestamp": datetime.now().isoformat(),
        "base_model": args.base_model,
        "train_file": str(train_path),
        "val_file": str(val_path),
        "train_samples": len(train_records),
        "val_samples": len(val_records),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum,
        "effective_batch_size": args.batch_size * args.grad_accum,
        "learning_rate": args.lr,
        "max_length": args.max_length,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "seed": args.seed,
    }

    if args.dry_run:
        print("[Dry Run] Verified dataset files & training configuration:")
        print(json.dumps(run_config, indent=2))
        return run_config

    import numpy as np
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        device = "cuda"
        dtype = torch.float16
        torch.cuda.manual_seed_all(args.seed)
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device = "mps"
        dtype = torch.float32
    else:
        device = "cpu"
        dtype = torch.float32

    run_config["device"] = device
    run_config["dtype"] = str(dtype)
    print(f"[TrainLoRA] Device: {device} | Base Model: {args.base_model}")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    class ReActDataset(Dataset):
        def __init__(self, rows: list[dict]):
            self.items = [build_supervised_tokens(r, tokenizer, args.max_length) for r in rows]

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> dict:
            return self.items[idx]

    def collate_fn(batch: list[dict]) -> dict:
        max_len = max(len(x["input_ids"]) for x in batch)
        pad_id = tokenizer.pad_token_id
        input_ids, attn_masks, labels = [], [], []
        for x in batch:
            pad_n = max_len - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad_id] * pad_n)
            attn_masks.append(x["attention_mask"] + [0] * pad_n)
            labels.append(x["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_masks, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    train_loader = DataLoader(ReActDataset(train_records), batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(ReActDataset(val_records), batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    model = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=dtype)
    model.config.use_cache = False
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=run_config["target_modules"],
    )
    model = get_peft_model(model, lora_cfg)
    model.to(device)
    model.print_trainable_parameters()

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    run_config["trainable_params"] = trainable_params
    run_config["total_params"] = total_params
    run_config["trainable_pct"] = round(100.0 * trainable_params / max(1, total_params), 4)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_opt_steps = max(1, (len(train_loader) * args.epochs) // max(1, args.grad_accum))
    warmup_steps = max(1, int(0.05 * total_opt_steps))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)

    def eval_val_loss() -> float:
        model.eval()
        losses = []
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                out = model(**batch)
                losses.append(float(out.loss.item()))
        model.train()
        return round(sum(losses) / max(1, len(losses)), 4)

    step_losses = []
    epoch_summaries = []
    global_step = 0
    t_start = time.time()
    initial_val_loss = eval_val_loss()
    print(f"[TrainLoRA] Initial Validation Loss (Epoch 0): {initial_val_loss:.4f}")

    model.train()
    for epoch in range(1, args.epochs + 1):
        ep_losses = []
        optimizer.zero_grad()
        for step_idx, batch in enumerate(train_loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss / args.grad_accum
            loss.backward()
            raw_loss = float(out.loss.item())
            ep_losses.append(raw_loss)

            if step_idx % args.grad_accum == 0 or step_idx == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1
                step_losses.append({
                    "step": global_step,
                    "epoch": epoch,
                    "train_loss": round(raw_loss, 4),
                    "lr": round(scheduler.get_last_lr()[0], 8),
                })
                if global_step % 5 == 0 or step_idx == len(train_loader):
                    print(f"  Epoch {epoch}/{args.epochs} | Step {global_step} | Train Loss: {raw_loss:.4f}")

        val_loss = eval_val_loss()
        mean_train = round(sum(ep_losses) / max(1, len(ep_losses)), 4)
        epoch_summaries.append({
            "epoch": epoch,
            "end_step": global_step,
            "mean_train_loss": mean_train,
            "val_loss": val_loss,
        })
        print(f"[TrainLoRA] Epoch {epoch} complete — Mean Train Loss: {mean_train:.4f} | Val Loss: {val_loss:.4f}")

    duration_s = round(time.time() - t_start, 2)

    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    with (output_dir / "training_config.json").open("w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2)

    metrics = {
        **run_config,
        "duration_seconds": duration_s,
        "initial_val_loss": initial_val_loss,
        "final_val_loss": epoch_summaries[-1]["val_loss"] if epoch_summaries else None,
        "epoch_summaries": epoch_summaries,
        "step_losses": step_losses,
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    plot_saved = save_loss_plot(metrics, plot_path)
    print(f"[TrainLoRA] Saved LoRA adapter -> {output_dir}")
    print(f"[TrainLoRA] Saved metrics      -> {metrics_path}")
    if plot_saved:
        print(f"[TrainLoRA] Saved loss plot    -> {plot_path}")

    del model, optimizer, scheduler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--train-file", default="data/training/train.jsonl")
    parser.add_argument("--val-file", default="data/training/val.jsonl")
    parser.add_argument("--output-dir", default="models/jarvis_lora_adapter")
    parser.add_argument("--metrics-file", default="logs/training_metrics.json")
    parser.add_argument("--plot-file", default="logs/training_loss_curve.png")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=640)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
