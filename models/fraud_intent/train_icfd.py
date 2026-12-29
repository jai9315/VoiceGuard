#!/usr/bin/env python3
"""
Train the ICFD (Indian Critical Fraud Detection) multi-label classifier.

Fine-tunes xlm-roberta-base on the ICFD-31k dataset (English / Hinglish)
for the 8 VoiceGuard fraud labels using BCEWithLogitsLoss.

IMPORTANT - DATA SCOPE:
    ICFD-31k covers ENGLISH and HINGLISH only. It does NOT contain
    Telugu-English (te-en) training data. It must never be presented as
    Telugu-English training data; te-en coverage comes from the
    heuristic backend and the E3 language-breakdown evaluation.

Configuration is tuned for a 4 GB VRAM GPU:
    small batch size + gradient accumulation, fp16=True,
    gradient checkpointing, bf16 off, gradient clipping.

CLI flags and MLflow logging are provided.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

DEFAULT_OUTPUT_DIR = "models/fraud_intent/checkpoints"

# Explicit, repeated warning so the data scope can never be mis-stated.
ICFD_SCOPE_WARNING = (
    "ICFD-31k covers ENGLISH and HINGLISH only. It contains NO Telugu-English "
    "(te-en) training data. Do NOT claim ICFD-31k as Telugu-English training "
    "data; te-en support is validated separately in experiments/e2_e3_asr_fraud."
)


def run_training(args: argparse.Namespace) -> dict:
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
    )

    warnings = [ICFD_SCOPE_WARNING]
    for w in warnings:
        print(f"[WARN] {w}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained("xlm-roberta-base")
    model = AutoModelForSequenceClassification.from_pretrained(
        "xlm-roberta-base", num_labels=args.num_labels,
        problem_type="multi_label_classification",
    )
    # 4 GB VRAM: use gradient checkpointing to recompute activations.
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    if device.type == "cuda":
        model.half()  # FP16 weights on GPU
    fp16 = device.type == "cuda" and args.fp16

    def load_dataset(path: str) -> Dataset:
        from torch.utils.data import Dataset as _DS

        class _JSONDataset(_DS):
            def __init__(self, path: str):
                with open(path, "r", encoding="utf-8") as f:
                    rows = json.load(f)
                self.rows = rows

            def __len__(self) -> int:
                return len(self.rows)

            def __getitem__(self, idx: int):
                row = self.rows[idx]
                enc = tokenizer(
                    row["text"], truncation=True, max_length=512,
                    padding="max_length", return_tensors="pt",
                )
                labels = torch.tensor(
                    row["labels"], dtype=torch.float32
                ).unsqueeze(0)
                return {
                    "input_ids": enc["input_ids"][0],
                    "attention_mask": enc["attention_mask"][0],
                    "labels": labels[0],
                }

        return _JSONDataset(path)

    train_ds = load_dataset(args.train_file)
    eval_ds = load_dataset(args.eval_file) if args.eval_file else None

    train_loader = DataLoader(
        train_ds, batch_size=args.per_device_train_batch_size,
        shuffle=True, num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
    )
    eval_loader = (
        DataLoader(
            eval_ds, batch_size=args.per_device_eval_batch_size,
            shuffle=False, num_workers=args.num_workers,
        )
        if eval_ds is not None else None
    )

    from torch.nn import BCEWithLogitsLoss

    loss_fn = BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    total_steps = max(1, len(train_loader) * args.num_epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps
    )
    scaler = torch.cuda.amp.GradScaler() if (fp16 and device.type == "cuda") else None

    model.train()
    global_step = 0
    mlflow_run = None
    try:
        import mlflow
        mlflow.set_experiment("voiceguard_icfd")
        mlflow.set_tracking_uri(args.mlflow_tracking_uri)
        mlflow_run = mlflow.start_run(run_name=args.run_name)
        mlflow.log_params(vars(args))
        mlflow.log_text(ICFD_SCOPE_WARNING, "icfd_data_scope_warning.txt")
    except Exception as exc:  # pragma: no cover - mlflow optional
        warnings.append(f"MLflow logging unavailable: {exc}")

    history = {"train_loss": [], "eval_loss": []}
    accum = max(1, args.gradient_accumulation_steps)
    for epoch in range(args.num_epochs):
        epoch_losses = []
        model.zero_grad()
        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            # Scale loss by accumulation steps so gradients average correctly.
            with torch.autocast(
                device_type="cuda", dtype=torch.float16, enabled=fp16
            ):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = loss_fn(outputs.logits, labels) / accum

            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            epoch_losses.append(float(loss.item() * accum))

            # Step the optimizer every `accum` micro-batches.
            if (step + 1) % accum == 0 or step == len(train_loader) - 1:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), args.max_grad_norm
                    )
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), args.max_grad_norm
                    )
                    optimizer.step()
                model.zero_grad()
                scheduler.step()
                global_step += 1
                if global_step % args.logging_steps == 0:
                    avg = sum(epoch_losses) / len(epoch_losses)
                    history["train_loss"].append(
                        {"step": global_step, "loss": avg}
                    )
                    print(f"[epoch {epoch} step {global_step}] loss={avg:.4f}",
                          flush=True)
                    if mlflow_run is not None:
                        mlflow.log_metric("train_loss_avg", avg, step=global_step)
        epoch_losses.clear()

        if eval_loader is not None:
            model.eval()
            eval_losses = []
            with torch.no_grad():
                for batch in eval_loader:
                    input_ids = batch["input_ids"].to(device)
                    attention_mask = batch["attention_mask"].to(device)
                    labels = batch["labels"].to(device)
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                    eval_losses.append(
                        float(loss_fn(outputs.logits, labels).item())
                    )
            model.train()
            avg_eval = sum(eval_losses) / len(eval_losses)
            history["eval_loss"].append({"epoch": epoch, "loss": avg_eval})
            print(f"[epoch {epoch}] eval_loss={avg_eval:.4f}", flush=True)
            if mlflow_run is not None:
                mlflow.log_metric("eval_loss", avg_eval, step=epoch)

    # Save the checkpoint
    os.makedirs(args.output_dir, exist_ok=True)
    ckpt_dir = Path(args.output_dir) / args.run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.cpu().float()
    model.save_pretrained(str(ckpt_dir))
    tokenizer.save_pretrained(str(ckpt_dir))
    print(f"[done] checkpoint saved to {ckpt_dir}", flush=True)

    if mlflow_run is not None:
        mlflow.log_artifacts(str(ckpt_dir))
        mlflow.log_params({"checkpoint_dir": str(ckpt_dir)})
        mlflow.end_run()

    return {
        "checkpoint_dir": str(ckpt_dir),
        "scope_warning": ICFD_SCOPE_WARNING,
        "history": history,
        "gpu": "cuda" if device.type == "cuda" else "cpu",
        "fp16": fp16,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train ICFD multi-label fraud classifier")
    p.add_argument("--train_file", default="data/icfd_31k/train.json",
                   help="JSONL/JSON dataset with {text, labels[]}")
    p.add_argument("--eval_file", default="data/icfd_31k/eval.json",
                   help="JSONL/JSON eval dataset (optional)")
    p.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR,
                   help="checkpoint output directory")
    p.add_argument("--run_name", default="icfd-xlmr-base")
    p.add_argument("--num_labels", type=int, default=8)
    p.add_argument("--num_epochs", type=int, default=3)
    p.add_argument("--per_device_train_batch_size", type=int, default=2,
                   help="small batch for 4 GB VRAM")
    p.add_argument("--per_device_eval_batch_size", type=int, default=4)
    p.add_argument("--gradient_accumulation_steps", type=int, default=8,
                   help="effective batch = per_device * accumulation")
    p.add_argument("--learning_rate", type=float, default=2e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--warmup_steps", type=int, default=50)
    p.add_argument("--lr_scheduler", default="cosine")
    p.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--gradient_checkpointing", action=argparse.BooleanOptionalAction,
                   default=True)
    p.add_argument("--logging_steps", type=int, default=20)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--mlflow_tracking_uri", default=os.environ.get("MLFLOW_TRACKING_URI", "mlruns"))
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    print(f"[INFO] {ICFD_SCOPE_WARNING}", flush=True)
    # Quick preflight: report GPU VRAM when CUDA is present.
    try:
        import torch
        if torch.cuda.is_available():
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            print(f"[INFO] CUDA GPU VRAM: {vram_gb:.2f} GB", flush=True)
        else:
            print("[WARN] CUDA unavailable - training will run on CPU (very slow)", flush=True)
    except ImportError:
        print("[WARN] torch not installed - training requires torch", flush=True)
        return 1

    try:
        result = run_training(args)
    except Exception as exc:
        print(f"[ERROR] training failed: {exc}", file=sys.stderr, flush=True)
        return 1
    print(f"[DONE] {json.dumps(result, indent=2)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
