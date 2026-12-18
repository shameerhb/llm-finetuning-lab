# Fine-tune DistilBERT on SST-2 (movie review sentences, positive / negative)
# Plain PyTorch training loop, no Hugging Face Trainer.
#
# full run (Colab / Kaggle T4):   python train_sst2.py
# quick check that things work:  python train_sst2.py --train_samples 2000 --epochs 1

import argparse
import json
import os
import random
import time

import matplotlib
matplotlib.use("Agg")  # running as a script, so just save the png, don't try to show it
import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

LABELS = ["negative", "positive"]

# a few sentences of my own, to see before vs after with my own eyes
MY_SENTENCES = [
    "This movie was an absolute joy to watch.",
    "A boring, lifeless mess with terrible acting.",
    "Not bad at all, I actually enjoyed it.",
    "I wanted to love it, but the second half drags badly.",
]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()  # turns off dropout
    correct, total, loss_sum = 0, 0, 0.0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        n = batch["labels"].size(0)
        loss_sum += out.loss.item() * n
        preds = out.logits.argmax(dim=-1)
        correct += (preds == batch["labels"]).sum().item()
        total += n
    model.train()
    return correct / total, loss_sum / total


@torch.no_grad()
def predict(model, tokenizer, sentences, device):
    model.eval()
    enc = tokenizer(sentences, padding=True, truncation=True, return_tensors="pt").to(device)
    probs = torch.softmax(model(**enc).logits, dim=-1)
    model.train()
    rows = []
    for s, p in zip(sentences, probs):
        i = p.argmax().item()
        rows.append({"sentence": s, "pred": LABELS[i], "confidence": round(p[i].item(), 3)})
    return rows


def plot_loss(losses, path, window=50):
    plt.figure(figsize=(8, 4))
    plt.plot(losses, alpha=0.3, label="loss per step")
    if len(losses) >= window:
        smooth = np.convolve(losses, np.ones(window) / window, mode="valid")
        plt.plot(range(window - 1, len(losses)), smooth, label=f"moving avg ({window} steps)")
    plt.xlabel("training step")
    plt.ylabel("cross-entropy loss")
    plt.title("DistilBERT on SST-2 - training loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="distilbert-base-uncased")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--warmup", type=float, default=0.1, help="fraction of total steps used for lr warmup")
    parser.add_argument("--train_samples", type=int, default=None, help="use only N training rows, for quick tests")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="outputs")
    parser.add_argument("--save_model", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    print("device:", gpu_name)

    # ---------------- data ----------------
    # SST-2 test labels are not public, so the validation split (872 rows) is my test set.
    # I don't tune anything on it, I only report numbers on it.
    raw = load_dataset("nyu-mll/glue", "sst2")
    train_raw = raw["train"].shuffle(seed=args.seed)
    if args.train_samples:
        train_raw = train_raw.select(range(args.train_samples))
    test_raw = raw["validation"]
    print(f"train rows: {len(train_raw)}, test rows: {len(test_raw)}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    def tokenize(batch):
        # no padding here, the collator pads each batch only up to its own longest sentence
        return tokenizer(batch["sentence"], truncation=True, max_length=args.max_len)

    train_ds = train_raw.map(tokenize, batched=True, remove_columns=["sentence", "idx"])
    test_ds = test_raw.map(tokenize, batched=True, remove_columns=["sentence", "idx"])
    # the model's forward() takes the targets as "labels", so rename
    train_ds = train_ds.rename_column("label", "labels")
    test_ds = test_ds.rename_column("label", "labels")

    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collator)
    test_loader = DataLoader(test_ds, batch_size=64, collate_fn=collator)

    # ---------------- model ----------------
    # pretrained DistilBERT body + a brand new classification head (random weights, 2 outputs)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2)
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_params / 1e6:.1f}M")

    # before training: the head is random, so expect something close to a coin toss
    acc_before, loss_before = evaluate(model, test_loader, device)
    preds_before = predict(model, tokenizer, MY_SENTENCES, device)
    print(f"BEFORE training: test acc {acc_before:.4f}, test loss {loss_before:.4f}")

    # ---------------- optimizer + lr schedule ----------------
    # weight decay only on the big weight matrices, not on biases and LayerNorm (those are 1-D)
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr,
    )
    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(args.warmup * total_steps)
    # lr goes 0 -> 2e-5 during warmup, then straight line down to 0 by the last step
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    # mixed precision: T4 is much faster in fp16. GradScaler stops tiny fp16 gradients becoming zero.
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # ---------------- training loop ----------------
    losses = []
    history = []
    model.train()  # dropout on
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.time()

    for epoch in range(args.epochs):
        pbar = tqdm(train_loader, desc=f"epoch {epoch + 1}/{args.epochs}")
        for step, batch in enumerate(pbar):
            batch = {k: v.to(device) for k, v in batch.items()}

            with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
                out = model(**batch)  # labels are inside batch, so the model also returns the loss
                loss = out.loss

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)  # bring grads back to real scale before clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            losses.append(loss.item())
            if step % 50 == 0:
                pbar.set_postfix(loss=f"{np.mean(losses[-50:]):.3f}", lr=f"{scheduler.get_last_lr()[0]:.1e}")

        acc, test_loss = evaluate(model, test_loader, device)
        history.append({"epoch": epoch + 1, "test_acc": round(acc, 4), "test_loss": round(test_loss, 4)})
        print(f"epoch {epoch + 1}: test acc {acc:.4f}, test loss {test_loss:.4f}")

    train_minutes = (time.time() - start) / 60
    peak_mem_gb = torch.cuda.max_memory_allocated() / 1024**3 if device == "cuda" else None

    # ---------------- results ----------------
    acc_after, loss_after = history[-1]["test_acc"], history[-1]["test_loss"]
    preds_after = predict(model, tokenizer, MY_SENTENCES, device)
    plot_loss(losses, os.path.join(args.out, "loss_curve.png"))

    results = {
        "model": args.model,
        "device": gpu_name,
        "parameters_millions": round(n_params / 1e6, 1),
        "train_rows": len(train_ds),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "total_steps": total_steps,
        "acc_before": round(acc_before, 4),
        "acc_after": acc_after,
        "loss_before": round(loss_before, 4),
        "loss_after": loss_after,
        "train_minutes": round(train_minutes, 1),
        "peak_gpu_mem_gb": round(peak_mem_gb, 2) if peak_mem_gb else None,
        "per_epoch": history,
        "my_sentences_before": preds_before,
        "my_sentences_after": preds_after,
    }
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"\ntraining time: {train_minutes:.1f} min", end="")
    print(f", peak GPU memory: {peak_mem_gb:.2f} GB" if peak_mem_gb else "")

    # small table I can paste straight into the README
    print("\n| | test accuracy | test loss |")
    print("|---|---|---|")
    print(f"| before fine-tuning | {acc_before:.2%} | {loss_before:.3f} |")
    print(f"| after fine-tuning | {acc_after:.2%} | {loss_after:.3f} |")

    print("\nmy own sentences:")
    for b, a in zip(preds_before, preds_after):
        print(f"  {b['sentence']}")
        print(f"    before: {b['pred']} ({b['confidence']})   after: {a['pred']} ({a['confidence']})")

    if args.save_model:
        model.save_pretrained(os.path.join(args.out, "model"))
        tokenizer.save_pretrained(os.path.join(args.out, "model"))
        print("model saved to", os.path.join(args.out, "model"))

    print("\nsaved:", os.path.join(args.out, "loss_curve.png"), "and", os.path.join(args.out, "results.json"))


if __name__ == "__main__":
    main()