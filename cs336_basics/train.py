import argparse
import csv
import os
import time
import numpy as np
import torch

from cs336_basics.layers import TransformerLM
from cs336_basics.train_utils import (
    AdamW,
    cross_entropy,
    get_batch,
    get_lr_cosine_schedule,
    gradient_clipping,
    load_checkpoint,
    save_checkpoint,
)


@torch.no_grad()
def estimate_val_loss(
    model: TransformerLM,
    val_data: np.ndarray,
    batch_size: int,
    context_length: int,
    device: str,
    eval_batches: int = 20,
) -> float:
    model.eval()
    losses = []
    for _ in range(eval_batches):
        x, y = get_batch(val_data, batch_size, context_length, device)
        logits = model(x)
        loss = cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_data", type=str, required=True)
    parser.add_argument("--val_data", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="checkpoints")
    parser.add_argument("--resume_from", type=str, default=None)

    # Default CS336 TinyStories 17M model config
    parser.add_argument("--vocab_size", type=int, default=10000)
    parser.add_argument("--context_length", type=int, default=256)
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--d_ff", type=int, default=1344)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--num_heads", type=int, default=16)
    parser.add_argument("--rope_theta", type=float, default=10000.0)

    # Training hyperparameters
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--max_steps", type=int, default=5000)
    parser.add_argument("--max_lr", type=float, default=3e-4)
    parser.add_argument("--min_lr", type=float, default=3e-5)
    parser.add_argument("--warmup_steps", type=int, default=250)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--eval_interval", type=int, default=250)
    parser.add_argument("--save_interval", type=int, default=500)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    log_path = os.path.join(args.out_dir, "train_log.csv")

    train_data = np.load(args.train_data, mmap_mode="r")
    val_data = np.load(args.val_data, mmap_mode="r")

    model = TransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        rope_theta=args.rope_theta,
        device=args.device,
    )
    optimizer = AdamW(
        model.parameters(),
        lr=args.max_lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=args.weight_decay,
    )

    start_step = 0
    if args.resume_from and os.path.exists(args.resume_from):
        start_step = load_checkpoint(args.resume_from, model, optimizer)
        print(f"Resumed from {args.resume_from} at step {start_step}")

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {total_params:,} | Device: {args.device} | Training steps: {start_step} -> {args.max_steps}")

    # Open CSV log
    write_header = not os.path.exists(log_path) or start_step == 0
    log_file = open(log_path, "a", newline="")
    writer = csv.writer(log_file)
    if write_header:
        writer.writerow(["step", "wall_time_s", "lr", "train_loss", "val_loss"])

    t0 = time.time()
    for step in range(start_step, args.max_steps):
        lr = get_lr_cosine_schedule(step, args.max_lr, args.min_lr, args.warmup_steps, args.max_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr

        x, y = get_batch(train_data, args.batch_size, args.context_length, args.device)
        logits = model(x)
        loss = cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))

        optimizer.zero_grad()
        loss.backward()
        gradient_clipping(model.parameters(), args.max_grad_norm)
        optimizer.step()

        if step % args.eval_interval == 0 or step == args.max_steps - 1:
            elapsed = time.time() - t0
            val_loss = estimate_val_loss(model, val_data, args.batch_size, args.context_length, args.device)
            print(f"step {step:5d} | time {elapsed:6.1f}s | lr {lr:.2e} | train_loss {loss.item():.4f} | val_loss {val_loss:.4f}")
            writer.writerow([step, f"{elapsed:.2f}", f"{lr:.6e}", f"{loss.item():.4f}", f"{val_loss:.4f}"])
            log_file.flush()

        if (step + 1) % args.save_interval == 0 or step == args.max_steps - 1:
            ckpt_path = os.path.join(args.out_dir, f"ckpt_step_{step + 1}.pt")
            save_checkpoint(model, optimizer, step + 1, ckpt_path)
            print(f"Saved checkpoint: {ckpt_path}")

    log_file.close()
    print("Training complete!")


if __name__ == "__main__":
    main()