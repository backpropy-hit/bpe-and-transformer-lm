import argparse
import csv
import math
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cs336_basics.train_utils import (
    AdamW,
    cross_entropy,
    get_batch,
    get_lr_cosine_schedule,
    gradient_clipping,
)


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x / rms * self.weight).to(dtype)


class RoPE(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int):
        super().__init__()
        freqs = 1.0 / (theta ** (torch.arange(0, d_k, 2).float() / d_k))
        t = torch.arange(max_seq_len).float()
        angles = torch.outer(t, freqs)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, H, T, d_k)
        T = x.size(2)
        cos = self.cos[:T].unsqueeze(0).unsqueeze(0)
        sin = self.sin[:T].unsqueeze(0).unsqueeze(0)
        x1, x2 = x[..., ::2], x[..., 1::2]
        out1 = x1 * cos - x2 * sin
        out2 = x1 * sin + x2 * cos
        return torch.stack((out1, out2), dim=-1).flatten(-2)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class SiLUFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)))


class CausalAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, max_seq_len: int, use_rope: bool, rope_theta: float = 10000.0):
        super().__init__()
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.rope = RoPE(rope_theta, self.d_k, max_seq_len) if use_rope else None
        mask = torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool))
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.num_heads, self.d_k).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.d_k).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.d_k).transpose(1, 2)

        if self.rope is not None:
            q = self.rope(q)
            k = self.rope(k)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)
        scores = scores.masked_fill(~self.causal_mask[:T, :T], float("-inf"))
        attn = F.softmax(scores, dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)


class AblationBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        max_seq_len: int,
        norm_mode: str,
        use_rope: bool,
        ffn_type: str,
    ):
        super().__init__()
        self.norm_mode = norm_mode  # "pre", "post", "none"
        self.ln1 = RMSNorm(d_model) if norm_mode != "none" else nn.Identity()
        self.ln2 = RMSNorm(d_model) if norm_mode != "none" else nn.Identity()
        self.attn = CausalAttention(d_model, num_heads, max_seq_len, use_rope=use_rope)
        self.ffn = SwiGLU(d_model, d_ff) if ffn_type == "swiglu" else SiLUFFN(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.norm_mode == "pre":
            x = x + self.attn(self.ln1(x))
            x = x + self.ffn(self.ln2(x))
        elif self.norm_mode == "post":
            x = self.ln1(x + self.attn(x))
            x = self.ln2(x + self.ffn(x))
        else:  # none
            x = x + self.attn(x)
            x = x + self.ffn(x)
        return x


class AblationLM(nn.Module):
    def __init__(
        self,
        vocab_size: int = 10000,
        context_length: int = 256,
        d_model: int = 512,
        num_layers: int = 4,
        num_heads: int = 16,
        d_ff: int = 1344,
        norm_mode: str = "pre",
        use_rope: bool = True,
        ffn_type: str = "swiglu",
    ):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([
            AblationBlock(d_model, num_heads, d_ff, context_length, norm_mode, use_rope, ffn_type)
            for _ in range(num_layers)
        ])
        self.ln_final = RMSNorm(d_model) if norm_mode != "none" else nn.Identity()
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.token_emb(x)
        for blk in self.blocks:
            h = blk(h)
        return self.lm_head(self.ln_final(h))


@torch.no_grad()
def eval_loss(model, val_data, batch_size, context_length, device, eval_batches=20):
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
    parser.add_argument("--name", type=str, required=True)
    parser.add_argument("--train_data", type=str, default="/content/data/train.npy")
    parser.add_argument("--val_data", type=str, default="/content/data/val.npy")
    parser.add_argument("--out_dir", type=str, default="/content/drive/MyDrive/cs336_ablations")
    parser.add_argument("--norm_mode", choices=["pre", "post", "none"], default="pre")
    parser.add_argument("--use_rope", action="store_true")
    parser.add_argument("--ffn_type", choices=["swiglu", "silu"], default="swiglu")
    parser.add_argument("--d_ff", type=int, default=1344)
    parser.add_argument("--max_steps", type=int, default=1500)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--context_length", type=int, default=256)
    parser.add_argument("--max_lr", type=float, default=1e-3)
    parser.add_argument("--min_lr", type=float, default=1e-4)
    parser.add_argument("--eval_interval", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    os.makedirs(args.out_dir, exist_ok=True)
    log_path = os.path.join(args.out_dir, f"{args.name}.csv")

    train_data = np.load(args.train_data, mmap_mode="r")
    val_data = np.load(args.val_data, mmap_mode="r")

    model = AblationLM(
        d_ff=args.d_ff,
        norm_mode=args.norm_mode,
        use_rope=args.use_rope,
        ffn_type=args.ffn_type,
    ).to(device)
    optimizer = AdamW(model.parameters(), lr=args.max_lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== [{args.name}] params={n_params:,} | norm={args.norm_mode} | rope={args.use_rope} | ffn={args.ffn_type} (d_ff={args.d_ff}) ===")

    t0 = time.time()
    warmup_steps = max(1, int(0.05 * args.max_steps))

    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "time_s", "train_loss", "val_loss"])

        for step in range(args.max_steps):
            lr = get_lr_cosine_schedule(step, args.max_lr, args.min_lr, warmup_steps, args.max_steps)
            for g in optimizer.param_groups:
                g["lr"] = lr

            x, y = get_batch(train_data, args.batch_size, args.context_length, device)
            logits = model(x)
            loss = cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))

            if torch.isnan(loss) or torch.isinf(loss):
                print(f"step {step:4d} | DIVERGED (NaN/Inf)")
                writer.writerow([step, f"{time.time()-t0:.1f}", "nan", "nan"])
                break

            optimizer.zero_grad()
            loss.backward()
            gradient_clipping(model.parameters(), 1.0)
            optimizer.step()

            if step % args.eval_interval == 0 or step == args.max_steps - 1:
                vloss = eval_loss(model, val_data, args.batch_size, args.context_length, device)
                elapsed = time.time() - t0
                print(f"step {step:4d} | {elapsed:5.1f}s | train {loss.item():.4f} | val {vloss:.4f}")
                writer.writerow([step, f"{elapsed:.1f}", f"{loss.item():.4f}", f"{vloss:.4f}"])
                f.flush()


if __name__ == "__main__":
    main()
