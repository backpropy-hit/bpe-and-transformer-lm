# BPE Tokenizer & Transformer Language Model from Scratch

A PyTorch implementation of a byte-level Byte-Pair Encoding (BPE) tokenizer and a decoder-only Transformer language model, built from scratch without high-level `torch.nn` layer shortcuts (based on Stanford CS336 Assignment 1).

## Highlights
* **Byte-Level BPE Tokenizer (`cs336_basics/bpe.py`):**
  * Regex pre-tokenization (`GPT2_PAT`) and special-token boundary preservation (`<|endoftext|>`).
  * Incremental pair-frequency tracking with a reverse word index and lexicographic tie-breaking.
  * Streaming `encode_iterable()` and UTF-8 safe `decode()` with `errors="replace"`.
* **Modern Transformer Architecture (`cs336_basics/layers.py`):**
  * Pre-norm `TransformerBlock` with `RMSNorm` and `SwiGLU` feed-forward networks.
  * `RotaryPositionalEmbedding` (RoPE) applied to queries and keys.
  * `CausalMultiHeadSelfAttention` using `einops` and scaled dot-product attention with causal masking.
* **Training & Inference (`cs336_basics/train_utils.py`, `train.py`, `generate.py`):**
  * Numerically stable `cross_entropy` (log-sum-exp trick).
  * `AdamW` optimizer with decoupled weight decay, cosine LR schedule with warmup, and global $l_2$ gradient clipping.
  * Checkpoint save/resume and autoregressive generation with temperature and top-$p$ (nucleus) sampling.

## Verification
Unit tests verified across local (Windows) and Colab (Linux) runtimes:
* `tests/test_model.py` — 13/13 passed
* `tests/test_nn_utils.py`, `test_optimizer.py`, `test_data.py`, `test_serialization.py` — 7/7 passed
* `tests/test_train_bpe.py` — 3/3 passed
* `tests/test_tokenizer.py` — 24 passed, 1 expected xfail (`test_encode_memory_usage`)

## TinyStories Training Results
Trained on a 50 MB slice of `TinyStoriesV2-GPT4` (`vocab_size=10000`, `context_length=256`, `d_model=512`, `d_ff=1344`, `num_layers=4`, `num_heads=16`, `batch_size=64`, `max_steps=5000`) on a Google Colab T4 GPU:
* Loss dropped from ~9.25 (matching $\ln(10000) \approx 9.21$) to **~1.30 train / ~1.74 val**.

![Training and Validation Loss Curve](assets/loss_curve.png)

### Sample Generation
**Prompt:** `Once upon a time, a friendly robot`

> Once upon a time, a friendly robot named Tim lived in a small house. Tim loved to play with his friends, the birds, and the bugs.
> One day, Tim found a big, red ball. He thought it would be fun to play with it. So, he picked it up and started to play with it. He threw it up in the air, and it went higher and higher.
> As Tim played with the big, red ball, he met a new friend named Sue. Sue saw the big, red ball and said, "Wow, that is a great big, red ball! Can we play with it?" Tim smiled and said, "Yes, let's play together!" So Tim and Sue played with the big, red ball all day long. `<|endoftext|>`

## Repository Structure
```text
cs336_basics/
├── bpe.py           # Byte-level BPE training & Tokenizer class
├── layers.py        # Linear, Embedding, RMSNorm, SwiGLU, RoPE, Attention, TransformerLM
├── train_utils.py   # cross_entropy, AdamW, cosine LR, grad clipping, batching, checkpoints
├── prepare_data.py  # BPE training + uint16 .npy dataset serialization
├── train.py         # CLI training loop with CSV logging & resuming
└── generate.py      # Temperature + top-p text generation
```

## Quick Start
```bash
# Run unit tests
pytest tests/test_model.py tests/test_nn_utils.py tests/test_optimizer.py tests/test_data.py tests/test_serialization.py tests/test_train_bpe.py

# Prepare data
python -m cs336_basics.prepare_data --train_txt data/train.txt --val_txt data/val.txt --out_dir data/out

# Train
python -m cs336_basics.train --train_data data/out/train.npy --val_data data/out/val.npy --out_dir checkpoints

# Generate
python -m cs336_basics.generate --ckpt checkpoints/ckpt_step_5000.pt --tokenizer_dir data/out/tokenizer --prompt "Once upon a time"
```

## Architectural Ablations (1,500 steps)
Controlled single-change ablations run via `cs336_basics/ablate.py` on the same 50 MB TinyStories slice (`batch_size=64`, `context_length=256`, `max_lr=1e-3`, `min_lr=1e-4`, `seed=42`):

| Variant | Final Train Loss | Final Val Loss | Δ vs. Baseline (Val) |
| :--- | :---: | :---: | :---: |
| Baseline (Pre-Norm + RoPE + SwiGLU) | 1.7287 | 1.8598 | — |
| Post-Norm (vs. Pre-Norm) | 1.7173 | 1.8449 | -0.0149 |
| No RMSNorm | 1.6745 | 1.8643 | +0.0045 |
| SiLU FFN (`d_ff=2048`, vs. SwiGLU) | 1.8327 | 1.9268 | +0.0670 |
| No RoPE | 1.8642 | 1.9545 | +0.0947 |

![Architectural Ablation Curves](assets/ablation_curve.png)

**Key takeaways:**
* Removing **RoPE** caused the largest drop in validation loss (+0.0947), confirming the importance of explicit positional encoding.
* Replacing **SwiGLU** with an ungated parameter-matched **SiLU FFN** degraded validation loss by +0.0670.
* At 4 layers with cosine warmup and gradient clipping, **Post-Norm** and **No RMSNorm** remained stable; No RMSNorm achieved the lowest train loss (1.6745) but generalized worse than baseline.
