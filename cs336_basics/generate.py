import argparse
import torch

from cs336_basics.bpe import Tokenizer
from cs336_basics.layers import TransformerLM, softmax


@torch.no_grad()
def generate(
    model: TransformerLM,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int = 256,
    temperature: float = 0.8,
    top_p: float = 0.9,
    device: str = "cpu",
) -> str:
    model.eval()
    eos_id = tokenizer.byte_to_id.get(b"<|endoftext|>", None)
    ids = tokenizer.encode(prompt)
    x = torch.tensor([ids], dtype=torch.long, device=device)

    for _ in range(max_new_tokens):
        x_cond = x[:, -256:]  # keep within context_length
        logits = model(x_cond)[:, -1, :] / max(temperature, 1e-6)
        probs = softmax(logits, dim=-1).squeeze(0)

        # Nucleus (top-p) sampling
        if top_p < 1.0:
            sorted_probs, sorted_indices = torch.sort(probs, descending=True)
            cum_probs = torch.cumsum(sorted_probs, dim=-1)
            mask = (cum_probs - sorted_probs) > top_p
            sorted_probs[mask] = 0.0
            sorted_probs /= sorted_probs.sum()
            next_idx = torch.multinomial(sorted_probs, num_samples=1)
            next_token = sorted_indices[next_idx]
        else:
            next_token = torch.multinomial(probs, num_samples=1)

        token_id = next_token.item()
        x = torch.cat([x, next_token.view(1, 1)], dim=1)
        if eos_id is not None and token_id == eos_id:
            break

    return tokenizer.decode(x[0].tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--tokenizer_dir", type=str, required=True)
    parser.add_argument("--prompt", type=str, default="Once upon a time, there was a little")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    tokenizer = Tokenizer.from_files(
        f"{args.tokenizer_dir}/vocab.json",
        f"{args.tokenizer_dir}/merges.jsonl",
        special_tokens=["<|endoftext|>"],
    )
    model = TransformerLM(
        vocab_size=10000, context_length=256, d_model=512,
        num_layers=4, num_heads=16, d_ff=1344, rope_theta=10000.0, device=args.device
    )
    ckpt = torch.load(args.ckpt, map_location=args.device)
    model.load_state_dict(ckpt["model_state_dict"])

    print(generate(model, tokenizer, args.prompt, args.max_new_tokens, args.temperature, args.top_p, args.device))


if __name__ == "__main__":
    main()