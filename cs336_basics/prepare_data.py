import argparse
import json
import os
import time
import numpy as np
from cs336_basics.bpe import Tokenizer, train_bpe


def save_tokenizer(vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]], out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    vocab_path = os.path.join(out_dir, "vocab.json")
    merges_path = os.path.join(out_dir, "merges.jsonl")

    # Save as latin1 so arbitrary byte values 0..255 survive JSON serialization losslessly
    with open(vocab_path, "w", encoding="utf-8") as vf:
        json.dump({str(k): v.decode("latin1") for k, v in vocab.items()}, vf)

    with open(merges_path, "w", encoding="utf-8") as mf:
        for p1, p2 in merges:
            mf.write(json.dumps([p1.decode("latin1"), p2.decode("latin1")]) + "\n")

    print(f"Saved tokenizer to {out_dir}/")


def encode_file_to_npy(tokenizer: Tokenizer, txt_path: str, npy_path: str):
    t0 = time.time()
    token_ids = []
    with open(txt_path, "r", encoding="utf-8") as f:
        for tid in tokenizer.encode_iterable(f):
            token_ids.append(tid)
    arr = np.array(token_ids, dtype=np.uint16)
    np.save(npy_path, arr)
    print(f"Encoded {txt_path} -> {npy_path} ({len(arr):,} tokens in {time.time() - t0:.1f}s)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_txt", type=str, required=True)
    parser.add_argument("--val_txt", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="/content/drive/MyDrive/cs336_data")
    parser.add_argument("--vocab_size", type=int, default=10000)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    special_tokens = ["<|endoftext|>"]

    # 1. Train BPE tokenizer on the training text
    print(f"Training BPE tokenizer (vocab_size={args.vocab_size}) on {args.train_txt}...")
    t0 = time.time()
    vocab, merges = train_bpe(args.train_txt, args.vocab_size, special_tokens)
    print(f"BPE training finished in {time.time() - t0:.1f}s")
    save_tokenizer(vocab, merges, os.path.join(args.out_dir, "tokenizer"))

    # 2. Encode train & val datasets to uint16 .npy arrays
    tokenizer = Tokenizer(vocab=vocab, merges=merges, special_tokens=special_tokens)
    encode_file_to_npy(tokenizer, args.val_txt, os.path.join(args.out_dir, "val.npy"))
    encode_file_to_npy(tokenizer, args.train_txt, os.path.join(args.out_dir, "train.npy"))


if __name__ == "__main__":
    main()