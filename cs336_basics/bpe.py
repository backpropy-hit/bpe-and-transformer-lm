from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
import json
import regex as re

GPT2_PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def _get_pairs(word: tuple[bytes, ...]) -> list[tuple[bytes, bytes]]:
    return [(word[i], word[i + 1]) for i in range(len(word) - 1)]


def _merge_word(
    word: tuple[bytes, ...], pair: tuple[bytes, bytes], new_tok: bytes
) -> tuple[bytes, ...]:
    merged = []
    i = 0
    while i < len(word):
        if i < len(word) - 1 and word[i] == pair[0] and word[i + 1] == pair[1]:
            merged.append(new_tok)
            i += 2
        else:
            merged.append(word[i])
            i += 1
    return tuple(merged)


def train_bpe(
    input_path: str,
    vocab_size: int,
    special_tokens: list[str],
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    # 1. Initialize vocabulary with 256 raw bytes + special tokens
    vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    for tok in special_tokens:
        tok_bytes = tok.encode("utf-8")
        if tok_bytes not in vocab.values():
            vocab[len(vocab)] = tok_bytes

    # 2. Read corpus and split on special tokens so merges never cross them
    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read()

    if special_tokens:
        split_pat = "|".join(re.escape(tok) for tok in special_tokens)
        chunks = re.split(split_pat, text)
    else:
        chunks = [text]

    # 3. Pre-tokenize into unique byte-tuple frequencies
    word_freqs: Counter[tuple[bytes, ...]] = Counter()
    compiled_pat = re.compile(GPT2_PAT)
    for chunk in chunks:
        for match in compiled_pat.finditer(chunk):
            raw_bytes = match.group(0).encode("utf-8")
            byte_tuple = tuple(bytes([b]) for b in raw_bytes)
            word_freqs[byte_tuple] += 1

    # 4. Build initial pair counts and reverse index (pair -> set of words containing it)
    pair_counts: defaultdict[tuple[bytes, bytes], int] = defaultdict(int)
    pair_to_words: defaultdict[tuple[bytes, bytes], set[tuple[bytes, ...]]] = defaultdict(set)

    for word, freq in word_freqs.items():
        for pair in _get_pairs(word):
            pair_counts[pair] += freq
            pair_to_words[pair].add(word)

    # 5. Iteratively merge most frequent pair (tie-break: lexicographically greater pair)
    merges: list[tuple[bytes, bytes]] = []
    num_merges = vocab_size - len(vocab)

    for _ in range(num_merges):
        if not pair_counts:
            break

        best_pair = max(pair_counts.items(), key=lambda item: (item[1], item[0]))[0]
        if pair_counts[best_pair] <= 0:
            break

        new_tok = best_pair[0] + best_pair[1]
        vocab[len(vocab)] = new_tok
        merges.append(best_pair)

        # Only update words affected by best_pair
        affected_words = list(pair_to_words[best_pair])
        for old_word in affected_words:
            freq = word_freqs.pop(old_word)

            # Decrement old pairs
            for p in _get_pairs(old_word):
                pair_counts[p] -= freq
                if pair_counts[p] <= 0:
                    pair_counts.pop(p, None)
                pair_to_words[p].discard(old_word)

            # Merge word and increment new pairs
            new_word = _merge_word(old_word, best_pair, new_tok)
            word_freqs[new_word] += freq
            for p in _get_pairs(new_word):
                pair_counts[p] += freq
                pair_to_words[p].add(new_word)

    return vocab, merges


class Tokenizer:
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ):
        self.vocab: dict[int, bytes] = dict(vocab)
        self.byte_to_id: dict[bytes, int] = {v: k for k, v in self.vocab.items()}
        self.merges = list(merges)
        self.merge_ranks: dict[tuple[bytes, bytes], int] = {
            pair: i for i, pair in enumerate(self.merges)
        }
        self.special_tokens: list[str] = list(special_tokens) if special_tokens else []

        # Append any special tokens not already in vocab
        for tok in self.special_tokens:
            tok_bytes = tok.encode("utf-8")
            if tok_bytes not in self.byte_to_id:
                new_id = len(self.vocab)
                self.vocab[new_id] = tok_bytes
                self.byte_to_id[tok_bytes] = new_id

        self._compiled_pat = re.compile(GPT2_PAT)
        if self.special_tokens:
            # Sort longest first so overlapping special tokens match greedily
            sorted_specials = sorted(self.special_tokens, key=len, reverse=True)
            self._special_pat = re.compile(
                "(" + "|".join(re.escape(t) for t in sorted_specials) + ")"
            )
        else:
            self._special_pat = None

    @classmethod
    def from_files(
        cls,
        vocab_filepath: str,
        merges_filepath: str,
        special_tokens: list[str] | None = None,
    ) -> "Tokenizer":
        with open(vocab_filepath, "r", encoding="utf-8") as vf:
            raw_vocab = json.load(vf)
        vocab = {int(k): v.encode("latin1") for k, v in raw_vocab.items()}

        merges = []
        with open(merges_filepath, "r", encoding="utf-8") as mf:
            for line in mf:
                p1, p2 = json.loads(line)
                merges.append((p1.encode("latin1"), p2.encode("latin1")))

        return cls(vocab=vocab, merges=merges, special_tokens=special_tokens)

    def _encode_pretoken(self, token_bytes: bytes) -> list[int]:
        parts: list[bytes] = [bytes([b]) for b in token_bytes]
        while len(parts) >= 2:
            best_idx = -1
            best_rank = float("inf")
            for i in range(len(parts) - 1):
                rank = self.merge_ranks.get((parts[i], parts[i + 1]))
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_idx = i

            if best_idx == -1:
                break

            parts = (
                parts[:best_idx]
                + [parts[best_idx] + parts[best_idx + 1]]
                + parts[best_idx + 2 :]
            )

        return [self.byte_to_id[p] for p in parts]

    def encode(self, text: str) -> list[int]:
        if not text:
            return []

        ids: list[int] = []
        segments = self._special_pat.split(text) if self._special_pat else [text]
        special_set = set(self.special_tokens)

        for seg in segments:
            if not seg:
                continue
            if seg in special_set:
                ids.append(self.byte_to_id[seg.encode("utf-8")])
            else:
                for match in self._compiled_pat.finditer(seg):
                    ids.extend(self._encode_pretoken(match.group(0).encode("utf-8")))

        return ids

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for chunk in iterable:
            yield from self.encode(chunk)

    def decode(self, ids: list[int]) -> str:
        raw_bytes = b"".join(self.vocab[i] for i in ids)
        return raw_bytes.decode("utf-8", errors="replace")