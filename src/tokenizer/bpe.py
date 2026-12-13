"""Hand-written byte-level BPE tokenizer for Quark."""

from collections import Counter
from collections.abc import Iterable
import json
from pathlib import Path


BASE_VOCAB_SIZE = 256


def _is_strict_int(value: object) -> bool:
    """Return True if value is an int and not a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def _merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace all non-overlapping occurrences of `pair` in `ids` with `new_id`."""
    merged: list[int] = []
    i = 0
    n = len(ids)
    while i < n:
        if i + 1 < n and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            merged.append(new_id)
            i += 2
        else:
            merged.append(ids[i])
            i += 1
    return merged


class Tokenizer:
    """Byte-level BPE tokenizer mapping UTF-8 text to integer token IDs."""

    def __init__(self, merges: dict[tuple[int, int], int] | None = None) -> None:
        self._merges: dict[tuple[int, int], int] = dict(merges) if merges else {}
        self._vocab: dict[int, bytes] = {i: bytes([i]) for i in range(BASE_VOCAB_SIZE)}
        for (p0, p1), token_id in sorted(self._merges.items(), key=lambda item: item[1]):
            self._vocab[token_id] = self._vocab[p0] + self._vocab[p1]

    @property
    def vocab_size(self) -> int:
        """Total number of tokens in the vocabulary."""
        return len(self._vocab)

    def encode(self, text: str) -> list[int]:
        """Encode a string into a list of token IDs using learned BPE merges."""
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            best_pair: tuple[int, int] | None = None
            best_rank: int | None = None
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                rank = self._merges.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None or best_rank is None:
                break
            ids = _merge_pair(ids, best_pair, best_rank)
        return ids

    def decode(self, ids: list[int], errors: str = "strict") -> str:
        """Decode a list of token IDs back into a UTF-8 string."""
        chunks: list[bytes] = []
        for token_id in ids:
            token_bytes = self._vocab.get(token_id)
            if token_bytes is None:
                raise ValueError(
                    f"Token ID {token_id} out of range [0, {self.vocab_size - 1}]"
                )
            chunks.append(token_bytes)
        return b"".join(chunks).decode("utf-8", errors=errors)

    def save(self, path: Path | str) -> None:
        """Serialize the tokenizer's merge rules to a JSON file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        ordered_merges = [
            [p0, p1, token_id]
            for (p0, p1), token_id in sorted(
                self._merges.items(), key=lambda item: item[1]
            )
        ]
        payload = {
            "base_vocab_size": BASE_VOCAB_SIZE,
            "merges": ordered_merges,
        }
        target.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> "Tokenizer":
        """Load a tokenizer from a JSON file created by `save()`."""
        raw = Path(path).read_text(encoding="utf-8")
        data = json.loads(raw)

        if not isinstance(data, dict):
            raise ValueError("Tokenizer file must contain a JSON object")

        base_vocab_size = data.get("base_vocab_size")
        if not _is_strict_int(base_vocab_size) or base_vocab_size != BASE_VOCAB_SIZE:
            raise ValueError(
                f"Expected base_vocab_size == {BASE_VOCAB_SIZE}, got {base_vocab_size!r}"
            )

        raw_merges = data.get("merges")
        if not isinstance(raw_merges, list):
            raise ValueError("Tokenizer file must contain a 'merges' list")

        merges: dict[tuple[int, int], int] = {}
        for idx, entry in enumerate(raw_merges):
            expected_id = BASE_VOCAB_SIZE + idx
            if not isinstance(entry, list) or len(entry) != 3:
                raise ValueError(f"Invalid merge entry at index {idx}: {entry!r}")
            p0, p1, new_id = entry
            if not (_is_strict_int(p0) and _is_strict_int(p1) and _is_strict_int(new_id)):
                raise ValueError(f"Merge entry must contain integers: {entry!r}")
            if new_id != expected_id:
                raise ValueError(
                    f"Expected sequential merge ID {expected_id}, got {new_id}"
                )
            if not (0 <= p0 < expected_id and 0 <= p1 < expected_id):
                raise ValueError(
                    f"Merge {entry!r} references undefined token ID (valid: 0..{expected_id - 1})"
                )
            pair = (p0, p1)
            if pair in merges:
                raise ValueError(f"Duplicate merge pair {pair!r} at index {idx}")
            merges[pair] = new_id

        return cls(merges=merges)


def train(corpus_iter: Iterable[str], vocab_size: int) -> Tokenizer:
    """Train a byte-level BPE tokenizer from an iterable of text strings."""
    if vocab_size < BASE_VOCAB_SIZE:
        raise ValueError(
            f"vocab_size must be at least {BASE_VOCAB_SIZE}, got {vocab_size}"
        )

    sequences = [list(text.encode("utf-8")) for text in corpus_iter]
    merges: dict[tuple[int, int], int] = {}
    num_merges = vocab_size - BASE_VOCAB_SIZE

    for i in range(num_merges):
        counts: Counter[tuple[int, int]] = Counter()
        for seq in sequences:
            for j in range(len(seq) - 1):
                counts[(seq[j], seq[j + 1])] += 1

        if not counts:
            break

        best_pair = max(counts, key=counts.__getitem__)
        new_id = BASE_VOCAB_SIZE + i
        merges[best_pair] = new_id
        sequences = [_merge_pair(seq, best_pair, new_id) for seq in sequences]

    return Tokenizer(merges=merges)
