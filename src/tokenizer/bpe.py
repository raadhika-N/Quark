"""Hand-written byte-level BPE tokenizer for Quark."""

from collections import defaultdict
from collections.abc import Iterable
import heapq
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
        tokens = list(text.encode("utf-8"))
        n = len(tokens)
        if n < 2 or not self._merges:
            return tokens

        prev_idx = [-1] + list(range(n - 1))
        next_idx = list(range(1, n)) + [-1]
        alive = [True] * n
        ver = [0] * n
        merges = self._merges

        heap: list[tuple[int, int, int, int]] = []
        for i in range(n - 1):
            rank = merges.get((tokens[i], tokens[i + 1]))
            if rank is not None:
                heap.append((rank, i, 0, 0))
        heapq.heapify(heap)

        while heap:
            rank, pos, v_left, v_right = heapq.heappop(heap)
            if not alive[pos]:
                continue
            nxt = next_idx[pos]
            if nxt == -1 or not alive[nxt]:
                continue
            if ver[pos] != v_left or ver[nxt] != v_right:
                continue
            if merges.get((tokens[pos], tokens[nxt])) != rank:
                continue

            tokens[pos] = rank
            ver[pos] += 1
            alive[nxt] = False
            after = next_idx[nxt]
            next_idx[pos] = after
            if after != -1:
                prev_idx[after] = pos

            before = prev_idx[pos]
            if before != -1:
                left_rank = merges.get((tokens[before], tokens[pos]))
                if left_rank is not None:
                    heapq.heappush(heap, (left_rank, before, ver[before], ver[pos]))

            if after != -1:
                right_rank = merges.get((tokens[pos], tokens[after]))
                if right_rank is not None:
                    heapq.heappush(heap, (right_rank, pos, ver[pos], ver[after]))

        out: list[int] = []
        cur = 0
        while cur != -1:
            out.append(tokens[cur])
            cur = next_idx[cur]
        return out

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


def _is_valid_heap_entry(
    neg_count: int,
    pair: tuple[int, int],
    pair_positions: dict[tuple[int, int], set[int]],
) -> bool:
    count = -neg_count
    positions = pair_positions.get(pair)
    return count > 0 and positions is not None and len(positions) == count


def _pop_valid_max(
    heap: list[tuple[int, tuple[int, int]]],
    pair_positions: dict[tuple[int, int], set[int]],
) -> tuple[int, tuple[int, int]] | None:
    """Pop the top heap entry whose count matches ``len(pair_positions[pair])``."""
    while heap:
        neg_count, pair = heapq.heappop(heap)
        if _is_valid_heap_entry(neg_count, pair, pair_positions):
            return -neg_count, pair
    return None


def _select_best_pair(
    heap: list[tuple[int, tuple[int, int]]],
    pair_positions: dict[tuple[int, int], set[int]],
) -> tuple[int, int] | None:
    """Select the highest-frequency pair, breaking ties by first occurrence position."""
    top = _pop_valid_max(heap, pair_positions)
    if top is None:
        return None
    max_count, first_pair = top

    tied: list[tuple[int, int]] = [first_pair]
    seen_tied: set[tuple[int, int]] = {first_pair}
    while heap and -heap[0][0] >= max_count:
        neg_count, pair = heapq.heappop(heap)
        if (
            -neg_count == max_count
            and _is_valid_heap_entry(neg_count, pair, pair_positions)
            and pair not in seen_tied
        ):
            tied.append(pair)
            seen_tied.add(pair)

    if len(tied) == 1:
        return first_pair

    # Break ties identically to a fresh left-to-right scan: smallest global position wins.
    winner = min(tied, key=lambda p: min(pair_positions[p]))
    for p in tied:
        if p != winner:
            heapq.heappush(heap, (-max_count, p))
    return winner


def _remove_pair_pos(
    pair_positions: dict[tuple[int, int], set[int]],
    dirty_pairs: set[tuple[int, int]],
    pair: tuple[int, int],
    pos: int,
) -> None:
    pos_set = pair_positions.get(pair)
    if pos_set is not None:
        pos_set.discard(pos)
        if not pos_set:
            pair_positions.pop(pair, None)
        dirty_pairs.add(pair)


def _add_pair_pos(
    pair_positions: dict[tuple[int, int], set[int]],
    dirty_pairs: set[tuple[int, int]],
    pair: tuple[int, int],
    pos: int,
) -> None:
    pair_positions[pair].add(pos)
    dirty_pairs.add(pair)


def train(corpus_iter: Iterable[str], vocab_size: int) -> Tokenizer:
    """Train a byte-level BPE tokenizer from an iterable of text strings."""
    if vocab_size < BASE_VOCAB_SIZE:
        raise ValueError(
            f"vocab_size must be at least {BASE_VOCAB_SIZE}, got {vocab_size}"
        )

    tokens: list[int] = []
    prev_idx: list[int] = []
    next_idx: list[int] = []
    for text in corpus_iter:
        doc_bytes = text.encode("utf-8")
        doc_len = len(doc_bytes)
        if doc_len == 0:
            continue
        base = len(tokens)
        tokens.extend(doc_bytes)
        for offset in range(doc_len):
            prev_idx.append(-1 if offset == 0 else base + offset - 1)
            next_idx.append(-1 if offset == doc_len - 1 else base + offset + 1)

    n = len(tokens)
    alive = [True] * n
    pair_positions: dict[tuple[int, int], set[int]] = defaultdict(set)
    for pos in range(n):
        nxt = next_idx[pos]
        if nxt != -1:
            pair_positions[(tokens[pos], tokens[nxt])].add(pos)

    heap: list[tuple[int, tuple[int, int]]] = [
        (-len(positions), pair) for pair, positions in pair_positions.items()
    ]
    heapq.heapify(heap)

    merges: dict[tuple[int, int], int] = {}
    num_merges = vocab_size - BASE_VOCAB_SIZE

    for i in range(num_merges):
        best_pair = _select_best_pair(heap, pair_positions)
        if best_pair is None:
            break

        new_id = BASE_VOCAB_SIZE + i
        merges[best_pair] = new_id
        p0, p1 = best_pair

        positions = sorted(pair_positions.pop(best_pair, ()))
        dirty_pairs: set[tuple[int, int]] = set()

        for pos in positions:
            if not alive[pos]:
                continue
            nxt = next_idx[pos]
            if nxt == -1 or not alive[nxt] or tokens[pos] != p0 or tokens[nxt] != p1:
                continue

            before = prev_idx[pos]
            after = next_idx[nxt]

            if before != -1:
                _remove_pair_pos(pair_positions, dirty_pairs, (tokens[before], p0), before)
            if after != -1:
                _remove_pair_pos(pair_positions, dirty_pairs, (p1, tokens[after]), nxt)

            tokens[pos] = new_id
            alive[nxt] = False
            next_idx[pos] = after
            if after != -1:
                prev_idx[after] = pos

            if before != -1:
                _add_pair_pos(pair_positions, dirty_pairs, (tokens[before], new_id), before)
            if after != -1:
                _add_pair_pos(pair_positions, dirty_pairs, (new_id, tokens[after]), pos)

        for p in dirty_pairs:
            p_positions = pair_positions.get(p)
            if p_positions:
                heapq.heappush(heap, (-len(p_positions), p))

    return Tokenizer(merges=merges)
