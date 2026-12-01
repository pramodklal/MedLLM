import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple


class SimpleBPETokenizer:
    """First-principles Byte-Pair Encoding tokenizer supporting UTF-8 text (English + Devanagari)."""

    def __init__(self, vocab: Dict[str, int] | None = None, merges: List[Tuple[str, str]] | None = None):
        self.special_tokens = ["<pad>", "<unk>", "<bos>", "<eos>"]
        self.vocab: Dict[str, int] = vocab if vocab is not None else {}
        self.merges: List[Tuple[str, str]] = merges if merges is not None else []
        self.id_to_token: Dict[int, str] = {idx: tok for tok, idx in self.vocab.items()}
        self.merge_ranks: Dict[Tuple[str, str], int] = {pair: i for i, pair in enumerate(self.merges)}

    @staticmethod
    def _get_pair_counts(word_freqs: Dict[Tuple[str, ...], int]) -> Counter:
        pairs: Counter = Counter()
        for symbols, freq in word_freqs.items():
            for i in range(len(symbols) - 1):
                pairs[(symbols[i], symbols[i + 1])] += freq
        return pairs

    @staticmethod
    def _merge_pair_in_word(symbols: Tuple[str, ...], pair: Tuple[str, str]) -> Tuple[str, ...]:
        merged: List[str] = []
        i = 0
        a, b = pair
        while i < len(symbols):
            if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
                merged.append(a + b)
                i += 2
            else:
                merged.append(symbols[i])
                i += 1
        return tuple(merged)

    def train(self, text: str, vocab_size: int = 800) -> None:
        assert vocab_size >= len(self.special_tokens) + 10, "vocab_size is too small"

        raw_tokens = text.splitlines(keepends=True)
        piece_counts: Counter = Counter()
        for line in raw_tokens:
            buf = ""
            for ch in line:
                if ch.isspace():
                    if buf:
                        piece_counts[buf] += 1
                        buf = ""
                    piece_counts[ch] += 1
                else:
                    buf += ch
            if buf:
                piece_counts[buf] += 1

        word_freqs: Dict[Tuple[str, ...], int] = {}
        base_chars = set()
        for piece, freq in piece_counts.items():
            syms = tuple(list(piece))
            word_freqs[syms] = freq
            base_chars.update(syms)

        vocab_list = list(self.special_tokens) + sorted(base_chars)
        self.merges = []

        while len(vocab_list) < vocab_size:
            pair_counts = self._get_pair_counts(word_freqs)
            if not pair_counts:
                break
            best_pair, best_freq = pair_counts.most_common(1)[0]
            if best_freq < 2:
                break

            merged_symbol = best_pair[0] + best_pair[1]
            if merged_symbol in vocab_list:
                break

            self.merges.append(best_pair)
            vocab_list.append(merged_symbol)

            new_word_freqs: Dict[Tuple[str, ...], int] = {}
            for syms, freq in word_freqs.items():
                new_word_freqs[self._merge_pair_in_word(syms, best_pair)] = freq
            word_freqs = new_word_freqs

        self.vocab = {tok: idx for idx, tok in enumerate(vocab_list)}
        self.id_to_token = {idx: tok for tok, idx in self.vocab.items()}
        self.merge_ranks = {pair: i for i, pair in enumerate(self.merges)}

    def _encode_piece(self, piece: str) -> List[str]:
        unk_id = self.vocab.get("<unk>", 1)
        unk_tok = self.id_to_token.get(unk_id, "<unk>")
        symbols = tuple(ch if ch in self.vocab else unk_tok for ch in piece)

        while len(symbols) > 1 and self.merge_ranks:
            best_pair = None
            best_rank = float("inf")
            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                rank = self.merge_ranks.get(pair)
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            symbols = self._merge_pair_in_word(symbols, best_pair)

        return list(symbols)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        ids: List[int] = []
        if add_bos and "<bos>" in self.vocab:
            ids.append(self.vocab["<bos>"])

        buf = ""
        pieces: List[str] = []
        for ch in text:
            if ch.isspace():
                if buf:
                    pieces.append(buf)
                    buf = ""
                pieces.append(ch)
            else:
                buf += ch
        if buf:
            pieces.append(buf)

        unk_id = self.vocab.get("<unk>", 1)
        for piece in pieces:
            for tok in self._encode_piece(piece):
                ids.append(self.vocab.get(tok, unk_id))

        if add_eos and "<eos>" in self.vocab:
            ids.append(self.vocab["<eos>"])
        return ids

    def decode(self, ids: List[int]) -> str:
        specials = set(self.special_tokens)
        parts = [self.id_to_token[i] for i in ids if i in self.id_to_token and self.id_to_token[i] not in specials]
        return "".join(parts)

    def save(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "vocab": self.vocab,
            "merges": [list(pair) for pair in self.merges],
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "SimpleBPETokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        merges = [(pair[0], pair[1]) for pair in data.get("merges", [])]
        return cls(vocab=data["vocab"], merges=merges)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BPE tokenizer on trilingual triage text")
    parser.add_argument("--input", type=Path, default=Path("data/raw/triage_100.txt"))
    parser.add_argument("--vocab-size", type=int, default=800)
    parser.add_argument("--out", type=Path, default=Path("data/tokenizer/bpe_triage_800.json"))
    args = parser.parse_args()

    corpus = args.input.read_text(encoding="utf-8")
    tok = SimpleBPETokenizer()
    tok.train(corpus, vocab_size=args.vocab_size)
    tok.save(args.out)

    reloaded = SimpleBPETokenizer.load(args.out)
    print(f"Saved tokenizer with vocab_size={len(reloaded.vocab)} to {args.out}")

    test_lines = [
        "[EN] Seek urgent PHC/hospital care immediately.",
        "[HI] तुरंत PHC या अस्पताल जाएं।",
        "[MAI] तुरंत PHC वा अस्पताल जाऊ।",
    ]
    for line in test_lines:
        encoded = reloaded.encode(line)
        decoded = reloaded.decode(encoded)
        print(f"Tokens ({len(encoded):2d}): {encoded[:10]} ... | Match: {line == decoded}")


if __name__ == "__main__":
    main()