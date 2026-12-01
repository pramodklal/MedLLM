import argparse
import json
import unicodedata
from pathlib import Path
from typing import List
import numpy as np

from tokenizer import SimpleBPETokenizer


def normalize_text(text: str) -> str:
    """Normalize Unicode (NFC is standard for Devanagari) and clean blank lines."""
    normalized = unicodedata.normalize("NFC", text)
    lines = [line.strip() for line in normalized.splitlines() if line.strip()]
    return "\n".join(lines) + ("\n" if lines else "")


def build_dataset(
    raw_files: List[Path],
    tokenizer_path: Path,
    processed_dir: Path,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> None:
    processed_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = SimpleBPETokenizer.load(tokenizer_path)

    chunks: List[str] = []
    for file_path in raw_files:
        if file_path.exists():
            chunks.append(normalize_text(file_path.read_text(encoding="utf-8")))

    merged_text = "".join(chunks)
    assert len(merged_text) > 0, "No text found in raw files."

    cleaned_path = processed_dir / "triage_clean.txt"
    cleaned_path.write_text(merged_text, encoding="utf-8")

    lines = [line for line in merged_text.splitlines() if line.strip()]
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(lines))

    val_count = max(1, int(len(lines) * val_ratio)) if len(lines) > 1 else 0
    val_idx = set(indices[:val_count].tolist())

    train_ids: List[int] = []
    val_ids: List[int] = []

    eos_id = tokenizer.vocab.get("<eos>")
    for i, line in enumerate(lines):
        ids = tokenizer.encode(line)
        if eos_id is not None:
            ids.append(eos_id)
        if i in val_idx:
            val_ids.extend(ids)
        else:
            train_ids.extend(ids)

    if not val_ids:
        val_ids = list(train_ids)

    dtype = np.uint16 if len(tokenizer.vocab) < 65535 else np.uint32
    train_arr = np.array(train_ids, dtype=dtype)
    val_arr = np.array(val_ids, dtype=dtype)

    np.save(processed_dir / "train.npy", train_arr)
    np.save(processed_dir / "val.npy", val_arr)

    meta = {
        "source_files": [str(p) for p in raw_files if p.exists()],
        "tokenizer_path": str(tokenizer_path),
        "vocab_size": len(tokenizer.vocab),
        "num_lines": len(lines),
        "train_tokens": int(train_arr.size),
        "val_tokens": int(val_arr.size),
        "dtype": str(dtype),
    }
    (processed_dir / "dataset_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Dataset preparation complete:")
    print(json.dumps(meta, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build train/val token arrays from raw triage corpus")
    parser.add_argument("--input", type=Path, default=Path("data/raw/triage_100.txt"))
    parser.add_argument("--tokenizer", type=Path, default=Path("data/tokenizer/bpe_triage_800.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    build_dataset(
        raw_files=[args.input],
        tokenizer_path=args.tokenizer,
        processed_dir=args.out_dir,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()