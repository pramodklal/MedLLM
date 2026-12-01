import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch

from model import BiharTrilingualTriageLLM


def get_batch(data: np.ndarray, batch_size: int, seq_len: int, device: torch.device, rng: np.random.Generator):
    max_start = len(data) - seq_len - 1
    assert max_start > 0, f"Dataset split ({len(data)} tokens) is too short for seq_len={seq_len}."
    starts = rng.integers(0, max_start, size=(batch_size,))
    x = np.stack([data[i : i + seq_len] for i in starts])
    y = np.stack([data[i + 1 : i + 1 + seq_len] for i in starts])
    return (
        torch.tensor(x, dtype=torch.long, device=device),
        torch.tensor(y, dtype=torch.long, device=device),
    )


def get_lr(step: int, max_steps: int, base_lr: float, warmup_steps: int = 100) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    if step >= max_steps:
        return base_lr * 0.1
    progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
    cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
    min_lr = base_lr * 0.1
    return min_lr + (base_lr - min_lr) * cosine_decay


@torch.no_grad()
def estimate_loss(
    model: BiharTrilingualTriageLLM,
    train_data: np.ndarray,
    val_data: np.ndarray,
    batch_size: int,
    seq_len: int,
    eval_iters: int,
    device: torch.device,
) -> dict:
    model.eval()
    rng = np.random.default_rng(123)
    out = {}
    for split, arr in [("train", train_data), ("val", val_data)]:
        losses = []
        for _ in range(eval_iters):
            xb, yb = get_batch(arr, batch_size, seq_len, device, rng)
            _, loss = model(xb, yb)
            losses.append(loss.item())
        out[split] = float(np.mean(losses))
    model.train()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Bihar Trilingual Triage LLM")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints/gpu_run"))
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=1500)
    parser.add_argument("--eval-interval", type=int, default=150)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    meta = json.loads((args.data_dir / "dataset_meta.json").read_text(encoding="utf-8"))
    vocab_size = int(meta["vocab_size"])

    train_data = np.load(args.data_dir / "train.npy", mmap_mode="r")
    val_data = np.load(args.data_dir / "val.npy", mmap_mode="r")

    max_seq = max(args.seq_len, 256)
    model = BiharTrilingualTriageLLM(
        vocab_size=vocab_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        max_seq_len=max_seq,
        dropout=args.dropout,
    ).to(device)

    param_count = sum(p.numel() for p in model.parameters())
    print(f"Device: {device} | Parameters: {param_count:,} | Vocab size: {vocab_size}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")

    for step in range(1, args.max_steps + 1):
        if step == 1 or step % args.eval_interval == 0 or step == args.max_steps:
            metrics = estimate_loss(
                model, train_data, val_data, args.batch_size, args.seq_len, eval_iters=10, device=device
            )
            cur_lr = optimizer.param_groups[0]["lr"]
            print(
                f"Step {step:4d}/{args.max_steps} | LR: {cur_lr:.6f} | "
                f"Train Loss: {metrics['train']:.4f} | Val Loss: {metrics['val']:.4f}"
            )
            if metrics["val"] < best_val_loss:
                best_val_loss = metrics["val"]
                ckpt_path = args.out_dir / "best_model.pt"
                torch.save(
                    {
                        "step": step,
                        "model_state_dict": model.state_dict(),
                        "val_loss": best_val_loss,
                        "config": {
                            "vocab_size": vocab_size,
                            "d_model": args.d_model,
                            "n_heads": args.n_heads,
                            "n_layers": args.n_layers,
                            "max_seq_len": max_seq,
                            "dropout": args.dropout,
                        },
                    },
                    ckpt_path,
                )

        lr = get_lr(step - 1, args.max_steps, args.lr, args.warmup_steps)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        xb, yb = get_batch(train_data, args.batch_size, args.seq_len, device, rng)
        optimizer.zero_grad()
        _, loss = model(xb, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

    print(f"Training finished. Best Val Loss: {best_val_loss:.4f} | Saved to: {args.out_dir / 'best_model.pt'}")


if __name__ == "__main__":
    main()