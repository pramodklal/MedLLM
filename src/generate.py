import argparse
from pathlib import Path
import torch

from model import BiharTrilingualTriageLLM
from tokenizer import SimpleBPETokenizer


def find_eos_id(tokenizer: SimpleBPETokenizer) -> int | None:
    vocab = getattr(tokenizer, "vocab", None)
    if isinstance(vocab, dict):
        for candidate in ("<eos>", "[EOS]", "<|eos|>", "</s>"):
            if candidate in vocab:
                return int(vocab[candidate])
    for attr in ("eos_id", "eos_token_id"):
        val = getattr(tokenizer, attr, None)
        if isinstance(val, int):
            return val
    return None


def find_bos_id(tokenizer: SimpleBPETokenizer) -> int | None:
    vocab = getattr(tokenizer, "vocab", None)
    if isinstance(vocab, dict):
        for candidate in ("<bos>", "[BOS]", "<|bos|>", "<s>"):
            if candidate in vocab:
                return int(vocab[candidate])
    for attr in ("bos_id", "bos_token_id"):
        val = getattr(tokenizer, "bos_id", None)
        if isinstance(val, int):
            return val
    return None


@torch.no_grad()
def generate_sample(
    model: BiharTrilingualTriageLLM,
    tokenizer: SimpleBPETokenizer,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int | None,
    repetition_penalty: float,
    device: torch.device,
) -> str:
    # Match prepare_data.py by omitting BOS so prompts align with training distributions
    prompt_ids = tokenizer.encode(prompt, add_bos=False, add_eos=False)
    if not prompt_ids:
        bos_id = find_bos_id(tokenizer)
        prompt_ids = [bos_id] if bos_id is not None else [0]

    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    eos_id = find_eos_id(tokenizer)

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.max_seq_len :]
        logits, _ = model(idx_cond)
        next_logits = logits[:, -1, :].clone()

        if repetition_penalty > 1.0:
            recent_tokens = set(idx[0, -32:].tolist())
            for token_id in recent_tokens:
                val = next_logits[0, token_id]
                next_logits[0, token_id] = torch.where(
                    val > 0, val / repetition_penalty, val * repetition_penalty
                )

        if temperature <= 0.0:
            next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
        else:
            scaled_logits = next_logits / temperature
            if top_k is not None and top_k > 0:
                v, _ = torch.topk(scaled_logits, min(top_k, scaled_logits.size(-1)))
                scaled_logits[scaled_logits < v[:, [-1]]] = float("-inf")
            probs = torch.softmax(scaled_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

        token_val = int(next_token.item())
        if eos_id is not None and token_val == eos_id:
            break

        idx = torch.cat([idx, next_token], dim=1)

    return tokenizer.decode(idx[0].tolist())


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text from trained Bihar Trilingual Triage LLM")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument(
        "--prompts",
        type=str,
        nargs="+",
        default=[
            "[EN] Symptom:",
            "[HI] लक्षण:",
            "[MAI] लक्षण:",
        ],
    )
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--repetition-penalty", type=float, default=1.15)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device)
    cfg = ckpt["config"]

    tokenizer = SimpleBPETokenizer.load(args.tokenizer)
    model = BiharTrilingualTriageLLM(
        vocab_size=cfg["vocab_size"],
        d_model=cfg["d_model"],
        n_heads=cfg["n_heads"],
        n_layers=cfg["n_layers"],
        max_seq_len=cfg["max_seq_len"],
        dropout=cfg.get("dropout", 0.0),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    for prompt in args.prompts:
        text = generate_sample(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            repetition_penalty=args.repetition_penalty,
            device=device,
        )
        print(f"=== Prompt: {prompt} ===")
        print(text)
        print()


if __name__ == "__main__":
    main()