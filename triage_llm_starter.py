import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, max_seq_len: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

        mask = torch.tril(torch.ones(max_seq_len, max_seq_len)).view(1, 1, max_seq_len, max_seq_len)
        self.register_buffer("causal_mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.size()
        qkv = self.qkv_proj(x)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(self.causal_mask[:, :, :seq_len, :seq_len] == 0, float("-inf"))
        probs = self.attn_drop(F.softmax(scores, dim=-1))

        out = (probs @ v).transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.resid_drop(self.out_proj(out))


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, max_seq_len: int, dropout: float = 0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, max_seq_len, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class BiharTrilingualTriageMiniLLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        max_seq_len: int = 256,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, max_seq_len, dropout) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        bsz, seq_len = idx.size()
        assert seq_len <= self.max_seq_len, "Sequence length exceeds max_seq_len"

        positions = torch.arange(0, seq_len, device=idx.device).unsqueeze(0)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(positions))

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int = 80, temperature: float = 0.6) -> torch.Tensor:
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.max_seq_len :]
            logits, _ = self(idx_cond)
            next_logits = logits[:, -1, :] / max(temperature, 1e-6)
            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_token), dim=1)
        return idx


def main():
    torch.manual_seed(42)
    device = torch.device("cpu")

    sample_text = (
        "[EN] Triage: Persistent high fever or dehydration needs urgent PHC/hospital care. Consult a doctor.\n"
        "[HI] ट्राइएज: तेज बुखार या पानी की कमी होने पर तुरंत PHC या अस्पताल जाएं। डॉक्टर से सलाह लें।\n"
        "[MAI] ट्राइएज: तेज ज्वर वा पानीक कमी भेला पर तुरंत PHC वा अस्पताल जाऊ। डॉक्टर सँ सलाह लिअ।\n"
    )

    chars = sorted(list(set(sample_text)))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    encode = lambda s: [stoi[c] for c in s]
    decode = lambda ids: "".join([itos[i] for i in ids])

    data = torch.tensor(encode(sample_text), dtype=torch.long, device=device)
    seq_len = min(160, len(data) - 1)
    x = data[:seq_len].unsqueeze(0)
    y = data[1 : seq_len + 1].unsqueeze(0)

    model = BiharTrilingualTriageMiniLLM(
        vocab_size=len(chars),
        d_model=128,
        n_heads=4,
        n_layers=3,
        max_seq_len=256,
        dropout=0.0,
    ).to(device)

    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,} | Vocab size: {len(chars)}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)

    for step in range(1, 251):
        optimizer.zero_grad()
        _, loss = model(x, y)
        loss.backward()
        optimizer.step()
        if step in (1, 50, 150, 250):
            print(f"Step {step:3d} | Loss: {loss.item():.4f}")

    prompt = torch.tensor([encode("[MAI] ट्राइएज: ")], dtype=torch.long, device=device)
    out_ids = model.generate(prompt, max_new_tokens=90, temperature=0.4)[0].tolist()
    print("\nSample output:\n", decode(out_ids))


if __name__ == "__main__":
    main()