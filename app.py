import os
import sys
from pathlib import Path
import gradio as gr
import torch

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
for p in (str(ROOT_DIR), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from model import BiharTrilingualTriageLLM
from tokenizer import SimpleBPETokenizer
from generate import generate_sample
from guardrails import check_input_guardrail, apply_output_guardrail

DISCLAIMER = (
    "⚠️ **Prototype / Research Demo Only:** `MedLLMByPramodKLal` (3.43M parameters, "
    "`[EN]` / `[HI]` / `[MAI]`) is an experimental ML model—**not** a medical device, "
    "diagnostic tool, or clinical triage system. Always consult a qualified healthcare provider."
)

# Optional: set HF_MODEL_REPO="your-username/bihar-trilingual-triage-llm" on Hugging Face Spaces
HF_MODEL_REPO = os.environ.get("HF_MODEL_REPO", "").strip()
DEFAULT_CKPT = Path(os.environ.get("CKPT_PATH", ROOT_DIR / "checkpoints" / "local_runs" / "best_model.pt"))
DEFAULT_TOK = Path(os.environ.get("TOK_PATH", ROOT_DIR / "data" / "tokenizer" / "bpe_triage_800.json"))

SAMPLE_PROMPTS = {
    "[EN]": "[EN] Symptom: Mild fever and sore throat for two days",
    "[HI]": "[HI] लक्षण: दो दिन से हल्का बुखार और गले में खराश है",
    "[MAI]": "[MAI] लक्षण: दू दिन सँ सामान्य ज्वर आ गला मे दर्द अछि",
}


def resolve_file(local_path: Path, filename: str, repo_subpath: str) -> Path:
    if local_path.exists():
        return local_path
    matches = sorted(ROOT_DIR.rglob(filename))
    if matches:
        return matches[0]
    if HF_MODEL_REPO:
        from huggingface_hub import hf_hub_download

        token = os.environ.get("HF_TOKEN")
        downloaded = hf_hub_download(
            repo_id=HF_MODEL_REPO,
            filename=repo_subpath,
            token=token,
        )
        return Path(downloaded)
    raise FileNotFoundError(f"Could not find '{filename}' locally and HF_MODEL_REPO is not set.")


def sanitize_prompt_ids(tokenizer: SimpleBPETokenizer, prompt: str, max_valid_id: int) -> list[int]:
    ids = tokenizer.encode(prompt, add_bos=False, add_eos=False)
    unk_id = tokenizer.vocab.get("<unk>", 1)
    if not (0 <= unk_id <= max_valid_id):
        unk_id = 0
    return [tid if 0 <= tid <= max_valid_id else unk_id for tid in ids]


def load_artifacts():
    ckpt_path = resolve_file(DEFAULT_CKPT, "best_model.pt", "best_model.pt")
    tok_path = resolve_file(DEFAULT_TOK, "bpe_triage_800.json", "bpe_triage_800.json")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ckpt["config"]

    tokenizer = SimpleBPETokenizer.load(tok_path)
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

    vocab_mismatch = len(tokenizer.vocab) != int(cfg["vocab_size"])
    return model, tokenizer, device, ckpt_path, tok_path, vocab_mismatch


model, tokenizer, device, loaded_ckpt, loaded_tok, vocab_mismatch = load_artifacts()


def on_lang_change(lang_tag: str) -> str:
    return SAMPLE_PROMPTS.get(lang_tag, "")


def run_triage(
    lang_tag: str,
    user_prompt: str,
    temperature: float,
    top_k: int,
    repetition_penalty: float,
    max_new_tokens: int,
) -> str:
    allowed, guardrail_msg = check_input_guardrail(user_prompt, lang_tag)
    if not allowed:
        return guardrail_msg

    prompt = user_prompt.strip()
    if not prompt.startswith(("[EN]", "[HI]", "[MAI]")):
        prompt = f"{lang_tag} {prompt}"

    max_valid_id = model.tok_emb.num_embeddings - 1
    safe_ids = sanitize_prompt_ids(tokenizer, prompt, max_valid_id)
    safe_prompt = tokenizer.decode(safe_ids) if safe_ids else prompt

    raw_output = generate_sample(
        model=model,
        tokenizer=tokenizer,
        prompt=safe_prompt,
        max_new_tokens=int(max_new_tokens),
        temperature=float(temperature),
        top_k=int(top_k),
        repetition_penalty=float(repetition_penalty),
        device=device,
    )
    return apply_output_guardrail(raw_output, lang_tag)


status_line = (
    f"**Checkpoint:** `{loaded_ckpt.name}` | "
    f"**Tokenizer:** `{loaded_tok.name}` | "
    f"**Device:** `{device}`"
)
if vocab_mismatch:
    status_line += (
        f"\n\n⚠️ **Vocab Mismatch:** Checkpoint has `{model.tok_emb.num_embeddings}` tokens vs. "
        f"`{len(tokenizer.vocab)}` in `{loaded_tok.name}`."
    )

with gr.Blocks(title="MedLLMByPramodKLal") as demo:
    gr.Markdown("# MedLLMByPramodKLal (`[EN]` / `[HI]` / `[MAI]`)")
    gr.Markdown(DISCLAIMER)
    gr.Markdown(status_line)

    with gr.Row():
        lang_tag = gr.Dropdown(["[EN]", "[HI]", "[MAI]"], value="[MAI]", label="Language")
        max_new_tokens = gr.Slider(16, 160, value=120, step=8, label="Max New Tokens")

    prompt_box = gr.Textbox(
        lines=3,
        value=SAMPLE_PROMPTS["[MAI]"],
        label="Symptom / Triage Prompt",
    )

    with gr.Row():
        temperature = gr.Slider(0.0, 1.2, value=0.5, step=0.05, label="Temperature")
        top_k = gr.Slider(1, 100, value=40, step=1, label="Top-K")
        repetition_penalty = gr.Slider(1.0, 2.0, value=1.15, step=0.05, label="Repetition Penalty")

    submit_btn = gr.Button("Run Triage Generation", variant="primary")
    output_box = gr.Markdown(label="Generated Triage Output")

    lang_tag.change(fn=on_lang_change, inputs=lang_tag, outputs=prompt_box)
    submit_btn.click(
        fn=run_triage,
        inputs=[lang_tag, prompt_box, temperature, top_k, repetition_penalty, max_new_tokens],
        outputs=output_box,
    )

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
    )