---
title: MedLLMByPramodKLal
emoji: 🩺
colorFrom: blue
colorTo: teal
sdk: gradio
app_file: app.py
pinned: false
---

# BiharTrilingualTriageLLM (`[EN]` / `[HI]` / `[MAI]`)

> **Research prototype only.** This project is not a medical device, diagnostic tool, clinical triage system, or source of medical advice. Do not use it to make healthcare decisions. For urgent symptoms, contact local emergency services or seek care from a qualified healthcare professional.

An educational, end-to-end language-model project that generates triage-style text in English (`[EN]`), Hindi (`[HI]`), and Maithili (`[MAI]`). It combines a custom BPE tokenizer, a small PyTorch causal transformer, a training pipeline, pattern-based input/output guardrails, and a Gradio interface.

The model is experimental and has not been clinically validated. Guardrails are rule-based and can miss or misinterpret context. Do not enter sensitive personal health information, especially when using a publicly shared demo.

## What this project does

- Prepares trilingual text and encodes it into training and validation token arrays.
- Trains a small next-token-prediction transformer with PyTorch.
- Saves the checkpoint with the best validation loss observed during training.
- Loads the checkpoint and tokenizer for autoregressive text generation.
- Provides a Gradio UI with language selection and decoding controls.
- Checks selected input and output patterns for crisis, emergency, medication-dosage, explicit, and abusive content.

This is a **text-generation demo**, not a classifier or a validated clinical decision-support system.

## Model and artifacts

The model is implemented in [`src/model.py`](src/model.py) as `BiharTrilingualTriageLLM`.

| Component | Details |
| --- | --- |
| Architecture | Causal transformer language model |
| Transformer blocks | 4 |
| Attention heads | 8 |
| Embedding dimension | 256 |
| Unique parameters | 3,429,888 (about 3.43M; token embedding and language-model head weights are tied) |
| Tokenizer | Custom BPE tokenizer; target vocabulary size 800 |
| Languages | English, Hindi, and Maithili |
| Training objective | Predict the next token using cross-entropy loss |
| Runtime device | CUDA when available; otherwise CPU |

### `best_model.pt`

The training script writes a PyTorch checkpoint named `best_model.pt`. It contains:

- `model_state_dict`: learned model tensors.
- `config`: architecture settings used to reconstruct the model.
- `step`: the training step associated with the saved checkpoint.
- `val_loss`: validation loss recorded when that checkpoint was saved.

The current local checkpoint at `checkpoints/local_runs/best_model.pt` records step `900`, validation loss about `1.8908`, and a config with `vocab_size=800`, `d_model=256`, `n_heads=8`, `n_layers=4`, `max_seq_len=256`, and `dropout=0.1`. These values describe that checkpoint; retraining may produce different metadata.

The checkpoint does **not** contain the Python model class or the tokenizer. Inference also requires `src/model.py` and the matching `bpe_triage_800.json` tokenizer.

## Project layout

```text
app.py                         Gradio application and inference orchestration
src/
  model.py                     Causal transformer definition
  tokenizer.py                 Custom BPE tokenizer
  prepare_data.py              Text normalization and dataset preparation
  train.py                     Training loop and best-checkpoint saving
  generate.py                  Autoregressive sampling
  guardrails.py                Pattern-based input/output checks
data/
  raw/                         Trilingual source text
  tokenizer/                   BPE tokenizer JSON files
  processed/                   Token arrays and dataset metadata
checkpoints/
  local_runs/best_model.pt     Locally downloaded/trained model checkpoint
docs/
  dfd.drawio                   Data-flow diagram
  tech.drawio                  Technical architecture diagram
  MedLLM_Project_Overview.pptx Project presentation
requirements.txt               Python dependencies
```

## Quick start (Windows PowerShell)

Use Python 3.10 or later.

```powershell
Set-Location 'D:\GenAI_Project_Demo\RHCC'
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```

By default, the app looks for:

- Checkpoint: `checkpoints/local_runs/best_model.pt`
- Tokenizer: `data/tokenizer/bpe_triage_800.json`

The app loads the model once at startup and selects CUDA if it is available. You can override artifact locations with `CKPT_PATH` and `TOK_PATH`. If local files are not found, optional Hugging Face Hub retrieval can be configured with `HF_MODEL_REPO` (and `HF_TOKEN` when required). The server binds to `0.0.0.0`; its default port is `7860`, configurable with `PORT`.

## Rebuild the tokenizer and dataset

Run these commands from the project root. The corpus and tokenizer paths can be changed to suit your data.

```powershell
python src/tokenizer.py `
  --input data/raw/triage_100.txt `
  --vocab-size 800 `
  --out data/tokenizer/bpe_triage_800.json

python src/prepare_data.py `
  --input data/raw/triage_100.txt `
  --tokenizer data/tokenizer/bpe_triage_800.json `
  --out-dir data/processed `
  --val-ratio 0.15 `
  --seed 42
```

Dataset preparation normalizes Unicode text, creates a line-level train/validation split, tokenizes each line, and writes `train.npy`, `val.npy`, and `dataset_meta.json`.

## Train the model

```powershell
python src/train.py `
  --data-dir data/processed `
  --out-dir checkpoints/local_runs `
  --d-model 256 `
  --n-heads 8 `
  --n-layers 4 `
  --seq-len 128 `
  --batch-size 16 `
  --max-steps 1500 `
  --lr 5e-4 `
  --warmup-steps 100 `
  --dropout 0.1
```

Training uses AdamW, periodic train/validation loss estimates, gradient clipping, and a warmup/cosine learning-rate schedule. The best checkpoint is saved whenever validation loss improves. The training script detects CUDA automatically, so it can run on a GPU such as a Colab T4 or fall back to CPU.

In the current training script, the model position capacity is set to `max(seq_len, 256)`. With the default `seq_len=128`, the resulting checkpoint config has `max_seq_len=256`; the checkpoint config is authoritative when loading the model.

## Generate text from a checkpoint

```powershell
python src/generate.py `
  --checkpoint checkpoints/local_runs/best_model.pt `
  --tokenizer data/tokenizer/bpe_triage_800.json `
  --max-new-tokens 160 `
  --temperature 0.5 `
  --top-k 40 `
  --repetition-penalty 1.15
```

The default prompts cover `[EN]`, `[HI]`, and `[MAI]`. Sampling can be stochastic: `model.eval()` disables dropout, but temperature/top-k sampling may still produce different text across runs.

## Hugging Face Hub and Google Colab

The model repository used by the demo is [`pramodklal/bihar-trilingual-triage-llm`](https://huggingface.co/pramodklal/bihar-trilingual-triage-llm). The Colab workflow can download source modules, `best_model.pt`, and `bpe_triage_800.json` with `hf_hub_download`, then initialize the tokenizer and model in the Colab runtime.

Typical loading flow:

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ckpt = torch.load(ckpt_path, map_location=device)
model = BiharTrilingualTriageLLM(**ckpt["config"]).to(device)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()
```

The model code, checkpoint, and tokenizer are separate artifacts. The Colab notebook runs inference in its own CPU/GPU runtime; it downloads the model files rather than calling a hosted Hugging Face Inference API. `demo.launch(share=True)` creates a temporary Gradio share link while that runtime is active.

## Request flow

1. The user selects `[EN]`, `[HI]`, or `[MAI]` and enters a prompt in Gradio.
2. `check_input_guardrail()` checks empty/long prompts and selected patterns. Blocked requests return a guardrail message without model generation.
3. The app adds a language tag when needed, encodes the prompt, and replaces out-of-range token IDs with a safe unknown-token ID.
4. `generate_sample()` runs autoregressive generation with temperature, top-k, repetition penalty, and maximum-token settings.
5. `apply_output_guardrail()` removes special tokens, applies selected output checks, and adds a prototype disclaimer before returning text to Gradio.

## Safety and limitations

- This project is not intended for diagnosis, treatment, triage decisions, or emergency assessment.
- Pattern-based checks are incomplete and do not establish clinical safety or accuracy.
- A low validation loss is a training metric, not evidence of medical correctness.
- Generated text may be inaccurate, repetitive, incomplete, or inconsistent across languages.
- Do not use the project with real patient information or as a substitute for professional care.

## Documentation

- [Data-flow diagram](docs/dfd.drawio)
- [Technical architecture diagram](docs/tech.drawio)
- [Project overview presentation](docs/MedLLM_Project_Overview.pptx)
