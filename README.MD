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

> **Disclaimer:** Prototype / research demo only (3.43M parameters)—**not** a medical device, diagnostic tool, or clinical triage system. Always consult a qualified healthcare provider or visit a clinic/hospital for health concerns.

Experimental trilingual (`[EN]`, `[HI]`, `[MAI]`) medical triage prototype using a 4-layer, 8-head causal transformer (`d_model=256`, `max_seq_len=128`), an 800-token BPE tokenizer (`bpe_triage_800.json`), input/output guardrails (`src/guardrails.py`), and a Gradio UI (`app.py`).