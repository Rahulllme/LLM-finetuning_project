# ESG Report Section Generation — LoRA Fine-Tuning of Llama-3.1-8B

## Overview

This part of the repository fine-tunes **Llama-3.1-8B-Instruct** to draft **section-wise ESG reports** for Indian listed companies from their BRSR and Annual Report disclosures.

Rather than asking the model to generate final numeric ESG figures directly (which risks hallucinated or incorrect numbers), the model is trained to generate **placeholder-based templates** — e.g.:

```
{{company}} disclosed Scope 1 emissions of {{scope1_current}} tCO2e.
```

A separate Python pipeline then fills these placeholders with **verified, extracted KPI values**:

```
Alicon Castalloy Limited disclosed Scope 1 emissions of 14,258.71 tCO2e.
```

This "generate-the-structure, fill-the-numbers-in-code" design keeps the report's language fluent while guaranteeing that every reported figure is traceable to an extracted source value, not model-generated text.


---

## Pipeline

```
BRSR / Annual Report PDFs
        │
        ▼
KPI + metadata extraction (JSONL)          ── upstream extraction (see /scripts)
        │
        ▼
Placeholder-based SFT dataset construction  ── HYBRID SUSGEN-STYLE PLACEHOLDER SFT CONVERTER.py
        │
        ▼
LoRA fine-tuning (Unsloth)                  ── unsloth finetuning.py
        │
        ▼
Evaluation on held-out validation set       ── TEST TRAINED PLACEHOLDER SECTION-GENERATION LORA ADAPTER.py
        │
        ▼
Section generation + KPI placeholder fill   ── Single-Company ESG Report Generator.py
                                                FAST COMPANY-LEVEL ESG REPORT GENERATION USING PLACEHOLDER LoRA ADAPTER.py
```

---

## Files

| File | Purpose |
|---|---|
| `HYBRID SUSGEN-STYLE PLACEHOLDER SFT CONVERTER.py` | Converts extracted KPI + evidence + company metadata JSONL into a **placeholder-based SFT dataset** (train/valid/test JSONL). Builds one training example per report section (company overview, GHG emissions, energy, water, waste, social & diversity, governance, targets & transition, disclosure limitations), with numeric KPI values replaced by named placeholders (e.g. `{{scope1_current}}`, `{{water_consumption_current}}`). Also emits an audit CSV and a fixed section ordering file. |
| `unsloth finetuning.py` | Fine-tunes `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` using **LoRA (r=16, all attention + MLP projections)** via Unsloth on the placeholder SFT dataset. Uses 4-bit quantization, gradient checkpointing, cosine LR schedule, and 8-bit AdamW. Saves the resulting LoRA adapter. |
| `TEST TRAINED PLACEHOLDER SECTION-GENERATION LORA ADAPTER.py` | Loads the fine-tuned adapter and runs inference on the held-out validation set. Extracts and validates the placeholders produced by the model (checks for malformed single-brace placeholders, unexpected numeric leaks, etc.) to sanity-check generation quality before use. |
| `Single-Company ESG Report Generator.py` | Generates a full section-wise ESG report for a **single company**, either from an existing placeholder JSONL entry or from raw KPI/metadata/evidence input, then fills the generated placeholders with real KPI values. |
| `FAST COMPANY-LEVEL ESG REPORT GENERATION USING PLACEHOLDER LoRA ADAPTER.py` | Batched version of the above — generates and assembles full ESG reports for **many companies at once**, with speed optimizations (batched inference, template caching, optional skipping of LoRA for missing-data/disclosure sections) and an audit trail of any sections that fell back to a safe default. |
| `DATASETS.md` | Links to the source BRSR and Annual Report datasets (hosted on Kaggle) used upstream to build the KPI/metadata inputs for this pipeline. |
| `outputs_all years.zip` | Sample generated section-wise ESG report outputs. |

---

## Fine-Tuning Details

- **Base model:** `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit`
- **Method:** LoRA (r=16, α=16, dropout=0) via [Unsloth](https://github.com/unslothai/unsloth), targeting `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`
- **Precision:** 4-bit quantized base model, fp16 training
- **Trainer:** TRL `SFTTrainer`, max sequence length 4096
- **Optimizer:** 8-bit AdamW, cosine LR schedule, learning rate 1e-4, 500 max steps
- **Data:** Placeholder-based SFT examples built from BRSR/Annual Report KPIs and disclosures for **1,000+ Indian listed companies**, covering 10 fixed report sections per company

---

## Data Source

The BRSR and Annual Report PDFs used to build the KPI/metadata inputs for this pipeline are listed in [`DATASETS.md`](./DATASETS.md). Extraction of raw report text, KPIs, and metadata from these PDFs was handled upstream by a teammate as part of the same internship project; this component picks up from the extracted KPI/metadata JSONL to build the fine-tuning dataset and train/evaluate the model.
