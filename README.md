# SMS Spam Detection with Classical ML, Encoder-Only Transformers, and Decoder-Only LLMs (LoRA)

This repository contains a university project for the **LLM / NLP** course: **binary text classification** on the **SMS Spam** dataset.  
Goal: compare three families of approaches and evaluate them consistently with the same metrics and visualizations.

## Project topic

**Task:** Detect whether an SMS message is **spam** or **ham** (not spam).  
**Dataset:** `ucirvine/sms_spam` (Hugging Face Datasets)

## What’s inside

- **Approach 1 — Classical features + ML**
  - **TF‑IDF** text representations
  - **Logistic Regression** classifier
- **Approach 2 — Encoder-only Transformer**
  - **DistilBERT** fine-tuned for sequence classification
- **Approach 3 — Decoder-only (generative) LLM**
  - **Few-shot prompting (ICL)**: model generates `spam` / `ham` without training
  - **PEFT (LoRA)**: efficient fine-tuning of a decoder-only model (`distilgpt2`) to generate labels reliably

For each approach:
- metrics on **train** and **test**: **accuracy, precision, recall, F1** (per class)
- **confusion matrices** on train/test
- **UMAP** visualization of learned representations (subset of test set)

## Repository structure

```
.
├── docs/
│   └── LLM_Sprawozdanie_projektowe.pdf # final report (PDF)
├── notebook/
│   └── ProjektLLM.ipynb # Jupyter notebook with experiments
└── graphs/
    ├── train_test_confusion_tfidf.png
    ├── train_test_confusion_bert.png
    ├── train_test_confusion_gpt2_lora.png
    ├── umap_tfidf.png
    ├── umap_bert_cls.png
    └── umap_gpt2_lora.png
```


## Key results (test set)

From the final report in `docs/`:

| Model | Accuracy | Precision (spam) | Recall (spam) | F1 (spam) |
|---|---:|---:|---:|---:|
| TF‑IDF + Logistic Regression | 0.97 | 0.99 | 0.69 | 0.87 |
| DistilBERT (fine-tuned) | 0.99 | 0.98 | 0.95 | 0.97 |
| distilgpt2 + LoRA (PEFT) | 0.98 | 0.95 | 0.94 | 0.94 |


## How to run

### Google Colab 
1. Upload the notebook from `notebook/` to Colab
2. Enable GPU: **Runtime → Change runtime type → T4 GPU**
3. Run all cells



