# NLI Debiasing Generalization Study 
**"The Architecture Was Doing the Work: Why NLI Debiasing Results Do Not Generalise"**  

Author: Prabhjot Singh

Accepted to the EMNLP 2026 Workshop on Insights from Negative Results in NLP ✨

---

## Overview

NLI debiasing papers routinely report improvements on the HANS diagnostic
benchmark while evaluating on a single architecture and a single training
corpus. This study asks whether those improvements generalise. The answer is no.

We run **44 controlled experiments** — 11 debiasing strategies × 2 models ×
2 training corpora — under identical conditions with Wilson 95% confidence
intervals throughout. On ELECTRA-small (87.4% in-domain accuracy), every
debiasing intervention fails: all methods fall within the baseline confidence
interval on HANS (CoV = 0.75%). On RoBERTa-base, methods show real but
inconsistent effects — the median intervention hurts, and method rankings
reverse across corpora. The root cause is model capacity: debiasing methods
presuppose a representational substrate that not all architectures possess,
a precondition the literature neither states nor tests.

---

## Key Findings

| Finding | Result |
|---|---|
| ELECTRA debiasing failure | All 10 methods within baseline CI, CoV = 0.75% |
| RoBERTa method sensitivity | CoV = 10.76%, ~14× higher than ELECTRA |
| Median RoBERTa intervention | Hurts HANS accuracy (Wilcoxon p = 0.065) |
| Dataset-method reversal | Contrastive aug: +3.59pp MNLI, −2.02pp SNLI |
| Robustness-accuracy correlation | r = +0.848 on RoBERTa (inverts assumed tradeoff) |
| Best method overall | ANLI augmentation: +5.85pp HANS, zero in-domain cost |
| Worst method overall | DFL γ=3.0: −15.63pp HANS, −22.96pp in-domain |

---
## Repository Structure

```
nli-debiasing-generalisation-study/
├── nli_common.py          # Shared library: dataset loading, loss functions,
│                          # augmentation pipelines, evaluation logic
├── run_electra.py         # ELECTRA-small experiment driver
├── run_roberta.py         # RoBERTa-base experiment driver
├── make_tables.py         # Post-hoc analysis and statistics
├── preflight.py           # Environment and dependency checks
├── logs/                  # Training logs (electra.log, roberta.log)
├── outputs/               # Per-run model weights, predictions, loss history
└── results/
    ├── master_results.csv      # All 88 rows (44 experiments × 2 eval sets)
    ├── ledger_electra.json     # Resumable run tracking for ELECTRA
    ├── ledger_roberta.json     # Resumable run tracking for RoBERTa
    └── paper_tables.xlsx       # Full analysis workbook (12 sheets)
```
---

## Methods Evaluated

| Family | Methods |
|---|---|
| Degenerate reference | Hypothesis-Only |
| Loss modification | Label Smoothing (ε=0.15), Confidence Penalty (β=0.1) |
| Bias-model-based | Ensemble Debiasing, Product-of-Experts, DFL γ=3.0, DFL γ=2.0 |
| Data augmentation | ANLI Augmentation, Contrastive Augmentation (150K), Aggressive Augmentation (30%) |

---

## Models and Datasets

| | ELECTRA-small | RoBERTa-base |
|---|---|---|
| Checkpoint | google/electra-small-discriminator | FacebookAI/roberta-base |
| Parameters | 14M | 125M |
| Pretraining | Replaced-Token-Detection | Masked Language Modelling |
| SNLI in-domain | 87.41% | 91.50% |
| HANS baseline | 49.84% | 67.21% |

Training corpora: SNLI (549K), MNLI (393K). OOD evaluation: HANS (30K).

---

## Reproducing Results

**Requirements**
```bash
pip install torch transformers datasets scipy numpy pandas openpyxl
```

**Run ELECTRA experiments**
```bash
python run_electra.py
```

**Run RoBERTa experiments**
```bash
python run_roberta.py
```

**Generate tables and statistics**
```bash
python make_tables.py
```

All experiments use seed 42 (Python / NumPy / PyTorch / CUDA). Results are
written to `results/master_results.csv`. The run ledgers support resuming
interrupted experiment suites without rerunning completed experiments.

---

## Evaluation Protocol

- All HANS accuracies reported with Wilson 95% confidence intervals
- Systematic improvement tested with Wilcoxon signed-rank tests (10 methods vs. baseline)
- Method ranking consistency measured with Spearman ρ between SNLI and MNLI rankings
- Pairwise significance via McNemar tests with Bonferroni correction
- Premise-irrelevance gap (full model minus hypothesis-only HANS accuracy) reported
  as a diagnostic of premise conditioning capacity
