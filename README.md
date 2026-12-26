# FOMC Monetary Policy Stance Classifier

An end-to-end NLP pipeline that classifies Federal Reserve (FOMC) sentences into three monetary policy stances (**Dovish**, **Hawkish**, **Neutral**) using the `gtfintechlab/fomc_communication` dataset, with data-leakage filtering against scraped FOMC statements and multi-seed `roberta-base` fine-tuning.

## Dataset & Leakage Prevention
- **Source Dataset:** `gtfintechlab/fomc_communication` (**1,984** training sentences, **496** test sentences across 3 classes: `0=Dovish`, `1=Hawkish`, `2=Neutral`).
- **FOMC Statement Corpus:** Scraped **105** historical/calendar FOMC statements (`2011-01-26` to `2024-12-18`) from `federalreserve.gov`.
- **Leakage Filtering:** Purged **38** training sentences overlapping with downstream FOMC statements, leaving **1,946** clean training sentences.

## Model Benchmarks (Test Set: 496 Sentences)
| Model / Baseline | Accuracy | Macro F1 | Notes |
| :--- | :---: | :---: | :--- |
| Keyword Lexicon | `0.4556` | `0.3723` | Rule-based hawkish/dovish token count |
| TF-IDF + Logistic Regression | `0.5685` | `0.5526` | 10K features, 1–2 n-grams, balanced class weights |
| Fine-Tuned `roberta-base` (Seed `42`) | `0.6915` | `0.6757` | 4 epochs, FP16, best checkpoint selected by Macro F1 |
| Fine-Tuned `roberta-base` (mean of 3 seeds) | `0.6841 ± 0.0119` | `0.6683 ± 0.0134` | Seeds `42`, `100`, `2024` |

## Does Fed Tone Predict the 2Y Treasury Yield?
The second half of the notebook scores each FOMC statement for hawkishness and tests whether that helps predict if the 2Y yield rises over the next 20 trading days. Monthly macro data is lagged 45 days, and evaluation is purged walk-forward over **65** out-of-sample meetings.

| Model | Out-of-Sample AUC |
| :--- | :---: |
| Logistic Regression (macro only) | `0.5389` |
| Logistic Regression (macro + tone) | `0.5531` |
| LightGBM (macro + tone) | `0.4222` |

Adding tone lifts AUC by `+0.0142`, but the paired bootstrap 95% CI is `[-0.0256, +0.0559]`. That includes zero, and the smallest effect this sample could reliably detect is about `0.058`. **The result is inconclusive: there is no reliable evidence here that tone adds predictive power.**

## How to Run
1. Open the notebook in **Google Colab** (or Jupyter) with GPU runtime enabled.
2. Run the cells in order to scrape FOMC statements, filter training overlap, evaluate the lexicon and TF-IDF baselines, and fine-tune `roberta-base` across random seeds (`42`, `100`, `2024`), then run the yield test.
