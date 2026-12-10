# FOMC Monetary Policy Stance Classifier

An end-to-end NLP pipeline that classifies Federal Reserve (FOMC) sentences into three monetary policy stances (**Dovish**, **Hawkish**, **Neutral**) using the `gtfintechlab/fomc_communication` dataset, with data-leakage filtering against scraped FOMC statements and multi-seed `roberta-base` fine-tuning[cite: 9].

## Dataset & Leakage Prevention
- **Source Dataset:** `gtfintechlab/fomc_communication` (**1,984** training sentences, **496** test sentences across 3 classes: `0=Dovish`, `1=Hawkish`, `2=Neutral`)[cite: 9].
- **FOMC Statement Corpus:** Scraped **105** historical/calendar FOMC statements (`2011-01-26` to `2024-12-18`) from `federalreserve.gov`[cite: 9].
- **Leakage Filtering:** Purged **38** training sentences overlapping with downstream FOMC statements, leaving **1,946** clean training sentences[cite: 9].

## Model Benchmarks (Test Set: 496 Sentences)
| Model / Baseline | Accuracy | Macro F1 | Notes |
| :--- | :---: | :---: | :--- |
| Keyword Lexicon | `0.4556` | `0.3723` | Rule-based hawkish/dovish token count |
| TF-IDF + Logistic Regression | `0.5685` | `0.5526` | 10K features, 1–2 n-grams, balanced class weights |
| Fine-Tuned `roberta-base` (Seed `42`) | `0.6915` | `0.6757` | 4 epochs, FP16, best checkpoint selected by Macro F1[cite: 9] |

## How to Run
1. Open the notebook in **Google Colab** (or Jupyter) with GPU runtime enabled[cite: 9].
2. Run the cells in order to scrape FOMC statements, filter training overlap, evaluate the lexicon and TF-IDF baselines, and fine-tune `roberta-base` across random seeds (`42`, `100`, `2024`)[cite: 9].