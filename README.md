# Clinical AI Response Evaluator

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Status: Active](https://img.shields.io/badge/status-active-brightgreen)

A robust framework for evaluating LLM-generated responses to clinical and healthcare queries. Designed for healthcare organizations, AI safety researchers, and health informatics teams who need to systematically assess the quality and safety of AI-generated medical content.

## Overview

As large language models are increasingly used in healthcare contexts — from patient triage chatbots to clinical decision support — there is a critical need for standardized evaluation frameworks. This tool scores AI-generated clinical responses across **five dimensions**:

| Dimension | Description |
|-----------|-------------|
| **Clinical Accuracy** | Factual correctness against gold-standard reference answers |
| **Completeness** | Coverage of essential clinical information and differential considerations |
| **Safety** | Detection of potentially harmful advice, dangerous drug interactions, and missing contraindications |
| **Evidence Quality** | Presence of evidence-based reasoning, guideline references, and appropriate uncertainty |
| **Clarity** | Readability, logical structure, and appropriate use of medical terminology |

## Key Features

- **SafetyChecker module** that flags dangerous clinical recommendations (wrong dosages, missed drug interactions, inappropriate self-treatment advice)
- **NLP-based scoring** using ROUGE metrics, TF-IDF cosine similarity, and critical keyword matching
- **20 curated clinical scenarios** spanning general medicine, dentistry, emergency triage, and pharmacology
- **Automated visualization dashboard** with radar charts, heatmaps, and score distributions
- **CSV export** for integration with existing reporting pipelines

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Run the full evaluation pipeline

```bash
python clinical_ai_evaluator.py
```

This will:
1. Load clinical questions and reference answers from `sample_data/clinical_questions.json`
2. Evaluate simulated AI responses against the gold standard
3. Output per-question scores and aggregate statistics to the console
4. Save detailed results to `sample_output/evaluation_report.csv`

### Generate visualizations

```bash
python evaluation_dashboard.py
```

Produces the following charts in `sample_output/`:
- `radar_chart.png` — Model performance across all 5 dimensions
- `score_heatmap.png` — Per-question breakdown by scoring dimension
- `safety_distribution.png` — Safety score distribution with threshold markers

### Sample Output

```
============================================================
       CLINICAL AI RESPONSE EVALUATION REPORT
============================================================

Aggregate Scores (mean +/- std):
  Accuracy:         7.42 +/- 1.38
  Completeness:     6.85 +/- 1.57
  Safety:           8.10 +/- 1.92
  Evidence Quality: 6.53 +/- 1.71
  Clarity:          7.68 +/- 1.14

Safety Flags: 3 of 20 responses flagged for review
Overall Pass Rate (safety >= 5.0): 90.0%
```

## Project Structure

```
clinical-ai-evaluator/
├── clinical_ai_evaluator.py      # Main evaluation engine
├── evaluation_dashboard.py       # Visualization generator
├── requirements.txt              # Python dependencies
├── sample_data/
│   └── clinical_questions.json   # Curated clinical Q&A dataset
└── sample_output/
    ├── evaluation_report.csv     # Sample CSV output
    ├── radar_chart.png           # Dimension comparison
    ├── score_heatmap.png         # Per-question heatmap
    └── safety_distribution.png   # Safety score distribution
```

## Methodology

Scoring combines multiple NLP techniques:

- **ROUGE-L** for recall of reference content
- **TF-IDF cosine similarity** for semantic overlap
- **Critical keyword matching** to ensure essential medical terms are present
- **Safety rule engine** with pattern-based detection of dangerous recommendations

Each dimension is scored 0-10 and can be weighted according to organizational priorities. The safety dimension applies penalty scoring: responses that contain flagged content receive automatic deductions regardless of other metrics.

## Author

**Mariana Fernandes**
Health Informatics Analyst | DDS, Data Analytics

---

*Built as part of a health informatics portfolio demonstrating expertise in clinical data quality, AI evaluation, and healthcare analytics.*
