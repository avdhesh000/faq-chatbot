# FAQ Chatbot — Stage 1 (Python NLP Core + CLI)

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![NLP](https://img.shields.io/badge/NLP-NLTK-green)
![ML](https://img.shields.io/badge/Matching-TF--IDF%20%2B%20Cosine%20Similarity-orange)
![Status](https://img.shields.io/badge/Stage%201-Complete-brightgreen)
![AI%20Assisted](https://img.shields.io/badge/Built%20With-LLM%20Assistance-lightgrey)

A lightweight, offline-first retrieval FAQ chatbot built in Python. Instead of hardcoding keyword rules or requiring cloud APIs, it preprocesses questions with **NLTK**, vectorizes them with **TF-IDF (unigrams + bigrams)**, and ranks answers using **cosine similarity** against a confidence threshold defined directly inside the FAQ data file.

---

## Key Capabilities & Data Design

- **Single-Source Configuration:** The similarity `threshold` (default `0.22`) and `fallback_message` live inside your data file (`.json`, `.csv`, or `.xlsx`)—no Python code edits required to tune behavior.
- **Multi-Format Data Loader (`src/loader.py`):**
  - **JSON (`.json`):** Top-level `"threshold"`, `"fallback_message"`, and `"faqs"` array.
  - **CSV (`.csv`):** `# threshold: 0.22` and `# fallback_message: ...` header comments above `id,intent,question,answer`.
  - **Excel (`.xlsx`):** `Config` sheet (`setting`, `value`) paired with a `FAQs` sheet.
- **NLTK Preprocessing Pipeline (`src/preprocess.py`):** Lowercasing, punctuation/symbol stripping, word tokenization, stopword filtering (retaining domain/negation words like `not`, `no`, `after`, `before`, `refund`, `return`, `cancel`, `order`), and WordNet lemmatization.
- **Sparse TF-IDF + Cosine Similarity (`src/matcher.py`):** Uses `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)` with `Top-K` ranked suggestions and confidence gating.
- **Debug CLI (`src/bot.py`):** Displays cleaned tokens, matched intent, similarity score, active threshold, and confidence status in real time.

---

## Project Structure

```text
faq-chatbot-stage1/
├── .gitignore                # Excludes .venv, __pycache__, and local IDE files
├── README.md                 # Stage 1 documentation, facts, limitations & run guide
├── requirements.txt          # nltk, scikit-learn, pandas, openpyxl
├── data/
│   ├── sample_faqs.json      # 15 sample FAQs + threshold (0.22)
│   ├── sample_faqs.csv       # 15 sample FAQs + # threshold: 0.22
│   └── sample_faqs.xlsx      # Config tab + FAQs tab
└── src/
    ├── __init__.py
    ├── preprocess.py         # Text cleaning, stopword filtering & lemmatization
    ├── loader.py             # Reads .json, .csv, or .xlsx + extracts threshold
    ├── matcher.py            # TF-IDF indexing & cosine similarity scoring
    └── bot.py                # Interactive CLI runner
```

---

## Quick Start (Windows PowerShell)

```powershell
# 1. Create & activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the CLI chatbot (default: data/sample_faqs.json)
python -m src.bot --debug
```

### Switch Data Formats (CSV or Excel)

```powershell
python -m src.bot --faqs data/sample_faqs.csv --debug
python -m src.bot --faqs data/sample_faqs.xlsx --debug
```

---

## Performance Facts & Threshold Tuning

| Metric / Aspect | Behavior |
| :--- | :--- |
| **Memory Footprint** | ~KB for 20 FAQs; ~1–5 MB sparse matrix for 1,000 FAQs |
| **Index Fit Time** | ~10–30 ms (20 FAQs) to ~0.2–1.0 s (1,000 FAQs), run once on startup |
| **Per-Query Latency** | ~1–10 ms per user question |
| **Recommended Starting Threshold** | `0.18–0.25` (~5–15 FAQs) \| `0.22–0.32` (~30 FAQs) \| `0.25–0.35` (50–100+ FAQs) |

> **Tip:** Edit `"threshold"` directly inside your `.json`, `.csv`, or `.xlsx` file after testing sample queries with `--debug` to find the cutoff that best separates valid paraphrases from out-of-scope questions.

---

## Known Limitations

- **Lexical / N-Gram Overlap Only:** TF-IDF matches literal words and bigrams rather than deep semantic meaning. Synonyms absent from the stored FAQ question (e.g., *"parcel"* vs. *"delivery"*) may receive lower scores unless added to the FAQ phrasing.
- **No Built-In Typo Correction:** Misspelled words outside the fitted vocabulary are ignored during vectorization.
- **Corpus-Size Sensitivity:** On very small FAQ lists (<10 items), single shared words carry higher IDF weight and can occasionally trigger false positives; expanding FAQ coverage or tuning the threshold mitigates this.
- **Lemmatization Without POS Tagging:** Default WordNet lemmatization operates without part-of-speech tags, which can occasionally normalize verbs unconventionally.

---

## LLM Assistance Disclosure

This project's code structure, preprocessing pipeline, and documentation were generated and refined with the assistance of an LLM (Gemini).
