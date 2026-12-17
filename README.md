# QueryBridge — Intelligent FAQ Chatbot

**QueryBridge** is a retrieval-based NLP FAQ chatbot built with Python, Flask, NLTK, and scikit-learn for college enquiry and student support. It preprocesses natural-language questions, vectorizes them with TF-IDF, computes cosine similarity against a curated FAQ dataset, and returns the most relevant stored answer—or a safe fallback when confidence is below the similarity threshold.

> **Demo Dataset Notice:** QueryBridge is a demonstration project for generic college enquiries. The 115 FAQs in `data/faqs.csv` are clearly labelled demonstration content and do **not** represent verified fees, dates, eligibility rules, contacts, or policies of any specific institution. The CSV dataset is designed to be replaced with verified institutional data before real-world use.

---

## Project Objectives & CodeAlpha Task 2 Requirements

This project fulfills all five requirements of **CodeAlpha Internship Task 2 (Chatbot for FAQs)**:

1. **FAQ Collection:** Curated 115 distinct canonical FAQs (460 total indexed questions including alternative phrasings) across 14 college enquiry categories.
2. **NLP Preprocessing:** Implemented an NLTK pipeline (`preprocess.py`) covering Unicode/case normalization, contraction expansion, punctuation removal, tokenization, stop-word filtering with negation preservation, and WordNet lemmatization.
3. **Similarity Matching:** Vectorized preprocessed FAQs once at startup using scikit-learn `TfidfVectorizer` (unigrams + bigrams) and matched user queries via cosine similarity.
4. **Chatbot Response & Fallback:** Returns the best matching stored answer above a validation-tuned similarity threshold (`0.40`) and a helpful fallback message for unrelated or low-confidence queries.
5. **Interactive Chat UI:** Built a responsive, accessible web interface (`HTML5`, `CSS3`, `Vanilla JS`) connected directly to the Flask `/chat` API.

---

## Features

- **115 Canonical FAQs across 14 Categories:** Admissions, Courses, Eligibility, Fees, Scholarships, Examinations, Placements, Internships, Hostel, Library, Campus Facilities, College Timings, Student Support, and Contact Information.
- **Fast In-Memory Retrieval:** TF-IDF matrix is fitted once at startup (`460` indexed canonical + alternative questions) and reused across requests.
- **Negation-Aware Preprocessing:** Preserves words like `no`, `not`, `nor`, `neither`, `never`, and `cannot` and expands contractions (`don't` -> `do not`) before stop-word removal.
- **Interactive Web Interface:**
  - Suggested FAQ chips and an expandable **Browse Topics** sidebar populated from `data/faqs.csv`.
  - Session chat history with timestamps, matched category badges, typing indicator, and **Clear chat** (which also aborts in-flight requests).
  - Safe `textContent` rendering to prevent HTML/XSS injection.
  - Responsive layout for desktop, tablet, and mobile (`320px`+), with error/retry handling and `1000`-character input validation.

---

## Technology Stack

- **Backend:** Python 3.12, Flask 3.1.3, Gunicorn 27.0.1
- **NLP & ML:** NLTK 3.10.4, scikit-learn 1.10.0, pandas 3.1.2, numpy 2.5.5, scipy 1.18.1
- **Frontend:** HTML5, CSS3, Vanilla JavaScript
- **Dataset:** UTF-8 CSV (`data/faqs.csv`, `data/evaluation.csv`)
- **Testing:** pytest 9.2.0

---

## Project Structure

```text
CodeAlpha_FAQChatbot/
  app.py                    # Flask application, routes, and API validation
  chatbot.py                # FAQChatbot engine (dataset validation, TF-IDF, cosine similarity)
  preprocess.py             # Reusable NLTK preprocessing pipeline
  data/
    faqs.csv                # 115 canonical FAQs + JSON-encoded alternative phrasings
    evaluation.csv          # 70 independently phrased validation & held-out test queries
  templates/
    index.html              # QueryBridge chat UI template
  static/
    css/style.css           # Responsive, accessible styling
    js/script.js            # Frontend state, fetch('/chat'), safe DOM rendering
  tests/
    test_preprocess.py      # Unit tests for NLP preprocessing
    test_chatbot.py         # Unit tests for TF-IDF matching & dataset validation
    test_api.py             # Integration tests for Flask endpoints
  scripts/
    evaluate.py             # Validation threshold tuning & held-out evaluation script
  requirements.txt          # Pinned Python dependencies
  .gitignore
  README.md
```

---

## How the Chatbot Works

1. **NLP Preprocessing (`preprocess.py`):**
   - Normalizes Unicode (`NFKC`) and converts text to lowercase.
   - Expands common English contractions (`can't`, `don't`, `isn't`, etc.) so negations are not lost.
   - Strips punctuation while preserving alphanumeric terms and numbers (e.g. `12th`, `75`).
   - Tokenizes with NLTK `word_tokenize`, removes English stop words (while keeping `no`, `not`, `nor`, `neither`, `never`, `cannot`, `without`), and lemmatizes nouns and verbs with `WordNetLemmatizer`.
   - Uses `punkt`, `punkt_tab`, `stopwords`, `wordnet`, and `omw-1.4`.
2. **TF-IDF Vectorization (`chatbot.py`):**
   - Every canonical question and each alternative phrasing in `data/faqs.csv` is preprocessed and indexed separately, mapped back to its canonical `faq_id`.
   - `TfidfVectorizer(ngram_range=(1, 2), lowercase=False)` fits once on the corpus at startup.
3. **Cosine Similarity Matching:**
   - Each incoming query is preprocessed with the exact same pipeline, transformed into a TF-IDF vector, and compared against the cached sparse matrix using `cosine_similarity`.
   - Scores are aggregated per `faq_id` using the maximum score across its canonical and alternative phrasings.
   - If the top score meets `DEFAULT_SIMILARITY_THRESHOLD` (`0.40`), the stored answer is returned; otherwise, the fallback message is returned.

---

## Local Setup & Execution (Windows PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m nltk.downloader -d .\nltk_data punkt punkt_tab stopwords wordnet omw-1.4
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

Run automated tests and evaluation:

```powershell
python -m pytest -v
python scripts/evaluate.py
```

---

## API Documentation

### `GET /`
Renders the QueryBridge chat interface (`templates/index.html`).

### `GET /health`
Returns service health and loaded FAQ count:
```json
{"status": "ok", "faq_count": 115}
```

### `POST /chat`
Accepts JSON:
```json
{"message": "How do I apply for admission?"}
```

**Matched Response (`200 OK`):**
```json
{
  "answer": "Check the institution's official admissions portal for the application form, step-by-step instructions, and required documents.",
  "matched": true,
  "faq_id": "ADM001",
  "category": "Admissions",
  "similarity": 1.0
}
```

**Fallback Response (`200 OK`):**
```json
{
  "answer": "I couldn't find a reliable answer to that question. Try rephrasing it or ask about admissions, courses, fees, scholarships or campus facilities.",
  "matched": false,
  "faq_id": null,
  "category": null,
  "similarity": 0.142
}
```

**Validation Errors (`400 Bad Request`):** Returned for non-JSON requests, malformed JSON, missing/non-string/blank `message`, or messages exceeding 1000 characters.

---

## Testing & Evaluation Results

### Automated Tests (`pytest`)
- `28` unit and integration tests across `tests/test_preprocess.py`, `tests/test_chatbot.py`, and `tests/test_api.py`.

### Retrieval Evaluation (`scripts/evaluate.py`)
Evaluated on `data/evaluation.csv` (70 independently phrased queries not present in `data/faqs.csv`: 22 validation, 48 held-out test) with threshold tuned on the validation split (`0.40`):

- **Validation Split (22 queries):**
  - In-domain Top-1 Accuracy: `7/14` (`50.0%`)
  - Unrelated Rejection Rate: `8/8` (`100.0%`)
- **Held-Out Test Split (48 queries):**
  - In-domain Top-1 Accuracy: `25/34` (`73.53%`)
  - Unrelated Rejection Rate: `12/14` (`85.71%`)

### Known Limitations
- **Lexical Matching:** TF-IDF + cosine similarity relies on shared vocabulary and n-grams rather than deep semantic embeddings. Queries using completely unseen synonyms (e.g., *"papers"* instead of *"documents"* or *"certificates"*) may score below threshold or match a neighboring FAQ in the same category.
- **Short-Query Sensitivity:** Single-word overlap on short queries can occasionally produce moderate cosine similarity for out-of-domain queries (e.g., *"cost"* matching a fee FAQ).
- **English Only:** Preprocessing and stop-word lists are configured for English.

---

## Deployment Instructions (Render)

1. Push the repository to GitHub (excluding `venv/` and `nltk_data/` via `.gitignore`).
2. Create a new **Web Service** on Render connected to your GitHub repository.
3. Configure:
   - **Build Command:**
     ```bash
     pip install -r requirements.txt && python -m nltk.downloader -d ./nltk_data punkt punkt_tab stopwords wordnet omw-1.4
     ```
   - **Start Command:**
     ```bash
     gunicorn --bind 0.0.0.0:$PORT app:app
     ```
   - **Health Check Path:** `/health`
   - **Environment Variables (optional):** `SIMILARITY_THRESHOLD=0.40` (`preprocess.py` automatically adds `./nltk_data` relative to the project root to `nltk.data.path`).

---

## Future Enhancements

- Add synonym expansion or dense sentence embeddings (if heavier dependencies are acceptable) to improve recall on unseen paraphrases.
- Add clarifying suggestions when two candidate FAQs have close similarity scores.
- Support importing institutional FAQs from a CMS or admin-verified JSON/CSV feed.
