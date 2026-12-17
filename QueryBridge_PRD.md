# QueryBridge — Product Requirements Document (PRD)

**Project:** CodeAlpha_FAQChatbot | **Task:** 2 — Chatbot for FAQs
**Version:** 1.0 | **Status:** Ready for implementation
**Audience:** Antigravity coding agent and project developer

## 1. Implementation directive
Build a complete, runnable, deployable FAQ chatbot in the current project workspace. Inspect existing files before editing; if the workspace is empty, initialize the structure below. Implement the requirements in order, test the application, and document the results. Do not merely generate a plan or mockup. Do not overwrite unrelated files, commit, push, create branches, or deploy automatically. Stop after implementation and verification; the developer handles Git and deployment manually.

## 2. Product overview
QueryBridge is an NLP-based college enquiry assistant that retrieves the most relevant answer from a curated FAQ dataset. It accepts natural-language questions, preprocesses them, converts them to TF-IDF vectors, calculates cosine similarity against stored questions, and returns the best matching FAQ answer or a safe fallback. It is a retrieval-based chatbot, not a generative AI assistant.

**Domain assumption:** A generic college enquiry assistant, not an official chatbot for a named institution. Use clearly labelled demonstration content; do not invent real college fees, dates, eligibility, contacts or policies. The dataset must be replaceable with verified institutional information later.

## 3. Scope and success criteria
| ID | Requirement | Acceptance criterion |
|---|---|---|
| R1 | Collect FAQ questions and answers | At least 100 distinct FAQ entries across at least 8 categories, with meaningful answers and alternative phrasings |
| R2 | NLP preprocessing | NLTK tokenization, normalization, stop-word handling and lemmatization applied consistently to stored questions and user input |
| R3 | Similarity matching | Scikit-learn TF-IDF and cosine similarity return the highest-scoring eligible FAQ |
| R4 | Chatbot response | Correct stored answer displayed for supported queries; fallback for low-confidence or unrelated queries |
| R5 | Chat UI (optional in assignment, required in this PRD) | Responsive, accessible web interface connected to the real Python backend |
| R6 | Delivery | Runnable source code, dataset, tests, README, requirements and deployment instructions |

Out of scope: LLM APIs, paid AI services, user accounts, databases, admin dashboard, voice input, multilingual NLP, web scraping, and automatic deployment. Initial matching language is English.

## 4. Technology stack
- Python 3.11 or 3.12; Flask for HTTP API and template serving.
- NLTK for preprocessing; scikit-learn for TF-IDF and cosine similarity; pandas for CSV loading.
- HTML5, CSS3 and vanilla JavaScript for the frontend. No React or other frontend framework.
- CSV for FAQ storage; pytest for automated tests; Gunicorn for production on Linux.
- GitHub for source control; Render-compatible deployment (hosting availability and pricing to be checked by developer). GitHub Pages alone cannot execute Flask.
- Pin compatible dependency versions after verifying installation. No API keys or external AI services required.

## 5. Project structure
```text
CodeAlpha_FAQChatbot/
  app.py
  chatbot.py
  preprocess.py
  data/faqs.csv
  data/evaluation.csv
  templates/index.html
  static/css/style.css
  static/js/script.js
  tests/test_preprocess.py
  tests/test_chatbot.py
  tests/test_api.py
  scripts/evaluate.py
  requirements.txt
  README.md
  .gitignore
```
Use paths relative to the source file, not the current working directory. Exclude virtual environments, caches and secrets from Git.

## 6. FAQ dataset
Use UTF-8 CSV with columns `faq_id,category,question,answer,alternatives`. Store alternatives as a JSON array string inside a properly quoted CSV field. Each FAQ has a unique stable ID, a canonical question, a nonempty answer and ideally 2–3 alternative phrasings. Index each alternative separately but map it back to its canonical FAQ ID.

Categories: admissions, courses, fees, scholarships, examinations, placements, hostel, library, campus facilities, student support. Include at least 100 distinct canonical FAQs, not merely duplicated paraphrases. Avoid contradictory or near-identical questions with different answers. Validate required fields, duplicate IDs, invalid alternatives and empty processed text at startup.

Example (demonstration content):
| ID | Category | Question | Answer | Alternative |
|---|---|---|---|---|
| ADM001 | Admissions | How do I apply for admission? | Check the institution's official admissions portal for the application process and required documents. | How can I register for admission? |
| FEE001 | Fees | How can I pay my fees? | Contact the accounts office for approved payment methods and payment deadlines. | What are the fee payment options? |
| HOS001 | Hostel | Is hostel accommodation available? | Check with the hostel office for availability, eligibility and application details. | How do I get a hostel room? |

Display a clear demo-data notice in the interface and README. Do not present sample answers as verified institutional policies.

## 7. NLP and matching pipeline
1. Load and validate FAQ data at application startup.
2. Normalize Unicode and case, normalize whitespace, tokenize using NLTK, remove unnecessary punctuation and stop words, preserve meaningful negation (no, not, nor) and important numbers, then lemmatize. Handle contractions carefully so negation is not lost.
3. Apply the same preprocessing function to every canonical question, alternative and user query.
4. Fit a `TfidfVectorizer` once on the processed FAQ question corpus, using word unigrams and bigrams (`ngram_range=(1,2)`). Cache the sparse matrix in memory; never refit on each request.
5. Transform the processed user query using the fitted vectorizer. Calculate cosine similarity against indexed questions.
6. Aggregate by FAQ ID using the maximum score for each FAQ; select the highest-scoring FAQ deterministically.
7. Start with a configurable minimum similarity threshold of 0.30; tune it on validation data. A zero vector or empty processed query must return fallback. For ambiguous close matches between different FAQs, optionally ask the user to clarify rather than guess.
8. Return the stored answer, matched FAQ ID, category and similarity score. Do not generate or fabricate answers. Similarity is not a calibrated probability.

Fallback: “I couldn't find a reliable answer to that question. Try rephrasing it or ask about admissions, courses, fees, scholarships or campus facilities.”

Install required NLTK resources during setup/build, not on every request. Document the exact resources used (e.g. punkt, punkt_tab, stopwords, wordnet, omw-1.4). Fail clearly if required data is missing.

## 8. Backend API contract
`GET /` renders the chat page. `GET /health` returns HTTP 200 when the FAQ index is initialized. `POST /chat` accepts JSON:
```json
{"message":"How can I apply for admission?"}
```
Successful match (illustrative score):
```json
{"answer":"Check the institution's official admissions portal for the application process and required documents.","matched":true,"faq_id":"ADM001","category":"Admissions","similarity":0.82}
```
Fallback uses HTTP 200, `matched:false`, null FAQ ID/category and the actual similarity score. Invalid JSON, missing/non-string/blank message or message exceeding 1000 characters returns HTTP 400 with a readable JSON error. Unexpected failures return HTTP 500 with a generic message, not a traceback. Limit request body size. Keep debug mode disabled in production. Do not persist user messages or log their raw contents by default.

## 9. UI/UX requirements
Design a professional, original FAQ support interface, not a generic AI/Claude-style template. Use a compact centered QueryBridge wordmark, subtle tagline “Find the answers you need”, and a practical chat workspace. Proposed palette: off-white #F5F6F2, white #FFFFFF, deep forest #203D35, charcoal #202522, muted text #64716B, borders #DFE4DF. Use Public Sans or a suitable system sans-serif fallback; restrained typography, modest corner radii, clear borders, no gradients, glassmorphism, sparkle icons or oversized marketing sections.

- Header with product name, FAQ assistant label and clear-chat control.
- Welcome message and 4–6 clickable suggested questions drawn from the actual dataset.
- Distinct user and bot messages, optional timestamps, scrollable conversation area and automatic scrolling to latest message.
- Message input, Send button, Enter to send (Shift+Enter for newline if using textarea), 1000-character validation.
- Pending indicator while waiting for backend; prevent duplicate submissions; show network errors with a retry option.
- Clear chat resets the conversation and invalidates pending responses; no page reload required.
- Render responses and user input safely using textContent, not raw HTML. Do not fake responses or artificial delays.
- Responsive layout at 320px, 768px and desktop widths; no horizontal overflow; keyboard navigation, visible focus, accessible labels, live region for responses and adequate contrast.
- Show demo-data notice. Do not show similarity as a percentage of correctness; diagnostic score may be available in API/tests only.
- Chat history is session-memory only; no persistent storage or authentication required.

## 10. Evaluation and testing
Create a separate `data/evaluation.csv` with columns `query,expected_faq_id,split`; blank expected ID denotes an unrelated query. Include at least 60 independently phrased queries: 40 in-domain and 20 unrelated/ambiguous, split into validation and held-out test sets. Do not copy evaluation queries into indexed alternatives. Tune threshold only on validation data; report held-out results separately.

Report top-1 correct FAQ rate for in-domain queries, fallback rate for unrelated queries, and examples of incorrect matches. Initial targets: at least 80% correct in-domain matches and 90% unrelated-query rejection on held-out data; these are goals, not guaranteed results. If targets are missed, report actual results and limitations honestly. Avoid claiming semantic understanding beyond lexical matching.

Automated tests must cover preprocessing, negation, case and punctuation, exact FAQ, paraphrase, unknown vocabulary, unrelated query, empty query, threshold behavior, alternative-to-canonical mapping, malformed dataset, API success/fallback, invalid JSON, invalid input and length limits. Manually verify real frontend/backend integration, suggested questions, send/clear, pending/error states, safe rendering and mobile/desktop layouts. Do not claim browser/device tests that were not run.

## 11. Implementation sequence
1. Inspect workspace and initialize project structure and dependencies.
2. Create and validate the FAQ dataset and separate evaluation dataset.
3. Implement preprocessing and retrieval engine; verify via unit tests.
4. Implement Flask routes and API validation; test with Flask test client.
5. Build responsive frontend and connect it to the actual `/chat` API.
6. Run evaluation, tune on validation split and report held-out metrics.
7. Run regression tests and verify UI; fix discovered issues within scope.
8. Write README, deployment instructions and final implementation report. Stop without committing or pushing.

## 12. Local setup and deployment
Document Windows PowerShell commands:
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m nltk.downloader punkt punkt_tab stopwords wordnet omw-1.4
python app.py
```
Open `http://127.0.0.1:5000`. Run tests with `python -m pytest` and evaluation with `python scripts/evaluate.py` (ensure imports work from project root).

For Render-compatible Linux hosting, document build command `pip install -r requirements.txt && python -m nltk.downloader -d ./nltk_data punkt punkt_tab stopwords wordnet omw-1.4`, set `NLTK_DATA` to the absolute deployed path of that directory (or configure the application to add its project-relative nltk_data directory to NLTK search paths), and start command `gunicorn --bind 0.0.0.0:$PORT app:app`. Verify exact resource requirements and hosting configuration. Use `/health` for health checks. Serve frontend and API from the same origin. Do not deploy automatically.

## 13. Final deliverables and definition of done
- Complete working source code and FAQ dataset; no placeholder core functionality.
- All five original CodeAlpha task requirements implemented, including chat UI.
- README explaining project purpose, architecture, NLP algorithm, dataset, setup, tests, limitations and deployment.
- Automated tests and evaluation script with actual results.
- Final report listing files created/modified, FAQ counts and categories, dependency versions, commands executed, test results, measured evaluation metrics, screenshots if actually captured, known limitations and manual deployment steps.
- Explicitly report any blockers, unexecuted tests or incomplete requirements. Do not claim the site is live unless deployment was independently verified.
- Leave changes uncommitted. Do not commit, push, create pull requests or modify unrelated repositories.
