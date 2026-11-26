# AI Intern Take-Home Assignment

Support-ticket NLP cleaning, REST API ingestion with graceful fallback, and written answers
on prompt engineering, RAG chunking and prompt-injection defense.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Assignment Objectives](#assignment-objectives)
3. [Rubric Coverage](#rubric-coverage)
4. [Features](#features)
5. [Technology Stack](#technology-stack)
6. [Project Structure](#project-structure)
7. [Prerequisites](#prerequisites)
8. [Setup](#setup)
9. [Running Part 1 - NLP Cleaner](#running-part-1---nlp-cleaner)
10. [Running Part 2 - API Client](#running-part-2---api-client)
11. [Expected Outputs](#expected-outputs)
12. [Testing the API Fallback with a Broken URL](#testing-the-api-fallback-with-a-broken-url)
13. [Running the Unit Tests](#running-the-unit-tests)
14. [Implementation Details](#implementation-details)
15. [Assumptions and Challenges](#assumptions-and-challenges)
16. [Future Improvements](#future-improvements)

---

## Project Overview

The project has three parts:

| Part | File | What it does |
|------|------|--------------|
| 1 | `task1_nlp_cleaner.py` | Cleans raw support tickets (duplicates, empty queries, HTML), turns each query into keywords (lowercase, punctuation removal, tokenization, stop-word removal, optional stemming bonus), counts tickets per category, finds the Top 5 keywords and saves `data/cleaned_tickets.json`. |
| 2 | `task2_api_client.py` | Calls the JSONPlaceholder `/posts` API, converts the first five posts into RAG-ready documents and falls back to two mock documents if anything goes wrong. |
| 3 | `ANSWERS.md` | Answers to the six Part 3 questions (A1-C2): prompt engineering and hallucinations, RAG document chunking, and AI safety / prompt injection. |

## Assignment Objectives

1. Write clean, modular, well-documented Python.
2. Apply basic NLP text preprocessing.
3. Integrate a REST API with robust error handling and logging.
4. Explain prompt engineering and RAG fundamentals.
5. Show awareness of AI safety and prompt injection.
6. Follow good documentation and Git practices.

## Rubric Coverage

| Rubric category | Points | Where it is covered |
|-----------------|--------|---------------------|
| Environment, Git & README | 15 | `.venv` virtual environment, `requirements.txt`, this README (setup, run steps, assumptions, challenges), `ANSWERS.md`, small focused commits, `.gitignore` keeping `venv/`, `.venv/`, caches and `.env` out of Git |
| Part 1: Python & Basic NLP | 35 (+2 bonus) | `task1_nlp_cleaner.py`: `clean_tickets()`, `preprocess_text()`, `analyze_tickets()`; bonus stemmer `stem_word()` |
| Part 2: API & Error Handling | 25 | `task2_api_client.py`: `fetch_posts()` with `timeout=10`, `raise_for_status()`, `try`/`except`, timestamped logging, 2-document fallback |
| Part 3: AI/RAG & Safety Concepts | 25 | `ANSWERS.md`: A1-A2 (prompts, temperature/top_p), B1-B2 (single vector, chunk overlap), C1-C2 (prompt injection, two guardrails) |

## Features

**Part 1 - NLP Cleaner**
- Removes duplicate tickets by `ticket_id`, keeping the first valid occurrence.
- Drops tickets whose query is `null`, empty or whitespace-only.
- Strips HTML tags and decodes HTML entities (`&amp;` becomes `&`).
- Skips malformed records (non-objects, missing or invalid `ticket_id`, non-text query) and logs why.
- Never modifies the input data; every cleaned ticket is a new dictionary.
- Text preprocessing: lowercase, punctuation removal, tokenization and stop-word removal with a
  predefined set of 193 grouped words that includes all 14 example words from the assignment.
- Keeps hyphenated words and contractions together (`Wi-Fi` becomes `wifi`, `don't` becomes `dont`).
- Counts valid tickets per category, printed as `{"IT": 3, "HR": 2, "Finance": 1}`, and the
  Top 5 keywords after stop-word removal with `collections.Counter`.
- **Bonus (+2):** a dependency-free plural stemmer (`receipts` becomes `receipt`), enabled with
  `preprocess_text(text, apply_stemming=True)`; the Top 5 after stemming is printed separately.
- Saves each ticket with its original fields plus `tokens` and `stemmed_tokens` lists.
- Handles missing or malformed JSON files with a clear error message and exit code `1`.

**Part 2 - API Client**
- `requests.get()` with `timeout=10` and `response.raise_for_status()`.
- Transforms posts into `{doc_id, title, content, word_count}` documents.
- Separate handling for `Timeout`, `ConnectionError`, `HTTPError`, invalid JSON,
  other `RequestException`s and unexpected response structures.
- Logs when the request starts, succeeds, fails, and when fallback data is used.
- Returns two mock documents with the same structure if the request fails.
- Configurable URL (`--url`) and timeout (`--timeout`) for testing error handling.

**Quality**
- 63 unit tests using only the standard library (`unittest`, `unittest.mock`); the API is mocked,
  so tests run offline. One optional live test calls the real API.
- Type hints and docstrings on every function.

## Technology Stack

| Tool | Purpose |
|------|---------|
| Python 3.10+ (tested on 3.12, 3.13 and 3.14) | Language |
| `requests` 2.34.2 | HTTP client (the only external dependency) |
| `json`, `re`, `html`, `collections.Counter` | Data loading, regex cleaning, HTML entity decoding, counting |
| `logging`, `argparse`, `pathlib`, `textwrap` | Logging, command-line options, file paths, output formatting |
| `unittest`, `unittest.mock` | Automated tests and API mocking |
| Git | Version control |

No heavy NLP library (NLTK, spaCy) is used: the stop-word list and stemmer are implemented in plain Python.

## Project Structure

```text
ai-intern-takehome/
├── data/
│   ├── support_tickets.json      # Raw input dataset (9 tickets)
│   └── cleaned_tickets.json      # Output of Part 1 (6 tickets + tokens)
├── tests/
│   ├── __init__.py
│   ├── test_task1_nlp_cleaner.py # 37 tests for Part 1
│   └── test_task2_api_client.py  # 26 tests for Part 2 (1 optional live test)
├── task1_nlp_cleaner.py          # Part 1 - data cleaning and NLP
├── task2_api_client.py           # Part 2 - REST API client with fallback
├── ANSWERS.md                    # Part 3 - conceptual answers
├── README.md
├── requirements.txt
└── .gitignore
```

## Prerequisites

- Python **3.10 or newer** (`python --version`)
- `pip` (included with Python)
- Git
- Internet access for the live API call in Part 2 (the fallback and the tests work offline)

## Setup

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd ai-intern-takehome
```

### 2. Create and activate a virtual environment

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

> If PowerShell says running scripts is disabled, run
> `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` once, then activate again.

**Windows (Command Prompt)**

```bat
python -m venv .venv
.venv\Scripts\activate.bat
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Running Part 1 - NLP Cleaner

```bash
python task1_nlp_cleaner.py
```

Optional arguments (useful for testing error handling):

```bash
python task1_nlp_cleaner.py --input data/support_tickets.json --output data/cleaned_tickets.json
python task1_nlp_cleaner.py --input data/does_not_exist.json   # prints an error, exit code 1
```

## Running Part 2 - API Client

```bash
python task2_api_client.py
```

Optional arguments:

```bash
python task2_api_client.py --url <any-url>   # call a different (or broken) endpoint
python task2_api_client.py --timeout 5       # change the timeout in seconds (default: 10)
```

## Expected Outputs

### Part 1

```text
INFO: Skipping ticket T-101: duplicate ticket_id (first one kept).
INFO: Skipping ticket T-104: query is empty after cleaning.
INFO: Skipping ticket T-106: query is missing or not text.

Loaded 9 raw tickets -> 6 valid tickets (3 removed).

================================================================
SUPPORT TICKET ANALYSIS
================================================================
Valid tickets analyzed: 6
Tickets per category:   {"IT": 3, "HR": 2, "Finance": 1}

Top 5 keywords (after stop-word removal):
  1. vpn          count: 2
  2. days         count: 2
  3. reset        count: 1
  4. password     count: 1
  5. urgent       count: 1

Bonus - top 5 keywords after stemming:
  1. vpn          count: 2
  2. day          count: 2
  3. reset        count: 1
  4. password     count: 1
  5. urgent       count: 1

Keywords per ticket:
  T-101   reset, vpn, password, urgent
  T-102   company, policy, remote, work, wfh, days
  T-103   laptop, screen, flickering, latest, windows, update
  T-105   submit, travel, meal, expense, reimbursement, receipts
  T-107   paid, sick, leave, days, interns, fulltime, employees
  T-108   connect, office, wifi, network, vpn, ubuntu, linux

Processed tickets saved to: <project folder>/data/cleaned_tickets.json
================================================================
```

One record from `data/cleaned_tickets.json` (the file lists one token per line; shown compactly here):

```json
{
  "ticket_id": "T-105",
  "category": "Finance",
  "query": "How can I submit my travel & meal expense reimbursement receipts?",
  "status": "closed",
  "tokens": ["submit", "travel", "meal", "expense", "reimbursement", "receipts"],
  "stemmed_tokens": ["submit", "travel", "meal", "expense", "reimbursement", "receipt"]
}
```

The raw T-101 query `" How do I reset my VPN password??<br>Urgent!! "` is saved as
`"How do I reset my VPN password?? Urgent!!"`: the `<br>` tag and the outer spaces are removed.

> Only `vpn` and `days` appear twice in the sample data. The other three keywords are tied
> at 1; `Counter.most_common()` keeps ties in the order the words were first seen.

### Part 2 (live API)

```text
22:42:10 | INFO    | Starting GET request to https://jsonplaceholder.typicode.com/posts (timeout: 10s)
22:42:11 | INFO    | Request succeeded (HTTP 200). Transformed 5 posts into documents.
========================================================================
RETRIEVED 5 DOCUMENTS
========================================================================
doc_id     : 1
title      : sunt aut facere repellat provident occaecati excepturi optio reprehenderit
word_count : 23
content    : quia et suscipit suscipit recusandae consequuntur expedita
             et cum reprehenderit molestiae ut ut quas totam nostrum
             rerum est autem sunt rem eveniet architecto
------------------------------------------------------------------------
... documents 2 to 5 follow in the same format ...
```

### Part 2 (fallback)

```text
22:54:24 | INFO    | Starting GET request to https://jsonplaceholder.typicode.com/invalid-endpoint (timeout: 10s)
22:54:24 | ERROR   | HTTP error from server: 404 Client Error: Not Found for url: https://jsonplaceholder.typicode.com/invalid-endpoint
22:54:24 | WARNING | Using fallback data: returning 2 mock documents.
========================================================================
RETRIEVED 2 DOCUMENTS
========================================================================
doc_id     : -1
title      : Fallback document 1
word_count : 14
content    : The live API could not be reached. This placeholder
             document keeps the pipeline running.
------------------------------------------------------------------------
doc_id     : -2
title      : Fallback document 2
word_count : 15
content    : Mock data is returned so that later steps still receive
             documents with the expected structure.
------------------------------------------------------------------------
```

## Testing the API Fallback with a Broken URL

Each command below was run against the real internet and triggered a different error branch.
In every case the error is logged and the two fallback documents are returned.

| Failure | Command | Logged error |
|---------|---------|--------------|
| HTTP 404 | `python task2_api_client.py --url https://jsonplaceholder.typicode.com/invalid-endpoint` | `HTTP error from server: 404 Client Error: Not Found ...` |
| Unknown host | `python task2_api_client.py --url https://this-host-does-not-exist.invalid/posts` | `Connection failed (no internet or unknown host): ...` |
| Timeout | `python task2_api_client.py --timeout 0.001` | `Request timed out after 0.001 seconds.` |
| Invalid JSON | `python task2_api_client.py --url https://jsonplaceholder.typicode.com/` | `Response is not valid JSON: Expecting value: line 1 column 1 (char 0)` |
| Unexpected structure | `python task2_api_client.py --url https://jsonplaceholder.typicode.com/posts/1` | `Unexpected response structure: Expected a JSON list of posts, got dict.` |
| Malformed URL | `python task2_api_client.py --url not-a-url` | `Request failed: Invalid URL 'not-a-url': No scheme supplied. ...` |

You can also simply disconnect from the internet and run `python task2_api_client.py`.
The "Invalid JSON" row depends on the JSONPlaceholder home page returning HTML; the unit tests
cover every case deterministically without the network.

## Running the Unit Tests

From the project root (with the virtual environment active):

```bash
python -m unittest discover -v
```

Result: `Ran 63 tests ... OK (skipped=1)`. The skipped test is the optional live API test.
To include it:

```powershell
# Windows PowerShell
$env:RUN_LIVE_TESTS = "1"; python -m unittest discover -v
```

```bash
# macOS / Linux
RUN_LIVE_TESTS=1 python -m unittest discover -v
```

What the tests cover:

| Area | Covered cases |
|------|---------------|
| Cleaning | duplicates (first kept), `null` / empty / whitespace queries, HTML tags and entities (including the `<br>` in the sample data), `<`/`>` in plain text, whitespace, malformed records, extra fields preserved, input not modified |
| Preprocessing | lowercase, punctuation, tokenization, required stop words, hyphenated words and contractions, stemming off by default and on for the bonus, non-text input |
| Analysis | category counts (exact `{"IT": 3, "HR": 2, "Finance": 1}` output), Top 5 keywords, stemmed Top 5 bonus, valid JSON output with `tokens`, printed summary, full pipeline on the sample data |
| File errors | missing file, invalid JSON, JSON that is not a list, exit codes `0`/`1` |
| API success | exactly five documents, exact transformation, word counts, `timeout=10`, configurable URL, start/success logs |
| API failures | `Timeout`, `ConnectTimeout`, `ConnectionError`, HTTP 404 and 500, other `RequestException`, invalid JSON, object instead of list, empty list, missing fields, malformed URL |
| Fallback | exactly two documents, same structure, accurate word counts, fresh copies on every call |

During development the code was also checked with `ruff` and `mypy --strict` (optional tools,
not needed to run the project).

## Implementation Details

### Part 1 - `task1_nlp_cleaner.py`

| Function | Responsibility |
|----------|----------------|
| `load_tickets(path)` | Reads the JSON file. Raises `TicketDataError` with a clear message if the file is missing, unreadable, invalid JSON or not a list. |
| `clean_query(text)` | Removes HTML tags with a regex, decodes HTML entities with `html.unescape()`, collapses whitespace and strips the ends. |
| `clean_tickets(tickets)` | Validates each record, cleans the query, skips empty/malformed records and duplicates (tracked in a `set`), and returns **new** dictionaries. |
| `preprocess_text(text)` | Lowercase, join hyphenated words, replace non-alphanumeric characters with spaces, split into tokens, remove stop words. With `apply_stemming=True` it also stems each word (bonus). |
| `stem_word(word)` | Bonus rule-based plural stemmer: `policies`->`policy`, `receipts`->`receipt`, `addresses`->`address`; leaves `status`, `access`, short words and exceptions such as `windows` unchanged. |
| `analyze_tickets(tickets)` | Adds `tokens` and `stemmed_tokens` to each ticket, counts categories and keywords with `Counter` (required Top 5 after stop-word removal, plus the stemmed Top 5 bonus), saves JSON and prints the summary. Returns the results for reuse and testing. |
| `main()` | Parses `--input`/`--output`, configures logging, runs the pipeline and returns exit code `0` or `1`. |

Processing order inside `clean_tickets`: structure check, then query check, then cleaning,
then duplicate check. Checking duplicates last means a broken first copy of a ticket cannot
hide a valid later copy.

### Part 2 - `task2_api_client.py`

| Function | Responsibility |
|----------|----------------|
| `fetch_posts(url, timeout)` | Logs the start, calls `requests.get(url, timeout=10)`, calls `raise_for_status()`, parses the JSON and returns five documents. On any handled error it logs the problem and returns the fallback. It never raises. |
| `parse_posts(data)` | Checks the JSON is a non-empty list, then transforms the first five posts. |
| `transform_post(post)` | Validates one post and builds `{doc_id, title, content, word_count}` exactly as specified. |
| `get_fallback_documents()` | Builds two mock documents by passing mock posts through `transform_post()`, so the structure always matches real documents. |
| `main()` | Parses `--url`/`--timeout`, configures logging and prints the documents. |

The order of the `except` blocks is deliberate, because Python uses the first matching block:

1. `Timeout` comes before `ConnectionError`, because `ConnectTimeout` is a subclass of both.
2. `requests.exceptions.JSONDecodeError` comes before `RequestException`, because it inherits from it.
3. `RequestException` comes before `ValueError`, because `MissingSchema` (invalid URL) inherits
   from both. The final `ValueError` block therefore only catches structure problems raised by
   `parse_posts()` and `transform_post()`.

## Assumptions and Challenges

**Assumptions**
- **The `<br>` in T-101.** In the assignment document, the HTML example in "remove any HTML tags
  (like `<br>`)" and the middle of both T-101 queries appear as line breaks: the document
  rendered its `<br>` tags. A raw line break is not valid inside a JSON string, so
  `data/support_tickets.json` stores T-101 as `password??<br>Urgent!!`. Every other value is
  exactly as given.
- **Top 5 before stemming.** The assignment asks for the Top 5 keywords "after stop-word
  removal" and lists stemming as an optional bonus. So stemming is off by default, the required
  Top 5 uses the plain tokens (`days`) and the stemmed Top 5 (`day`) is printed separately.
- **Stop words.** The assignment gives 14 example stop words ("e.g."). The predefined set has all
  14 plus other common English stop words (193 in total). On this dataset the larger set also
  removes `many`, `get` and `cannot`; the Top 5 and the category counts are the same as with the
  14-word example set.
- A ticket without a text `ticket_id` is skipped, because it cannot be deduplicated or traced.
- If the first copy of a duplicate ticket is invalid but a later copy is valid, the valid copy is kept.
- A missing or blank category becomes `"Unknown"` so it is still counted.
- The cleaned query replaces the original `query` value in the output; all other fields are kept unchanged.
- Text is English. Only the characters `a-z` and `0-9` are kept, so accented letters are
  removed (`café` becomes `caf`).
- The stemmer only handles plurals, so it is predictable but imperfect (for example, `caches`
  becomes `cach`). Product names ending in "s" are protected by an exception list.
- If the API returns fewer than five posts, all of them are returned. An empty list, a
  non-list response or a post with missing fields is treated as a failure and triggers the fallback.
- Fallback documents use negative IDs (`-1`, `-2`) so they can never be confused with real posts.

**Challenges**
- **Exception hierarchy in `requests`:** some exceptions belong to two families (see the
  ordering notes above). Each branch was tested with both mocks and live failing URLs.
- **Testing without the network:** `requests.get` is mocked and real `requests.Response` objects
  are built in memory, so `raise_for_status()` and `.json()` behave exactly as in production.
- **Tokenizing "Wi-Fi":** plain punctuation removal would produce the meaningless tokens `wi`
  and `fi`, so hyphens and apostrophes inside words are removed first.
- **Reading the sample data correctly:** the copied assignment text showed line breaks where the
  `<br>` tags were (see Assumptions), which would have produced invalid JSON.

## Future Improvements

- Use spaCy or NLTK for lemmatization, better tokenization and multilingual text.
- Rank keywords with TF-IDF instead of raw counts.
- Add retries with exponential backoff for temporary errors (HTTP 429 / 5xx).
- Request only five posts from the server (JSONPlaceholder supports `?_limit=5`) instead of downloading all of them.
- Validate API data with a schema library such as Pydantic.
- Move settings (URL, timeout, file paths) to environment variables or a config file.
- Extend Part 2 into a full RAG pipeline: chunking, embeddings and a vector database.
- Add a GitHub Actions workflow that runs the tests, `ruff` and `mypy` on every push.
