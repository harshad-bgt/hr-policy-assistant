# HR Policy Assistant

I built this HR Policy Assistant for the **AZ4C Campus Challenge (Level 4)**. It answers employee questions using the generated Tarangini Softworks Employee Handbook (Version 7.2, effective 1 April 2026). It includes the relevant handbook section with each supported answer and refuses questions that the handbook does not cover instead of making up a policy.

A wrong HR policy answer, such as an outdated notice period or leave limit, can mislead an employee. Because of that, I focused on finding the correct policy, handling exceptions and tables, and refusing questions when there is not enough evidence in the handbook.

## Project Overview

The starter project generates a Markdown handbook (`data/handbook.md`) and sample questions (`data/sample_qa.json`) from an email seed. The main interface is the `answer()` function in `assistant/qa.py`.

```python
from assistant import answer

print(answer("How many casual leaves do I get in a year?"))
# {"answer": "...", "section": "4.1 Casual leave"}

print(answer("Is there a free bus from the railway station to the office?"))
# {"answer": "The handbook does not cover this. Please ask HR.", "section": None}
```

During evaluation, `$HANDBOOK_PATH` can point to a different generated handbook with different policy numbers, allowances, and holiday lists. I did not hardcode policy values. The assistant loads and searches the handbook supplied through `load_handbook()`.

## How It Works

### 1. Handbook Parsing (`assistant/parser.py`)

The parser reads the handbook dynamically and organises it into numbered policy sections.

- It uses `handbook_path()` and `load_handbook()` to locate and load the handbook.
- It skips the table of contents and splits the document at numbered headings such as `### 4.1 Casual leave`.
- It keeps section headings, policy paragraphs, Markdown tables, bullet points, and cross-references together in structured `PolicySection` objects.
- It separates `Example:` and `How to ...:` blocks from the main policy rules. This helps prevent an example, such as the daily allowance example in section `6.2`, from being mistaken for the actual policy.
- It reads abbreviations such as WFH, EL, CL, LWP, and F&F from Appendix B (`B.1`).
- It identifies the older policies in Appendix A (`A.1`–`A.4`) as superseded, so they are not treated as current rules.

### 2. Hybrid Retrieval (`assistant/retriever.py`)

I tested different ways to find the right policy section. The final implementation uses a hybrid retrieval approach.

- **BM25 keyword search (`BM25Retriever`):** I implemented this using Python's standard library. It scores matches across section titles, chapter information, and policy text.
- **TF-IDF similarity (`VectorRetriever`):** This uses scikit-learn with word 1–2 n-grams and character 3–5 n-grams. Character matching helps with different word forms and spelling variations.
- **Hybrid ranking (`HybridRetriever`):** It combines BM25 and TF-IDF results using weighted scoring and Reciprocal Rank Fusion (RRF). It also checks whether important concepts from the question appear in the retrieved section, and uses section titles, phrases, abbreviations, grade ranges, and a controlled synonym list to improve matching.
- **Older policy handling:** If a question refers to an older Appendix A policy, the retriever directs it to the current replacement section rather than answering from the outdated rule.

I also implemented an optional Latent Semantic Analysis retriever (`LSARetriever`) using scikit-learn's `TfidfVectorizer` and `TruncatedSVD`. I kept LSA disabled by default because the hybrid BM25 and TF-IDF setup performed better in my local evaluation and avoids loading the optional LSA components during normal use.

The starter `assistant/llm.py` file is preserved, but the default assistant does not need an external API key or model server. Its normal retrieval and answer process runs locally.

### 3. Answer Grounding and Refusal (`assistant/answerer.py`, `assistant/qa.py`)

After retrieving a relevant section, the answerer checks the evidence before returning a response.

- **Input handling:** It handles empty, non-string, malformed, and oversized inputs safely.
- **Prompt-injection handling:** Instruction-like text that tries to override the handbook is removed while preserving any genuine policy question that remains.
- **Multi-part questions:** It can split a question into smaller parts and answer supported parts using their relevant policy sections.
- **Evidence extraction:** It selects relevant policy sentences and table rows. It also handles tested exceptions and the 15% hotel-limit increase for Mumbai, Delhi, and Bengaluru.
- **Refusal check:** It checks the retrieval signal and whether the important concepts in the question are supported by the retrieved policy section.

When the handbook does not contain the answer, the assistant returns:

```text
The handbook does not cover this. Please ask HR.
```

The returned `section` is `None` for an unsupported question. I chose this behavior because giving no answer is safer than inventing an HR policy.

## Interactive Terminal Chat (`chat.py`)

I added `chat.py` so the assistant can be used interactively from the terminal instead of having to run a separate Python command for every question.

To start it, activate the virtual environment and run:

```powershell
python chat.py
```

The program waits for a question, sends it to the existing `answer()` function, and displays the answer along with its handbook section. You can keep asking questions in the same session and exit when you are finished.

This is a lightweight way to try the assistant. It does not change the main `answer(question)` interface used by the tests or evaluation.

## Repository Structure

```text
AZ4C/
├── assistant/
│   ├── __init__.py       # Exposes answer()
│   ├── answerer.py       # Input checks, evidence grounding, and answer extraction
│   ├── llm.py            # Preserved starter OpenAI-compatible helper
│   ├── parser.py         # Handbook sections, tables, abbreviations, and old policies
│   ├── qa.py             # handbook_path(), load_handbook(), and answer()
│   └── retriever.py      # BM25, TF-IDF, optional LSA, and hybrid retrieval
├── data/
│   ├── generate.py       # Generates the handbook and sample questions
│   ├── handbook.md       # Generated handbook (gitignored)
│   └── sample_qa.json    # Generated sample questions (gitignored)
├── tests/
│   ├── eval_set.json     # 47 additional evaluation questions
│   ├── test_assistant.py # Assistant, edge-case, and evaluation tests
│   └── test_sample.py    # Starter sample tests
├── chat.py               # Interactive terminal chat
├── conftest.py           # Makes the project root available to pytest
├── requirements.txt      # Project dependencies
├── RESEARCH.md           # Retrieval experiments and evaluation notes
└── README.md
```

## Setup and Running on Windows

**Requirements:** Python 3.10 or later. The project was tested with Python 3.12.10 on Windows PowerShell.

### 1. Open the project directory

```powershell
cd D:\AZ4C
```

### 2. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

The default BM25 retrieval uses the Python standard library. The TF-IDF retriever and optional LSA implementation use scikit-learn when that optional dependency is installed. The default `requirements.txt` is kept lightweight for the challenge environment.

### 4. Generate the handbook and sample questions

If the generated files are not already present, run the generator with an email seed:

```powershell
python data\generate.py --me your.email@example.com
```

Replace the example email with the seed required for your challenge setup. The generated handbook and sample question files are ignored by Git, so generate them locally before running the assistant if they are not present.

### 5. Start the interactive chat

```powershell
python chat.py
```

Enter a question when prompted. The assistant prints its answer and the relevant handbook section. Continue entering questions in the same session, then use the exit option shown by the program to close it.

### 6. Call the answer function directly

You can also use the assistant from another Python script:

```powershell
python -c "from assistant import answer; print(answer('What is the notice period for a manager?'))"
```

## Running Tests

Run the full test suite from the project root with the virtual environment active:

```powershell
python -m pytest -v
```

Or run it directly with the virtual environment's Python executable:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

### Local Test Results

The latest reported run completed with **65 tests passed**:

- `tests/test_sample.py`: 8 tests.
- `tests/test_assistant.py`: 57 tests, including the custom evaluation questions, malformed-input checks, missing or malformed handbook handling, unseen-handbook behavior, parser tests, and retriever tests.

The combined local question set contains 55 questions: 8 sample questions and 47 additional questions. In the recorded local evaluation, the assistant returned the expected fact and section for 46 of the 46 supported questions and refused all 9 unsupported questions.

These figures describe the local evaluation set only. They do not guarantee the same results on the challenge's hidden questions, which may use different wording or policy combinations.

## Current Limitations

- Answers are mainly extracted from the handbook rather than rewritten as fully conversational responses. This makes them traceable to the source, but the wording can sound formal.
- The implementation handles the tested percentage increase for the metro hotel limit. It does not calculate every possible scenario, such as prorated leave for an arbitrary joining date.
- Unusual paraphrases may be difficult to match if they have little word or character overlap with the handbook and are not covered by the controlled synonym list.
- More complex chains of cross-references may need additional retrieval and validation.

## AI Usage Note

I used **Google Antigravity** as a coding assistant during development. It helped me work on parts of the handbook parser, retrieval modules, answer-grounding logic, tests, and documentation. I reviewed the changes, ran the test suite locally, and checked the assistant's answers and section citations against the generated handbook.
