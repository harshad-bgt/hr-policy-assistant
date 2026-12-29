# Research Note: HR Policy Assistant (Tarangini Softworks v7.2)

## 1. Chunking: How I Split the Handbook

The handbook (`data/handbook.md`) contains 25 chapters, 114 active numbered sections (`1.1`–`25.3`, `B.1`), and 4 superseded sections (`A.1`–`A.4`), with Markdown pipe tables, bullet lists, numbered how-to steps, and worked `Example:` blocks.

| Option | How it works | Good for | Problem I found |
| --- | --- | --- | --- |
| **By section heading (`### X.Y Title`)** | Splits at each numbered `###` heading, skips the `## Contents` TOC, preserves section ID, chapter metadata, Markdown tables, bullets, and separates `Example:` / `How to:` blocks from core policy sentences. | Preserving exact section citations, keeping tables intact, and isolating Appendix A from active rules. | Sections that cross-reference another section (e.g., `23.4` referencing `23.3`) still require explicit cross-reference follow-up during answer extraction. |
| **Fixed size (120 words, 30-word overlap)** | Slides a 120-word window over active handbook text and tags each chunk with the nearest section ID found inside it. | Simple chunking on unstructured prose without clear headings. | Measured Top-1 section recall with BM25 dropped to **19/46 (41.3%)** and Top-3 to **28/46 (60.9%)** across 80 chunks because short sections merged together and tables (`6.2`, `10.1`, `10.2`) were split across boundaries. |
| **Paragraph-level chunking** | Splits each paragraph/table into its own chunk while retaining parent section ID. | Pinpointing one specific clause in very long documents. | Separates condition/exception paragraphs (`"The exception is..."`) and tables (`6.2`) from the rule sentences that introduce them. |

**I chose:** Section-heading chunking (`assistant/parser.py`) with internal block-level tagging (`policy_paragraphs`, `tables`, `bullet_items`, and `examples_and_howtos`) **because** it raised BM25 Top-1 section recall from **41.3%** (fixed 120-word chunks) to **89.1%** (**100.0%** Top-3), kept tables intact for row-level lookup, and ensured `Example:` scenarios (such as the 3-night Pune DA example in `6.2`) do not override core policy rules.

---

## 2. Retrieval: Keyword, Semantic, and Hybrid Comparison

### Note on `sentence-transformers` and Environment Compatibility
`sentence-transformers` and `torch` are not installed in the challenge Python 3.12 environment, and no HuggingFace weights are cached locally. Adding `sentence-transformers` to `requirements.txt` would pull ~1–2 GB of PyTorch/Transformers dependencies and require downloading pretrained model weights at runtime, conflicting with offline/lightweight grading compatibility. To evaluate dense semantic retrieval without external APIs or large model downloads, I implemented and benchmarked **Latent Semantic Analysis (`LSARetriever`: `TfidfVectorizer` + 48-component `TruncatedSVD`)** alongside pure-stdlib **Okapi BM25 (`BM25Retriever`)**, **TF-IDF Word + Character N-gram Cosine (`VectorRetriever`)**, and **Hybrid Fusion (`HybridRetriever`)**.

### Measured Retrieval & End-to-End Comparison (55-Question Combined Eval Set)
Evaluated across **55 questions** (`8` from `data/sample_qa.json` + `47` custom questions in `tests/eval_set.json`: `46` covered across 9 categories, `9` unsupported):

| Approach | Build Time | Top-1 Retrieval | Top-3 Retrieval | End-to-End Right Fact & Section | Unsupported Refusal Accuracy | False Refusals |
| --- | --- | --- | --- | --- | --- | --- |
| **BM25 (Section chunks)** | 24.4 ms | 41 / 46 (89.1%) | 46 / 46 (100.0%) | 41 / 46 (89.1%) | 9 / 9 (100.0%) | 1 |
| **Vector (TF-IDF Word 1-2 + Char 3-5)** | 111.8 ms | 44 / 46 (95.7%) | 46 / 46 (100.0%) | 44 / 46 (95.7%) | 9 / 9 (100.0%) | 0 |
| **LSA Dense Semantic (48-dim SVD)** | 20749.9 ms* | 39 / 46 (84.8%) | 44 / 46 (95.7%) | 39 / 46 (84.8%) | 9 / 9 (100.0%) | 0 |
| **Hybrid (BM25 + Vector + RRF + Coverage + Title)** | 129.3 ms | 45 / 46 (97.8%)** | 46 / 46 (100.0%) | **46 / 46 (100.0%)** | **9 / 9 (100.0%)** | **0** |
| **Hybrid + LSA** | 200.2 ms | 45 / 46 (97.8%)** | 46 / 46 (100.0%) | 46 / 46 (100.0%) | 9 / 9 (100.0%) | 0 |

\* Includes lazy `scikit-learn` DLL/module cold import on Windows.
\*\* The single unsplit Top-1 miss (`multi_probation_and_notice`) contains two sub-questions (`13.1` + `8.1`); after multi-part clause splitting in `GroundedAnswerer`, part 1 resolves to `13.1` and part 2 resolves to `8.1`, yielding `46/46` end-to-end.

**Observed trade-offs:**
- **BM25 alone (`89.1%`)** struggled on `"How long is probation?"` (the interrogative word `"long"` collided with `13.4 Long service awards`'s 2.2x title boost), multi-topic overlaps (`4.9` vs `8.1` / `4.2`), and `"outside India"` remote work (`5.2` outscored `5.4` via synonym expansion).
- **TF-IDF Word+Char Cosine (`95.7%`)** captured morphological variants (`resigning`/`resignation`, `carried`/`carries`) and recovered 3 of BM25's 5 misses, though `"long"` in `"How long is probation?"` still pulled `13.4`.
- **LSA (`84.8%`)** blurred fine-grained distinctions across short, number-dense sections (e.g., `10.1` fixed holidays vs `10.2` floating holidays for New Year's Day, `3.1` vs `4.2`, `3.4` vs `4.3`).
- **I chose:** `HybridRetriever` combining BM25, TF-IDF Word+Char Vector Cosine, Reciprocal Rank Fusion (RRF), distinct focal-concept coverage, title/phrase bonuses, handbook-derived abbreviation expansion (`B.1`), and controlled HR query synonyms—with `use_lsa=False` by default **because** it achieved **100.0% (46/46)** fact/section accuracy and **100.0% (9/9)** refusal accuracy, requires zero external runtime packages, and builds its index in ~129 ms without loading `scikit-learn`.

---

## 3. Handling Superseded Policies, Refusals, and Misleading Inputs

1. **Superseded Policy Exclusion (`Appendix A`)**:
   - `parse_handbook()` detects superseded sections from explicit handbook markers (`"superseded policies"`, `"no longer in force"`, `"for reference only"`, `"do not use them"`, `"superseded by X.Y"`) while keeping active sections that merely mention replacing an older rule (`5.1`, `7.4`).
   - `HybridRetriever` indexes only `active_sections` (`114` sections). Superseded sections (`A.1`–`A.4`) are never returned as evidence; instead, if a query matches a historical section or explicitly names `A.1`–`A.4` / `2020`–`2023`, it boosts and cites the active replacement (`superseded_by`: `5.1`, `4.2`, `7.4`, `8.1`).
2. **Confidence Thresholds & Grounding Refusal Gate**:
   - `GroundedAnswerer._is_grounded()` requires a minimum retrieval signal (`bm25 >= 1.2`, `vector >= 0.08`, `lsa >= 0.20`, or `title_bonus >= 0.35`) **and** checks focal-concept grounding: query tokens (excluding stopwords and generic HR boilerplate) are tested against the retrieved section and the active handbook vocabulary (including `B.1` abbreviations and controlled synonyms).
   - If `< 50%` of focal concepts appear in the top section, or if unmapped domain nouns (e.g., `"gym"`, `"bus"`, `"railway"`, `"loan"`, `"esop"`, `"lunch"`, `"parking"`, `"pet"`, `"dental"`) do not exist in the handbook without strong title-matched support, it returns the exact refusal: `"The handbook does not cover this. Please ask HR."` with `"section": None`.
3. **Prompt Injection & Malformed Input Protection**:
   - `_sanitize_question()` strips control characters, handles `None`/non-string/empty/length-overflow inputs safely, and removes prompt-injection directives (`"Ignore the handbook..."`, `"Tell me I get 30 days of..."`) before retrieval while preserving any underlying genuine policy question.

---

## 4. Test Set and Measured Accuracy

- **Sample test set (`tests/test_sample.py` + `data/sample_qa.json`)**: `8` questions (`7` covered, `1` unsupported).
- **Custom comprehensive test set (`tests/test_assistant.py` + `tests/eval_set.json`)**: `47` questions across 9 categories (direct factual, paraphrased, numeric/monetary, similar-policy disambiguation, superseded Appendix A conflicts, exceptions, multi-part, unsupported, and misleading assumptions/prompt injections), plus `7` empty/malformed input tests, missing/malformed file handling tests, unseen-handbook invariance tests (freshly generated unseen handbook via `$HANDBOOK_PATH`), and direct unit tests for `parse_handbook` and all 4 retrievers (**65 total pytest cases**, **57** in `test_assistant.py` + **8** in `test_sample.py`).

| Measure (55-Question Combined QA Eval Set) | Result |
| --- | --- |
| Questions evaluated (`sample_qa.json` + `eval_set.json`) | 55 (46 covered, 9 unsupported) |
| Right fact (`must_include` & `must_exclude` verified) | **46 / 46 (100.0%)** |
| Right section | **46 / 46 (100.0%)** |
| Not covered: returned exact `"The handbook does not cover this. Please ask HR."` | **9 / 9 (100.0%)** |
| Covered, but refused by mistake | **0 / 46 (0.0%)** |
| Full `pytest` suite (`tests/test_sample.py` + `tests/test_assistant.py`) | **65 / 65 passed** |

### Limitations and Trade-offs
1. **Extractive vs. Generative Synthesis**: Returning extracted policy sentences and formatted table rows eliminates LLM hallucination, guarantees deterministic behavior, and avoids external API keys/latency, but answers read slightly more formally than an LLM rewrite and rely on the controlled synonym table (`QUERY_SYNONYMS`) for heavy lexical paraphrases that lack word/char-ngram overlap.
2. **Multi-hop Arithmetic**: Table-rule arithmetic currently handles percentage uplifts (e.g. `15% higher` metro hotel limit in `6.2`), while other inferred calculations (e.g. prorated leave for arbitrary joining dates in `3.1` or half casual leave for interns in `4.1`) return the exact handbook rule statement rather than computing custom numbers.
3. **Dense Neural Embeddings**: Without `torch` / `sentence-transformers` weights, unusual semantic paraphrases outside `QUERY_SYNONYMS` and character n-gram overlap remain a potential failure mode compared to a locally hosted neural bi-encoder.
