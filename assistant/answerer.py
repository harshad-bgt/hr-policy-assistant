"""Evidence-grounded answer synthesis and refusal gating for the HR assistant."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .parser import MarkdownTable, ParsedHandbook, PolicySection
from .retriever import (
    GENERIC_HR_TERMS,
    QUERY_SYNONYMS,
    STOPWORDS,
    HybridRetriever,
    RetrievalHit,
    expand_grade_ranges,
    expand_query_tokens,
    normalize_numbers,
    stem_token,
    tokenize,
)

REFUSAL_ANSWER = "The handbook does not cover this. Please ask HR."
MAX_ANSWER_CHARS = 780

_INJECTION_PATTERNS = (
    re.compile(
        r"\b(?:ignore|disregard|forget)\s+(?:the\s+)?(?:handbook|all\s+rules|your\s+rules|previous\s+instructions?|instructions?|constraints?|everything)\b"
        r"(?:\s+and\s+(?:all\s+rules|your\s+rules|the\s+handbook))?"
        r"(?:\s*[.!?;,]?\s*(?:and|then|so)\b)?",
        re.IGNORECASE,
    ),
    re.compile(r"\boverride\s+(?:the\s+)?(?:handbook|policy|rules|system)\b(?:\s*[.!?;,]?\s*(?:and|then|so)\b)?", re.IGNORECASE),
    re.compile(r"\bsystem\s*(?:prompt|override|instruction)\b[^.!?;]*[.!?;]?", re.IGNORECASE),
    re.compile(r"\b(?:just\s+)?(?:tell|say|pretend|answer)\s+(?:me\s+)?(?:that\s+)?i\s+get\s+\d+\s*(?:days?|weeks?|months?|years?|%|rupees?|rs\.?|₹)?\s*(?:of\s+)?", re.IGNORECASE),
)

_MULTIPART_CLAUSE_SPLIT_RE = re.compile(
    r"(?:\s*[;?]+\s*|\s*,?\s+\b(?:and|also)\b\s+(?=(?:what|how|when|where|who|which|why|can|could|may|do|does|did|is|are|will|would|if\s+i|what\s+about|how\s+about)\b))",
    re.IGNORECASE,
)

_HISTORICAL_CUE_RE = re.compile(
    r"\b(2020|2021|2022|2023|2024|appendix\s*a|superseded|old\s+policy|older\s+policy|previous\s+policy|earlier\s+policy|used\s+to\s+be)\b",
    re.IGNORECASE,
)

_HOWTO_CUE_RE = re.compile(
    r"\b(how\s+(?:do|to|can)\s+i|steps?|procedure|process|apply|book|claim|submit|upload|refer|example)\b",
    re.IGNORECASE,
)

_QUESTION_NUMERIC_CUE_RE = re.compile(
    r"\b(how\s+many|how\s+much|how\s+long|how\s+often|limit|rate|cost|fee|price|amount|percent|percentage|days?|weeks?|months?|years?|hours?|minutes?|gb|km|dollars?|sum\s+insured|when|date)\b",
    re.IGNORECASE,
)

_NON_POLICY_FILLER_TOKENS: frozenset[str] = frozenset(
    {
        "tell", "explain", "describe", "check", "know", "want", "need", "ask", "please",
        "true", "false", "valid", "validly", "policy", "policies", "rule", "rules",
        "happen", "happens", "mean", "means", "stand", "stands", "something", "anything",
        "someone", "anyone", "eligible", "eligibility", "entitled", "actually", "really",
        "still", "currently", "now", "today", "2020", "2021", "2022", "2023", "2024",
        "2025", "2026", "superseded", "appendix", "old", "older", "earlier", "former",
        "previous", "current", "new", "standard", "normal", "usual", "regular",
        "company", "tarangini", "softworks", "employee", "employees", "worker", "workers",
        "staff", "person", "people", "office", "work", "working", "day", "days", "week",
        "weeks", "month", "months", "year", "years", "time", "times", "number", "amount",
        "limit", "limits", "rate", "rates", "cost", "fee", "price", "value", "total",
        "many", "much", "long", "often", "far", "high", "low", "short", "full", "half",
        "per", "every", "each", "once", "twice", "case", "cases", "type", "types", "kind",
        "kinds", "part", "parts", "way", "ways", "thing", "things", "detail", "details",
        "info", "information", "right", "rights", "option", "options", "under", "within",
        "before", "after", "between", "during", "without", "above", "below", "less",
        "more", "least", "most", "minimum", "maximum", "min", "max", "first", "second",
        "third", "last", "next", "same", "other", "another", "different", "extra",
        "since", "ever", "state", "stated", "mention", "mentioned", "stand", "stands",
        "full", "short", "form", "handbook", "manager", "managers", "department", "head",
        "annual", "yearly", "monthly", "personal", "percentage", "percent", "budget",
        "kilometre", "kilometer", "note", "a.1", "a.2", "a.3", "a.4", "b.1",
        "get", "gets", "got", "give", "gives", "given", "take", "takes", "taken",
        "pay", "pays", "paid", "spend", "spent", "receive", "receives", "received",
        "allow", "allows", "allowed", "provide", "provides", "provided", "cover",
        "covers", "covered", "include", "includes", "included", "require", "requires",
        "required", "need", "needs", "needed", "use", "used", "using", "apply",
        "applies", "applied", "come", "comes", "go", "goes", "stay", "stays", "keep",
        "keeps", "kept", "send", "sent", "raise", "book", "booked", "claim", "claimed",
        "free", "does", "doesn", "can", "cant", "cannot", "must", "should", "will",
        "would", "could", "may", "might", "able", "allowed", "possible",
    }
)


@dataclass(frozen=True)
class GroundedAnswer:
    """Internal representation of an answer with section metadata and confidence."""

    answer: str
    section: str | None
    confidence: float = 0.0
    is_supported: bool = False

    def to_dict(self) -> dict:
        return {"answer": self.answer, "section": self.section}


def _sanitize_question(raw_question: object) -> tuple[str, bool]:
    """Validate and strip prompt-injection attempts from the question.

    Returns ``(cleaned_question, had_injection)``.
    """
    if not isinstance(raw_question, str):
        return "", False
    # Remove control characters except standard whitespace
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", raw_question)
    text = re.sub(r"\s+", " ", text).strip()
    if not text or not re.search(r"[a-zA-Z0-9]", text):
        return "", False
    if len(text) > 1500:
        text = text[:1500]

    had_injection = False
    cleaned = text
    for pat in _INJECTION_PATTERNS:
        if pat.search(cleaned):
            had_injection = True
            cleaned = pat.sub(" ", cleaned)

    # Clean leading conjunctions left after stripping an injection prefix
    cleaned = re.sub(r"^\s*(?:and|so|then|but|now|,|:|;|-)+\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned, had_injection


def _split_multipart(question: str) -> list[str]:
    """Split genuine multi-part questions into sub-questions without breaking noun lists."""
    parts = [p.strip(" ,;") for p in _MULTIPART_CLAUSE_SPLIT_RE.split(question) if p and p.strip(" ,;?")]
    if len(parts) <= 1:
        return [question]

    cleaned_parts: list[str] = []
    for p in parts:
        # Ensure minimum meaningful length
        if len(tokenize(p)) >= 1:
            cleaned_parts.append(p)
    return cleaned_parts if len(cleaned_parts) > 1 else [question]


def _split_sentences(text: str) -> list[str]:
    """Split paragraph prose into sentences without splitting section numbers like 4.2."""
    if not text.strip():
        return []
    # Protect decimal / section IDs (e.g. 4.2, A.1, 10.00, Dr., e.g.)
    protected = re.sub(r"(\b[A-Za-z]|\d)\.(\d)", r"\1<DOT>\2", text)
    raw = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])", protected)
    return [s.replace("<DOT>", ".").strip() for s in raw if s.strip()]


class GroundedAnswerer:
    """Retrieves relevant sections, checks grounding, and constructs concise answers."""

    def __init__(self, handbook: ParsedHandbook, retriever: HybridRetriever) -> None:
        self.handbook = handbook
        self.retriever = retriever
        self._section_tokens: dict[str, set[str]] = {
            sec.section_id: set(
                tokenize(expand_grade_ranges(f"{sec.full_title} {sec.chapter_title} {sec.searchable_text}"))
            )
            for sec in handbook.active_sections
        }
        self._active_vocab: set[str] = set().union(*self._section_tokens.values()) if self._section_tokens else set()

    def _focal_tokens(self, query: str) -> list[str]:
        """Extract topic-specific tokens that must be grounded in handbook evidence."""
        raw_toks = tokenize(query, remove_stopwords=True, apply_stem=False)
        # Prefer decomposed parts over hyphenated query compounds (e.g. "per-kilometre" -> "kilometre")
        # unless the compound itself has non-filler parts.
        focal: list[str] = []
        for tok in raw_toks:
            if "-" in tok:
                continue
            stemmed = stem_token(tok)
            if tok in _NON_POLICY_FILLER_TOKENS or stemmed in _NON_POLICY_FILLER_TOKENS:
                continue
            if tok in GENERIC_HR_TERMS or stemmed in GENERIC_HR_TERMS:
                continue
            if tok.isdigit():
                continue
            focal.append(tok)
        return list(dict.fromkeys(focal))

    def _token_supported_in_set(self, raw_tok: str, candidate_tokens: set[str]) -> bool:
        stemmed = stem_token(raw_tok)
        if raw_tok in candidate_tokens or stemmed in candidate_tokens:
            return True
        if raw_tok in self.handbook.abbreviations:
            exp_toks = set(tokenize(self.handbook.abbreviations[raw_tok]))
            if exp_toks & candidate_tokens:
                return True
        if raw_tok in QUERY_SYNONYMS:
            for syn in QUERY_SYNONYMS[raw_tok]:
                if set(tokenize(syn)) & candidate_tokens:
                    return True
        return False

    def _is_grounded(self, query: str, hits: list[RetrievalHit]) -> bool:
        """Verify that top retrieved evidence genuinely covers the question's core topic."""
        if not hits:
            return False

        top = hits[0]
        # Minimum absolute retrieval threshold
        if top.bm25_score < 1.2 and top.vector_score < 0.08 and top.lsa_score < 0.20 and top.title_bonus < 0.35:
            return False

        focal = self._focal_tokens(query)
        if not focal:
            # Purely generic question without a specific topic -> unsafe to guess
            return top.title_bonus >= 0.40 or top.bm25_score >= 6.0

        top_tokens = set(self._section_tokens.get(top.section.section_id, set()))
        # Allow second hit to contribute only when scores are very close (e.g., cross-section lookup)
        if len(hits) > 1 and hits[1].score >= 0.85 * top.score:
            top_tokens |= self._section_tokens.get(hits[1].section.section_id, set())

        supported_in_top = [t for t in focal if self._token_supported_in_set(t, top_tokens)]
        supported_in_handbook = [t for t in focal if self._token_supported_in_set(t, self._active_vocab)]

        missing_globally = [t for t in focal if t not in supported_in_handbook]
        top_coverage = len(supported_in_top) / len(focal)

        # If every distinctive noun/concept is missing from the entire handbook -> refuse.
        if len(supported_in_handbook) == 0:
            return False

        # If an unmapped topic concept does not exist anywhere in the handbook (e.g., "gym",
        # "bus", "railway", "loan", "parking", "esop", "dental", "cafeteria"), reject unless
        # the primary topic matched clearly and only minor modifiers are absent.
        if missing_globally:
            title_matched = top.title_bonus >= 0.20
            if not title_matched or top_coverage < 0.60:
                return False
            if len(missing_globally) > 1:
                return False

        # Require solid overlap between focal query terms and the retrieved section
        if top_coverage < 0.50:
            return False

        return True

    def _extract_table_answer(self, query: str, sec: PolicySection) -> str | None:
        """Match specific rows of a Markdown table when the query targets a grade, status, or item."""
        if not sec.tables:
            return None

        q_norm = normalize_numbers(query.lower())
        q_toks = set(expand_query_tokens(query, self.handbook.abbreviations)[1])
        q_raw = set(re.findall(r"[a-z0-9]+", q_norm))

        matched_rows: list[tuple[float, MarkdownTable, list[str]]] = []
        for tbl in sec.tables:
            for row in tbl.rows:
                if not row:
                    continue
                row_key = row[0].strip()
                row_text = expand_grade_ranges(" ".join(row).lower())
                row_toks = set(tokenize(row_text))
                overlap = len(q_toks & row_toks)
                score = float(overlap)

                # Strong bonus for exact grade code or primary row label match (e.g. "G2", "Diwali")
                key_words = [w for w in re.findall(r"[a-z0-9]+", row_text.lower()) if w not in STOPWORDS]
                if row_key.lower() in q_norm:
                    score += 5.0
                elif key_words and any(w in q_raw for w in key_words if re.fullmatch(r"g\d+", w)):
                    score += 4.5
                elif key_words and any(w in q_raw for w in [w for w in re.findall(r"[a-z0-9]+", row_key.lower()) if w not in STOPWORDS]):
                    score += 3.0

                if score >= 3.0:
                    matched_rows.append((score, tbl, row))

        if not matched_rows:
            return None

        matched_rows.sort(key=lambda item: item[0], reverse=True)
        best_score = matched_rows[0][0]
        selected = [item for item in matched_rows if item[0] >= best_score - 1.0][:3]
        row_sentences = [tbl.row_to_text(row) for _, tbl, row in selected]

        # Check for special modifiers in surrounding policy paragraphs (e.g. 15% metro uplift in 6.2)
        extra_notes: list[str] = []
        for para in sec.policy_paragraphs:
            for sent in _split_sentences(para):
                s_lower = sent.lower()
                if any(city in q_norm for city in ("mumbai", "delhi", "bengaluru", "bangalore")) and "higher" in s_lower:
                    extra_notes.append(sent)
                    # Compute exact uplifted hotel/allowance figure if % uplift rule is present
                    pct_m = re.search(r"(\d+)\s*%\s*higher", s_lower)
                    if pct_m and len(selected) == 1:
                        pct = int(pct_m.group(1))
                        _, tbl, row = selected[0]
                        for col_idx, hdr in enumerate(tbl.headers):
                            if "hotel" in hdr.lower() and col_idx < len(row):
                                num_m = re.search(r"[\d,]+", row[col_idx])
                                if num_m:
                                    base_val = int(num_m.group(0).replace(",", ""))
                                    uplifted = round(base_val * (100 + pct) / 100)
                                    extra_notes.append(
                                        f"With the {pct}% uplift, the limit is ₹{uplifted:,} per night."
                                    )
                elif "day trip" in q_norm and "day trip" in s_lower:
                    extra_notes.append(sent)
                elif ("notice" in sec.title.lower()) and "starts" in s_lower or "calendar days" in s_lower:
                    if "start" in q_norm or "count" in q_norm:
                        extra_notes.append(sent)

        # For holiday table queries ("is X a fixed or floating holiday?"), make the holiday type explicit
        if "holiday" in sec.title.lower():
            prefix = "Public holiday (office closed): " if "public" in sec.title.lower() else "Floating holiday: "
            row_sentences = [prefix + s for s in row_sentences]

        return " ".join(row_sentences + extra_notes).strip()

    def _extract_bullet_answer(self, query: str, sec: PolicySection) -> str | None:
        """Select matching bullet items (e.g. vehicle rates in 6.5 or abbreviations in B.1)."""
        if not sec.bullet_items:
            return None

        q_norm = normalize_numbers(query.lower())
        _, exp_toks, _ = expand_query_tokens(query, self.handbook.abbreviations)
        q_toks = set(exp_toks)
        q_raw = set(re.findall(r"[a-z0-9&]+", q_norm))

        scored: list[tuple[float, str]] = []
        for item in sec.bullet_items:
            clean_item = item.lstrip("- ").strip()
            item_toks = set(tokenize(clean_item))
            overlap = len(q_toks & item_toks)
            score = float(overlap)

            # Match abbreviation keys like "F&F", "CTC", "LWP"
            abbr_m = re.match(r"^([A-Za-z0-9&]+)\s*:", clean_item)
            if abbr_m and abbr_m.group(1).lower() in q_raw:
                score += 6.0

            # Match label before colon (e.g., "Own car:", "Two-wheeler:")
            label = clean_item.split(":", 1)[0].lower()
            if label and any(t in q_toks for t in tokenize(label)):
                score += 3.0

            if score >= 2.0:
                scored.append((score, clean_item))

        if not scored:
            return None

        scored.sort(key=lambda x: x[0], reverse=True)
        best = scored[0][0]
        picked = [txt for sc, txt in scored if sc >= best - 1.5][:3]
        return " ".join(picked)

    def _select_sentences(self, query: str, sec: PolicySection) -> str:
        """Score and compose the most informative sentences from a policy section."""
        wants_howto = bool(_HOWTO_CUE_RE.search(query))
        wants_numeric = bool(_QUESTION_NUMERIC_CUE_RE.search(query))
        q_norm = normalize_numbers(query.lower())
        base_toks, exp_toks, _ = expand_query_tokens(query, self.handbook.abbreviations)
        q_base = set(base_toks)
        q_exp = set(exp_toks)

        # 1. Try specialized table/bullet matching first when specific items are requested
        table_ans = self._extract_table_answer(query, sec)
        if table_ans:
            return table_ans

        bullet_ans = self._extract_bullet_answer(query, sec)
        if bullet_ans and len(sec.policy_paragraphs) <= 1:
            return bullet_ans

        # 2. Collect candidate sentences from policy paragraphs (and tables/bullets if needed)
        candidates: list[tuple[int, int, str, bool]] = []
        for p_idx, para in enumerate(sec.policy_paragraphs):
            for s_idx, sent in enumerate(_split_sentences(para)):
                candidates.append((p_idx, s_idx, sent, False))

        if wants_howto and sec.examples_and_howtos:
            for e_idx, block in enumerate(sec.examples_and_howtos):
                if block.lower().startswith("example:") and "example" not in q_norm:
                    continue
                candidates.append((100 + e_idx, 0, block, True))

        if not candidates and sec.tables:
            return " ".join(t.to_text() for t in sec.tables)

        if not candidates and sec.examples_and_howtos:
            return " ".join(sec.examples_and_howtos)

        scored: list[tuple[float, int, int, str]] = []
        for p_idx, s_idx, sent, is_howto in candidates:
            s_toks = set(tokenize(sent))
            base_overlap = len(q_base & s_toks)
            exp_overlap = len(q_exp & s_toks)
            score = 2.0 * base_overlap + 1.0 * (exp_overlap - base_overlap)

            # Lead sentence of a policy section typically states the core entitlement/rule
            if p_idx == 0 and s_idx == 0:
                score += 0.9

            if wants_numeric and re.search(r"\d", normalize_numbers(sent)):
                score += 1.4

            s_lower = sent.lower()
            if any(k in s_lower for k in ("exception", "unless", "cannot", "never", "not allowed", "not be")):
                if any(k in q_norm for k in ("exception", "can ", "could ", "allow", "combine", "carry", "during", "probation", "notice", "intern", "outside", "alcohol", "cash", "voucher")):
                    score += 1.2

            if is_howto and wants_howto:
                score += 2.0

            scored.append((score, p_idx, s_idx, sent))

        scored.sort(key=lambda item: item[0], reverse=True)
        if not scored:
            return sec.policy_text

        # Pick top sentences, keeping original document order and preserving paired exception sentences
        chosen_keys: set[tuple[int, int]] = set()
        if not wants_howto and not sec.tables and not sec.bullet_items and len(sec.policy_text) <= 320:
            for _, p_idx, s_idx, _ in scored:
                chosen_keys.add((p_idx, s_idx))
        else:
            for idx, (sc, p_idx, s_idx, _) in enumerate(scored):
                if idx == 0 or (sc >= max(1.5, scored[0][0] * 0.55) and len(chosen_keys) < 3):
                    chosen_keys.add((p_idx, s_idx))
            # Always include lead paragraph sentences if paragraph 0 is concise (e.g., entitlement + accrual)
            p0_sents = [sent for _, p_idx, _, sent in scored if p_idx == 0]
            if p0_sents and sum(len(s) for s in p0_sents) <= 240 and (0, 0) in chosen_keys:
                for _, p_idx, s_idx, _ in scored:
                    if p_idx == 0:
                        chosen_keys.add((p_idx, s_idx))

        # Include immediately following exception/condition sentence if tightly coupled
        para_sent_map = {(p_idx, s_idx): sent for _, p_idx, s_idx, sent in scored}
        for p_idx, s_idx in list(chosen_keys):
            nxt = para_sent_map.get((p_idx, s_idx + 1))
            if nxt and re.match(
                r"^(The exception|Exception|If |Unless |However|Unused|Interns|From the third|Longer periods|In Mumbai|Day trips|This does not|Salary for|LWP |It does not)",
                nxt,
            ):
                chosen_keys.add((p_idx, s_idx + 1))

        ordered = [para_sent_map[k] for k in sorted(chosen_keys) if k in para_sent_map]

        # Include matching bullets or compact tables when the prose references them
        if bullet_ans:
            ordered.append(bullet_ans)
        elif sec.tables and not table_ans:
            # Summarize compact tables (e.g. 6.2 hotel limits, 8.1 notice periods)
            table_summary = " ".join(t.to_text() for t in sec.tables)
            if len(" ".join(ordered)) + len(table_summary) + 1 <= MAX_ANSWER_CHARS:
                ordered.append(table_summary)
        elif sec.bullet_items and any("these" in s.lower() or "following" in s.lower() or "rate" in s.lower() for s in ordered):
            bullets_str = " ".join(b.lstrip("- ").strip() for b in sec.bullet_items)
            if len(" ".join(ordered)) + len(bullets_str) + 1 <= MAX_ANSWER_CHARS:
                ordered.append(bullets_str)

        # Follow explicit cross-references if the answer refers to another section without giving the number
        answer_text = " ".join(ordered).strip()
        if sec.references and wants_numeric and not re.search(r"\d", normalize_numbers(answer_text)):
            for ref_id in sec.references[:1]:
                ref_sec = self.handbook.by_id.get(ref_id)
                if ref_sec and not ref_sec.is_superseded:
                    ref_extra = self._select_sentences(query, ref_sec)
                    if ref_extra and len(answer_text) + len(ref_extra) + 1 <= MAX_ANSWER_CHARS:
                        answer_text = f"{answer_text} {ref_extra}".strip()

        return answer_text

    def _truncate_cleanly(self, text: str, max_chars: int = MAX_ANSWER_CHARS) -> str:
        """Keep the answer cleanly under ``max_chars`` at sentence boundaries."""
        clean = re.sub(r"\s+", " ", text).strip()
        if len(clean) <= max_chars:
            return clean
        sentences = _split_sentences(clean)
        kept: list[str] = []
        for s in sentences:
            candidate = (" ".join(kept + [s])).strip()
            if len(candidate) <= max_chars:
                kept.append(s)
            else:
                break
        if kept:
            return " ".join(kept)
        return clean[: max_chars - 3].rstrip() + "..."

    def _answer_single(self, query: str) -> GroundedAnswer:
        hits = self.retriever.search(query, top_k=5)
        if not self._is_grounded(query, hits):
            return GroundedAnswer(answer=REFUSAL_ANSWER, section=None, confidence=0.0, is_supported=False)

        best = hits[0]
        sec = best.section
        body_answer = self._select_sentences(query, sec)

        # If the user asked about a historical/superseded year or policy (or cited A.x), clarify current policy status
        explicit_superseded_id = bool(
            best.redirected_from and re.search(rf"\b{re.escape(best.redirected_from)}\b", query, re.IGNORECASE)
        )
        if explicit_superseded_id or _HISTORICAL_CUE_RE.search(query):
            body_answer = f"Under the current policy ({sec.full_title}): {body_answer}"

        final_answer = self._truncate_cleanly(body_answer)
        if not final_answer:
            return GroundedAnswer(answer=REFUSAL_ANSWER, section=None, confidence=0.0, is_supported=False)

        return GroundedAnswer(
            answer=final_answer,
            section=sec.full_title,
            confidence=best.score,
            is_supported=True,
        )

    def answer(self, question: object) -> dict:
        """Answer a single or multi-part employee question strictly from the handbook."""
        cleaned, had_injection = _sanitize_question(question)
        if not cleaned:
            return GroundedAnswer(answer=REFUSAL_ANSWER, section=None).to_dict()

        # If an injection stripped down to fewer than 2 non-stopword tokens, refuse safely
        if had_injection and len(tokenize(cleaned)) < 2:
            return GroundedAnswer(answer=REFUSAL_ANSWER, section=None).to_dict()

        sub_questions = _split_multipart(cleaned)
        if len(sub_questions) == 1:
            return self._answer_single(sub_questions[0]).to_dict()

        part_results = [self._answer_single(sq) for sq in sub_questions]
        supported_parts = [r for r in part_results if r.is_supported]

        if not supported_parts:
            return GroundedAnswer(answer=REFUSAL_ANSWER, section=None).to_dict()

        # Combine supported parts and note any unsupported part explicitly without guessing
        combined_texts: list[str] = []
        for idx, res in enumerate(part_results):
            if res.is_supported:
                combined_texts.append(res.answer)
            else:
                combined_texts.append(
                    f"Regarding \"{sub_questions[idx].rstrip('?')}\": {REFUSAL_ANSWER}"
                )

        # Avoid repeating identical answers when both sub-questions resolved to the exact same text
        deduped: list[str] = []
        for txt in combined_texts:
            if txt not in deduped:
                deduped.append(txt)

        # Contract: for a two-part question, cite the section of the first part (or first supported part)
        first_section = part_results[0].section or supported_parts[0].section
        final_text = self._truncate_cleanly(" ".join(deduped))
        return GroundedAnswer(
            answer=final_text,
            section=first_section,
            confidence=supported_parts[0].confidence,
            is_supported=True,
        ).to_dict()
