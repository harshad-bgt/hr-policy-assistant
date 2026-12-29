"""Retrieval engines for the HR policy handbook.

Provides:
- ``BM25Retriever``: Field-weighted Okapi BM25 over policy sections (pure stdlib).
- ``VectorRetriever``: Sublinear TF-IDF cosine retrieval over word 1-2 grams and
  character 3-5 n-grams (pure stdlib).
- ``LSARetriever``: Latent Semantic Analysis dense vector retrieval via SVD
  (uses ``scikit-learn`` when installed, or falls back cleanly to ``VectorRetriever``).
- ``HybridRetriever``: Combines BM25, Vector Cosine, LSA, title/phrase bonuses,
  and superseded-policy redirection into a calibrated retrieval result.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .parser import ParsedHandbook, PolicySection

def _load_sklearn_lsa():
    """Lazily import scikit-learn LSA components only when LSARetriever is constructed."""
    try:
        from sklearn.decomposition import TruncatedSVD  # type: ignore
        from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore
        from sklearn.preprocessing import normalize  # type: ignore

        return TfidfVectorizer, TruncatedSVD, normalize
    except ImportError:
        return None

STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "if", "then", "else", "when", "where",
        "while", "what", "which", "who", "whom", "whose", "why", "how", "is", "are",
        "am", "was", "were", "be", "been", "being", "do", "does", "did", "done",
        "have", "has", "had", "can", "could", "may", "might", "must", "shall",
        "should", "will", "would", "to", "of", "in", "on", "at", "by", "for", "from",
        "with", "about", "against", "between", "into", "through", "during", "before",
        "after", "above", "below", "up", "down", "out", "off", "over", "under",
        "again", "further", "once", "here", "there", "all", "any", "both", "each",
        "few", "more", "most", "other", "some", "such", "no", "nor", "not", "only",
        "own", "same", "so", "than", "too", "very", "just", "now", "i", "me", "my",
        "myself", "we", "our", "ours", "you", "your", "yours", "he", "him", "his",
        "she", "her", "hers", "it", "its", "they", "them", "their", "this", "that",
        "these", "those", "there", "get", "gets", "got", "give", "gives", "given",
        "take", "takes", "taken", "make", "makes", "made", "need", "needs", "tell",
        "say", "says", "said", "ask", "please", "true", "false",
    }
)

# Generic terms that appear across dozens of HR sections and do not anchor a specific topic.
GENERIC_HR_TERMS: frozenset[str] = frozenset(
    {
        "company", "employee", "employees", "staff", "person", "people", "handbook",
        "policy", "policies", "section", "chapter", "rule", "rules", "hr", "team",
        "work", "working", "day", "days", "week", "weeks", "month", "months", "year",
        "years", "time", "number", "amount", "limit", "limits", "rate", "per",
        "allow", "allowed", "provide", "provides", "provided", "available", "cover",
        "covered", "covers", "eligible", "eligibility", "entitled", "receive",
        "receives", "many", "much", "long", "old", "new", "current", "previous",
        "former", "still", "max", "maximum", "minimum", "min", "total", "case",
        "cases", "one", "two", "three", "four", "five", "first", "last",
    }
)

# Controlled query-side synonyms for common paraphrases. Used strictly for query
# expansion / alignment; answers always come verbatim from retrieved handbook evidence.
QUERY_SYNONYMS: dict[str, tuple[str, ...]] = {
    "quit": ("resign", "resignation", "notice"),
    "quitting": ("resign", "resignation", "notice"),
    "resign": ("resignation", "notice", "leaving"),
    "resigning": ("resign", "resignation", "notice"),
    "ram": ("memory", "gb"),
    "memory": ("ram", "gb"),
    "remote": ("work from home", "wfh", "fully"),
    "remotely": ("work from home", "wfh", "fully"),
    "telecommute": ("work from home", "wfh"),
    "wfh": ("work from home", "hybrid"),
    "doctor": ("medical", "registered doctor"),
    "physician": ("doctor", "medical"),
    "sick": ("ill", "illness", "medical"),
    "ill": ("sick", "illness", "medical"),
    "unwell": ("sick", "ill", "illness"),
    "salary": ("pay", "ctc", "payroll"),
    "wage": ("salary", "pay"),
    "paycheck": ("salary", "payslip"),
    "payslip": ("salary", "payslip"),
    "compensation": ("salary", "ctc", "pay"),
    "reimburse": ("reimbursed", "claim", "claims", "allowance"),
    "reimbursement": ("reimbursed", "claim", "claims", "allowance"),
    "reimbursed": ("claim", "allowance"),
    "refund": ("reimbursed", "claim"),
    "budget": ("pays up to", "limit", "allowance"),
    "allowance": ("allowance", "limit", "claims"),
    "stipend": ("allowance",),
    "contribution": ("contributes", "contribution"),
    "percentage": ("%", "percent"),
    "annual": ("year", "financial year", "calendar year"),
    "yearly": ("year", "financial year", "calendar year"),
    "monthly": ("month", "per month"),
    "personal": ("own", "personal"),
    "kilometre": ("km", "kilometre"),
    "kilometer": ("km", "kilometre"),
    "scooter": ("two-wheeler",),
    "motorcycle": ("two-wheeler",),
    "motorbike": ("two-wheeler",),
    "bike": ("two-wheeler", "cycle"),
    "flight": ("flights", "economy", "business class"),
    "airfare": ("flight", "flights", "tickets"),
    "plane": ("flight", "flights"),
    "train": ("trains", "ac 2-tier"),
    "rail": ("train", "trains"),
    "cab": ("taxi", "cab", "auto-rickshaw"),
    "taxi": ("cab", "auto-rickshaw"),
    "rickshaw": ("auto-rickshaw",),
    "vacation": ("earned leave", "leave"),
    "pto": ("earned leave", "casual leave", "leave"),
    "fired": ("dismissal", "ends your employment", "notice"),
    "dismissed": ("dismissal", "ends your employment"),
    "termination": ("dismissal", "ends your employment", "notice"),
    "marry": ("marriage", "wedding"),
    "married": ("marriage", "wedding"),
    "wedding": ("marriage",),
    "die": ("dies", "death", "bereavement"),
    "died": ("dies", "death", "bereavement"),
    "death": ("bereavement", "dies", "accident"),
    "funeral": ("bereavement", "dies"),
    "bereavement": ("dies", "immediate family"),
    "pregnant": ("pregnancy", "maternity"),
    "pregnancy": ("maternity", "delivery", "remote"),
    "maternity": ("delivery", "child", "adoption"),
    "paternity": ("male employees", "birth", "adoption"),
    "father": ("paternity", "parents"),
    "mother": ("maternity", "parents"),
    "mom": ("parents",),
    "dad": ("parents",),
    "wife": ("spouse",),
    "husband": ("spouse",),
    "kid": ("child", "children"),
    "kids": ("child", "children"),
    "probationary": ("probation",),
    "trial": ("probation",),
    "appraisal": ("performance", "review", "rating"),
    "evaluation": ("performance", "review", "rating"),
    "refer": ("referral", "referrals"),
    "referral": ("refer", "bonus"),
    "password": ("passwords",),
    "passcode": ("password", "passwords"),
    "stolen": ("theft", "lost", "police report"),
    "theft": ("stolen", "police report"),
    "steal": ("stolen", "theft"),
    "badge": ("id card", "visitor badge", "access card"),
    "card": ("id card", "access card", "health card", "gift cards"),
    "buyback": ("buy", "buying", "original cost"),
    "purchase": ("buy", "buying"),
    "insurance": ("insured", "cover", "policy"),
    "insured": ("insurance", "sum insured", "cover"),
    "coverage": ("insurance", "cover", "sum insured"),
    "counselling": ("assistance", "sessions", "confidential"),
    "counseling": ("counselling", "assistance", "sessions"),
    "therapy": ("counselling", "assistance"),
    "mental": ("counselling", "assistance"),
    "hotel": ("lodging", "stay", "hotel"),
    "lodging": ("hotel", "stay"),
    "accommodation": ("hotel", "stay"),
    "course": ("courses", "certification", "learning"),
    "courses": ("certification", "learning"),
    "certifications": ("certification", "courses", "learning"),
    "upskilling": ("learning", "courses", "certification"),
    "training": ("learning", "mandatory training", "courses"),
    "holiday": ("holidays", "public holiday", "floating holiday"),
    "holidays": ("holiday", "public holidays", "floating holidays"),
    "attire": ("dress", "clothes", "jeans"),
    "clothing": ("dress", "clothes"),
    "clothes": ("dress",),
    "uniform": ("dress", "clothes"),
    "freelance": ("freelancing", "outside work"),
    "freelancing": ("outside work", "conflicts"),
    "moonlighting": ("outside work", "freelancing"),
    "gifts": ("gift", "vouchers"),
    "bribe": ("bribery", "fraud"),
    "harass": ("harassment", "internal committee"),
    "harassed": ("harassment", "internal committee"),
    "complaint": ("complaints", "grievance", "harassment"),
    "gratuity": ("continuous service", "five years"),
    "pf": ("provident fund",),
    "tax": ("income tax", "form 16", "declarations"),
    "taxes": ("income tax", "taxes"),
    "interns": ("intern",),
    "intern": ("interns",),
    "contractor": ("contract staff", "agencies"),
    "contractors": ("contract staff", "agencies"),
    "onsite": ("client site", "deputation"),
    "deputed": ("deputation", "client site"),
    "notice": ("notice period", "resignation"),
    "carryover": ("carry forward",),
    "encashment": ("encashed", "paid out"),
    "encash": ("encashed", "paid out"),
    "cashout": ("paid out", "encashed"),
    "payout": ("paid out", "settlement"),
    "fnf": ("full and final", "settlement"),
    "f&f": ("full and final", "settlement"),
    "relieving": ("relieving letter", "experience letter"),
    "visas": ("visa",),
    "chair": ("chair", "desk"),
    "ergonomic": ("chair", "desk", "adjustments"),
    "wifi": ("wi-fi", "vpn", "network"),
    "wi-fi": ("wifi", "vpn", "network"),
    "disaster": ("fire", "alarm", "accident"),
    "emergency": ("urgent", "helpline", "medical emergency", "accident"),
    "shift": ("night shift", "rota", "working hours"),
    "shifts": ("night shifts", "rota"),
    "weekend": ("weekly off", "compensatory off", "saturday", "sunday"),
    "weekends": ("weekend", "weekly off", "compensatory off"),
    "compoff": ("compensatory off",),
    "comp-off": ("compensatory off",),
    "late": ("late arrival", "grace period", "late mark"),
    "tardy": ("late arrival", "grace period"),
    "overtime": ("weekend work", "compensatory off"),
}

_PROTECTED_STEM_WORDS: frozenset[str] = frozenset(
    {
        "g1", "g2", "g3", "g4", "cl", "el", "sl", "lwp", "wfh", "ctc", "ic", "pf",
        "it", "hr", "vpn", "gb", "km", "ac", "id", "cv", "bus", "gym", "pet", "dog",
        "car", "cab", "ram", "tax", "da", "us", "days", "day",
    }
)


def normalize_numbers(text: str) -> str:
    """Normalize currency symbols, apostrophes, and digit commas for matching."""
    cleaned = text.replace("₹", " ")
    cleaned = re.sub(r"['’]s\b", "", cleaned)
    cleaned = re.sub(r"['’]", "", cleaned)
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", cleaned)
    return cleaned


def stem_token(tok: str) -> str:
    """Apply conservative rule-based suffix normalization without mangling codes."""
    if len(tok) <= 3 or tok in _PROTECTED_STEM_WORDS or tok.isdigit():
        return tok
    if tok.endswith("ied") and len(tok) > 4:
        return tok[:-3] + "y"
    if tok.endswith("ies") and len(tok) > 4:
        return tok[:-3] + "y"
    if tok.endswith("ing") and len(tok) > 5:
        base = tok[:-3]
        if len(base) >= 3 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if tok.endswith("ed") and len(tok) > 4:
        base = tok[:-2]
        if len(base) >= 3 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if tok.endswith("es") and len(tok) > 4 and tok.endswith(("ches", "shes", "xes", "sses")):
        return tok[:-2]
    if tok.endswith("es") and len(tok) > 4:
        return tok[:-1] if tok[:-1].endswith("e") and len(tok) <= 5 else tok[:-2]
    if tok.endswith("s") and len(tok) > 3 and not tok.endswith("ss"):
        return tok[:-1]
    if tok.endswith("e") and len(tok) > 4 and tok[-2] not in "aeiou":
        return tok[:-1]
    return tok


def tokenize(text: str, remove_stopwords: bool = True, apply_stem: bool = True) -> list[str]:
    """Tokenize text preserving section IDs, numbers, and hyphenated terms."""
    norm = normalize_numbers(text.lower())
    raw_tokens = re.findall(r"[a-z0-9]+(?:[.&/-][a-z0-9]+)*", norm)
    tokens: list[str] = []
    for raw in raw_tokens:
        raw = raw.strip(".-/")
        if not raw:
            continue
        if remove_stopwords and raw in STOPWORDS:
            continue
        tokens.append(stem_token(raw) if apply_stem else raw)
        # Also split hyphenated compounds (e.g. "two-wheeler", "work-from-home")
        if "-" in raw:
            for part in raw.split("-"):
                if part and (not remove_stopwords or part not in STOPWORDS):
                    tokens.append(stem_token(part) if apply_stem else part)
    return tokens


def char_ngrams(text: str, n_min: int = 3, n_max: int = 5) -> list[str]:
    """Generate word-padded character n-grams for morphological similarity."""
    norm = re.sub(r"\s+", " ", normalize_numbers(text.lower())).strip()
    grams: list[str] = []
    for word in re.findall(r"[a-z0-9]+", norm):
        if len(word) < 2:
            continue
        padded = f" {word} "
        for n in range(n_min, n_max + 1):
            if len(padded) >= n:
                for i in range(len(padded) - n + 1):
                    grams.append(padded[i : i + n])
    return grams


def word_ngrams(tokens: list[str]) -> list[str]:
    """Generate unigrams and bigrams from a token list."""
    if not tokens:
        return []
    out = list(tokens)
    for i in range(len(tokens) - 1):
        out.append(f"{tokens[i]}_{tokens[i + 1]}")
    return out


def expand_query_tokens(
    query: str, abbreviations: dict[str, str] | None = None
) -> tuple[list[str], list[str], set[str]]:
    """Return ``(base_tokens, expanded_tokens, matched_synonym_terms)``.

    ``base_tokens`` come directly from the query; ``expanded_tokens`` add
    handbook-defined abbreviations and controlled HR synonyms for retrieval.
    """
    raw_words = re.findall(r"[a-z0-9&.-]+", normalize_numbers(query.lower()))
    base_tokens = tokenize(query, remove_stopwords=True, apply_stem=True)
    expanded = list(base_tokens)
    synonym_terms: set[str] = set()

    abbr_map = abbreviations or {}
    for w in raw_words:
        w_clean = w.strip(".,?!:;()[]\"'")
        if not w_clean:
            continue
        if w_clean in abbr_map:
            exp_phrase = abbr_map[w_clean]
            synonym_terms.add(w_clean)
            expanded.extend(tokenize(exp_phrase, remove_stopwords=True, apply_stem=True))
        if w_clean in QUERY_SYNONYMS:
            synonym_terms.add(w_clean)
            for syn in QUERY_SYNONYMS[w_clean]:
                expanded.extend(tokenize(syn, remove_stopwords=True, apply_stem=True))

    # Multi-word query phrase expansion
    q_lower = normalize_numbers(query.lower())
    phrase_map = {
        "work from home": ("wfh", "hybrid", "remote"),
        "working from home": ("wfh", "hybrid", "remote"),
        "carry forward": ("carry forward", "earned leave", "lapse"),
        "carry over": ("carry forward", "lapse"),
        "full and final": ("full and final", "settlement", "f&f"),
        "stand for": ("abbreviation", "abbreviations"),
        "stands for": ("abbreviation", "abbreviations"),
        "full form": ("abbreviation", "abbreviations"),
        "short form": ("abbreviation", "abbreviations"),
        "medical certificate": ("sick leave", "medical certificate"),
        "doctor note": ("medical certificate", "sick leave"),
        "doctors note": ("medical certificate", "sick leave"),
        "health checkup": ("health check-up", "partner clinic"),
        "health check up": ("health check-up", "partner clinic"),
        "check up": ("health check-up",),
        "new joiner": ("new joiners", "joining", "probation", "buddy"),
        "new hire": ("new joiners", "joining", "probation"),
        "client site": ("deputation", "client site"),
        "business trip": ("business travel", "daily allowance", "hotel"),
        "day trip": ("day trips", "daily allowance"),
        "personal vehicle": ("own vehicle", "own car", "two-wheeler"),
        "own car": ("own vehicle", "car", "km"),
        "hotel limit": ("hotel limit", "domestic travel", "grade"),
        "notice period": ("notice period", "resign", "probation", "confirmed"),
    }
    for phrase, extras in phrase_map.items():
        if phrase in q_lower:
            for ex in extras:
                expanded.extend(tokenize(ex, remove_stopwords=True, apply_stem=True))

    return base_tokens, expanded, synonym_terms


@dataclass(frozen=True)
class RetrievalHit:
    """Scored policy section returned by a retriever."""

    section: PolicySection
    score: float
    bm25_score: float = 0.0
    vector_score: float = 0.0
    lsa_score: float = 0.0
    title_bonus: float = 0.0
    redirected_from: str | None = None


def expand_grade_ranges(text: str) -> str:
    """Expand grade ranges like 'G1 to G3' so middle grades like G2 are searchable."""
    def _repl(m: re.Match) -> str:
        start, end = int(m.group(1)), int(m.group(2))
        if start <= end and end - start <= 10:
            return m.group(0) + " " + " ".join(f"g{i}" for i in range(start, end + 1))
        return m.group(0)

    return re.sub(r"\bG(\d+)\s+to\s+G(\d+)\b", _repl, text, flags=re.IGNORECASE)


class BM25Retriever:
    """Field-weighted Okapi BM25 retriever over parsed policy sections."""

    def __init__(
        self,
        sections: list[PolicySection],
        abbreviations: dict[str, str] | None = None,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.sections = sections
        self.abbreviations = abbreviations or {}
        self.k1 = k1
        self.b = b

        self._title_tokens: list[list[str]] = []
        self._body_tokens: list[list[str]] = []
        self._title_freqs: list[Counter[str]] = []
        self._body_freqs: list[Counter[str]] = []
        self._doc_freqs: Counter[str] = Counter()

        for sec in sections:
            t_toks = tokenize(f"{sec.section_id} {sec.title} {sec.chapter_title}")
            # Weight core policy & tables slightly higher than examples by including policy twice vs examples once
            expanded_policy = expand_grade_ranges(sec.policy_text)
            expanded_search = expand_grade_ranges(sec.searchable_text)
            b_toks = tokenize(expanded_policy) + tokenize(expanded_search)
            self._title_tokens.append(t_toks)
            self._body_tokens.append(b_toks)
            tf = Counter(t_toks)
            bf = Counter(b_toks)
            self._title_freqs.append(tf)
            self._body_freqs.append(bf)
            for tok in set(tf) | set(bf):
                self._doc_freqs[tok] += 1

        n_docs = len(sections) or 1
        self._avg_title_len = sum(len(t) for t in self._title_tokens) / n_docs or 1.0
        self._avg_body_len = sum(len(b) for b in self._body_tokens) / n_docs or 1.0
        self._idf: dict[str, float] = {
            tok: math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            for tok, df in self._doc_freqs.items()
        }

    def _bm25_field(self, q_counts: Counter[str], doc_freq: Counter[str], doc_len: int, avg_len: float) -> float:
        score = 0.0
        norm = 1.0 - self.b + self.b * (doc_len / avg_len)
        for tok, q_wt in q_counts.items():
            tf = doc_freq.get(tok, 0)
            if tf <= 0:
                continue
            idf = self._idf.get(tok, 0.0)
            tf_norm = (tf * (self.k1 + 1.0)) / (tf + self.k1 * norm)
            # Cap query weight influence so repeated expansions don't dominate rare terms
            score += idf * tf_norm * min(q_wt, 2.0)
        return score

    def score_all(self, query: str) -> list[float]:
        """Compute BM25 scores aligned with ``self.sections``."""
        base_toks, exp_toks, _ = expand_query_tokens(query, self.abbreviations)
        if not exp_toks:
            return [0.0] * len(self.sections)

        # Base query tokens receive weight 1.0; expanded synonym tokens receive 0.55
        q_counts: Counter[str] = Counter()
        for tok in exp_toks:
            q_counts[tok] += 0.55
        for tok in base_toks:
            q_counts[tok] += 0.45

        scores: list[float] = []
        for i in range(len(self.sections)):
            s_title = self._bm25_field(
                q_counts, self._title_freqs[i], len(self._title_tokens[i]), self._avg_title_len
            )
            s_body = self._bm25_field(
                q_counts, self._body_freqs[i], len(self._body_tokens[i]), self._avg_body_len
            )
            scores.append(2.2 * s_title + s_body)
        return scores

    def search(self, query: str, top_k: int = 5) -> list[RetrievalHit]:
        """Return top-k sections ranked by BM25 score."""
        scores = self.score_all(query)
        ranked = sorted(range(len(self.sections)), key=lambda i: scores[i], reverse=True)
        return [
            RetrievalHit(section=self.sections[i], score=scores[i], bm25_score=scores[i])
            for i in ranked[:top_k]
            if scores[i] > 0.0
        ]


class VectorRetriever:
    """Sublinear TF-IDF cosine retriever over word 1-2 grams and char 3-5 n-grams."""

    def __init__(
        self,
        sections: list[PolicySection],
        abbreviations: dict[str, str] | None = None,
    ) -> None:
        self.sections = sections
        self.abbreviations = abbreviations or {}
        self._doc_vectors: list[dict[str, float]] = []
        self._idf: dict[str, float] = {}

        raw_features: list[Counter[str]] = []
        df: Counter[str] = Counter()
        for sec in sections:
            full_text = f"{sec.full_title} {sec.full_title} {sec.chapter_title} {sec.searchable_text}"
            w_toks = word_ngrams(tokenize(full_text))
            c_toks = char_ngrams(f"{sec.full_title} {sec.searchable_text}")
            counts = Counter(w_toks)
            for cg, cnt in Counter(c_toks).items():
                counts[f"c:{cg}"] += cnt * 0.35
            raw_features.append(counts)
            for feat in counts:
                df[feat] += 1

        n_docs = len(sections) or 1
        self._idf = {feat: math.log((1.0 + n_docs) / (1.0 + count)) + 1.0 for feat, count in df.items()}

        for counts in raw_features:
            vec: dict[str, float] = {}
            sq_sum = 0.0
            for feat, tf in counts.items():
                wt = (1.0 + math.log(tf)) * self._idf[feat]
                vec[feat] = wt
                sq_sum += wt * wt
            norm = math.sqrt(sq_sum) or 1.0
            self._doc_vectors.append({k: v / norm for k, v in vec.items()})

    def _encode_query(self, query: str) -> dict[str, float]:
        base_toks, exp_toks, _ = expand_query_tokens(query, self.abbreviations)
        counts: Counter[str] = Counter()
        for feat in word_ngrams(base_toks):
            counts[feat] += 1.0
        for feat in word_ngrams(exp_toks):
            counts[feat] += 0.45
        for cg in char_ngrams(query):
            counts[f"c:{cg}"] += 0.35

        vec: dict[str, float] = {}
        sq_sum = 0.0
        for feat, tf in counts.items():
            idf = self._idf.get(feat)
            if idf is None:
                continue
            wt = (1.0 + math.log(tf)) * idf
            vec[feat] = wt
            sq_sum += wt * wt
        norm = math.sqrt(sq_sum) or 1.0
        return {k: v / norm for k, v in vec.items()}

    def score_all(self, query: str) -> list[float]:
        """Compute cosine similarities aligned with ``self.sections``."""
        q_vec = self._encode_query(query)
        if not q_vec:
            return [0.0] * len(self.sections)
        scores: list[float] = []
        for d_vec in self._doc_vectors:
            dot = sum(q_wt * d_vec.get(feat, 0.0) for feat, q_wt in q_vec.items())
            scores.append(dot)
        return scores

    def search(self, query: str, top_k: int = 5) -> list[RetrievalHit]:
        """Return top-k sections ranked by TF-IDF cosine similarity."""
        scores = self.score_all(query)
        ranked = sorted(range(len(self.sections)), key=lambda i: scores[i], reverse=True)
        return [
            RetrievalHit(section=self.sections[i], score=scores[i], vector_score=scores[i])
            for i in ranked[:top_k]
            if scores[i] > 0.0
        ]


class LSARetriever:
    """Dense semantic retrieval using TF-IDF + TruncatedSVD (Latent Semantic Analysis).

    Falls back to ``VectorRetriever`` when ``scikit-learn`` is unavailable or when
    the corpus has fewer than 3 sections.
    """

    def __init__(
        self,
        sections: list[PolicySection],
        abbreviations: dict[str, str] | None = None,
        n_components: int = 48,
    ) -> None:
        self.sections = sections
        self.abbreviations = abbreviations or {}
        self._fallback: VectorRetriever | None = None
        self._vectorizer = None
        self._svd = None
        self._doc_matrix = None
        self._normalize = None

        sklearn_tools = _load_sklearn_lsa() if len(sections) >= 4 else None
        if sklearn_tools is None:
            self._fallback = VectorRetriever(sections, abbreviations=self.abbreviations)
            return

        TfidfVectorizer, TruncatedSVD, normalize_fn = sklearn_tools
        self._normalize = normalize_fn
        docs = [f"{s.full_title} {s.chapter_title} {s.searchable_text}" for s in sections]
        self._vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
        )
        tfidf = self._vectorizer.fit_transform(docs)
        dims = max(2, min(n_components, tfidf.shape[0] - 1, tfidf.shape[1] - 1))
        self._svd = TruncatedSVD(n_components=dims, random_state=42)
        dense = self._svd.fit_transform(tfidf)
        self._doc_matrix = self._normalize(dense)

    @property
    def using_sklearn(self) -> bool:
        return self._fallback is None

    def score_all(self, query: str) -> list[float]:
        """Compute semantic cosine similarities aligned with ``self.sections``."""
        if self._fallback is not None:
            return self._fallback.score_all(query)
        _, exp_toks, _ = expand_query_tokens(query, self.abbreviations)
        augmented_query = f"{query} {' '.join(exp_toks)}".strip()
        q_tfidf = self._vectorizer.transform([augmented_query])
        q_dense = self._normalize(self._svd.transform(q_tfidf))
        sims = (self._doc_matrix @ q_dense.T).ravel()
        return [max(0.0, float(x)) for x in sims]

    def search(self, query: str, top_k: int = 5) -> list[RetrievalHit]:
        """Return top-k sections ranked by LSA cosine similarity."""
        scores = self.score_all(query)
        ranked = sorted(range(len(self.sections)), key=lambda i: scores[i], reverse=True)
        return [
            RetrievalHit(section=self.sections[i], score=scores[i], lsa_score=scores[i])
            for i in ranked[:top_k]
            if scores[i] > 0.0
        ]


def _minmax_normalize(values: list[float]) -> list[float]:
    if not values:
        return []
    hi = max(values)
    if hi <= 0.0:
        return [0.0] * len(values)
    return [v / hi for v in values]


class HybridRetriever:
    """Hybrid retriever combining BM25, Vector Cosine, LSA, and structural bonuses.

    Indexes active sections separately from superseded sections so Appendix A
    policies are never returned as active policy evidence.
    """

    def __init__(self, handbook: ParsedHandbook, use_lsa: bool = False) -> None:
        self.handbook = handbook
        self.use_lsa = use_lsa
        self.active_sections = handbook.active_sections
        self.superseded_sections = handbook.superseded_sections

        self.bm25 = BM25Retriever(self.active_sections, abbreviations=handbook.abbreviations)
        self.vector = VectorRetriever(self.active_sections, abbreviations=handbook.abbreviations)
        self.lsa = (
            LSARetriever(self.active_sections, abbreviations=handbook.abbreviations)
            if use_lsa
            else None
        )
        self.superseded_bm25 = (
            BM25Retriever(self.superseded_sections, abbreviations=handbook.abbreviations)
            if self.superseded_sections
            else None
        )
        self._section_vocab: list[set[str]] = [
            set(tokenize(expand_grade_ranges(f"{s.full_title} {s.chapter_title} {s.searchable_text}")))
            for s in self.active_sections
        ]

    def _title_and_phrase_bonus(self, query: str, sec: PolicySection, q_tokens: set[str]) -> float:
        q_norm = normalize_numbers(query.lower())
        title_lower = sec.title.lower()
        body_lower = normalize_numbers(sec.searchable_text.lower())

        bonus = 0.0
        # Direct section number mention (unless asking about a superseded section ID)
        if re.search(rf"\b{re.escape(sec.section_id)}\b", q_norm, re.IGNORECASE):
            bonus += 0.45

        # Exact multi-word title match or ordered non-stopword title token match
        t_toks_list = tokenize(sec.title)
        q_base_list = tokenize(query)
        if len(title_lower) >= 5 and title_lower in q_norm:
            bonus += 0.40
        elif t_toks_list and len(t_toks_list) >= 2 and all(t in q_base_list for t in t_toks_list):
            bonus += 0.36

        # Abbreviation lookup cue (e.g. "what does F&F stand for")
        if "abbreviation" in title_lower and any(
            cue in q_norm for cue in ("stand for", "stands for", "full form", "short form", "abbreviation", "mean")
        ):
            bonus += 0.55

        # Title token overlap ratio
        t_toks = set(t_toks_list)
        if t_toks and q_tokens:
            overlap = len(t_toks & q_tokens) / len(t_toks)
            bonus += 0.25 * overlap

        # Bigram phrase overlap in body
        q_words = [w for w in re.findall(r"[a-z0-9]+", q_norm) if w not in STOPWORDS]
        for i in range(len(q_words) - 1):
            phrase = f"{q_words[i]} {q_words[i + 1]}"
            if phrase in body_lower:
                bonus += 0.06
        return min(bonus, 0.75)

    def _superseded_redirect_scores(self, query: str) -> dict[str, tuple[float, str]]:
        """Detect if query strongly targets a superseded section and map to its replacement."""
        if not self.superseded_bm25 or not self.superseded_sections:
            return {}
        raw_scores = self.superseded_bm25.score_all(query)
        q_lower = query.lower()
        redirects: dict[str, tuple[float, str]] = {}
        for sec, sc in zip(self.superseded_sections, raw_scores):
            if not sec.superseded_by:
                continue
            explicit_id = bool(re.search(rf"\b{re.escape(sec.section_id)}\b", q_lower, re.IGNORECASE))
            if explicit_id or sc > 4.0:
                prev = redirects.get(sec.superseded_by)
                boost = 0.25 if explicit_id else min(0.15, sc / 50.0)
                if prev is None or boost > prev[0]:
                    redirects[sec.superseded_by] = (boost, sec.section_id)
        return redirects

    def search(self, query: str, top_k: int = 5) -> list[RetrievalHit]:
        """Rank active handbook sections using hybrid BM25 + Vector + LSA fusion."""
        if not self.active_sections or not query.strip():
            return []

        raw_bm25 = self.bm25.score_all(query)
        raw_vec = self.vector.score_all(query)
        raw_lsa = self.lsa.score_all(query) if self.lsa is not None else [0.0] * len(self.active_sections)

        norm_bm25 = _minmax_normalize(raw_bm25)
        norm_vec = _minmax_normalize(raw_vec)
        norm_lsa = _minmax_normalize(raw_lsa) if self.lsa is not None else [0.0] * len(self.active_sections)

        base_toks, exp_toks, _ = expand_query_tokens(query, self.handbook.abbreviations)
        q_base_unique = [t for t in dict.fromkeys(base_toks) if t not in GENERIC_HR_TERMS]
        q_tokens = set(exp_toks)
        redirects = self._superseded_redirect_scores(query)

        # Reciprocal Rank Fusion signal across BM25 and Vector
        bm25_order = {idx: rank for rank, idx in enumerate(sorted(range(len(raw_bm25)), key=lambda i: raw_bm25[i], reverse=True))}
        vec_order = {idx: rank for rank, idx in enumerate(sorted(range(len(raw_vec)), key=lambda i: raw_vec[i], reverse=True))}

        hits: list[RetrievalHit] = []
        for idx, sec in enumerate(self.active_sections):
            if raw_bm25[idx] <= 0.0 and raw_vec[idx] <= 0.02:
                continue
            title_bonus = self._title_and_phrase_bonus(query, sec, q_tokens)
            rrf = (1.0 / (20.0 + bm25_order[idx])) + (1.0 / (20.0 + vec_order[idx]))
            redir_boost, redir_from = redirects.get(sec.section_id, (0.0, None))

            # Reward breadth of distinct focal concepts matched in this section
            sec_voc = self._section_vocab[idx]
            matched_concepts = sum(1 for t in q_base_unique if t in sec_voc)
            concept_cov = (matched_concepts / len(q_base_unique)) if q_base_unique else 0.0

            if self.lsa is not None:
                combined = (
                    0.40 * norm_bm25[idx]
                    + 0.25 * norm_vec[idx]
                    + 0.12 * norm_lsa[idx]
                    + 0.08 * (rrf * 10.0)
                    + 0.35 * concept_cov
                    + title_bonus
                    + redir_boost
                )
            else:
                combined = (
                    0.45 * norm_bm25[idx]
                    + 0.28 * norm_vec[idx]
                    + 0.09 * (rrf * 10.0)
                    + 0.38 * concept_cov
                    + title_bonus
                    + redir_boost
                )
            hits.append(
                RetrievalHit(
                    section=sec,
                    score=combined,
                    bm25_score=raw_bm25[idx],
                    vector_score=raw_vec[idx],
                    lsa_score=raw_lsa[idx],
                    title_bonus=title_bonus,
                    redirected_from=redir_from,
                )
            )

        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]
