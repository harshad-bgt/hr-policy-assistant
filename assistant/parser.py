"""Markdown parser for structured HR handbooks.

Parses chapters, numbered policy sections (e.g. ``4.1``, ``A.1``, ``B.1``),
Markdown tables, bullet/numbered lists, worked examples, cross-references,
abbreviations, and superseded-policy metadata without hardcoding handbook data.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_CHAPTER_RE = re.compile(r"^##\s+(?:(\d+)\.\s+(.+)|Appendix\s+([A-Z]):\s+(.+)|(.+))$")
_SECTION_RE = re.compile(r"^###\s+([A-Z]\.\d+|\d+\.\d+)\s+(.+)$")
_SUPERSEDED_BY_RE = re.compile(r"\bsuperseded\s+by\s+([A-Z]\.\d+|\d+\.\d+)\b", re.IGNORECASE)
_SECTION_REF_RE = re.compile(r"\b([A-Z]\.\d+|\d+\.\d+)\b")
_ABBR_ITEM_RE = re.compile(r"^-\s*([A-Z][A-Z0-9&]{1,8})\s*:\s*(.+)$")

_SUPERSEDED_CHAPTER_CUES = (
    "superseded policies",
    "no longer in force",
    "for reference only",
    "do not use them",
    "must not be used",
)
_SUPERSEDED_HEADING_CUES = (
    "superseded by",
    "(superseded",
    "no longer in force",
)


@dataclass(frozen=True)
class MarkdownTable:
    """Structured representation of a Markdown pipe table."""

    headers: list[str]
    rows: list[list[str]]

    def row_to_text(self, row: list[str]) -> str:
        """Render one table row as a readable ``Key: field is value`` sentence."""
        if not self.headers or not row:
            return ""
        cells = [c.strip() for c in row]
        if len(self.headers) == 2:
            return f"{cells[0]}: {self.headers[1]} is {cells[1]}."
        lead_parts = [cells[0]]
        if len(cells) > 1 and self.headers[1].strip().lower() in {"who", "who is covered"}:
            lead_parts.append(f"({cells[1]})")
            start_idx = 2
        else:
            start_idx = 1
        details = [
            f"{self.headers[i].strip()} is {cells[i]}"
            for i in range(start_idx, min(len(self.headers), len(cells)))
            if cells[i]
        ]
        if details:
            return f"{' '.join(lead_parts)}: {'; '.join(details)}."
        return "; ".join(cells) + "."

    def to_text(self) -> str:
        """Render all rows as readable lines."""
        return "\n".join(self.row_to_text(r) for r in self.rows if r)


@dataclass(frozen=True)
class PolicySection:
    """A single numbered policy section parsed from the handbook."""

    section_id: str
    title: str
    chapter_num: str
    chapter_title: str
    chapter_intro: str
    raw_body: str
    policy_paragraphs: list[str] = field(default_factory=list)
    examples_and_howtos: list[str] = field(default_factory=list)
    bullet_items: list[str] = field(default_factory=list)
    tables: list[MarkdownTable] = field(default_factory=list)
    is_superseded: bool = False
    superseded_by: str | None = None
    references: list[str] = field(default_factory=list)

    @property
    def full_title(self) -> str:
        return f"{self.section_id} {self.title}".strip()

    @property
    def table_text(self) -> str:
        return "\n".join(t.to_text() for t in self.tables if t.rows)

    @property
    def policy_text(self) -> str:
        """Core policy prose, bullets, and tables (excluding worked examples)."""
        parts: list[str] = []
        if self.policy_paragraphs:
            parts.extend(self.policy_paragraphs)
        if self.bullet_items:
            parts.extend(self.bullet_items)
        if self.tables:
            parts.append(self.table_text)
        return "\n\n".join(p for p in parts if p.strip())

    @property
    def searchable_text(self) -> str:
        """Complete section text including title, policy, tables, and examples."""
        parts = [self.full_title, self.policy_text]
        if self.examples_and_howtos:
            parts.append("\n\n".join(self.examples_and_howtos))
        return "\n\n".join(p for p in parts if p.strip())


@dataclass(frozen=True)
class ParsedHandbook:
    """Complete parsed representation of an employee handbook."""

    title: str
    version_info: str
    sections: list[PolicySection]
    active_sections: list[PolicySection]
    superseded_sections: list[PolicySection]
    by_id: dict[str, PolicySection]
    abbreviations: dict[str, str]


def _is_table_line(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith("|") and stripped.endswith("|") and len(stripped) >= 3


def _is_table_separator(line: str) -> bool:
    stripped = line.strip().strip("|").strip()
    if not stripped:
        return False
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    return all(bool(re.fullmatch(r":?-{2,}:?", cell)) for cell in cells)


def _split_table_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _parse_section_blocks(
    body_lines: list[str],
) -> tuple[list[str], list[str], list[str], list[MarkdownTable]]:
    """Split a section's lines into policy paragraphs, examples/how-tos, bullets, and tables."""
    policy_paragraphs: list[str] = []
    examples_and_howtos: list[str] = []
    bullet_items: list[str] = []
    tables: list[MarkdownTable] = []

    raw_text = "\n".join(body_lines).strip()
    if not raw_text:
        return policy_paragraphs, examples_and_howtos, bullet_items, tables

    blocks = re.split(r"\n\s*\n", raw_text)
    in_howto = False

    for block in blocks:
        lines = [ln.rstrip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue

        # Markdown pipe table block
        if len(lines) >= 2 and _is_table_line(lines[0]) and _is_table_separator(lines[1]):
            headers = _split_table_row(lines[0])
            rows = [
                _split_table_row(ln)
                for ln in lines[2:]
                if _is_table_line(ln) and not _is_table_separator(ln)
            ]
            if headers and rows:
                tables.append(MarkdownTable(headers=headers, rows=rows))
            in_howto = False
            continue

        # Bullet list block
        if all(ln.lstrip().startswith("- ") for ln in lines):
            in_howto = False
            for ln in lines:
                bullet_items.append(ln.strip())
            continue

        joined = " ".join(ln.strip() for ln in lines)
        lowered = joined.lower()

        if lowered.startswith("example:"):
            in_howto = False
            examples_and_howtos.append(joined)
            continue

        if re.match(r"^how to\b[^:]*:", lowered):
            # Some "How to ..." blocks are inline single paragraphs; others introduce a numbered list block.
            examples_and_howtos.append(joined)
            in_howto = lowered.rstrip().endswith(":")
            continue

        if in_howto and all(re.match(r"^\d+\.\s+", ln.lstrip()) for ln in lines):
            examples_and_howtos.append("\n".join(ln.strip() for ln in lines))
            in_howto = False
            continue

        in_howto = False
        policy_paragraphs.append(joined)

    return policy_paragraphs, examples_and_howtos, bullet_items, tables


def _extract_abbreviations(sections: list[PolicySection]) -> dict[str, str]:
    """Extract abbreviations dynamically from Appendix B or any Abbreviations section."""
    abbrs: dict[str, str] = {}
    for sec in sections:
        if "abbreviation" not in sec.title.lower() and "abbreviation" not in sec.chapter_title.lower():
            continue
        for item in sec.bullet_items:
            m = _ABBR_ITEM_RE.match(item.strip())
            if not m:
                continue
            key = m.group(1).strip().lower()
            desc = re.sub(r"\s*\([^)]*\)\.?\s*$", "", m.group(2)).strip()
            # Keep clean phrase before comma explanation (e.g., "cost to company, the annual fixed salary")
            primary = desc.split(",")[0].strip().rstrip(".")
            if primary:
                abbrs[key] = primary
    return abbrs


def _is_section_superseded(
    chapter_title: str,
    chapter_intro: str,
    section_title: str,
    body_text: str,
) -> tuple[bool, str | None]:
    """Determine from explicit handbook statements whether a section is superseded."""
    heading_lower = section_title.lower()
    chapter_lower = f"{chapter_title}\n{chapter_intro}".lower()

    sup_match = _SUPERSEDED_BY_RE.search(section_title) or _SUPERSEDED_BY_RE.search(body_text)
    superseded_by = sup_match.group(1) if sup_match else None

    if any(cue in heading_lower for cue in _SUPERSEDED_HEADING_CUES):
        return True, superseded_by
    if any(cue in chapter_lower for cue in _SUPERSEDED_CHAPTER_CUES):
        return True, superseded_by
    if "no longer in force" in body_text.lower() or "superseded" in heading_lower:
        return True, superseded_by
    return False, None


def parse_handbook(text: str) -> ParsedHandbook:
    """Parse a Markdown employee handbook into structured chapters and numbered sections."""
    if not text or not text.strip():
        return ParsedHandbook(
            title="",
            version_info="",
            sections=[],
            active_sections=[],
            superseded_sections=[],
            by_id={},
            abbreviations={},
        )

    lines = text.splitlines()
    doc_title = ""
    version_lines: list[str] = []

    current_chapter_num = ""
    current_chapter_title = ""
    current_chapter_intro_lines: list[str] = []
    in_contents = False
    seen_first_chapter = False

    current_sec_id: str | None = None
    current_sec_title = ""
    current_sec_lines: list[str] = []

    sections: list[PolicySection] = []

    def flush_section() -> None:
        nonlocal current_sec_id, current_sec_title, current_sec_lines
        if current_sec_id is None:
            return
        raw_body = "\n".join(current_sec_lines).strip()
        chapter_intro = "\n".join(current_chapter_intro_lines).strip()
        policy_paragraphs, examples, bullets, tables = _parse_section_blocks(current_sec_lines)
        superseded, sup_by = _is_section_superseded(
            current_chapter_title, chapter_intro, current_sec_title, raw_body
        )
        refs = [
            ref
            for ref in dict.fromkeys(_SECTION_REF_RE.findall(raw_body))
            if ref != current_sec_id
        ]
        sections.append(
            PolicySection(
                section_id=current_sec_id,
                title=current_sec_title,
                chapter_num=current_chapter_num,
                chapter_title=current_chapter_title,
                chapter_intro=chapter_intro,
                raw_body=raw_body,
                policy_paragraphs=policy_paragraphs,
                examples_and_howtos=examples,
                bullet_items=bullets,
                tables=tables,
                is_superseded=superseded,
                superseded_by=sup_by,
                references=refs,
            )
        )
        current_sec_id = None
        current_sec_title = ""
        current_sec_lines = []

    for line in lines:
        stripped = line.strip()

        if stripped.startswith("# ") and not stripped.startswith("## ") and not doc_title:
            doc_title = stripped[2:].strip()
            continue

        if stripped.startswith("## "):
            flush_section()
            heading_text = stripped[3:].strip()
            if heading_text.lower() == "contents":
                in_contents = True
                current_chapter_num = ""
                current_chapter_title = "Contents"
                current_chapter_intro_lines = []
                continue

            in_contents = False
            seen_first_chapter = True
            m = _CHAPTER_RE.match(stripped)
            if m:
                if m.group(1):
                    current_chapter_num = m.group(1).strip()
                    current_chapter_title = m.group(2).strip()
                elif m.group(3):
                    current_chapter_num = m.group(3).strip()
                    current_chapter_title = f"Appendix {m.group(3).strip()}: {m.group(4).strip()}"
                else:
                    current_chapter_num = ""
                    current_chapter_title = (m.group(5) or heading_text).strip()
            else:
                current_chapter_num = ""
                current_chapter_title = heading_text
            current_chapter_intro_lines = []
            continue

        if in_contents:
            continue

        if stripped.startswith("### "):
            m_sec = _SECTION_RE.match(stripped)
            if m_sec:
                flush_section()
                current_sec_id = m_sec.group(1).strip()
                current_sec_title = m_sec.group(2).strip()
                current_sec_lines = []
                continue

        if not seen_first_chapter:
            if stripped:
                version_lines.append(stripped)
            continue

        if current_sec_id is not None:
            current_sec_lines.append(line)
        else:
            current_chapter_intro_lines.append(line)

    flush_section()

    active_sections = [s for s in sections if not s.is_superseded]
    superseded_sections = [s for s in sections if s.is_superseded]
    by_id = {s.section_id: s for s in sections}
    abbreviations = _extract_abbreviations(sections)

    return ParsedHandbook(
        title=doc_title,
        version_info=" ".join(version_lines),
        sections=sections,
        active_sections=active_sections,
        superseded_sections=superseded_sections,
        by_id=by_id,
        abbreviations=abbreviations,
    )
