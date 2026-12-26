"""Clause segmentation: hierarchy-aware and simple regex baseline splitters."""

from __future__ import annotations

import re
from typing import Dict, List, Optional

from .schemas import CanonicalDocument, Clause

SECTION_HEADER_RE = re.compile(
    r"^(?:Section\s+|Article\s+|Clause\s+)?(?P<sec>\d+(?:\.\d+)*)(?:\([a-z0-9]+\))?\.?\s+(?P<rest>.+)$",
    re.I | re.M,
)


def _page_for_offset(doc: CanonicalDocument, offset: int) -> int:
    for blk in doc.blocks:
        if blk.start_offset <= offset < blk.end_offset:
            return blk.page_number
    return doc.blocks[-1].page_number if doc.blocks else 1


def _parent_section_no(section_no: str) -> Optional[str]:
    parts = section_no.split(".")
    if len(parts) <= 1:
        return None
    return ".".join(parts[:-1])


def segment_clauses_hierarchical(doc: CanonicalDocument) -> List[Clause]:
    """Hierarchy-aware clause splitter preserving section numbers, parent-child links, pages, and exact offsets."""
    text = doc.canonical_text
    matches = list(SECTION_HEADER_RE.finditer(text))
    if not matches:
        return [
            Clause(
                clause_id=f"{doc.contract_id}-C001",
                contract_id=doc.contract_id,
                parent_clause_id=None,
                section_no="1",
                title="Full Document",
                text=text,
                page_number=1,
                start_offset=0,
                end_offset=len(text),
            )
        ]

    clauses: List[Clause] = []
    sec_to_id: Dict[str, str] = {}

    for idx, match in enumerate(matches):
        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        # Trim trailing whitespace without breaking offset validity
        while end > start and text[end - 1].isspace():
            end -= 1

        section_no = match.group("sec").strip().rstrip(".")
        clause_text = text[start:end]
        first_line = clause_text.split("\n", 1)[0]
        # Extract title if present (e.g., "9.2 Limitation of Liability. ...")
        title_match = re.match(
            r"^(?:Section\s+|Article\s+|Clause\s+)?\d+(?:\.\d+)*\.?\s+([^.:;\n]{2,70})",
            first_line,
            re.I,
        )
        title = title_match.group(1).strip() if title_match else ""
        clause_id = f"{doc.contract_id}-S{section_no}"
        parent_sec = _parent_section_no(section_no)
        parent_id = sec_to_id.get(parent_sec) if parent_sec else None
        sec_to_id[section_no] = clause_id

        clauses.append(
            Clause(
                clause_id=clause_id,
                contract_id=doc.contract_id,
                parent_clause_id=parent_id,
                section_no=section_no,
                title=title,
                text=clause_text,
                page_number=_page_for_offset(doc, start),
                start_offset=start,
                end_offset=end,
            )
        )

    return clauses


def segment_clauses_simple(doc: CanonicalDocument) -> List[Clause]:
    """Simple paragraph/top-level splitter for B0/ablation comparison (no parent hierarchy)."""
    clauses: List[Clause] = []
    for idx, blk in enumerate(doc.blocks, start=1):
        sec_match = re.match(r"^(?:Section\s+)?(\d+(?:\.\d+)*)", blk.text, re.I)
        section_no = sec_match.group(1) if sec_match else str(idx)
        clauses.append(
            Clause(
                clause_id=f"{doc.contract_id}-P{idx:03d}",
                contract_id=doc.contract_id,
                parent_clause_id=None,
                section_no=section_no,
                title=blk.text[:50],
                text=blk.text,
                page_number=blk.page_number,
                start_offset=blk.start_offset,
                end_offset=blk.end_offset,
            )
        )
    return clauses
