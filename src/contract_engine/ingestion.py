"""Layout-aware document ingestion for TXT/MD, DOCX, and PDF contracts."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import List, Tuple

from .schemas import CanonicalDocument, LayoutBlock
from .security import detect_hidden_text, strip_hidden_text

MAX_FILE_BYTES = 15 * 1024 * 1024  # 15 MB safety limit
MAX_PAGES = 250


def normalize_text(text: str) -> str:
    """Canonical text normalization preserving line structure and deterministic offsets."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse repeated spaces/tabs on each line while keeping paragraph breaks
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    normalized = "\n".join(lines)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _parse_text_pages(raw_text: str) -> List[Tuple[int, str]]:
    """Split text by explicit [PAGE N] or form-feed markers; default to page 1."""
    if "\f" in raw_text:
        parts = raw_text.split("\f")
        return [(idx + 1, part) for idx, part in enumerate(parts) if part.strip()]

    page_marker = re.compile(r"^---+\s*PAGE\s+(\d+)\s*---+$", re.I | re.M)
    matches = list(page_marker.finditer(raw_text))
    if not matches:
        return [(1, raw_text)]

    pages: List[Tuple[int, str]] = []
    for i, match in enumerate(matches):
        page_num = int(match.group(1))
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(raw_text)
        pages.append((page_num, raw_text[start:end]))
    return pages


def _parse_pdf(path: Path) -> Tuple[List[Tuple[int, str]], List[str]]:
    from pypdf import PdfReader

    warnings: List[str] = []
    reader = PdfReader(str(path))
    if reader.is_encrypted:
        raise ValueError("Encrypted PDF documents are not supported without decryption authorization.")
    if len(reader.pages) > MAX_PAGES:
        raise ValueError(f"PDF exceeds maximum supported page limit ({MAX_PAGES}).")

    pages: List[Tuple[int, str]] = []
    for idx, page in enumerate(reader.pages, start=1):
        extracted = page.extract_text() or ""
        if not extracted.strip():
            warnings.append(f"Page {idx} yielded empty text (possible scanned PDF requiring OCR).")
        pages.append((idx, extracted))
    return pages, warnings


def _parse_docx(path: Path) -> Tuple[List[Tuple[int, str]], List[str]]:
    from docx import Document

    warnings: List[str] = []
    doc = Document(str(path))
    lines: List[str] = []
    for para in doc.paragraphs:
        if para.text.strip():
            lines.append(para.text)
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_text:
                lines.append(row_text)
    combined = "\n".join(lines)
    return _parse_text_pages(combined), warnings


def ingest_document(
    path: str | Path,
    contract_id: str,
    tenant_id: str = "default",
) -> CanonicalDocument:
    """Parse a contract file into a CanonicalDocument with exact offsets and layout blocks."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Contract file not found: {file_path}")

    raw_bytes = file_path.read_bytes()
    if len(raw_bytes) > MAX_FILE_BYTES:
        raise ValueError(f"File exceeds maximum supported size ({MAX_FILE_BYTES} bytes).")
    if len(raw_bytes) == 0:
        raise ValueError("Contract file is empty.")

    doc_hash = _sha256_bytes(raw_bytes)
    suffix = file_path.suffix.lower().lstrip(".")
    warnings: List[str] = []

    if suffix in ("txt", "md"):
        raw_text = raw_bytes.decode("utf-8", errors="replace")
        pages = _parse_text_pages(raw_text)
        file_format = "md" if suffix == "md" else "txt"
    elif suffix == "pdf":
        pages, warnings = _parse_pdf(file_path)
        file_format = "pdf"
    elif suffix == "docx":
        pages, warnings = _parse_docx(file_path)
        file_format = "docx"
    else:
        raise ValueError(f"Unsupported contract format: .{suffix}")

    hidden_markers: List[str] = []
    blocks: List[LayoutBlock] = []
    canonical_parts: List[str] = []
    cursor = 0
    block_idx = 0

    for page_num, page_text in pages:
        hidden_markers.extend(detect_hidden_text(page_text))
        clean_page = normalize_text(strip_hidden_text(page_text))
        if not clean_page:
            continue

        paragraphs = [p.strip() for p in re.split(r"\n{2,}", clean_page) if p.strip()]
        for para in paragraphs:
            if canonical_parts:
                canonical_parts.append("\n\n")
                cursor += 2
            start = cursor
            canonical_parts.append(para)
            cursor += len(para)
            end = cursor
            block_idx += 1
            is_heading = bool(re.match(r"^(?:SECTION\s+)?\d+(?:\.\d+)*\.?\s+[A-Z]", para)) and len(para) < 120
            blocks.append(
                LayoutBlock(
                    block_id=f"BLK-{block_idx:04d}",
                    page_number=page_num,
                    text=para,
                    start_offset=start,
                    end_offset=end,
                    block_type="heading" if is_heading else "paragraph",
                )
            )

    canonical_text = "".join(canonical_parts)
    if not canonical_text:
        raise ValueError("No extractable text found in document.")

    canonical_hash = hashlib.sha256(canonical_text.encode("utf-8")).hexdigest()
    page_count = max((p for p, _ in pages), default=1)

    return CanonicalDocument(
        contract_id=contract_id,
        tenant_id=tenant_id,
        source_path=str(file_path),
        file_format=file_format,
        document_hash=doc_hash,
        canonical_text=canonical_text,
        canonical_text_hash=canonical_hash,
        page_count=page_count,
        blocks=blocks,
        hidden_text_markers=hidden_markers,
        parser_warnings=warnings,
    )
