"""Format-aware document ingestion for DocuResQ AI.

Extracts native document structure where possible. It deliberately does not
pretend native extraction is OCR, and preserves page/sheet/slide provenance.
"""
from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path
from typing import Any

SUPPORTED_EXTENSIONS = {
    ".pdf", ".docx", ".xlsx", ".pptx", ".csv", ".txt", ".md", ".html", ".htm",
    ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"
}


def _block(kind: str, text: str, location: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {"type": kind, "text": text, "location": location, **extra}


def _clean(text: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", (text or "").replace("\x00", " ")).strip()


def parse_document(filename: str, data: bytes) -> dict[str, Any]:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported document format: {ext or 'unknown'}")
    if ext == ".pdf":
        return _parse_pdf(data)
    if ext == ".docx":
        return _parse_docx(data)
    if ext == ".xlsx":
        return _parse_xlsx(data)
    if ext == ".pptx":
        return _parse_pptx(data)
    if ext == ".csv":
        return _parse_csv(data)
    if ext in {".txt", ".md"}:
        text = _clean(data.decode("utf-8-sig", errors="replace"))
        blocks = [_block("text", part, {"section": i + 1}) for i, part in enumerate(re.split(r"\n\s*\n", text)) if part.strip()]
        return _result("text", blocks, 1)
    if ext in {".html", ".htm"}:
        try:
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(data, "html.parser")
            for tag in soup(["script", "style", "noscript"]):
                tag.decompose()
            text = _clean(soup.get_text("\n", strip=True))
        except ImportError:
            text = _clean(re.sub(r"<[^>]+>", " ", data.decode("utf-8", errors="replace")))
        return _result("html", [_block("text", text, {"section": 1})], 1)
    if ext in {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}:
        return {"format": "image", "page_count": 1, "blocks": [], "text": "", "requires_ocr": True}
    raise ValueError("Parser not implemented for this format")


def _result(fmt: str, blocks: list[dict[str, Any]], page_count: int) -> dict[str, Any]:
    text = "\n\n".join(b.get("text", "") for b in blocks if b.get("text"))
    return {"format": fmt, "page_count": page_count, "blocks": blocks, "text": _clean(text), "requires_ocr": False}


def _parse_pdf(data: bytes) -> dict[str, Any]:
    try:
        import fitz
    except ImportError as exc:
        raise RuntimeError("PDF parsing requires PyMuPDF") from exc
    doc = fitz.open(stream=data, filetype="pdf")
    blocks: list[dict[str, Any]] = []
    for page_no, page in enumerate(doc, 1):
        page_dict = page.get_text("dict")
        for block_no, item in enumerate(page_dict.get("blocks", []), 1):
            if item.get("type") != 0:
                continue
            lines = []
            for line in item.get("lines", []):
                lines.append("".join(span.get("text", "") for span in line.get("spans", [])))
            text = _clean("\n".join(lines))
            if text:
                blocks.append(_block("paragraph", text, {"page": page_no, "block": block_no, "bbox": item.get("bbox")}))
    page_count = len(doc)
    doc.close()
    result = _result("pdf", blocks, page_count)
    result["requires_ocr"] = not bool(result["text"])
    result["native_text_available"] = bool(result["text"])
    return result


def _parse_docx(data: bytes) -> dict[str, Any]:
    try:
        from docx import Document
    except ImportError as exc:
        raise RuntimeError("DOCX parsing requires python-docx") from exc
    doc = Document(io.BytesIO(data)); blocks = []; index = 0
    for para in doc.paragraphs:
        text = _clean(para.text)
        if text:
            index += 1
            blocks.append(_block("heading" if para.style and para.style.name.startswith("Heading") else "paragraph", text, {"block": index, "style": para.style.name if para.style else None}))
    for table_no, table in enumerate(doc.tables, 1):
        rows = [[_clean(cell.text) for cell in row.cells] for row in table.rows]
        blocks.append(_block("table", "\n".join(" | ".join(row) for row in rows), {"table": table_no}, rows=rows))
    return _result("docx", blocks, 1)


def _parse_xlsx(data: bytes) -> dict[str, Any]:
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise RuntimeError("XLSX parsing requires openpyxl") from exc
    wb = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    blocks = []
    for sheet in wb.worksheets:
        rows = [["" if value is None else str(value) for value in row] for row in sheet.iter_rows(values_only=True)]
        while rows and not any(cell.strip() for cell in rows[-1]): rows.pop()
        if rows:
            blocks.append(_block("spreadsheet", "\n".join(" | ".join(row) for row in rows), {"sheet": sheet.title}, rows=rows))
    count = len(wb.worksheets); wb.close()
    return _result("xlsx", blocks, count)


def _parse_pptx(data: bytes) -> dict[str, Any]:
    try:
        from pptx import Presentation
    except ImportError as exc:
        raise RuntimeError("PPTX parsing requires python-pptx") from exc
    prs = Presentation(io.BytesIO(data)); blocks = []
    for slide_no, slide in enumerate(prs.slides, 1):
        for shape_no, shape in enumerate(slide.shapes, 1):
            if getattr(shape, "has_text_frame", False):
                text = _clean(shape.text)
                if text:
                    blocks.append(_block("slide_text", text, {"slide": slide_no, "shape": shape_no}))
            if getattr(shape, "has_table", False):
                rows = [[_clean(cell.text) for cell in row.cells] for row in shape.table.rows]
                blocks.append(_block("table", "\n".join(" | ".join(row) for row in rows), {"slide": slide_no, "shape": shape_no}, rows=rows))
    return _result("pptx", blocks, len(prs.slides))


def _parse_csv(data: bytes) -> dict[str, Any]:
    text = data.decode("utf-8-sig", errors="replace")
    sample = text[:4096]
    try: dialect = csv.Sniffer().sniff(sample)
    except csv.Error: dialect = csv.excel
    rows = list(csv.reader(io.StringIO(text), dialect))
    block = _block("table", "\n".join(" | ".join(row) for row in rows), {"sheet": "CSV"}, rows=rows)
    return _result("csv", [block], 1)
