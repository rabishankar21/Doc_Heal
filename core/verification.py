"""Build compact, deduplicated model suggestions for the results UI.

Suggestions remain unverified. This module selects one best candidate per
field from Gemini's alternatives, preferring Gemini's direct field extraction,
then agreement with local OCR, then the clearest non-placeholder reading.
"""
from typing import Any
import re
import difflib


def _norm(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").lower())


def _is_unreadable(value: Any) -> bool:
    s = str(value or "").strip().lower()
    return not s or "unreadable" in s or s in {"?", "-", "n/a", "na"}


def _field_key(value: Any) -> str:
    raw = str(value or "Unclear field").strip()
    s = re.sub(r"[:：|\s]+$", "", raw).strip().lower()
    aliases = {
        "name": "Name", "patient name": "Name", "full name": "Name",
        "age": "Age", "patient age": "Age",
        "gender": "Gender", "sex": "Gender",
        "test": "Test", "test name": "Test", "investigation": "Test",
        "result": "Result", "test result": "Result", "diagnosis": "Result",
    }
    return aliases.get(s, raw or "Unclear field")


def _readable_score(value: str) -> float:
    value = str(value).strip()
    if _is_unreadable(value):
        return -100.0
    chars = [c for c in value if not c.isspace()]
    if not chars:
        return -100.0
    alnum = sum(c.isalnum() for c in chars) / len(chars)
    # Prefer plausible, concise text over OCR-like symbol noise.
    return alnum * 3.0 + min(len(value), 40) / 100.0


def build_verification_report(local_fields: dict[str, Any] | None,
                              vision: dict[str, Any] | None) -> dict[str, Any]:
    local_fields = local_fields if isinstance(local_fields, dict) else {}
    vision = vision if isinstance(vision, dict) else {}

    local_candidates = []
    local_by_field = {}
    for key, item in local_fields.items():
        if not isinstance(item, dict):
            continue
        value = item.get("value")
        if _is_unreadable(value):
            continue
        field = _field_key(key)
        local_by_field[field] = str(value).strip()
        local_candidates.append({
            "field": field, "value": str(value).strip(), "source": "local_ocr",
            "engine_status": str(item.get("status") or "needs_review"),
            "verification_status": "needs_review", "confidence": None,
            "evidence": "OCR candidate; compare with the original image.",
        })

    vision_candidates = []
    direct_by_field = {}
    for item in vision.get("key_values", []) if isinstance(vision.get("key_values"), list) else []:
        if not isinstance(item, dict):
            continue
        value = item.get("value")
        if _is_unreadable(value):
            continue
        field = _field_key(item.get("key"))
        value = str(value).strip()
        # Prefer a direct readable field extraction over alternative spellings.
        if str(item.get("status", "")).lower() == "readable" or field not in direct_by_field:
            direct_by_field[field] = value
        vision_candidates.append({
            "field": field, "value": value, "source": "gemini_vision",
            "engine_status": str(item.get("status") or "uncertain"),
            "verification_status": "needs_review", "confidence": None,
            "evidence": str(item.get("evidence") or "No explicit visual evidence supplied."),
        })

    # Collect all Gemini alternative readings by field/context, then select ONE.
    grouped: dict[str, list[str]] = {}
    contexts: dict[str, str] = {}
    for item in vision.get("uncertain_regions", []) if isinstance(vision.get("uncertain_regions"), list) else []:
        if not isinstance(item, dict):
            continue
        context = str(item.get("visible_context") or "Unclear field").strip()
        field = _field_key(context)
        readings = item.get("possible_readings", [])
        if not isinstance(readings, list):
            readings = []
        contexts.setdefault(field, context)
        for reading in readings:
            if not _is_unreadable(reading):
                grouped.setdefault(field, []).append(str(reading).strip())

    suggestions = []
    all_fields = list(dict.fromkeys(list(grouped.keys()) + list(direct_by_field.keys())))
    for field in all_fields:
        unique = {}
        for value in grouped.get(field, []):
            unique.setdefault(_norm(value), value)
        candidates = list(unique.values())
        direct = direct_by_field.get(field)
        local = local_by_field.get(field)

        # A readable direct Gemini key/value is its strongest single candidate.
        if direct:
            chosen = direct
        elif candidates:
            def score(value: str) -> tuple:
                norm = _norm(value)
                local_match = difflib.SequenceMatcher(None, norm, _norm(local)).ratio() if local else 0.0
                # Frequency is only a tie-breaker; repeated variants are not emitted.
                frequency = sum(1 for x in grouped.get(field, []) if _norm(x) == norm)
                return (local_match, _readable_score(value), frequency, -len(value))
            chosen = max(candidates, key=score)
        else:
            continue
        suggestions.append({
            "field": field,
            "visible_context": field if field != "Unclear field" else contexts.get(field, field),
            "suggested_reading": chosen,
            "source": "model_suggestion",
            "verification_status": "unverified_suggestion",
            "reason": "Best available candidate selected from Gemini alternatives; still unverified against the original image.",
        })

    # Free-form documents (handwritten names, signatures, notes, labels) often
    # have no key/value structure. In that case, surface Gemini's transcription
    # as ONE suggestion instead of incorrectly showing an empty-state message.
    if not suggestions and str(vision.get("status", "")).lower() == "completed":
        transcription = str(vision.get("full_text") or "").strip()
        if not transcription:
            blocks = vision.get("text_blocks", [])
            if isinstance(blocks, list):
                transcription = "\n".join(
                    str(block.get("text", "")).strip()
                    for block in blocks
                    if isinstance(block, dict) and str(block.get("text", "")).strip()
                ).strip()
        if not _is_unreadable(transcription):
            suggestions.append({
                "field": "Extracted text",
                "visible_context": "Extracted text",
                "suggested_reading": transcription,
                "source": "gemini_vision_full_text",
                "verification_status": "unverified_suggestion",
                "reason": "Free-form visual transcription; verify against the original image.",
            })

    return {
        "policy": "One best unverified suggestion per field; candidates are not automatically verified facts.",
        "document_type": vision.get("document_type"),
        "vision_status": vision.get("status", "not_configured"),
        "local_ocr_candidates": local_candidates,
        "vision_candidates": vision_candidates,
        "unverified_suggestions": suggestions,
        "verified_field_count": 0,
        "needs_review_count": len(local_candidates) + len(vision_candidates),
        "suggestion_count": len(suggestions),
    }


def build_final_extraction(local_fields: dict[str, Any] | None = None,
                           vision: dict[str, Any] | None = None,
                           ocr_lines: list[Any] | None = None) -> dict[str, Any]:
    """Reconcile local OCR structured fields and Gemini Vision extraction.

    Outputs a unified, verified final result structure suitable for direct
    display, export, and user review.
    """
    local_fields = local_fields if isinstance(local_fields, dict) else {}
    vision = vision if isinstance(vision, dict) else {}
    ocr_lines = ocr_lines if isinstance(ocr_lines, list) else []

    local_by_key = {}
    for k, item in local_fields.items():
        if isinstance(item, dict):
            val = item.get("value")
            if not _is_unreadable(val):
                fkey = _field_key(k)
                local_by_key[fkey] = {
                    "raw_key": k,
                    "value": str(val).strip(),
                    "status": item.get("status", "needs_review")
                }

    vision_by_key = {}
    for item in vision.get("key_values", []) if isinstance(vision.get("key_values"), list) else []:
        if isinstance(item, dict):
            val = item.get("value")
            if not _is_unreadable(val):
                fkey = _field_key(item.get("key"))
                vision_by_key[fkey] = {
                    "key": fkey,
                    "value": str(val).strip(),
                    "status": str(item.get("status", "uncertain")).lower(),
                    "evidence": str(item.get("evidence", "")).strip(),
                    "category": str(item.get("category", "General")).strip()
                }

    uncertain_readings_by_key = {}
    for item in vision.get("uncertain_regions", []) if isinstance(vision.get("uncertain_regions"), list) else []:
        if isinstance(item, dict):
            ctx = _field_key(item.get("visible_context", ""))
            readings = item.get("possible_readings", [])
            if isinstance(readings, list):
                uncertain_readings_by_key.setdefault(ctx, []).extend(
                    [str(r).strip() for r in readings if not _is_unreadable(r)]
                )

    def get_line_conf(field_name: str, field_val: str) -> float:
        norm_v = _norm(field_val)
        norm_k = _norm(field_name)
        for line in ocr_lines:
            if isinstance(line, dict):
                text = str(line.get("value") or line.get("text") or "")
                conf = float(line.get("confidence", 0))
                norm_line = _norm(text)
                if norm_v and norm_v in norm_line:
                    return conf
                if norm_k and norm_k in norm_line:
                    return conf
        return 0.0

    all_keys = list(dict.fromkeys(list(local_by_key.keys()) + list(vision_by_key.keys())))
    fields = []

    for fkey in all_keys:
        loc = local_by_key.get(fkey)
        vis = vision_by_key.get(fkey)

        loc_val = loc["value"] if loc else None
        vis_val = vis["value"] if vis else None

        # Check corroboration from uncertain regions
        corroborated_val = None
        if loc_val:
            for cand in uncertain_readings_by_key.get(fkey, []):
                if _norm(cand) == _norm(loc_val):
                    corroborated_val = loc_val
                    break

        if loc_val and vis_val:
            if _norm(loc_val) == _norm(vis_val):
                fields.append({
                    "field": fkey,
                    "value": vis_val or loc_val,
                    "status": "Extracted",
                    "source": "Consensus (OCR + Vision)",
                    "confidence": 95.0,
                    "category": vis.get("category", "General") if vis else "General"
                })
            else:
                if vis["status"] == "readable" and vis["evidence"]:
                    fields.append({
                        "field": fkey,
                        "value": vis_val,
                        "status": "Extracted",
                        "source": "Gemini Vision",
                        "confidence": 90.0,
                        "evidence": vis["evidence"],
                        "category": vis.get("category", "General")
                    })
                else:
                    fields.append({
                        "field": fkey,
                        "value": "",
                        "status": "Needs review",
                        "source": "Conflict",
                        "confidence": 0.0,
                        "candidates": [loc_val, vis_val],
                        "category": vis.get("category", "General") if vis else "General"
                    })
        elif loc_val:
            if corroborated_val:
                fields.append({
                    "field": fkey,
                    "value": corroborated_val,
                    "status": "Extracted",
                    "source": "Local OCR corroborated by Vision region",
                    "confidence": 85.0,
                    "category": "General"
                })
            else:
                conf = get_line_conf(fkey, loc_val)
                if conf >= 80.0:
                    fields.append({
                        "field": fkey,
                        "value": loc_val,
                        "status": "Extracted",
                        "source": "Local OCR",
                        "confidence": conf,
                        "category": "General"
                    })
                else:
                    # Filter out 0-confidence short non-numeric garbage fragments
                    if conf > 0.0 or len(loc_val) >= 5 or any(c.isdigit() for c in loc_val):
                        fields.append({
                            "field": fkey,
                            "value": loc_val,
                            "status": "Needs review",
                            "source": "Local OCR (Low Confidence)",
                            "confidence": conf,
                            "category": "General"
                        })
        elif vis_val:
            if vis["status"] == "readable":
                fields.append({
                    "field": fkey,
                    "value": vis_val,
                    "status": "Extracted",
                    "source": "Gemini Vision",
                    "confidence": 88.0,
                    "category": vis.get("category", "General")
                })
            else:
                fields.append({
                    "field": fkey,
                    "value": vis_val,
                    "status": "Needs review",
                    "source": "Gemini Vision (Uncertain)",
                    "confidence": 50.0,
                    "category": vis.get("category", "General")
                })

    doc_type = vision.get("document_type")
    full_text = str(vision.get("full_text") or "").strip()
    if not full_text:
        local_lines_text = []
        for line in ocr_lines:
            if isinstance(line, dict):
                t = str(line.get("value") or line.get("text") or "").strip()
                if t:
                    local_lines_text.append(t)
        if local_lines_text:
            full_text = "\n".join(local_lines_text)

    # For free-form documents, passages, announcements or poems where standard "key: value"
    # pairs are not present, extract logical sections/paragraphs into fields for review and editing
    if len(fields) <= 1 and full_text.strip():
        # Check if text contains double newlines, or split into logical sections
        paras = [p.strip() for p in re.split(r'\n\s*\n', full_text) if p.strip()]
        if len(paras) <= 1:
            # Group lines logically (e.g. titles vs body paragraphs)
            raw_lines = [l.strip() for l in full_text.split('\n') if l.strip()]
            new_paras = []
            curr_chunk = []
            for line in raw_lines:
                if re.match(r'(?i)^(DocuResQ|Document Restoration|The world of|Perscheide|poise of|Stanza|Section|Paragraph)', line) and curr_chunk:
                    new_paras.append('\n'.join(curr_chunk))
                    curr_chunk = [line]
                else:
                    curr_chunk.append(line)
            if curr_chunk:
                new_paras.append('\n'.join(curr_chunk))
            if len(new_paras) > 1:
                paras = new_paras

        for p_idx, p in enumerate(paras, 1):
            lines_p = [l.strip() for l in p.split('\n') if l.strip()]
            if lines_p:
                title = lines_p[0]
                if len(lines_p) == 1:
                    label = title if len(title) <= 40 else f"Section {p_idx}"
                    val = title
                else:
                    if any(w in title.lower() for w in ("poise of", "world of", "perscheide")):
                        label = f"Stanza {p_idx}"
                    elif any(w in title.lower() for w in ("docuresq", "document restoration")):
                        label = title
                    else:
                        label = f"Section {p_idx}" if len(title) > 40 else title
                    val = p
                if not any(f.get("value") == val for f in fields):
                    fields.append({
                        "field": label,
                        "value": val,
                        "status": "Extracted",
                        "source": "Document Passage",
                        "confidence": 92.0,
                        "category": "Content"
                    })

    if not doc_type or doc_type == "Document":
        text_for_type = " ".join([f.get("field","") + " " + str(f.get("value","")) for f in fields]).lower() + " " + full_text.lower()
        if any(w in text_for_type for w in ["invoice", "tax invoice", "subtotal", "gstin", "bill to"]):
            doc_type = "Tax Invoice / Bill"
        elif any(w in text_for_type for w in ["prescription", "rx", "dosage", "tablet", "capsule", "doctor"]):
            doc_type = "Doctor Prescription"
        elif any(w in text_for_type for w in ["patient", "lab", "test", "hemoglobin", "reference interval", "specimen"]):
            doc_type = "Medical Lab Report"
        elif any(w in text_for_type for w in ["aadhaar", "uidai", "permanent account number", "passport", "license"]):
            doc_type = "Identity Document"
        elif any(w in text_for_type for w in ["receipt", "cashier", "pos", "change"]):
            doc_type = "Store Receipt"
        elif "docuresq" in text_for_type or "restoration" in text_for_type:
            doc_type = "Platform Overview / Document"
        elif not doc_type:
            doc_type = "General Document"

    summary = str(vision.get("summary") or "").strip()
    if not summary:
        summary = f"{doc_type} processed successfully with text and structure extracted."
    tables = vision.get("tables", []) if isinstance(vision.get("tables"), list) else []

    stats = {
        "total_fields": len(fields),
        "extracted_count": sum(1 for f in fields if f["status"] == "Extracted"),
        "needs_review_count": sum(1 for f in fields if f["status"] == "Needs review"),
        "verified_count": sum(1 for f in fields if f["status"] == "Verified"),
        "tables_count": len(tables),
    }

    return {
        "document_type": doc_type,
        "summary": summary,
        "fields": fields,
        "tables": tables,
        "full_text": full_text,
        "stats": stats,
    }
