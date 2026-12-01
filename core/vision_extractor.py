"""Optional Google Gemini Vision fallback for difficult document images."""
import base64, json, os, re
from io import BytesIO
from pathlib import Path
import requests
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")
load_dotenv()

API_BASE = "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent"

def _image_payload(image):
    buf = BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=94, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")

def _parse_json(text):
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start:end+1])
        raise ValueError("Gemini did not return valid JSON")

def extract_with_vision(image, ocr_text=""):
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return {"available": False, "status": "not_configured", "message": "Set GEMINI_API_KEY in .env to enable Gemini Vision fallback."}
    
    preferred_model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
    candidate_models = [preferred_model]
    for fallback in ("gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash"):
        if fallback not in candidate_models:
            candidate_models.append(fallback)
            
    prompt = """You are an expert document understanding and visual transcription system for DocuResQ AI.
Analyze the supplied image thoroughly. The image can be ANY document type (medical report, doctor prescription, invoice, receipt, identity card, legal contract, letter, academic certificate, handwritten note, or form).

Extract and transcribe all content faithfully. Return ONLY valid JSON matching this schema:
{
  "document_type": string,
  "summary": string,
  "languages": [string],
  "full_text": string,
  "text_blocks": [{"text": string, "kind": string, "language": string|null}],
  "key_values": [
    {"key": string, "value": string, "category": string, "evidence": string, "status": "readable"|"uncertain"}
  ],
  "tables": [
    {"title": string, "headers": [string], "rows": [[string]]}
  ],
  "uncertain_regions": [
    {"visible_context": string, "possible_readings": [string], "reason": string}
  ],
  "warnings": [string]
}

Guidelines:
1. document_type: Identify specific type (e.g. Medical Lab Report, Prescription, Tax Invoice, Store Receipt, Identity Document, Official Certificate, Handwritten Note, General Document).
2. summary: A concise 1-2 sentence overview of the document's contents.
3. full_text: Transcribe ALL visible text faithfully in natural reading order, preserving headings, bullet points, and paragraphs.
4. key_values: Extract every visible key-value pair or entity (e.g., Names, Dates, Numbers, Amounts, Addresses, Test results, Statuses, Totals). Category can be: Identity, Clinical, Financial, Contact, Dates, Items, Metadata, or General.
5. tables: Preserve all tabular data, line items, or test parameter rows with column headers and cell values.
6. For ambiguous numbers/characters (0/O, 1/I, 5/S), note them in uncertain_regions.
7. Do not invent or hallucinate missing data. Output empty arrays/strings when none. Do not translate."""

    body = {
        "contents": [{
            "role": "user",
            "parts": [
                {"text": prompt},
                {"inline_data": {"mime_type": "image/jpeg", "data": _image_payload(image)}}
            ]
        }],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.1}
    }

    last_error = ""
    for model in candidate_models:
        try:
            url = API_BASE.format(model)
            response = requests.post(url, params={"key": api_key}, json=body, timeout=(15, 120))
            if response.status_code == 404:
                last_error = f"Model {model} returned 404 Not Found"
                continue
            if response.status_code >= 400:
                try:
                    detail = response.json().get("error", {}).get("message", "")
                except Exception:
                    detail = response.text[:500]
                return {
                    "available": True,
                    "status": "api_error",
                    "model": model,
                    "message": f"Gemini API returned HTTP {response.status_code}: {detail}"
                }
            payload = response.json()
            candidates = payload.get("candidates", [])
            parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
            text = "\n".join(p.get("text", "") for p in parts if isinstance(p, dict))
            parsed = _parse_json(text)
            if not isinstance(parsed, dict):
                parsed = {}
            for key in ("languages", "text_blocks", "key_values", "tables", "uncertain_regions", "warnings"):
                if not isinstance(parsed.get(key), list):
                    parsed[key] = []
            if not isinstance(parsed.get("full_text"), str):
                parsed["full_text"] = "\n".join(str(x.get("text", "")) for x in parsed["text_blocks"] if isinstance(x, dict))
            parsed.update({
                "available": True,
                "status": "completed",
                "model": model,
                "verification": "unverified_model_output",
                "ocr_hint_used": False,
                "note": "Independent visual candidate. Reconciled with local OCR in final extraction."
            })
            return parsed
        except requests.Timeout:
            return {"available": True, "status": "timeout", "model": model, "message": "Gemini request timed out. Local OCR results were retained."}
        except Exception as exc:
            last_error = str(exc)
            break

    return {"available": True, "status": "error", "model": preferred_model, "message": f"Gemini extraction failed: {last_error}. Local OCR results were retained."}
