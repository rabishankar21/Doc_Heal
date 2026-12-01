# DocuResQ AI — Phase 8 changes

## Fixed
- Gemini no longer receives local OCR text as a prompt hint during independent visual transcription.
- OCR output, Gemini readable key/value candidates, and Gemini uncertain-region suggestions remain separate.
- Possible readings such as `Rahul Das` are explicitly marked `unverified_suggestion` and cannot be treated as verified extraction.
- No automatic field verification is performed.
- Results UI now labels source and review state separately.

## API additions
`pages[].ocr.verification_report`:
- `local_ocr_candidates[]`
- `vision_candidates[]`
- `unverified_suggestions[]`
- `verified_field_count` (currently always 0 until a human verification workflow is added)
- `needs_review_count`
- `suggestion_count`

## Important
- Previously uploaded records retain their old OCR JSON. Re-upload test documents after installing Phase 8.
- Keep your existing `.env`, `storage/`, and database when replacing code.
- The API key must remain private and `.env` must not be committed to Git.

## Phase 9 — speed and live processing UI
- Reworked OCR to use a fast-first pass: 3 image variants × 2 Tesseract page modes.
- Targeted horizontal-band recovery runs only when the quick pass has weak confidence or sparse text.
- Avoids running the expensive Richardson–Lucy deconvolution by default; enable only when needed with `DOCURESQ_ENABLE_DECONVOLUTION=1`.
- EasyOCR and line-crop OCR are opt-in CPU-heavy recovery steps (`DOCURESQ_ENABLE_EASYOCR=1`, `DOCURESQ_ENABLE_LINE_OCR=1`).
- Reuses preprocessing variants during upload instead of calculating them twice.
- Gemini is skipped on strong local OCR results; it remains enabled for uncertain pages. This avoids network latency on clean documents.
- Added an animated processing overlay with rotating stage messages while the upload/analysis request is running.

### Performance controls (.env)
```env
# Fast defaults (recommended for everyday use)
DOCURESQ_ENABLE_DECONVOLUTION=0
DOCURESQ_ENABLE_EASYOCR=0
DOCURESQ_ENABLE_LINE_OCR=0
```
Set any of these to `1` only when testing difficult scans. Deep band OCR remains automatic for weak local OCR results.
