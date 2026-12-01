# DocuResQ AI — Universal Document Ingestion (Phase 1)

This version preserves the existing Flask OCR UI and adds a native document-ingestion API for office and text formats.

## Existing OCR workflow

Use `POST /api/documents/upload` for scanned PDFs and raster images. This keeps the existing page preview, OpenCV enhancement, Tesseract OCR, and export workflow.

## New native document workflow

Use `POST /api/documents/ingest` with multipart form field `file` for:

- PDF with an embedded text layer
- DOCX
- XLSX
- PPTX
- CSV
- TXT
- Markdown
- HTML

Native parsers preserve basic structure and provenance (page, slide, sheet, table, block). This endpoint does not run OCR on raster images. Scanned PDFs and images should use the existing `/api/documents/upload` route.

### New endpoints

- `GET /api/capabilities` — supported formats and implemented capabilities.
- `POST /api/documents/ingest` — native document parsing and persistence.
- `GET /api/documents/<document_id>/content` — retrieve normalized extracted content.
- `GET /api/documents/<document_id>/search?q=term` — deterministic keyword retrieval baseline.

The search endpoint is not semantic RAG and does not generate AI answers. Multimodal model routing, vector embeddings, semantic retrieval, and conversational chat are planned subsequent phases.

## Windows setup

Activate your existing virtual environment and install the updated requirements:

```cmd
venv\Scripts\activate
pip install -r requirements.txt
```

For image/PDF OCR, install Tesseract separately and configure `TESSERACT_CMD` as described in `.env.example`.

Run:

```cmd
python app.py
```

Open `http://127.0.0.1:5000`.

## Smoke testing native ingestion

Use Postman or curl with `multipart/form-data`, field name `file`:

```cmd
curl -X POST http://127.0.0.1:5000/api/documents/ingest -F "file=@report.docx"
```

Then retrieve content:

```cmd
curl http://127.0.0.1:5000/api/documents/DOCUMENT_ID/content
```

## Current limitations

- Legacy `.doc` and `.xls` formats are not supported in this phase.
- PDF native extraction reads embedded text. Scanned PDFs must use `/api/documents/upload` for OCR.
- Images use `/api/documents/upload` for OCR and restoration.
- OCR confidence is engine-reported and is not a calibrated probability.
- Semantic RAG and LLM chat are not yet implemented.
- The Flask development server is for local development only.

## Adaptive image and scanned-PDF OCR

The OCR upload endpoint (`POST /api/documents/upload`) accepts PDF and raster images (PNG, JPG/JPEG, WEBP, TIFF and BMP). Each PDF page is rasterized and processed independently; each uploaded image is treated as one page.

For every page, DocuResQ calculates complementary quality signals: Laplacian variance, Gaussian-smoothed Laplacian variance, Tenengrad gradient energy, brightness, contrast and a robust high-frequency noise estimate. These are screening signals, not a guarantee that an image is readable.

The adaptive OCR pipeline creates grayscale, CLAHE, denoised, unsharp-mask, adaptive-threshold and Otsu variants, then evaluates Tesseract page segmentation modes 3, 6 and 11. It selects a candidate using engine confidence plus a modest text-coverage/word-count term, and returns a candidate leaderboard. The selected OCR remains reviewable; disagreement with the baseline is flagged. Tesseract confidence is engine-reported and is not a calibrated probability.

**Important limitation:** deblurring cannot reliably reconstruct characters that are absent from the pixels. Very defocused, motion-blurred, low-resolution or obstructed images may still require a better scan/photo or human verification. OCR must not be used to silently infer clinical values.



## Severe-blur recovery (Phase 3)

The OCR pipeline now evaluates additional Richardson-Lucy deconvolution candidates using two Gaussian point-spread-function (PSF) hypotheses, alongside the existing grayscale, CLAHE, denoising, unsharp-mask and threshold candidates. Tesseract page segmentation modes 3, 6, 11 and 13 are compared. This is a best-effort restoration strategy: a guessed PSF may not match camera motion or optical defocus, and no method can reliably reconstruct characters whose visual information is absent. Always verify low-confidence medical, legal and numeric fields against the original.

Install/update dependencies with `pip install -r requirements.txt`. The extra deconvolution candidates increase processing time.


## Phase 4: Region-aware OCR

This build adds overlapping 3x3 region OCR and local tile sharpness metrics. Inspect `region_text`, `region_lines`, `region_attempt_count`, and `quality.local_tile_scores` in `/api/documents/<id>/results`. Region output is deliberately marked for review and is not treated as verified text. Processing cost is higher because each tile is evaluated with multiple preprocessing variants and Tesseract PSM modes.


## Phase 5: Full-page OCR recovery

This build replaces square 3x3 OCR crops (which can split labels and values) with overlapping full-width horizontal bands. Each band is enlarged 3x and processed with grayscale, CLAHE and mild sharpening using Tesseract PSM 6/11. The response exposes `full_text`, `all_text`, `region_text`, and `region_lines`. TXT export uses `full_text`.

### Optional second OCR engine (recommended for difficult images)

Tesseract remains the default engine. To add an independent neural OCR engine, activate the virtual environment and run:

```cmd
pip install -r requirements-advanced.txt
```

This installs EasyOCR and its PyTorch dependencies, which are large and may take time. On first use, EasyOCR may download its English model weights. It runs on CPU by default and its detections are added to the review output. Check `GET /api/health` for `easyocr_available`.

After upload, inspect `ocr.full_text` in the response or download the TXT export. For the JSON endpoint:

```cmd
curl http://127.0.0.1:5000/api/documents/DOCUMENT_ID/results
```

**Important:** no OCR engine can guarantee recovery of characters destroyed by severe blur or low resolution. DocuResQ preserves alternate readings for review; it must not invent missing medical, numeric, legal or identity details. For production use, retain the original image and require human verification of uncertain fields.

## Phase 6 — line-level OCR and conservative field suggestions

Phase 6 adds morphology-based horizontal text-line detection, padded line crops, 2.5x–4x upscaling, and Tesseract PSM 7/13 comparisons. Detected line candidates are returned separately for review and do not silently replace the page-level OCR result. It also adds conservative key/value suggestions for `name`, `age`, `gender`, `test`, and `result` under `ocr.structured_fields`. Every extracted field is marked `needs_review`; missing fields are `not_detected`.

New response fields:
- `ocr.line_attempt_count`
- `ocr.line_candidates` (text, confidence, word count, bounding box)
- `ocr.structured_fields` (field-wise suggested value and review status)

No new Python packages are required for Phase 6. Existing OpenCV, Tesseract, Pillow, and NumPy dependencies are used. OCR output is not a medical diagnosis; verify all fields against the source document. Super-resolution/deblurring can create plausible-looking details that were not present in the source, so restored images are candidate views only.

## Hybrid universal extraction (Phase 7)

The local OCR pipeline remains the first pass. If `GEMINI_API_KEY` is configured, each uploaded raster page is also sent to a vision-capable model through the Google Gemini API using original image detail. This is a paid API call and may add latency. The vision result is stored separately as `ocr.vision_extraction`; it never overwrites local OCR. It returns dynamic document type, languages, text blocks, key/value pairs, tables and uncertain regions rather than assuming a patient-report schema.

### Enable optional vision fallback on Windows

1. Copy `.env.example` to `.env` in the `DocHeal` folder.
2. Open `.env` and set your own API key:

   `GEMINI_API_KEY=your_api_key_here`

3. Keep `GEMINI_MODEL=gemini-2.5-flash` unless your API account uses another supported vision model.
4. Install dependencies and restart the server:

   ```cmd
   venv\Scripts\activate
   pip install -r requirements.txt
   python app.py
   ```

Without an API key, local OCR works as before and the vision status is `not_configured`. Never commit or share `.env`; it contains a secret. API usage is billed separately by the provider. For OCR-heavy dense images, the integration requests `detail: original` to preserve more visual detail. Vision models can still make mistakes; output is unverified and uncertain text must be checked against the original.

### New response fields

- `ocr.vision_extraction.document_type`
- `ocr.vision_extraction.full_text`
- `ocr.vision_extraction.text_blocks`
- `ocr.vision_extraction.key_values`
- `ocr.vision_extraction.tables`
- `ocr.vision_extraction.uncertain_regions`
- `ocr.vision_extraction.warnings`

This is a hybrid extraction path, not a guarantee that every pixel can be recovered. When information is absent from the source image, the system must flag it rather than fabricate it.

## Phase 8 — Evidence-based extraction and verification

- Gemini visual extraction is now independent of local OCR hints. This prevents an OCR guess from being echoed as if Gemini independently read the pixels.
- Local OCR candidates, Gemini readable key/value candidates, and model-proposed alternate readings are returned in separate arrays under `ocr.verification_report`.
- `uncertain_regions[].possible_readings` are displayed as **unverified suggestions**, never as extracted facts.
- No field is automatically marked verified. Engine confidence is not a calibrated probability; users must compare candidates against the original image.
- The results panel explicitly separates local OCR, Gemini visual candidates, and uncertain suggestions.

The API response adds `ocr.verification_report` with `local_ocr_candidates`, `vision_candidates`, `unverified_suggestions`, `verified_field_count`, and review counts. Existing documents stored in SQLite are not automatically reprocessed; upload a document again to evaluate the Phase 8 pipeline.

## Processing speed and progress animation
The upload screen now shows a live animated processing panel while the server analyses a file. OCR uses a fast-first strategy and invokes deeper band analysis only when the quick pass is weak. To keep CPU processing responsive, the expensive optional stages are disabled by default. Add these to `.env` only when you want to trade speed for additional recovery attempts:

```env
DOCURESQ_ENABLE_DECONVOLUTION=0
DOCURESQ_ENABLE_EASYOCR=0
DOCURESQ_ENABLE_LINE_OCR=0
```

For a difficult scan, selectively set one option to `1` and restart Flask. Gemini Vision is called only when local OCR needs additional help; clean pages skip the network call.


## Phase 10 performance tuning

The default fast path skips CPU-heavy non-local-means denoising and avoids an extra duplicate baseline Tesseract pass. Upload responses include `performance.total_ms`; each page includes preprocessing, local OCR, Gemini and page-total timings. For noisy/difficult scans, set `DOCURESQ_ENABLE_HEAVY_PREPROCESSING=1` in `.env` to opt back into non-local-means denoising. Compare timings and extraction quality before enabling it globally.
"# Doc_Heal" 
