# DocuResQ AI — Phase 11: Final Result Decision Engine

## What changed
- Added field-level reconciliation between local OCR structured values and independent Gemini Vision key/value results.
- Exact agreement is selected as the final value.
- A Gemini value is eligible to win a disagreement only when the model marks it `readable` and supplies visual evidence.
- A local-only field is selected automatically only when a matching OCR line has engine confidence >= 80; otherwise it is retained as `Needs review`.
- Conflicts without a defensible winner are not guessed; the field is displayed as `Needs review`.
- Dynamic labels returned by Gemini are preserved; the implementation is not restricted to Name/Age/Gender/Test/Result.
- The analysis panel now displays only the final extracted output. Raw OCR candidates, Gemini candidates, duplicate suggestions, confidence details, and internal comparison evidence remain in the backend response and are not shown in the main results panel.
- CSV export now exports the final selected result only.

## Important limitation
This is evidence-based selection, not a guarantee of perfect OCR. If text is absent, obscured, or irrecoverably blurred in the image, the system cannot reliably recreate it. Unresolved values remain marked for review rather than being invented.

## Validation
- Python compilation: passed.
- Existing unit tests: 4 passed (`PYTHONPATH=. pytest -q`).
- Decision-engine smoke tests: exact agreement and readable-vision conflict selection passed.

## Phase 11.1 – Consensus and candidate reconciliation fix
- Exact Local OCR + Gemini field agreement is selected as the final extracted value even when Gemini marks its candidate `uncertain`.
- Gemini `uncertain_regions.possible_readings` can corroborate a matching Local OCR field candidate (for example, `Name: Cealier`).
- OCR line confidence matching accepts the actual `value`/`text` field formats emitted by the OCR pipeline.
- Conflicting candidates are resolved only when one source has supporting evidence; otherwise the field remains `Needs review` rather than being guessed.
- The UI continues to display only final selected fields, not raw OCR/Gemini candidates or comparison details.
- Added regression tests for matching uncertain candidates and Gemini region corroboration.
