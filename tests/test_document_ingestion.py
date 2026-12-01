import io
from core.document_ingestion import parse_document


def test_text_and_markdown():
    result = parse_document('notes.txt', b'First paragraph\n\nSecond paragraph')
    assert result['format'] == 'text'
    assert len(result['blocks']) == 2


def test_csv_table():
    result = parse_document('data.csv', b'name,amount\nA,10\nB,20')
    assert result['blocks'][0]['type'] == 'table'
    assert result['blocks'][0]['rows'][1] == ['A', '10']


def test_reject_unsupported_extension():
    try:
        parse_document('payload.exe', b'nope')
    except ValueError as exc:
        assert 'Unsupported' in str(exc)
    else:
        raise AssertionError('Unsupported file should be rejected')


def test_verification_keeps_sources_separate_and_never_verifies_automatically():
    from core.verification import build_verification_report
    report = build_verification_report(
        {"name": {"value": "Rabo! Das", "status": "needs_review"},
         "age": {"value": None, "status": "not_detected"}},
        {"status": "completed", "document_type": "Patient Report",
         "key_values": [{"key": "Name", "value": "[UNREADABLE]", "status": "uncertain"}],
         "uncertain_regions": [{"visible_context": "Name :", "possible_readings": ["Rahul Das"],
                                "reason": "OCR hint; image not legible."}]}
    )
    assert report["verified_field_count"] == 0
    assert report["local_ocr_candidates"][0]["value"] == "Rabo! Das"
    assert report["vision_candidates"] == []
    assert report["unverified_suggestions"][0]["suggested_reading"] == "Rahul Das"
    assert report["unverified_suggestions"][0]["verification_status"] == "unverified_suggestion"
