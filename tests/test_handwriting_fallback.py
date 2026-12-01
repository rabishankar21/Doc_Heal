from core.verification import build_verification_report


def test_freeform_handwriting_full_text_is_shown_as_single_suggestion():
    report = build_verification_report({}, {
        "status": "completed",
        "document_type": "Handwritten note",
        "full_text": "Sudip Prasad Sinha",
        "key_values": [],
        "uncertain_regions": [],
        "text_blocks": [],
    })
    suggestions = report["unverified_suggestions"]
    assert len(suggestions) == 1
    assert suggestions[0]["field"] == "Extracted text"
    assert suggestions[0]["suggested_reading"] == "Sudip Prasad Sinha"
    assert suggestions[0]["verification_status"] == "unverified_suggestion"


def test_structured_suggestions_are_not_duplicated_by_full_text_fallback():
    report = build_verification_report({}, {
        "status": "completed",
        "full_text": "Name: Rahul Das",
        "key_values": [{"key": "Name", "value": "Rahul Das", "status": "readable"}],
        "uncertain_regions": [],
    })
    assert len(report["unverified_suggestions"]) == 1
    assert report["unverified_suggestions"][0]["field"] == "Name"


def test_unavailable_gemini_does_not_create_fake_suggestion():
    report = build_verification_report({}, {"status": "api_error", "full_text": ""})
    assert report["unverified_suggestions"] == []
