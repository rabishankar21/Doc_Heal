from core.verification import build_final_extraction


def test_agreement_selects_shared_value():
    result = build_final_extraction(
        {"name": {"value": "Rahul Das", "status": "needs_review"}},
        {"status": "completed", "document_type": "Patient Report", "key_values": [
            {"key": "Name", "value": "Rahul Das", "status": "readable", "evidence": "Name field visibly reads Rahul Das"}
        ]},
        [{"value": "Name Rahul Das", "confidence": 92}],
    )
    assert result["fields"][0]["value"] == "Rahul Das"
    assert result["fields"][0]["status"] == "Extracted"


def test_readable_vision_with_evidence_resolves_conflict():
    result = build_final_extraction(
        {"name": {"value": "Rahul D.", "status": "needs_review"}},
        {"status": "completed", "key_values": [
            {"key": "Name", "value": "Rahul Das", "status": "readable", "evidence": "The visible name field reads Rahul Das"}
        ]},
        [{"value": "Name Rahul D.", "confidence": 88}],
    )
    assert result["fields"][0]["value"] == "Rahul Das"


def test_ambiguous_vision_is_not_guessed():
    result = build_final_extraction(
        {"name": {"value": "Rahul D.", "status": "needs_review"}},
        {"status": "completed", "key_values": [
            {"key": "Name", "value": "Rahul Das", "status": "uncertain", "evidence": ""}
        ]},
        [{"value": "Name Rahul D.", "confidence": 50}],
    )
    assert result["fields"][0]["value"] == ""
    assert result["fields"][0]["status"] == "Needs review"


def test_local_value_corroborated_by_gemini_uncertain_region_is_selected():
    result = build_final_extraction(
        {"name": {"value": "Cealier", "status": "needs_review"}},
        {"status": "completed", "document_type": "Document", "key_values": [],
         "uncertain_regions": [{"visible_context": "Name :", "possible_readings": ["Cealier"],
                                "reason": "Gemini visual candidate"}]},
        [{"value": "Name Cealier", "confidence": 47.5}],
    )
    assert result["fields"][0]["value"] == "Cealier"
    assert result["fields"][0]["status"] == "Extracted"


def test_agreement_wins_even_if_gemini_marks_candidate_uncertain():
    result = build_final_extraction(
        {"name": {"value": "Cealier", "status": "needs_review"}},
        {"status": "completed", "key_values": [
            {"key": "Name", "value": "Cealier", "status": "uncertain", "evidence": ""}
        ]}, [],
    )
    assert result["fields"][0]["value"] == "Cealier"
    assert result["fields"][0]["status"] == "Extracted"
