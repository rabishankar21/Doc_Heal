from app import extract_universal_fields
from core.verification import build_final_extraction


def test_invoice_universal_fields():
    sample_invoice = """
    TAX INVOICE
    Vendor: CarePharma Laboratories Ltd
    Invoice No: INV-2024-9912
    Date: 22/08/2024
    Patient Name: Amit Kumar
    Doctor: Dr. S. K. Roy
    Total Amount: $450.00
    Phone: +91 98310 12345
    """
    fields = extract_universal_fields(sample_invoice)
    assert fields["Vendor"]["value"] == "CarePharma Laboratories Ltd"
    assert fields["Invoice No"]["value"] == "INV-2024-9912"
    assert fields["Date"]["value"] == "22/08/2024"
    assert fields["name"]["value"] == "Amit Kumar"
    assert fields["Total Amount"]["value"] == "$450.00"
    assert fields["Phone"]["value"] == "+91 98310 12345"


def test_end_to_end_final_extraction():
    local_fields = {
        "name": {"value": "Amit Kumar", "status": "needs_review"},
        "Doctor": {"value": "Dr. S. K. Roy", "status": "needs_review"},
        "Total Amount": {"value": "$450.00", "status": "needs_review"}
    }
    vision = {
        "status": "completed",
        "document_type": "Tax Invoice",
        "summary": "Medical supply tax invoice for Amit Kumar issued by CarePharma.",
        "key_values": [
            {"key": "Name", "value": "Amit Kumar", "status": "readable", "evidence": "Visibly matches patient name"},
            {"key": "Doctor", "value": "Dr. S. K. Roy", "status": "readable", "evidence": "Visibly matches doctor field"},
            {"key": "Total Amount", "value": "$450.00", "status": "readable", "evidence": "Total amount box reads $450.00"},
            {"key": "Payment Mode", "value": "UPI", "status": "readable", "evidence": "Payment mode reads UPI"}
        ],
        "tables": [
            {
                "title": "Itemized Charges",
                "headers": ["Item", "Qty", "Rate", "Total"],
                "rows": [["Paracetamol 500mg", "2", "$50.00", "$100.00"], ["Amoxicillin 250mg", "1", "$350.00", "$350.00"]]
            }
        ],
        "full_text": "TAX INVOICE\nCarePharma Laboratories\nPatient: Amit Kumar..."
    }
    ocr_lines = [{"value": "Name Amit Kumar", "confidence": 94.0}]

    final = build_final_extraction(local_fields, vision, ocr_lines)

    assert final["document_type"] == "Tax Invoice"
    assert "Amit Kumar" in final["summary"]
    assert len(final["fields"]) == 4
    assert any(f["field"] == "Name" and f["value"] == "Amit Kumar" and f["status"] == "Extracted" for f in final["fields"])
    assert any(f["field"] == "Payment Mode" and f["value"] == "UPI" for f in final["fields"])
    assert len(final["tables"]) == 1
    assert final["tables"][0]["rows"][0][0] == "Paracetamol 500mg"
    assert final["stats"]["extracted_count"] == 4
