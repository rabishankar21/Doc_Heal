"""Example usage for the DocHeal / DocuResQ Model & Engine.

Shows both ways to use this engine:
Method 1: Direct Python Model Import (within any Python project)
Method 2: Calling via HTTP REST API (from Python, Node.js, React, Go, etc.)
"""

import os
from pathlib import Path


# ==============================================================================
# METHOD 1: Direct Python Import (Embed the Model inside your Python Project)
# ==============================================================================
def demo_python_model():
    print("--- DEMO 1: Direct Python Model Import ---")
    from core.engine import DocHealEngine

    # 1. Initialize the engine (automatically detects Tesseract and .env settings)
    model = DocHealEngine()

    # Sample blurry image
    sample_img = r"C:\Users\RABI SHANKAR SINGH\.gemini\antigravity\brain\ad09ae04-313d-403f-8a78-d47c4390e57d\.user_uploaded\media_1796048546790_2144134a.jpg"

    # 2. Call model.predict() - accepts file path, PIL Image, bytes, or numpy array
    result = model.predict(sample_img, return_enhanced_base64=False)

    print("Success:", result["success"])
    print("Document Type:", result["document_type"])
    print("Summary:", result["summary"])
    print(f"Extracted Fields ({len(result['fields'])}):")
    for f in result["fields"]:
        print(f"  - [{f.get('status')}] {f.get('field')}: {f.get('value')[:60]}... (conf: {f.get('confidence')}%)")
    print("\nFull Text Extracted:")
    print(result["full_text"])
    print("------------------------------------------\n")


# ==============================================================================
# METHOD 2: HTTP API Call (Call from ANY other project / language)
# ==============================================================================
def demo_api_call():
    print("--- DEMO 2: Calling via REST API ---")
    print("To start the standalone server, run:")
    print("    python api_server.py --port 5005\n")
    print("Example Python client code:")
    print("""
import requests

url = "http://localhost:5005/predict"
with open("my_document.jpg", "rb") as f:
    response = requests.post(url, files={"file": f}, params={"include_image": "true"})

data = response.json()
print("Document Type:", data["document_type"])
print("Full Text:", data["full_text"])
print("Fields:", data["fields"])
""")
    print("Example Node.js / JavaScript client code:")
    print("""
const fs = require('fs');
const FormData = require('form-data');
const axios = require('axios');

async function extractDocument() {
    const form = new FormData();
    form.append('file', fs.createReadStream('my_document.jpg'));

    const res = await axios.post('http://localhost:5005/predict', form, {
        headers: form.getHeaders()
    });
    console.log(res.data.full_text);
    console.log(res.data.fields);
}
extractDocument();
""")


if __name__ == "__main__":
    demo_python_model()
    demo_api_call()
