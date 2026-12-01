# DocHeal / DocuResQ AI - Standalone Engine & API Model Guide

Yeh document explain karta hai ki **DocHeal Engine** ko kisi bhi doosre project me kaise use karein — chahe direct Python code me import karke, ya fir standalone REST API server run karke kisi bhi frontend/backend (Node.js, React, Next.js, Go, Java, Python) se call karke.

---

## 🚀 Option 1: Direct Python Model Import (Kisi bhi Python project me)

Agar aapka doosra project Python me hai, toh aapko bas `core/` folder ko apne project me rakhna hai.

### Installation
```bash
pip install opencv-python pillow numpy pytesseract requests python-dotenv
```
*(Make sure Tesseract-OCR is installed on the machine).*

### Code Example
```python
from core.engine import DocHealEngine

# 1. Model initialize karein
model = DocHealEngine()

# 2. Predict call karein (file path, PIL Image, bytes, ya numpy array de sakte hain)
result = model.predict("path/to/blurry_image.jpg", return_enhanced_base64=True)

# 3. Response use karein
print("Document Type:", result["document_type"])
print("Summary:", result["summary"])
print("Confidence:", result["confidence"])
print("Full Text:\n", result["full_text"])

# Structured key-value fields aur paragraphs
for field in result["fields"]:
    print(f"[{field['status']}] {field['field']}: {field['value']}")

# Deblurred sharp image (base64 string)
enhanced_base64 = result.get("enhanced_image_base64")
```

---

## 🌐 Option 2: Standalone REST API Microservice (Any Language / Tech Stack)

Agar aapka project Node.js, React, Next.js, Java, Go, PHP ya mobile app me hai, toh aap is engine ko as an API Server run kar sakte hain.

### 1. Server Start Karein:
```bash
python api_server.py --port 5005
```
Default port: `5005` (ya custom port de sakte hain: `--port 8080`).

---

### 2. API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/predict` | Full document extraction: deblurred text, structured fields, quality metrics, summary, aur sharp image base64. |
| `POST` | `/enhance` | Sirf deblur/sharpen image return karta hai (Direct PNG binary download). |
| `POST` | `/text` | Fast text extraction (returns JSON with `full_text`). |
| `GET` | `/health` | Server & engine health check. |

---

### 3. API Call Examples (Different Languages)

#### A. cURL (Terminal / Command Line)
```bash
# File upload karke extract karein:
curl -X POST http://localhost:5005/predict -F "file=@blurry_doc.jpg"

# Base64 JSON bhejkar:
curl -X POST http://localhost:5005/predict \
  -H "Content-Type: application/json" \
  -d '{"image_base64": "<BASE64_STRING>", "include_image": true}'

# Sirf sharp deblurred image download karein:
curl -X POST http://localhost:5005/enhance -F "file=@blurry_doc.jpg" --output sharp.png
```

#### B. JavaScript / Node.js / React / Next.js
```javascript
// Using fetch in browser or Next.js
const formData = new FormData();
formData.append('file', fileInput.files[0]);

const response = await fetch('http://localhost:5005/predict?include_image=true', {
    method: 'POST',
    body: formData
});

const data = await response.json();
console.log("Document Type:", data.document_type);
console.log("Extracted Text:", data.full_text);
console.log("Fields:", data.fields);
```

#### C. Python `requests`
```python
import requests

with open("blurry_doc.jpg", "rb") as f:
    resp = requests.post("http://localhost:5005/predict", files={"file": f}, params={"include_image": "true"})

data = resp.json()
print("Success:", data["success"])
print("Full Text:", data["full_text"])
print("Fields:", data["fields"])
```

---

## 📦 Output JSON Response Structure

```json
{
  "success": true,
  "document_type": "Platform Overview / Document",
  "summary": "Platform Overview / Document processed successfully with text and structure extracted.",
  "confidence": 92.0,
  "full_text": "DocuResQ AI\nDocument Restoration and OCR Enhancement...",
  "fields": [
    {
      "field": "DocuResQ AI",
      "value": "DocuResQ AI",
      "status": "Extracted",
      "confidence": 92.0,
      "category": "Content",
      "source": "Document Passage"
    },
    {
      "field": "Document Restoration and OCR Enhancement",
      "value": "Document Restoration and OCR Enhancement",
      "status": "Extracted",
      "confidence": 92.0,
      "category": "Content",
      "source": "Document Passage"
    }
  ],
  "tables": [],
  "quality": {
    "blur_score": 105.4,
    "contrast": 74.2,
    "possible_blur": true
  },
  "ocr_details": {
    "engine": "Tesseract",
    "selected_source": "sharp_clahe",
    "selected_psm": 6,
    "average_confidence": 60.5
  },
  "enhanced_image_base64": "iVBORw0KGgoAAAANSUhEUgAA..."
}
```
