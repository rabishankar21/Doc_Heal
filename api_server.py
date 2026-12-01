"""DocHeal / DocuResQ Standalone REST API Microservice.

Run this server in any environment to serve the Document Intelligence & Deblurring engine:
    python api_server.py --port 5005

Call it from any language or framework (Node.js, React, Python, Go, Java, cURL):
    curl -X POST http://localhost:5005/predict -F "file=@document.jpg"
"""

import argparse
import base64
import io
import json
import os
import sys
from pathlib import Path
from flask import Flask, jsonify, request, send_file
from werkzeug.utils import secure_filename
from PIL import Image

# Ensure core package is importable
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from core.engine import DocHealEngine

app = Flask("DocHealAPI")
app.config['MAX_CONTENT_LENGTH'] = 35 * 1024 * 1024  # 35 MB

# Initialize engine singleton
engine = None

def get_engine() -> DocHealEngine:
    global engine
    if engine is None:
        engine = DocHealEngine()
    return engine


@app.get('/')
def home():
    """Service status and interactive API documentation."""
    return jsonify({
        "service": "DocHeal / DocuResQ AI Document Intelligence API",
        "status": "online",
        "endpoints": {
            "POST /predict": "Upload an image (file or base64) to get deblurred extraction, fields, and text.",
            "POST /enhance": "Upload an image to get the sharpened/deblurred image file directly.",
            "POST /text": "Upload an image to get only the extracted text.",
            "GET /health": "Check system health and engine readiness."
        },
        "examples": {
            "curl_file": "curl -X POST http://localhost:5005/predict -F 'file=@sample.jpg'",
            "curl_base64": "curl -X POST http://localhost:5005/predict -H 'Content-Type: application/json' -d '{\"image_base64\": \"...\"}'"
        }
    })


@app.get('/health')
def health():
    """Engine health check."""
    try:
        eng = get_engine()
        return jsonify({
            "status": "healthy",
            "tesseract_cmd": eng.tesseract_cmd,
            "easyocr_enabled": eng.enable_easyocr,
            "vision_configured": bool(eng.gemini_api_key)
        })
    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc)}), 500


def _extract_image_from_request():
    """Parse image from either multipart form upload or JSON payload."""
    eng = get_engine()
    
    # 1. Multipart form file upload
    if 'file' in request.files or 'image' in request.files:
        f = request.files.get('file') or request.files.get('image')
        if not f or not f.filename:
            return None, "No file uploaded in form data."
        try:
            im = Image.open(f.stream).convert('RGB')
            return im, None
        except Exception as exc:
            return None, f"Failed to decode image file: {exc}"

    # 2. JSON payload with base64 or file path
    if request.is_json:
        data = request.get_json(silent=True) or {}
        b64 = data.get('image_base64') or data.get('base64') or data.get('image')
        if b64:
            try:
                # Strip data url prefix if present
                if ',' in b64:
                    b64 = b64.split(',', 1)[1]
                raw_bytes = base64.b64decode(b64)
                im = Image.open(io.BytesIO(raw_bytes)).convert('RGB')
                return im, None
            except Exception as exc:
                return None, f"Failed to decode base64 image: {exc}"

        file_path = data.get('file_path') or data.get('path')
        if file_path:
            p = Path(file_path)
            if not p.exists():
                return None, f"File not found: {file_path}"
            try:
                im = Image.open(p).convert('RGB')
                return im, None
            except Exception as exc:
                return None, f"Failed to load file from path: {exc}"

    return None, "No image found. Send multipart file ('file') or JSON {'image_base64': '...'}"


@app.post('/predict')
def predict_endpoint():
    """Main extraction endpoint."""
    im, err = _extract_image_from_request()
    if err or im is None:
        return jsonify({"success": False, "error": err}), 400

    include_base64 = request.args.get('include_image', 'false').lower() in ('1', 'true', 'yes')
    use_vision = request.args.get('use_vision', 'true').lower() in ('1', 'true', 'yes')

    if request.is_json:
        data = request.get_json(silent=True) or {}
        if 'include_image' in data:
            include_base64 = bool(data['include_image'])
        if 'use_vision' in data:
            use_vision = bool(data['use_vision'])

    try:
        eng = get_engine()
        result = eng.predict(
            im,
            use_vision=use_vision,
            return_enhanced_image=False,
            return_enhanced_base64=include_base64
        )
        return jsonify(result), 200
    except Exception as exc:
        app.logger.exception("Prediction failed")
        return jsonify({"success": False, "error": str(exc)}), 500


@app.post('/enhance')
def enhance_endpoint():
    """Deblur/sharpen endpoint that returns the enhanced image binary directly."""
    im, err = _extract_image_from_request()
    if err or im is None:
        return jsonify({"success": False, "error": err}), 400

    try:
        eng = get_engine()
        enhanced = eng.restore(im)
        buf = io.BytesIO()
        enhanced.save(buf, format='PNG')
        buf.seek(0)
        return send_file(buf, mimetype='image/png', as_attachment=False, download_name='enhanced.png')
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 500


@app.post('/text')
def text_endpoint():
    """Quick text extraction endpoint."""
    im, err = _extract_image_from_request()
    if err or im is None:
        return jsonify({"success": False, "error": err}), 400

    try:
        eng = get_engine()
        result = eng.predict(im, use_vision=False, return_enhanced_image=False)
        return jsonify({
            "success": True,
            "document_type": result.get("document_type"),
            "full_text": result.get("full_text"),
            "word_count": len(result.get("full_text", "").split())
        }), 200
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 500


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="DocHeal AI Standalone API Microservice")
    parser.add_argument('--port', type=int, default=int(os.getenv('PORT', '5005')), help="Port to listen on (default: 5005)")
    parser.add_argument('--host', type=str, default='0.0.0.0', help="Host to bind to (default: 0.0.0.0)")
    args = parser.parse_args()

    print(f"Starting DocHeal Model API Server on http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False)
