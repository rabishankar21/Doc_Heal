import io
import os
import unittest
from pathlib import Path
from PIL import Image, ImageDraw

from core.engine import DocHealEngine, DocuResQModel
from api_server import app as api_app


def _create_synthetic_test_image(text="Patient Name: Ramesh Kumar\nTotal Amount: 1500"):
    im = Image.new('RGB', (600, 200), color=(255, 255, 255))
    draw = ImageDraw.Draw(im)
    draw.text((20, 30), text, fill=(0, 0, 0))
    return im


def test_engine_instantiation():
    engine = DocHealEngine()
    assert engine.tesseract_cmd is not None
    assert isinstance(engine, DocuResQModel)


def test_quality_metrics():
    engine = DocHealEngine()
    im = _create_synthetic_test_image()
    q = engine.measure_quality(im)
    for key in ('laplacian_variance', 'tenengrad_score', 'contrast', 'brightness', 'noise_estimate'):
        assert key in q, f"Missing quality metric: {key}"
    assert q['width'] == 600
    assert q['height'] == 200


def test_restore_returns_enhanced_image():
    engine = DocHealEngine()
    im = _create_synthetic_test_image()
    enhanced = engine.restore(im)
    assert isinstance(enhanced, Image.Image)
    assert enhanced.size[0] >= im.size[0]


def test_predict_from_pil_image():
    engine = DocHealEngine()
    im = _create_synthetic_test_image()
    res = engine.predict(im, use_vision=False, return_enhanced_base64=True)
    assert res['success'] is True
    assert 'document_type' in res
    assert 'full_text' in res
    assert 'fields' in res
    assert 'quality' in res
    assert 'enhanced_image_base64' in res


def test_predict_from_bytes():
    engine = DocHealEngine()
    im = _create_synthetic_test_image("DocuResQ AI\nDocument Restoration and OCR Enhancement")
    buf = io.BytesIO()
    im.save(buf, format='PNG')
    res = engine.predict(buf.getvalue(), use_vision=False)
    assert res['success'] is True
    assert 'DocuResQ' in res['full_text'] or len(res['full_text']) > 0


def test_api_server_health_and_predict():
    client = api_app.test_client()
    resp = client.get('/health')
    assert resp.status_code == 200
    data = resp.get_json()
    assert data['status'] == 'healthy'

    im = _create_synthetic_test_image()
    buf = io.BytesIO()
    im.save(buf, format='PNG')
    buf.seek(0)
    post_resp = client.post('/predict?include_image=true', data={'file': (buf, 'test.png')})
    assert post_resp.status_code == 200
    pdata = post_resp.get_json()
    assert pdata['success'] is True
    assert 'full_text' in pdata
