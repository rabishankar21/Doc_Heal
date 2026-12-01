"""DocuResQ AI Flask backend. OCR confidence is engine-reported, not calibrated probability."""
import csv, io, json, os, re, shutil, sqlite3, uuid, time
from datetime import datetime, timezone
from contextlib import contextmanager
from pathlib import Path
from statistics import mean
from dotenv import load_dotenv
import cv2, numpy as np, pytesseract
try:
    from skimage.restoration import richardson_lucy
except ImportError:
    richardson_lucy = None
from flask import Flask, jsonify, render_template, request, send_file, url_for
from PIL import Image, ImageFile
from werkzeug.utils import secure_filename
from core.document_ingestion import parse_document, SUPPORTED_EXTENSIONS
from core.vision_extractor import extract_with_vision
from core.verification import build_verification_report, build_final_extraction
try:
    import pymupdf as fitz  # preferred modern import; keeps existing rendering code compatible
except ImportError:
    try:
        import fitz  # compatibility with older PyMuPDF releases
    except ImportError:
        fitz = None

BASE = Path(__file__).resolve().parent
load_dotenv(BASE / '.env')
STORE = Path(os.environ.get('DOCURESQ_STORAGE', BASE / 'storage')).resolve()
ORIGINALS, ENHANCED, SOURCE_FILES, DB = STORE/'originals', STORE/'enhanced', STORE/'source_files', STORE/'docuresq.sqlite3'
for folder in (ORIGINALS, ENHANCED, SOURCE_FILES): folder.mkdir(parents=True, exist_ok=True)
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = int(os.getenv('DOCURESQ_MAX_UPLOAD_MB', '30')) * 1024 * 1024
_tesseract_cmd = os.getenv('TESSERACT_CMD')
if not _tesseract_cmd:
    # Common Windows install path; users can override via TESSERACT_CMD.
    _windows_tesseract = Path(r'C:\Program Files\Tesseract-OCR\tesseract.exe')
    if _windows_tesseract.exists():
        _tesseract_cmd = str(_windows_tesseract)
if _tesseract_cmd:
    pytesseract.pytesseract.tesseract_cmd = _tesseract_cmd
ImageFile.LOAD_TRUNCATED_IMAGES = False
ALLOWED = {'png','jpg','jpeg','webp','tif','tiff','bmp','pdf'}

def now(): return datetime.now(timezone.utc).isoformat()
@contextmanager
def db():
    c=sqlite3.connect(DB); c.row_factory=sqlite3.Row; c.execute('PRAGMA foreign_keys=ON')
    try:
        yield c
        c.commit()
    except Exception:
        c.rollback()
        raise
    finally:
        c.close()
def init_db():
    with db() as c:
        c.executescript('''CREATE TABLE IF NOT EXISTS documents(id TEXT PRIMARY KEY, original_name TEXT NOT NULL, uploaded_at TEXT NOT NULL, page_count INTEGER NOT NULL, status TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS pages(id TEXT PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE, page_number INTEGER NOT NULL, original_path TEXT NOT NULL, enhanced_path TEXT NOT NULL, quality_json TEXT NOT NULL, ocr_json TEXT NOT NULL, created_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS corrections(id INTEGER PRIMARY KEY AUTOINCREMENT, page_id TEXT NOT NULL REFERENCES pages(id) ON DELETE CASCADE, line_id INTEGER NOT NULL, original_text TEXT NOT NULL, corrected_text TEXT NOT NULL, corrected_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS document_content(document_id TEXT PRIMARY KEY REFERENCES documents(id) ON DELETE CASCADE, format TEXT NOT NULL, extracted_text TEXT NOT NULL, content_json TEXT NOT NULL, source_path TEXT NOT NULL, created_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS document_blocks(id TEXT PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE, block_index INTEGER NOT NULL, block_type TEXT NOT NULL, text_content TEXT NOT NULL, location_json TEXT NOT NULL, block_json TEXT NOT NULL);''')
from core.engine import DocHealEngine

doc_engine = DocHealEngine()
ensure_tesseract = doc_engine._ensure_tesseract
quality = doc_engine.measure_quality
_upscale = doc_engine._upscale
heal_ocr_text = doc_engine.heal_ocr_text
preprocess_candidates = doc_engine.preprocess_candidates
restore = doc_engine.restore
run_ocr = doc_engine.run_ocr
_ocr_tiles = doc_engine._ocr_tiles
run_easyocr = doc_engine.run_easyocr
extract_universal_fields = doc_engine.extract_universal_fields
extract_structured_fields = doc_engine.extract_universal_fields
adaptive_ocr = doc_engine.adaptive_ocr

def page_payload(row):
    r=json.loads(row['ocr_json'])
    return {'page_id':row['id'],'page_number':row['page_number'],'original_url':url_for('page_image',pid=row['id'],variant='original'),'enhanced_url':url_for('page_image',pid=row['id'],variant='enhanced'),'quality':json.loads(row['quality_json']),'fields':r['fields'],'final_extraction':r.get('final_extraction',{}),'ocr':{'text':r['text'],'average_confidence':r['average_confidence'],'engine':r['engine'],'selected_source':r['selected_source'],'selected_psm':r.get('selected_psm'),'disagreement':r['disagreement'],'candidate_leaderboard':r.get('candidate_leaderboard',[]),'attempt_count':r.get('attempt_count',0),'deep_scan_used':r.get('deep_scan_used',False),'region_text':r.get('region_text',''),'region_lines':r.get('region_lines',[]),'region_attempt_count':r.get('region_attempt_count',0),'line_attempt_count':r.get('line_attempt_count',0),'line_candidates':r.get('line_candidates',[]),'structured_fields':r.get('structured_fields',{}),'easyocr':r.get('easyocr',{}),'vision_extraction':r.get('vision_extraction',{}),'verification_report':r.get('verification_report',{}),'final_extraction':r.get('final_extraction',{}),'all_text':r.get('all_text',r['text']),'full_text':r.get('full_text',r.get('all_text',r['text'])),'confidence_note':r['confidence_note'],'performance':r.get('performance',{})}}

@app.get('/')
def index(): return render_template('index.html')
@app.get('/api/health')
def health():
    try: ensure_tesseract(); tess=True
    except RuntimeError: tess=False
    return jsonify({'status':'ok','service':'DocuResQ AI','tesseract_available':tess,'pdf_support':fitz is not None,'native_ingestion':True,'adaptive_image_ocr':True,'region_aware_ocr':True,'line_level_ocr':True,'field_extraction':True,'evidence_based_verification':True,'vision_fallback_configured':bool(os.getenv('GEMINI_API_KEY')),'easyocr_enabled':os.getenv('DOCURESQ_ENABLE_EASYOCR', '0').lower() in ('1','true','yes'),'deconvolution_available':richardson_lucy is not None,'quality_metrics':['laplacian_variance','gaussian_laplacian_variance','tenengrad_score','contrast','brightness','noise_estimate']})
@app.post('/api/documents/upload')
def upload():
    f=request.files.get('file')
    if not f or not f.filename: return jsonify(error='Choose a document to upload.'),400
    name=secure_filename(f.filename); ext=name.rsplit('.',1)[-1].lower() if '.' in name else ''
    if ext not in ALLOWED: return jsonify(error='Unsupported format. Use PDF, JPG, PNG, WEBP, TIFF or BMP.'),415
    docid=str(uuid.uuid4()); images=[]
    request_started = time.perf_counter()
    try:
        ensure_tesseract()
        if ext=='pdf':
            if fitz is None: return jsonify(error='PDF support missing. Install PyMuPDF.'),503
            pdf=fitz.open(stream=f.read(),filetype='pdf')
            if pdf.page_count>100: return jsonify(error='PDF exceeds the 100-page limit.'),413
            for page in pdf:
                pix=page.get_pixmap(matrix=fitz.Matrix(2,2),alpha=False)
                images.append(Image.open(io.BytesIO(pix.tobytes('png'))).convert('RGB'))
            pdf.close()
        else:
            im=Image.open(f.stream).convert('RGB')
            if im.width*im.height>40_000_000: return jsonify(error='Image exceeds 40 megapixels.'),413
            images=[im]
        with db() as c: c.execute('INSERT INTO documents VALUES(?,?,?,?,?)',(docid,name,now(),len(images),'PROCESSING'))
        for number,im in enumerate(images,1):
            page_started = time.perf_counter()
            stage_ms = {}
            pid=str(uuid.uuid4()); op=ORIGINALS/f'{pid}.png'; ep=ENHANCED/f'{pid}.png'
            im.save(op, format='PNG', optimize=True)
            stage_started = time.perf_counter()
            q = quality(im)
            candidates, _ = preprocess_candidates(im, include_deconvolution=False)
            stage_ms['preprocessing'] = round((time.perf_counter()-stage_started)*1000, 1)
            enhanced = restore(im)
            enhanced.save(ep, format='PNG', optimize=True)
            stage_started = time.perf_counter()
            result = adaptive_ocr(im, precomputed_variants=(candidates, q))
            stage_ms['local_ocr'] = round((time.perf_counter()-stage_started)*1000, 1)
            # Multimodal vision enhancement: run whenever configured
            vision = {'available': False, 'status': 'not_configured', 'message': 'Set GEMINI_API_KEY to enable Gemini Vision fallback.'}
            vision_started = time.perf_counter()
            if os.getenv('GEMINI_API_KEY', '').strip():
                vision = extract_with_vision(enhanced)
            stage_ms['gemini'] = round((time.perf_counter()-vision_started)*1000, 1)

            # Build unified final extraction using decision engine
            final_ext = build_final_extraction(
                local_fields=result.get('structured_fields', {}),
                vision=vision,
                ocr_lines=result.get('lines', [])
            )
            if not final_ext.get('full_text'):
                final_ext['full_text'] = result.get('full_text') or result.get('text') or ''

            # Compare against the baseline already computed during the quick OCR pass.
            baseline = result.get('baseline_ocr', result)
            disagree = baseline['text'].split() != result['text'].split()
            if disagree:
                for line in result['lines']:
                    line['status'] = 'needs_review'
                    line['reason'] = 'Adaptive OCR and baseline OCR outputs differ on this page.'
            ocr = {'text': result['text'], 'fields': result['lines'], 'words': result['words'],
                   'average_confidence': result['average_confidence'], 'engine': 'Tesseract adaptive ensemble',
                   'selected_source': result['preprocessing'], 'selected_psm': result['psm'],
                   'disagreement': disagree, 'baseline_ocr': baseline,
                   'candidate_leaderboard': result['candidate_leaderboard'],
                   'region_text': result.get('region_text',''), 'region_lines': result.get('region_lines',[]),
                   'region_attempt_count': result.get('region_attempt_count',0), 'line_attempt_count':result.get('line_attempt_count',0), 'line_candidates':result.get('line_candidates',[]), 'structured_fields':result.get('structured_fields',{}), 'easyocr':result.get('easyocr',{}), 'vision_extraction':vision, 'verification_report':build_verification_report(result.get('structured_fields',{}), vision),
                   'final_extraction': final_ext,
                   'all_text':result.get('all_text',result['text']),
                   'full_text': final_ext.get('full_text') or result.get('full_text',result['text']),
                   'attempt_count': result['attempt_count'], 'confidence_note': result['confidence_note'],
                   'performance': {**stage_ms, 'page_total': round((time.perf_counter()-page_started)*1000, 1)}}
            with db() as c: c.execute('INSERT INTO pages VALUES(?,?,?,?,?,?,?,?)',(pid,docid,number,str(op),str(ep),json.dumps(q),json.dumps(ocr),now()))
        with db() as c:
            c.execute("UPDATE documents SET status='PROCESSED' WHERE id=?",(docid,))
            rows=c.execute('SELECT * FROM pages WHERE document_id=? ORDER BY page_number',(docid,)).fetchall()
        return jsonify(document_id=docid,name=name,status='PROCESSED',pages=[page_payload(x) for x in rows],
                       performance={'total_ms': round((time.perf_counter()-request_started)*1000, 1)}),201
    except Exception as e:
        app.logger.exception('Upload processing failed')
        with db() as c: c.execute('DELETE FROM documents WHERE id=?',(docid,))
        return jsonify(error=str(e)),503 if 'Tesseract' in str(e) else 500
@app.get('/api/capabilities')
def capabilities():
    return jsonify({
        'service': 'DocuResQ AI',
        'native_ingestion_formats': ['pdf', 'docx', 'xlsx', 'pptx', 'csv', 'txt', 'md', 'html'],
        'ocr_upload_formats': ['pdf', 'png', 'jpg', 'jpeg', 'webp', 'tif', 'tiff', 'bmp'],
        'native_parsers': {'pdf': 'PyMuPDF', 'docx': 'python-docx', 'xlsx': 'openpyxl', 'pptx': 'python-pptx', 'csv': 'Python csv', 'txt': 'UTF-8', 'md': 'UTF-8', 'html': 'BeautifulSoup (optional fallback available)'},
        'image_quality_analysis': ['Laplacian variance', 'Gaussian-smoothed Laplacian variance', 'Tenengrad gradient energy', 'contrast', 'brightness', 'robust noise estimate'],
        'independent_ocr_engine': 'EasyOCR optional (requirements-advanced.txt)',
        'line_level_ocr': 'Optional CPU-intensive recovery pass; enable with DOCURESQ_ENABLE_LINE_OCR=1',
        'structured_extraction': 'Conservative name/age/gender/test/result key-value suggestions; always needs human review',
        'adaptive_ocr': {'strategy': 'fast-first with conditional recovery', 'quick_pass': ['grayscale', 'CLAHE', 'adaptive threshold'], 'tesseract_psm_modes': [3, 6], 'deep_scan': 'conditional horizontal bands', 'deconvolution': 'opt-in'},
        'multimodal_vision_fallback': 'Google Gemini API; optional and activated when GEMINI_API_KEY is configured',
        'dynamic_extraction': 'Document-agnostic text blocks, key/value pairs, tables and uncertain regions',
        'chat_ready': False,
        'semantic_rag_ready': False,
        'evidence_based_verification': {'automatic_verified_fields': 0, 'policy': 'Local OCR and Gemini candidates remain separate; uncertain model suggestions are never promoted to extracted facts automatically.'},
        'note': 'Local OCR runs first. Gemini independently analyses the original page without receiving OCR hints. Candidate sources remain separate and require human verification.'
    })

@app.post('/api/documents/ingest')
def ingest_document():
    """Ingest native office/text/PDF content into a unified, source-linked representation.

    Scanned PDFs and raster images should use /api/documents/upload, which runs
    the existing OCR + restoration pipeline and creates page previews.
    """
    f = request.files.get('file')
    if not f or not f.filename:
        return jsonify(error='Choose a document to ingest.'), 400
    name = secure_filename(f.filename)
    ext = Path(name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        return jsonify(error=f'Unsupported format: {ext or "unknown"}'), 415
    raw = f.read()
    if not raw:
        return jsonify(error='The uploaded file is empty.'), 400
    if len(raw) > app.config['MAX_CONTENT_LENGTH']:
        return jsonify(error='Upload exceeds configured size limit.'), 413
    if ext in {'.png', '.jpg', '.jpeg', '.webp', '.tif', '.tiff', '.bmp'}:
        return jsonify(error='Image files should use /api/documents/upload for OCR and page preview.'), 400
    docid = str(uuid.uuid4())
    source_path = SOURCE_FILES / f'{docid}{ext}'
    try:
        parsed = parse_document(name, raw)
        source_path.write_bytes(raw)
        blocks = parsed.get('blocks', [])
        with db() as c:
            c.execute('INSERT INTO documents VALUES(?,?,?,?,?)', (docid, name, now(), int(parsed.get('page_count', 1)), 'PROCESSED'))
            c.execute('INSERT INTO document_content VALUES(?,?,?,?,?,?)', (docid, parsed['format'], parsed.get('text', ''), json.dumps(parsed, ensure_ascii=False), str(source_path), now()))
            for index, block in enumerate(blocks, 1):
                c.execute('INSERT INTO document_blocks VALUES(?,?,?,?,?,?,?)', (
                    str(uuid.uuid4()), docid, index, block.get('type', 'text'), block.get('text', ''),
                    json.dumps(block.get('location', {}), ensure_ascii=False), json.dumps(block, ensure_ascii=False)))
        return jsonify({
            'document_id': docid, 'name': name, 'status': 'PROCESSED',
            'format': parsed['format'], 'page_count': parsed.get('page_count', 1),
            'block_count': len(blocks), 'extracted_text': parsed.get('text', ''),
            'blocks': blocks[:100], 'truncated_blocks': max(0, len(blocks) - 100),
            'native_text_available': bool(parsed.get('text')),
            'requires_ocr': bool(parsed.get('requires_ocr', False)),
            'message': 'Document parsed and stored with source locations.'
        }), 201
    except (ValueError, RuntimeError) as e:
        source_path.unlink(missing_ok=True)
        return jsonify(error=str(e)), 422
    except Exception as e:
        source_path.unlink(missing_ok=True)
        app.logger.exception('Universal document ingestion failed')
        return jsonify(error='Document ingestion failed. Check server logs.'), 500

@app.get('/api/documents/<docid>/content')
def document_content(docid):
    with db() as c:
        row = c.execute('SELECT format, extracted_text, content_json, created_at FROM document_content WHERE document_id=?', (docid,)).fetchone()
    if not row:
        return jsonify(error='Native document content not found. This document may have been processed through the OCR page pipeline.'), 404
    payload = json.loads(row['content_json'])
    return jsonify(document_id=docid, format=row['format'], text=row['extracted_text'], page_count=payload.get('page_count'), blocks=payload.get('blocks', []), created_at=row['created_at'])

@app.get('/api/documents/<docid>/search')
def search_document_content(docid):
    query = request.args.get('q', '').strip()
    if not query:
        return jsonify(error='Query parameter q is required.'), 400
    terms = {t.lower() for t in query.split() if len(t) > 1}
    with db() as c:
        exists = c.execute('SELECT 1 FROM documents WHERE id=?', (docid,)).fetchone()
        if not exists:
            return jsonify(error='Document not found.'), 404
        rows = c.execute('SELECT id, block_index, block_type, text_content, location_json FROM document_blocks WHERE document_id=?', (docid,)).fetchall()
    ranked = []
    for row in rows:
        text = row['text_content'] or ''
        words = {t.lower() for t in text.split()}
        score = len(terms & words)
        if score:
            ranked.append({'block_id': row['id'], 'block_index': row['block_index'], 'type': row['block_type'], 'text': text, 'location': json.loads(row['location_json']), 'keyword_score': score})
    ranked.sort(key=lambda x: x['keyword_score'], reverse=True)
    return jsonify(document_id=docid, query=query, results=ranked[:20], retrieval_mode='keyword_baseline', note='This is deterministic keyword retrieval, not an LLM-generated answer or semantic RAG.')

@app.get('/api/documents')
def documents():
    with db() as c: rows=c.execute('SELECT * FROM documents ORDER BY uploaded_at DESC LIMIT 200').fetchall()
    return jsonify([dict(x) for x in rows])
@app.get('/api/documents/<docid>')
def get_document(docid):
    with db() as c:
        d=c.execute('SELECT * FROM documents WHERE id=?',(docid,)).fetchone()
        if not d: return jsonify(error='Document not found.'),404
        pages=c.execute('SELECT * FROM pages WHERE document_id=? ORDER BY page_number',(docid,)).fetchall()
    return jsonify(document=dict(d),pages=[page_payload(x) for x in pages])
@app.get('/api/documents/<docid>/results')
def results(docid): return get_document(docid)
@app.get('/api/pages/<pid>/image/<variant>')
def page_image(pid,variant):
    if variant not in ('original','enhanced'): return jsonify(error='Invalid image variant.'),400
    with db() as c: row=c.execute('SELECT original_path,enhanced_path FROM pages WHERE id=?',(pid,)).fetchone()
    if not row: return jsonify(error='Page not found.'),404
    path=Path(row['original_path'] if variant=='original' else row['enhanced_path'])
    if not path.exists(): return jsonify(error='Image file missing.'),404
    return send_file(path,mimetype='image/png',conditional=True)
@app.put('/api/pages/<pid>/verify')
def verify(pid):
    payload=request.get_json(silent=True) or {}; corrections=payload.get('corrections')
    fields_update=payload.get('fields')
    with db() as c:
        row=c.execute('SELECT ocr_json FROM pages WHERE id=?',(pid,)).fetchone()
        if not row: return jsonify(error='Page not found.'),404
        result=json.loads(row['ocr_json'])
        
        # If updating final_extraction fields directly
        if isinstance(fields_update, list):
            final_ext = result.get('final_extraction') or {}
            final_ext['fields'] = fields_update
            if 'stats' in final_ext:
                final_ext['stats']['total_fields'] = len(fields_update)
                final_ext['stats']['verified_count'] = sum(1 for f in fields_update if f.get('status') == 'Verified')
                final_ext['stats']['extracted_count'] = sum(1 for f in fields_update if f.get('status') == 'Extracted')
                final_ext['stats']['needs_review_count'] = sum(1 for f in fields_update if f.get('status') == 'Needs review')
            result['final_extraction'] = final_ext
            c.execute('UPDATE pages SET ocr_json=? WHERE id=?',(json.dumps(result),pid))
            return jsonify(page_id=pid,final_extraction=final_ext,message='Fields updated successfully.')

        if not isinstance(corrections,list): return jsonify(error='corrections must be a list.'),400
        fields=result['fields']
        for item in corrections:
            try: lineid=int(item['line_id']); corrected=str(item['corrected_text']).strip()
            except (KeyError,TypeError,ValueError): return jsonify(error='Each correction needs line_id and corrected_text.'),400
            field=next((x for x in fields if x['id']==lineid),None)
            if field is None: return jsonify(error=f'Line {lineid} not found.'),404
            c.execute('INSERT INTO corrections(page_id,line_id,original_text,corrected_text,corrected_at) VALUES(?,?,?,?,?)',(pid,lineid,field['value'],corrected,now()))
            field['value']=corrected; field['status']='verified'; field['verified']=True
        result['text']='\n'.join(x['value'] for x in fields)
        c.execute('UPDATE pages SET ocr_json=? WHERE id=?',(json.dumps(result),pid))
    return jsonify(page_id=pid,fields=fields,message='Corrections saved.')

@app.post('/api/pages/<pid>/fields/update')
def update_page_fields(pid):
    payload = request.get_json(silent=True) or {}
    updated_fields = payload.get('fields')
    if not isinstance(updated_fields, list):
        return jsonify(error='fields must be a list.'), 400
    with db() as c:
        row = c.execute('SELECT ocr_json FROM pages WHERE id=?', (pid,)).fetchone()
        if not row:
            return jsonify(error='Page not found.'), 404
        result = json.loads(row['ocr_json'])
        final_ext = result.get('final_extraction') or {}
        final_ext['fields'] = updated_fields
        if 'stats' in final_ext:
            final_ext['stats']['total_fields'] = len(updated_fields)
            final_ext['stats']['verified_count'] = sum(1 for f in updated_fields if f.get('status') == 'Verified')
            final_ext['stats']['extracted_count'] = sum(1 for f in updated_fields if f.get('status') == 'Extracted')
            final_ext['stats']['needs_review_count'] = sum(1 for f in updated_fields if f.get('status') == 'Needs review')
        result['final_extraction'] = final_ext
        c.execute('UPDATE pages SET ocr_json=? WHERE id=?', (json.dumps(result), pid))
    return jsonify(page_id=pid, final_extraction=final_ext, message='Fields updated successfully.')

@app.get('/api/pages/<pid>/export')
def export(pid):
    fmt=request.args.get('format','txt').lower()
    with db() as c: row=c.execute('SELECT d.original_name,p.page_number,p.ocr_json FROM pages p JOIN documents d ON d.id=p.document_id WHERE p.id=?',(pid,)).fetchone()
    if not row: return jsonify(error='Page not found.'),404
    r=json.loads(row['ocr_json']); base=Path(row['original_name']).stem+f"_page_{row['page_number']}"
    final_ext = r.get('final_extraction') or {}
    if fmt=='json':
        export_data = {
            'document': row['original_name'],
            'page': row['page_number'],
            'final_extraction': final_ext,
            'confidence_note': r.get('confidence_note', ''),
            'quality_note': 'Extracted with DocuResQ AI'
        }
        data=json.dumps(export_data,ensure_ascii=False,indent=2).encode(); mime='application/json'; ext='json'
    elif fmt=='csv':
        out=io.StringIO(); w=csv.writer(out)
        fields = final_ext.get('fields') or []
        if fields:
            w.writerow(['Field Name','Value','Status','Confidence','Source','Category'])
            for f in fields:
                w.writerow([f.get('field',''), f.get('value',''), f.get('status',''), f.get('confidence',''), f.get('source',''), f.get('category','General')])
            tables = final_ext.get('tables') or []
            for t_idx, table in enumerate(tables, 1):
                w.writerow([])
                w.writerow([f"Table {t_idx}: {table.get('title', 'Extracted Table')}"])
                if table.get('headers'):
                    w.writerow(table['headers'])
                for row_data in table.get('rows', []):
                    w.writerow(row_data)
        else:
            w.writerow(['Line','Extracted text','Engine confidence','Status'])
            for x in r.get('fields', []): w.writerow([x['label'],x['value'],x['confidence'],x['status']])
        data=out.getvalue().encode('utf-8-sig'); mime='text/csv'; ext='csv'
    elif fmt=='txt':
        txt_content = final_ext.get('full_text') or r.get('full_text') or r.get('text') or ''
        data=txt_content.encode('utf-8'); mime='text/plain'; ext='txt'
    else: return jsonify(error='Supported formats: txt, csv, json.'),400
    return send_file(io.BytesIO(data),mimetype=mime,as_attachment=True,download_name=base+'.'+ext)
@app.delete('/api/documents/<docid>')
def delete_document(docid):
    with db() as c:
        rows=c.execute('SELECT original_path,enhanced_path FROM pages WHERE document_id=?',(docid,)).fetchall()
        source=c.execute('SELECT source_path FROM document_content WHERE document_id=?',(docid,)).fetchone()
        cur=c.execute('DELETE FROM documents WHERE id=?',(docid,))
        if not cur.rowcount: return jsonify(error='Document not found.'),404
    for row in rows:
        for key in ('original_path','enhanced_path'): Path(row[key]).unlink(missing_ok=True)
    if source: Path(source['source_path']).unlink(missing_ok=True)
    return jsonify(message='Document deleted.')
@app.errorhandler(413)
def too_large(_): return jsonify(error='Upload exceeds configured size limit.'),413
@app.errorhandler(404)
def api_404(_):
    if request.path.startswith('/api/'): return jsonify(error='API endpoint not found.'),404
    return 'Not found',404

init_db()
if __name__=='__main__': app.run(host='127.0.0.1',port=int(os.getenv('PORT','5000')),debug=os.getenv('FLASK_DEBUG','1')=='1')
