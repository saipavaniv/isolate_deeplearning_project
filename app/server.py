"""Isolate web server.  Run:  python -m uvicorn app.server:app --host 127.0.0.1 --port 8000
Security settings: see app/security.py and .env.example."""
import os, io, sys, json, time, uuid, shutil, zipfile, threading, subprocess, traceback
from concurrent.futures import ThreadPoolExecutor
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Body, Request, Depends
from fastapi.responses import FileResponse, StreamingResponse, PlainTextResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from . import engine as E
from . import security as SEC
from . import metrics as M
import registry as REG                               # ml/registry.py (engine put ml/ on the path)

app = FastAPI(title='Isolate', docs_url=None, redoc_url=None, openapi_url=None)   # no public API explorer
app.add_middleware(SEC.SecurityMiddleware)

@app.middleware('http')
async def _count_requests(request: Request, call_next):
    t = time.time()
    try: resp = await call_next(request)
    except Exception:
        M.inc('isolate_http_requests_total', dict(status='5xx')); traceback.print_exc()
        return JSONResponse({'detail': 'Internal error. It has been logged.'}, 500)
    if request.url.path.startswith('/api/') and not request.url.path.startswith('/api/jobs/'):
        M.inc('isolate_http_requests_total', dict(status=f'{resp.status_code // 100}xx'))
        M.observe('isolate_http_request_seconds', time.time() - t)
    return resp
if SEC.CORS_ORIGINS:                                   # front end hosted elsewhere (GitHub Pages); added after SecurityMiddleware so error replies carry CORS headers too
    from fastapi.middleware.cors import CORSMiddleware
    app.add_middleware(CORSMiddleware, allow_origins=SEC.CORS_ORIGINS, allow_methods=['GET', 'POST', 'DELETE', 'OPTIONS'],
                       allow_headers=['Content-Type', 'X-Admin-Token'], allow_credentials=False, max_age=600)
if os.environ.get('ISOLATE_ALLOWED_HOSTS'):
    from starlette.middleware.trustedhost import TrustedHostMiddleware
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=[h.strip() for h in os.environ['ISOLATE_ALLOWED_HOSTS'].split(',')])

BUILD = '2026-11-25.5'                      # must match BUILD in static/app.js
STATIC = os.path.join(os.path.dirname(__file__), 'static')
pool = ThreadPoolExecutor(max_workers=1)          # one analysis at a time: CPU-bound models
JOBS, JLOCK = {}, threading.Lock()

def _job_report(jid):
    def report(stage, frac, text, extra=None):
        j = JOBS[jid]; j.update(stage=stage, progress=round(frac, 3), text=text)
        if extra: j.setdefault('events', []).append(extra)
    return report

def _run(jid, iid, mode, opts):
    t = time.time()
    try:
        res = JOBS[jid]['result'] = E.analyze(iid, mode, opts, _job_report(jid))
        JOBS[jid].update(status='done', progress=1.0, text='Done')
        M.inc('isolate_analyses_total', dict(kind=res.get('kind', '?')))
        M.observe('isolate_analysis_seconds', time.time() - t, dict(kind=res.get('kind', '?')))
        if (res.get('notice') or {}).get('type') == 'learned': M.inc('isolate_plate_type_recalled_total')
    except Exception as e:
        M.inc('isolate_analysis_errors_total')
        traceback.print_exc()
        local = SEC.is_local(JOBS[jid].get('ip', ''))
        JOBS[jid].update(status='error', error=f'{e.__class__.__name__}: {e}' if local else 'The analysis failed on the server. Try another photo.')

def _opts(dilution, volume, plate_mm, force):
    def f(x, lo, hi):
        try:
            v = float(x) if x not in (None, '') else None
            return v if v is None or lo <= v <= hi else None
        except ValueError: return None
    return dict(dilution=f(dilution, 1e-15, 1), volume=f(volume, 1e-4, 10), plate_mm=f(plate_mm, 30, 200), force=force)

def _gc_jobs():
    cut = time.time() - 3600
    with JLOCK:
        for k in [k for k, j in JOBS.items() if j['status'] != 'running' and j['started'] < cut]: JOBS.pop(k, None)

def _start(iid, mode, opts, ip):
    _gc_jobs()
    with JLOCK:
        live = [j for j in JOBS.values() if j['status'] == 'running']
        if len(live) >= SEC.MAX_QUEUED_TOTAL: raise HTTPException(503, 'The server is busy. Try again in a minute.')
        if sum(j.get('ip') == ip for j in live) >= SEC.MAX_QUEUED_PER_IP:
            SEC.audit('queue_flood', ip); raise HTTPException(429, 'You already have many photos waiting. Let them finish first.')
        jid = uuid.uuid4().hex
        JOBS[jid] = dict(id=jid, item=iid, ip=ip, status='running', stage='queued', progress=0.0,
                         text='Waiting for the previous photo', events=[], started=time.time())
    pool.submit(_run, jid, iid, mode, opts)
    return dict(job=jid, item=iid)

def _check(iid):
    SEC.valid_id(iid)
    try: return E.item_dir(iid)
    except KeyError: raise HTTPException(404, 'Unknown photo')

# ------------------------------------------------------------------ analysis
@app.post('/api/analyze')
async def analyze(request: Request, file: UploadFile = File(...), mode: str = Form('auto'), dilution: str = Form(''),
                  volume: str = Form(''), plate_mm: str = Form('')):
    ip = SEC.client_ip(request); SEC.rate_check(ip, 'upload')
    if mode not in ('auto', 'colony', 'kb'): raise HTTPException(400, 'mode must be auto, colony or kb')
    data = await SEC.read_upload(file, ip)
    try: iid = E.new_item(data, SEC.safe_filename(file.filename))
    except Exception: raise HTTPException(415, 'This image could not be read. Export it as JPG or PNG and try again.')
    return _start(iid, mode, _opts(dilution, volume, plate_mm, False), ip)

@app.post('/api/reanalyze/{iid}')
def reanalyze(request: Request, iid: str, mode: str = Form(...), dilution: str = Form(''), volume: str = Form(''), plate_mm: str = Form('')):
    ip = SEC.client_ip(request); SEC.rate_check(ip, 'upload')
    if mode not in ('colony', 'kb'): raise HTTPException(400, 'mode must be colony or kb')
    _check(iid); return _start(iid, mode, _opts(dilution, volume, plate_mm, True), ip)

@app.post('/api/items/{iid}/plate_type')
def plate_type(request: Request, iid: str, body: dict = Body(...)):
    """'Wrong plate type?' correction: remember the user's answer, then re-read the photo as that type."""
    ip = SEC.client_ip(request); SEC.rate_check(ip, 'upload')
    kind = body.get('kind')
    if kind not in ('colony', 'kb'): raise HTTPException(422, 'kind must be colony or kb')
    _check(iid); rec = E.plate_type_feedback(iid, kind)
    M.inc('isolate_plate_type_corrections_total', {'from': rec.get('model_said') or '?', 'to': kind})
    opts = _opts(body.get('dilution'), body.get('volume'), body.get('plate_mm'), True); opts['corrected'] = True
    return _start(iid, kind, opts, ip)

@app.get('/api/jobs/{jid}')
def job(jid: str):
    if not (isinstance(jid, str) and jid.isalnum() and len(jid) <= 40): raise HTTPException(404, 'Unknown job')
    j = JOBS.get(jid)
    if not j: raise HTTPException(404, 'Unknown job')
    return {k: v for k, v in j.items() if k != 'ip'}

@app.get('/api/items/{iid}/image')
def image(iid: str): return FileResponse(os.path.join(_check(iid), 'image.jpg'), media_type='image/jpeg')

@app.get('/api/items/{iid}/thumb')
def thumb(iid: str): return FileResponse(os.path.join(_check(iid), 'thumb.jpg'), media_type='image/jpeg')

@app.get('/api/items/{iid}')
def item(iid: str):
    d = _check(iid); out = {}
    for k in ('meta', 'prediction', 'verified', 'recount'):
        p = os.path.join(d, f'{k}.json')
        if os.path.exists(p): out[k] = E._json(p)
    return out

def _analysed(iid, kind=None):
    p = E._json(os.path.join(_check(iid), 'prediction.json'))
    if not p or not p.get('result'): raise HTTPException(409, 'This photo has no analysis result yet.')
    if kind and p['kind'] != kind: raise HTTPException(409, f'This action needs a {"colony" if kind == "colony" else "zone"} result.')
    return p

@app.post('/api/items/{iid}/reason')
def reason(iid: str, body: dict = Body(...)):
    _analysed(iid, 'kb'); abx, species, ov, std = SEC.clean_reason_body(body)
    return E.reason(iid, abx, species, ov, std)

@app.post('/api/items/{iid}/recount')
def recount(iid: str, body: dict = Body(...)):
    _analysed(iid, 'colony')
    return E.recount(iid, SEC.clean_boxes(body.get('added') or []), SEC.clean_boxes(body.get('removed') or []))

@app.post('/api/items/{iid}/verify')
def verify(iid: str, body: dict = Body(...)):
    _analysed(iid)
    if len(json.dumps(body)) > SEC.MAX_JSON_KB * 1024: raise HTTPException(413, 'Request body too large.')
    out = E.verify(iid, body); c = out.get('comparison') or {}
    if 'error_pct' in c:
        M.inc('isolate_verified_total', dict(kind='colony'))
        M.summary('isolate_colony_verify_abs_error_pct', float(c['error_pct']))
    elif 'mean_adjustment_mm' in c:
        M.inc('isolate_verified_total', dict(kind='zones'))
        M.summary('isolate_zone_adjust_mm', float(c['mean_adjustment_mm']))
    return out

@app.get('/api/meta')
def meta():
    A = E.ABX or {}
    return dict(antibiotics=[dict(code=c, name=v['name'], cls=v['cls'], aliases=v['aliases']) for c, v in A.get('catalogue', {}).items()],
                organisms=A.get('organisms', []),
                standards={k: dict(label=v['label'], source=v['source'], groups=sorted(v['groups'])) for k, v in A.get('standards', {}).items()},
                accuracy=E.accuracy(), pool=E.pool_stats(), calibration=E.CAL,
                models=dict(colony=os.path.exists(E.COLONY_W), zones=os.path.exists(E.SEG_W), reasoning=E.MECH is not None),
                admin=dict(token_required=bool(SEC.ADMIN_TOKEN)), build=BUILD,
                training_available=_base_data_present(), model_versions=REG.summary())

# ------------------------------------------------------------------ training data (admin)
@app.get('/api/data')
def data(request: Request, _=Depends(SEC.require_admin)):
    return dict(items=E.library(limit=2000), pool=E.pool_stats(), training=_train_status())

@app.delete('/api/items/{iid}')
def remove(request: Request, iid: str, ip=Depends(SEC.require_admin)):
    d = _check(iid); dst = f'{E.DATA}/removed'; os.makedirs(dst, exist_ok=True)
    shutil.move(d, os.path.join(dst, iid))          # moved, not destroyed: recoverable from data/removed
    SEC.audit('item_removed', ip, item=iid); return dict(removed=iid)

@app.get('/api/data/export')
def export(request: Request, ip=Depends(SEC.require_admin)):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
        n = 0
        for it in E.library(limit=100000):
            if not it['verified']: continue
            d = E.item_dir(it['id'])
            for f in ('image.jpg', 'meta.json', 'prediction.json', 'verified.json'):
                if os.path.exists(f'{d}/{f}'): z.write(f'{d}/{f}', f"{it['kind']}/{it['id']}/{f}")
            n += 1
        z.writestr('README.txt', f'Isolate verified plates: {n}\nEach folder: image.jpg (photo), prediction.json (model output), '
                                 'verified.json (your corrections = ground truth).\n')
    SEC.audit('dataset_exported', ip); buf.seek(0)
    return StreamingResponse(buf, media_type='application/zip',
                             headers={'Content-Disposition': f'attachment; filename="isolate_verified_{time.strftime("%Y%m%d")}.zip"'})

TRAIN = dict(proc=None, kind=None, log=None, started=None)
def _train_status():
    p = TRAIN['proc']; running = bool(p and p.poll() is None)
    tail = ''
    if TRAIN['log'] and os.path.exists(TRAIN['log']):
        with open(TRAIN['log'], 'rb') as f:
            f.seek(0, 2); f.seek(max(0, f.tell() - 3000)); tail = f.read().decode('utf-8', 'replace')
    return dict(running=running, kind=TRAIN['kind'], started=TRAIN['started'],
                exit_code=(None if running or not p else p.returncode), log_tail=tail[-1500:])

@app.post('/api/train')
def train(request: Request, body: dict = Body(...), ip=Depends(SEC.require_admin)):
    kind = body.get('kind')
    if kind not in ('colony', 'zones'): raise HTTPException(422, 'kind must be colony or zones')
    if not _base_data_present():
        raise HTTPException(409, 'Fine-tuning needs the original training dataset, which is not on this server. '
                                 'On your laptop run: python ml/pull_collected.py <server-url> <admin-key>, then fine-tune there and push.')
    if TRAIN['proc'] and TRAIN['proc'].poll() is None: raise HTTPException(409, 'A training run is already in progress.')
    need = E.pool_stats()['verified_by_kind'].get('colony' if kind == 'colony' else 'kb', 0)
    if need < 5: raise HTTPException(409, f'Verify at least 5 {"colony" if kind == "colony" else "antibiotic"} plates first (you have {need}).')
    os.makedirs(f'{E.DATA}/train_logs', exist_ok=True)
    log = f'{E.DATA}/train_logs/{time.strftime("%Y%m%d-%H%M%S")}_{kind}.log'
    arg = '1.0' if kind == 'colony' else '12'                     # fixed arguments only: nothing user-typed reaches the shell
    TRAIN.update(proc=subprocess.Popen([sys.executable, '-u', os.path.join(E.ROOT, 'ml', 'finetune_collected.py'), kind, arg],
                                       cwd=E.ROOT, stdout=open(log, 'w'), stderr=subprocess.STDOUT),
                 kind=kind, log=log, started=time.time())
    SEC.audit('training_started', ip, kind=kind)
    return _train_status()

@app.get('/api/train')
def train_status(request: Request, _=Depends(SEC.require_admin)): return _train_status()

def _base_data_present():
    return os.path.exists(f'{E.ROOT}/data/colony/splits.csv') and os.path.exists(f'{E.ROOT}/data/kb/gt_geometry.json')

# ------------------------------------------------------------------ health, readiness, metrics (for Kubernetes + Prometheus)
STATE = dict(ready=False, warmup_error=None, warmup_seconds=None)

def _warmup():
    """load both models and run one real analysis so the first user does not wait for model loading"""
    t = time.time()
    try:
        import cv2
        img = cv2.imread(os.path.join(STATIC, 'samples', 'sample_zones.jpg'))
        if img is None: raise RuntimeError('static/samples/sample_zones.jpg is missing')
        with E._lock:
            E.classify(img)
            E.C.count(img[:800, :800], E.COLONY_W, conf=E.CONF, max_passes=1, min_passes=1)
        REG.summary()
        for k, v in (REG.summary() or {}).items():
            if v and 'version' in v: M.info('isolate_model_info', dict(model=k, version=v['version'], sha256=v['sha256']))
        STATE.update(ready=True, warmup_seconds=round(time.time() - t, 1))
        print(f'[isolate] models loaded and warmed up in {STATE["warmup_seconds"]} s', flush=True)
    except Exception as e:
        traceback.print_exc(); STATE['warmup_error'] = f'{e.__class__.__name__}: {e}'

@app.on_event('startup')
def _startup():
    missing = [p for p in (E.COLONY_W, E.SEG_W) if not os.path.exists(p)]
    if missing: STATE['warmup_error'] = f'model file missing: {missing}'; print('[isolate] ' + STATE['warmup_error'], flush=True); return
    threading.Thread(target=_warmup, daemon=True).start()

@app.get('/healthz')
def healthz():                         # liveness: the process answers
    return {'status': 'ok'}

@app.get('/readyz')
def readyz():                          # readiness: models loaded and a test analysis succeeded
    body = dict(ready=STATE['ready'], warmup_seconds=STATE['warmup_seconds'], error=STATE['warmup_error'], build=BUILD)
    return JSONResponse(body, 200 if STATE['ready'] else 503)

@app.get('/metrics')
def metrics(request: Request):
    if not (SEC.is_internal(request) or SEC.has_admin_token(request)): raise HTTPException(404, 'Not Found')
    with JLOCK: running = sum(j['status'] == 'running' for j in JOBS.values())
    pool = E.pool_stats()
    return PlainTextResponse(M.render({'isolate_queue_jobs': running, 'isolate_ready': int(STATE['ready']),
                                       'isolate_photos_stored': pool['collected'], 'isolate_photos_verified': pool['verified']}),
                             media_type='text/plain; version=0.0.4')

# ------------------------------------------------------------------ pages
@app.get('/')
def index(): return FileResponse(os.path.join(STATIC, 'index.html'))

app.mount('/static', StaticFiles(directory=STATIC), name='static')
