"""Isolate web server.  Run:  python -m uvicorn app.server:app --host 127.0.0.1 --port 8000
Security settings: see app/security.py and .env.example."""
import os, io, sys, json, time, uuid, shutil, zipfile, threading, subprocess, traceback
from concurrent.futures import ThreadPoolExecutor
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Body, Request, Depends
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from . import engine as E
from . import security as SEC

app = FastAPI(title='Isolate', docs_url=None, redoc_url=None, openapi_url=None)   # no public API explorer
app.add_middleware(SEC.SecurityMiddleware)
if os.environ.get('ISOLATE_ALLOWED_HOSTS'):
    from starlette.middleware.trustedhost import TrustedHostMiddleware
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=[h.strip() for h in os.environ['ISOLATE_ALLOWED_HOSTS'].split(',')])

BUILD = '2026-11-25.4'                      # must match BUILD in static/app.js
STATIC = os.path.join(os.path.dirname(__file__), 'static')
pool = ThreadPoolExecutor(max_workers=1)          # one analysis at a time: CPU-bound models
JOBS, JLOCK = {}, threading.Lock()

def _job_report(jid):
    def report(stage, frac, text, extra=None):
        j = JOBS[jid]; j.update(stage=stage, progress=round(frac, 3), text=text)
        if extra: j.setdefault('events', []).append(extra)
    return report

def _run(jid, iid, mode, opts):
    try:
        JOBS[jid]['result'] = E.analyze(iid, mode, opts, _job_report(jid))
        JOBS[jid].update(status='done', progress=1.0, text='Done')
    except Exception as e:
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
    _check(iid); E.plate_type_feedback(iid, kind)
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
    return E.verify(iid, body)

@app.get('/api/meta')
def meta():
    A = E.ABX or {}
    return dict(antibiotics=[dict(code=c, name=v['name'], cls=v['cls'], aliases=v['aliases']) for c, v in A.get('catalogue', {}).items()],
                organisms=A.get('organisms', []),
                standards={k: dict(label=v['label'], source=v['source'], groups=sorted(v['groups'])) for k, v in A.get('standards', {}).items()},
                accuracy=E.accuracy(), pool=E.pool_stats(), calibration=E.CAL,
                models=dict(colony=os.path.exists(E.COLONY_W), zones=os.path.exists(E.SEG_W), reasoning=E.MECH is not None),
                admin=dict(token_required=bool(SEC.ADMIN_TOKEN)), build=BUILD)

# ------------------------------------------------------------------ training data (admin)
@app.get('/api/data')
def data(request: Request, _=Depends(SEC.require_admin)):
    return dict(items=E.library(limit=2000), pool=E.pool_stats(), training=_train_status())

@app.delete('/api/items/{iid}')
def remove(request: Request, iid: str, ip=Depends(SEC.require_admin)):
    d = _check(iid); dst = f'{E.ROOT}/data/removed'; os.makedirs(dst, exist_ok=True)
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
    if TRAIN['proc'] and TRAIN['proc'].poll() is None: raise HTTPException(409, 'A training run is already in progress.')
    need = E.pool_stats()['verified_by_kind'].get('colony' if kind == 'colony' else 'kb', 0)
    if need < 5: raise HTTPException(409, f'Verify at least 5 {"colony" if kind == "colony" else "antibiotic"} plates first (you have {need}).')
    os.makedirs(f'{E.ROOT}/data/train_logs', exist_ok=True)
    log = f'{E.ROOT}/data/train_logs/{time.strftime("%Y%m%d-%H%M%S")}_{kind}.log'
    arg = '1.0' if kind == 'colony' else '12'                     # fixed arguments only: nothing user-typed reaches the shell
    TRAIN.update(proc=subprocess.Popen([sys.executable, '-u', os.path.join(E.ROOT, 'ml', 'finetune_collected.py'), kind, arg],
                                       cwd=E.ROOT, stdout=open(log, 'w'), stderr=subprocess.STDOUT),
                 kind=kind, log=log, started=time.time())
    SEC.audit('training_started', ip, kind=kind)
    return _train_status()

@app.get('/api/train')
def train_status(request: Request, _=Depends(SEC.require_admin)): return _train_status()

# ------------------------------------------------------------------ pages
@app.get('/')
def index(): return FileResponse(os.path.join(STATIC, 'index.html'))

app.mount('/static', StaticFiles(directory=STATIC), name='static')
