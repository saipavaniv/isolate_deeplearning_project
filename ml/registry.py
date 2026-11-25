"""Model registry + experiment tracking (MLOps).

runs/registry.json records, for each model (colony, zones):
  version  - increasing integer, bumped on every promotion
  sha256   - fingerprint of the weights file, so the running app can prove which model it serves
  metrics  - the evaluation numbers that justified the promotion
  history  - every earlier version, newest last (rollback = copy the backup named there)

runs/experiments.jsonl gets one line per training run (promoted or not).
If MLflow is installed (pip install mlflow) runs are ALSO logged there:
  set MLFLOW_TRACKING_URI, or it defaults to ./mlruns  ->  view with:  mlflow ui
"""
import os, json, time, hashlib

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
REG = f'{ROOT}/runs/registry.json'
EXP = f'{ROOT}/runs/experiments.jsonl'
WEIGHTS = dict(colony=f'{ROOT}/runs/colony_det/weights/best.pt', zones=f'{ROOT}/runs/kb_seg/best.pt')

def sha256(path, _cache={}):
    st = os.stat(path); key = (path, st.st_mtime, st.st_size)
    if key not in _cache:
        h = hashlib.sha256()
        with open(path, 'rb') as f:
            for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
        _cache[key] = h.hexdigest()
    return _cache[key]

def _load():
    try: return json.load(open(REG))
    except Exception: return {}

def _save(reg):
    tmp = REG + '.tmp'; json.dump(reg, open(tmp, 'w'), indent=2); os.replace(tmp, REG)

def _initial_metrics(kind):
    try:
        if kind == 'colony': return json.load(open(f'{ROOT}/runs/colony_eval/metrics.json')).get('test', {})
        return json.load(open(f'{ROOT}/runs/kb_eval/metrics.json')).get('test', {})
    except Exception: return {}

def current(kind):
    """registry entry for the weights file that is on disk right now (registers it as v1 if unknown)."""
    path = WEIGHTS[kind]
    if not os.path.exists(path): return None
    reg = _load(); e = reg.get(kind); h = sha256(path)
    if e and e.get('sha256') == h: return e
    if e:   # weights replaced outside the registry (manual copy): record it instead of lying
        e = register(kind, metrics={}, note='weights changed outside finetune_collected.py', reg=reg)
    else:
        e = register(kind, metrics=_initial_metrics(kind), note='initial model (original training run)', reg=reg)
    return e

def register(kind, metrics, note='', backup=None, reg=None):
    reg = reg if reg is not None else _load()
    old = reg.get(kind)
    hist = (old or {}).get('history', [])
    if old: hist.append({k: v for k, v in old.items() if k != 'history'})
    e = dict(version=(old or {}).get('version', 0) + 1, sha256=sha256(WEIGHTS[kind]), registered=time.strftime('%Y-%m-%d %H:%M:%S'),
             metrics=metrics, note=note, previous_backup=backup, history=hist[-20:])
    reg[kind] = e; _save(reg)
    return e

def summary():
    out = {}
    for k in WEIGHTS:
        try:
            e = current(k)
            out[k] = dict(version=e['version'], sha256=e['sha256'][:12], registered=e['registered']) if e else None
        except Exception as ex:
            out[k] = dict(error=str(ex))
    return out

def log_run(kind, params, metrics, promoted, note=''):
    rec = dict(t=time.strftime('%Y-%m-%d %H:%M:%S'), kind=kind, params=params, metrics=metrics, promoted=promoted, note=note)
    with open(EXP, 'a') as f: f.write(json.dumps(rec) + '\n')
    try:
        import mlflow
        mlflow.set_tracking_uri(os.environ.get('MLFLOW_TRACKING_URI', f'file:{ROOT}/mlruns'))
        mlflow.set_experiment(f'isolate-{kind}')
        with mlflow.start_run(run_name=f'finetune-{kind}'):
            mlflow.log_params(params)
            mlflow.log_metrics({k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))})
            mlflow.set_tag('promoted', str(promoted)); mlflow.set_tag('note', note)
            if promoted: mlflow.log_artifact(WEIGHTS[kind])
    except ImportError:
        pass
    except Exception as e:
        print(f'[mlflow] not logged: {e}')
