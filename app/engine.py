"""Isolate engine: wraps the trained models for the web app.
Everything the app shows is computed here; the browser only draws it."""
import os, sys, io, json, time, uuid, math, threading, glob, shutil
import cv2, numpy as np
from PIL import Image, ImageOps

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(ROOT, 'ml'))
import colony_count as C
import kb_measure as K
import kb_reasoning as KR

COLONY_W = f'{ROOT}/runs/colony_det/weights/best.pt'
SEG_W = f'{ROOT}/runs/kb_seg/best.pt'
RD = f'{ROOT}/runs/reasoning'
DATA = os.environ.get('ISOLATE_DATA_DIR') or f'{ROOT}/data'   # photos, confirmations, logs (a volume in Docker / Kubernetes)
STORE = f'{DATA}/collected'
MAX_SIDE = 4000
_lock = threading.Lock()          # models run one image at a time (CPU)

def _json(path, default=None):
    try: return json.load(open(path))
    except Exception: return default

CONF = (_json(f'{ROOT}/runs/colony_det/count_config.json', {}) or {}).get('conf', 0.25)
CAL = _json(f'{ROOT}/runs/kb_eval/calibration.json', dict(a=1.0, b=0.0))
BPS = _json(f'{RD}/breakpoints.json', {})
ERR = _json(f'{RD}/error_model.json')
MECH = _json(f'{RD}/mechanism_model.json')
ABX = _json(f'{RD}/antibiotics.json', {})

# ------------------------------------------------------------------ storage
def new_item(img_bytes, filename):
    iid = time.strftime('%Y%m%d-%H%M%S-') + uuid.uuid4().hex[:12]   # unguessable
    d = f'{STORE}/{iid}'; os.makedirs(d, exist_ok=True)
    src = Image.open(io.BytesIO(img_bytes))
    orient = src.getexif().get(0x0112, 1)
    im = ImageOps.exif_transpose(src).convert('RGB')        # phone photos carry their rotation in EXIF
    w, h = im.size
    if max(w, h) > MAX_SIDE:
        f = MAX_SIDE / max(w, h); im = im.resize((round(w * f), round(h * f)), Image.LANCZOS)
        im.save(f'{d}/image.jpg', quality=95)
    elif src.format in ('JPEG', 'PNG') and orient == 1:
        open(f'{d}/image.jpg', 'wb').write(img_bytes)       # keep the original pixels: no re-compression
    else:
        im.save(f'{d}/image.jpg', quality=97)
    t = im.copy(); t.thumbnail((360, 360)); t.save(f'{d}/thumb.jpg', quality=85)
    json.dump(dict(id=iid, filename=filename, created=time.time(), size=list(im.size)), open(f'{d}/meta.json', 'w'))
    return iid

def load_img(iid): return cv2.imread(f'{STORE}/{iid}/image.jpg')
def item_dir(iid):
    import re
    if not re.fullmatch(r'[0-9A-Za-z-]{6,40}', iid or ''): raise KeyError(iid)
    d = f'{STORE}/{iid}'
    if not os.path.isdir(d): raise KeyError(iid)
    return d

# ------------------------------------------------------------------ checks
def quality(img):
    h, w = img.shape[:2]
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    f = 1024 / max(h, w); gs = cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    sharp = float(cv2.Laplacian(gs, cv2.CV_64F).var())
    hsv = cv2.cvtColor(cv2.resize(img, None, fx=f, fy=f), cv2.COLOR_BGR2HSV)
    glare = float(((hsv[..., 2] > 250) & (hsv[..., 1] < 25)).mean())
    bright = float(gs.mean())
    issues = []
    if min(h, w) < 600: issues.append(dict(level='warn', text=f'Low resolution ({w}x{h}). Small colonies may be missed; use the original photo.'))
    if sharp < 25: issues.append(dict(level='warn', text='The photo looks blurry. Hold the camera steady and retake for best accuracy.'))
    if glare > 0.04: issues.append(dict(level='warn', text='Strong reflections on the lid. Tilt the light or remove the lid if your protocol allows.'))
    if bright < 35: issues.append(dict(level='warn', text='The photo is very dark. Add light from the side or below.'))
    return dict(width=w, height=h, sharpness=round(sharp, 1), glare=round(glare, 4), brightness=round(bright, 1), issues=issues)

def classify(img):
    """What is in this photo? Three independent cues (validated on 40 photos, 0 errors):
      - disks: identical round objects 3-10 % of the plate, WITH printed letters or clear zones -> antibiotic plate
      - rim: a strong continuous circular rim filling much of the frame -> a Petri dish
      - otherwise: not a dish (faces, hands, desks, screenshots)"""
    prob = K.seg_predict(img, SEG_W)
    is_kb, info = K.looks_like_disk_plate(prob, img)
    rim, area = C.dish_evidence(img)
    dish = is_kb or (rim >= 0.55 and area >= 0.25) or (rim >= 0.8 and area >= 0.12) or (rim >= 0.35 and area >= 0.7)  # close-up: dish fills the frame, rim partly cropped
    kind = 'kb' if is_kb else ('colony' if dish else 'none')
    out = dict(kind=kind, disk_check=info, rim=round(rim, 2), rim_area=round(area, 2), plate_found=bool(dish))
    out['features'] = _type_features(out)
    learned = _recall_type(out['features'])
    if learned and learned['kind'] != kind:
        out.update(model_kind=kind, kind=learned['kind'], plate_found=True, learned=learned)
    return out

# ------------------------------------------------------------------ plate-type memory (learns from "wrong plate type" corrections)
TYPE_MEM = f'{DATA}/plate_type_memory.jsonl'
def _type_features(cl):
    i = cl.get('disk_check') or {}
    g = lambda k, d=0.0: float(i.get(k) if i.get(k) is not None else d)
    return [round(v, 4) for v in (g('printed'), g('zoned'), min(g('same_size'), 20) / 20, min(g('size_cv', 1), 1),
                                  min(g('disk_to_plate') * 10, 1), min(g('objects'), 60) / 60, cl.get('rim', 0), cl.get('rim_area', 0))]

def _type_memory():
    out = []
    try:
        for line in open(TYPE_MEM, encoding='utf-8'):
            try: out.append(json.loads(line))
            except ValueError: pass
    except FileNotFoundError: pass
    return out[-2000:]

def _recall_type(f, radius=0.12):
    """nearest corrected plates in cue space; follow them only when they are clearly similar and agree"""
    mem = _type_memory()
    if not mem: return None
    x = np.array(f); near = []
    for m in mem:
        d = float(np.linalg.norm(x - np.array(m['features'])))
        if d <= radius: near.append((d, m['kind']))
    if not near: return None
    near.sort(); votes = {}
    for d, k in near[:5]: votes[k] = votes.get(k, 0) + 1 / (d + 0.02)
    k = max(votes, key=votes.get)
    if votes[k] < 0.7 * sum(votes.values()): return None            # corrections disagree: keep the model's call
    n = sum(1 for _, kk in near[:5] if kk == k)
    return dict(kind=k, similar=n, distance=round(near[0][0], 3),
                text=f"You corrected {n} similar plate{'s' if n > 1 else ''} before, so this one was read as "
                     f"{'a colony plate' if k == 'colony' else 'an antibiotic plate'}.")

def plate_type_feedback(iid, kind):
    """user says: this photo is a colony / antibiotic plate. Stored with the photo now; it enters the shared memory used by
    classify() only when the user CONFIRMS the corrected result (verify), so random clicks cannot poison the classifier."""
    d = item_dir(iid); pred = _json(f'{d}/prediction.json') or {}
    cl = pred.get('classification') or {}
    f = cl.get('features') or _type_features(cl)
    model = cl.get('model_kind') or cl.get('kind')
    rec = dict(item=iid, kind=kind, model_said=model, features=f, t=time.time())
    json.dump(rec, open(f'{d}/plate_type.json', 'w'))
    return rec

def _remember_type(d, confirmed_kind):
    """called on verify: a corrected plate whose result the user confirmed becomes a memory entry"""
    rec = _json(f'{d}/plate_type.json')
    if not rec or rec.get('remembered') or rec.get('kind') != confirmed_kind: return False
    os.makedirs(os.path.dirname(TYPE_MEM), exist_ok=True)
    with open(TYPE_MEM, 'a', encoding='utf-8') as fh: fh.write(json.dumps({k: v for k, v in rec.items() if k != 'remembered'}) + '\n')
    rec['remembered'] = time.time(); json.dump(rec, open(f'{d}/plate_type.json', 'w'))
    return True

# ------------------------------------------------------------------ analysis
def analyze(iid, mode, opts, report):
    img = load_img(iid)
    with _lock:
        report('checking', 0.04, 'Checking the photo')
        q = quality(img)
        report('classifying', 0.1, 'Identifying the plate type')
        cl = classify(img)
        notice = None
        kind = cl['kind'] if mode == 'auto' else mode
        if cl['kind'] == 'none' and not opts.get('force'):
            out = dict(id=iid, kind='none', quality=q, classification=cl, result=None, analysed=time.time(),
                       notice=dict(type='not_plate', asked=mode,
                                   text='This does not look like a Petri dish: no dish rim, colonies or antibiotic disks were found. '
                                        'If it is a plate, analyse it anyway.'))
            json.dump(out, open(f'{item_dir(iid)}/prediction.json', 'w'), default=float)
            return out
        if cl.get('learned') and mode == 'auto':
            notice = dict(type='learned', asked=cl['model_kind'], used=cl['kind'], text=cl['learned']['text'])
        if mode != 'auto' and cl['kind'] != 'none' and mode != cl['kind'] and not opts.get('force'):
            # the user picked one test but the photo is clearly the other -> switch, say why, allow override
            kind = cl['kind']
            notice = dict(type='switched', asked=mode, used=kind,
                          text=('This photo shows antibiotic disks (identical paper disks with printed codes), so it was read as a zone test.'
                                if kind == 'kb' else 'No antibiotic disks were found (no printed codes or clear zones), so it was read as a colony plate.'))
        if opts.get('corrected') and mode in ('colony', 'kb'):
            kind = mode
            notice = dict(type='corrected', asked=mode, used=kind,
                          text=f"Read as {'a colony plate' if mode == 'colony' else 'an antibiotic plate'}, as you said. "
                               "When you confirm the result, Isolate will remember this for similar-looking plates.")
        elif opts.get('force') and mode in ('colony', 'kb'):
            kind = mode
            if mode == 'kb' and cl['kind'] != 'kb':
                notice = dict(type='forced', asked=mode, used=kind,
                              text='You asked for a zone reading, but no antibiotic disks were recognised. '
                                   'Round colonies can be mistaken for disks, so check every circle before trusting the numbers.')
            elif mode == 'colony' and cl['kind'] == 'kb':
                notice = dict(type='forced', asked=mode, used=kind,
                              text='You asked for a colony count, but this plate has antibiotic disks. The disks themselves are not counted.')
        if kind not in ('colony', 'kb'): kind = 'colony'
        res = colony(img, opts, report) if kind == 'colony' else zones(img, opts, report)
        out = dict(id=iid, kind=kind, quality=q, classification=cl, notice=notice, result=res, analysed=time.time(),
                   model_version=dict(colony=_mtime(COLONY_W), zones=_mtime(SEG_W)))
        json.dump(out, open(f'{item_dir(iid)}/prediction.json', 'w'), default=float)
        return out

def _mtime(p): return time.strftime('%Y-%m-%d %H:%M', time.localtime(os.path.getmtime(p))) if os.path.exists(p) else None

def colony(img, opts, report):
    def cb(stage, *a):
        if stage == 'plate': report('plate', 0.2, 'Finding the dish')
        elif stage == 'pass':
            i, n, est, raw = a
            report('pass', 0.2 + 0.7 * i / n, f'Look {i}: {est} colonies', dict(look=i, max=n, estimate=est, raw=raw))
        elif stage == 'fuse': report('fuse', 0.93, 'Combining the looks')
    r = C.count(img, COLONY_W, conf=CONF, dilution=opts.get('dilution'), volume_ml=opts.get('volume'), progress=cb)
    # review list: what deserves a human look
    sizes = np.array([(c['box'][2] - c['box'][0]) * (c['box'][3] - c['box'][1]) for c in r['colonies']]) if r['colonies'] else np.zeros(0)
    med = float(np.median(sizes)) if len(sizes) else 0
    for i, c in enumerate(r['colonies']):
        c['id'] = i
        flags = []
        if c['agreement'] < 0.75: flags.append('seen in some looks only')
        if med and sizes[i] > 2.6 * med: flags.append('may be 2+ touching colonies')
        c['flags'] = flags
    r['review'] = dict(uncertain=sum(bool(c['flags']) for c in r['colonies']), faint=len(r['candidates']))
    r['typical_size_px'] = round(math.sqrt(med), 1) if med else None
    return r

def zones(img, opts, report):
    report('disks', 0.3, 'Locating antibiotic disks')
    r = K.analyse(img, seg_weights=SEG_W, plate_mm=opts.get('plate_mm'))
    report('zones', 0.85, 'Measuring zones on 360 rays')
    for d in r.get('disks', []):
        for key in ('inner', 'outer'):
            z = d[key]; z['mm'] = 6.0 if z['kind'] == 'no_zone' else round(CAL['a'] * z['diameter_mm'] + CAL['b'], 1)
    return r

# ------------------------------------------------------------------ reasoning (antibiotics)
def resolve_abx(text):
    """'GM 10' / 'gentamicin' / 'CN' -> ('CN', '10'). Disk makers print different codes for the same drug."""
    import re
    t = (text or '').strip().upper()
    if not t: return None, None
    m = re.match(r'^([A-Z/\-]+?)\s*([0-9.]+(?:[-/][0-9.]+)?)?(?:\s*(?:UG|µG|MCG))?$', t.replace('Μ', 'µ'))
    code, disk = (m.group(1), m.group(2)) if m else (t, None)
    al = ABX.get('aliases', {})
    if code in al: return al[code][0], disk
    if t in al: return al[t][0], None
    for c, v in ABX.get('catalogue', {}).items():          # full name typed
        if v['name'].upper().startswith(t) or t in v['name'].upper(): return c, None
    return None, disk

def organism_group(species):
    sp = (species or '').strip().lower()
    if not sp: return None, None
    for o in ABX.get('organisms', []):
        if o['name'].lower() == sp or o['name'].lower().startswith(sp): return o['group'], o['sub']
    for key, g in (('coli', 'Enterobacterales'), ('klebsiella', 'Enterobacterales'), ('enterobacter', 'Enterobacterales'),
                   ('proteus', 'Enterobacterales'), ('salmonella', 'Enterobacterales'), ('serratia', 'Enterobacterales'),
                   ('citrobacter', 'Enterobacterales'), ('pseudomonas', 'Pseudomonas'), ('acinetobacter', 'Acinetobacter'),
                   ('staph', 'Staphylococcus'), ('enterococ', 'Enterococcus'), ('strep', 'Streptococcus')):
        if key in sp: return g, ('aureus' if 'aureus' in sp else 'cons' if g == 'Staphylococcus' else '')
    return 'Other', ''

def breakpoint_for(code, disk, group, sub, standard):
    st = ABX.get('standards', {}).get(standard) or {}
    grp = group or 'Enterobacterales'
    b = (st.get('groups', {}).get(grp) or {}).get(code)
    if b and sub in ('cons', 'epi'):
        b = (st.get('overrides', {}).get('epi', {}) if sub == 'epi' else {}).get(code) or st.get('overrides', {}).get('cons', {}).get(code) or b
    if not b: return None, None
    warn = None
    if disk and b.get('disk') and disk.replace('/', '-') != b['disk']:
        warn = (f"This disk holds {disk} µg, but {st.get('label', standard)} breakpoints are for {b['disk']} µg disks "
                f"(other standards such as CLSI use different strengths). The S / I / R call may not apply.")
    return dict(S=b['S'], R=b['R'], disk=b.get('disk'), note=b.get('note'), name=ABX['catalogue'][code]['name']), warn

def reason(iid, antibiotics, species, overrides, standard='eucast16'):
    pred = _json(f'{item_dir(iid)}/prediction.json'); r = pred['result']
    group, sub = organism_group(species)
    rows, model_zones = [], {}
    for d in r['disks']:
        raw = (antibiotics or {}).get(str(d['id'])) or (antibiotics or {}).get(d['id'])
        code, disk = resolve_abx(raw)
        z = d['inner']; mm = z['mm']; kind = z['kind']
        if str(d['id']) in (overrides or {}):
            mm = float(overrides[str(d['id'])]); kind = 'no_zone' if mm <= 6.05 else 'measured'
        bp, warn = breakpoint_for(code, disk, group, sub, standard) if code else (None, None)
        k2 = 'overlap' if (kind == 'measured' and z['rays_overlap'] > 0.15) else kind
        P = KR.sir_probabilities(mm, k2, bp, ERR) if (bp and ERR) else None
        if code: model_zones[ABX.get('model_codes', {}).get(code, code)] = mm
        rows.append(dict(id=d['id'], input=raw, antibiotic=code, name=ABX.get('catalogue', {}).get(code, {}).get('name') if code else None,
                         disk_content=disk, mm=mm, kind=kind, sir=P, breakpoint=bp, warning=warn, lower_bound=kind == 'lower_bound',
                         unknown=bool(raw) and not code))
    ids = {x['id']: x['antibiotic'] for x in rows if x['antibiotic']}
    shape = KR.zone_shape_findings(r, {k: ({'AMP': 'AM10', 'TZP': 'TPZ'}.get(v, v)) for k, v in ids.items()}) if ids else []
    mech, mech_note = None, None
    if MECH and len(model_zones) >= 3:
        if group in (None, 'Enterobacterales'):
            mech = KR.mechanism_probabilities(model_zones, species, MECH)
            for m, v in mech.items():
                needed = {f[5:] for f in MECH['heads'][m]['features'] if f.startswith('zone_')}
                v['coverage'] = round(len(set(model_zones) & needed) / max(len(needed), 1), 2)
                # too many key drugs missing: a probability would be mostly guesswork, so do not give one
                v['insufficient'] = v['coverage'] < 0.5
                inv = {mc: c for c, mc in ABX.get('model_codes', {}).items()}
                v['missing'] = [inv.get(x, x) for x in v.get('missing', [])]
                for dv in v['drivers']:
                    f = dv['feature']
                    dv['label'] = (f"organism ({(species or '').strip() or 'not given'})" if f.startswith('genus_')
                                   else f"{ABX.get('catalogue', {}).get(inv.get(f[5:], f[5:]), {}).get('name', f[5:])} {dv['value']} mm")
            if group is None: mech_note = 'No organism given: this assumes an Enterobacterales species (E. coli, Klebsiella, ...).'
        else:
            mech_note = (f'Mechanism prediction was trained on Enterobacterales (E. coli, Klebsiella, Proteus, ...). '
                         f'It is switched off for {group}.')
    calls = [x['sir']['call'] for x in rows if x['sir']]
    summary = None
    if calls:
        nR, nI, nS = calls.count('R'), calls.count('I'), calls.count('S')
        border = sum(1 for x in rows if x['sir'] and x['sir']['needs_review'])
        parts = [f"Resistant to {nR} of {len(calls)}", f"susceptible to {nS}"] + ([f"{nI} need a higher dose (I)"] if nI else [])
        summary = ', '.join(parts) + '.' + (f" {border} {'reading is' if border == 1 else 'readings are'} borderline." if border else '')
        flagged = [m for m, v in (mech or {}).items() if v['flag'] and not v.get('insufficient')]
        if flagged:
            summary += ' Pattern fits ' + ' and '.join({'esbl': 'an ESBL', 'ampc': 'an AmpC', 'carbapenemase': 'a carbapenemase'}[m] for m in flagged) + ' producer.'
    st = ABX.get('standards', {}).get(standard, {})
    return dict(disks=rows, shape_findings=shape, mechanisms=mech, mechanism_note=mech_note, organism_group=group,
                standard=dict(id=standard, label=st.get('label'), source=st.get('source')), summary=summary)

# ------------------------------------------------------------------ learning from corrections
def _desc(img, box):
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    h, w = img.shape[:2]; x0, y0 = max(0, x0), max(0, y0); x1, y1 = min(w, max(x1, x0 + 2)), min(h, max(y1, y0 + 2))
    crop = img[y0:y1, x0:x1]
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
    ring = img[max(0, y0 - 6):min(h, y1 + 6), max(0, x0 - 6):min(w, x1 + 6)]
    bg = cv2.cvtColor(ring, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
    size = math.sqrt(max(1, (x1 - x0) * (y1 - y0)))
    return np.array([math.log(size) * 20, *lab.mean(0) / 4, (lab[:, 0].mean() - np.median(bg[:, 0])) / 2])

def _blob_radius(img, x, y, r0):
    """estimate the size of the colony a user clicked on (local Otsu inside a window)"""
    h, w = img.shape[:2]; R = int(max(6, 3 * r0))
    x0, y0, x1, y1 = max(0, int(x - R)), max(0, int(y - R)), min(w, int(x + R)), min(h, int(y + R))
    g = cv2.GaussianBlur(cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), (3, 3), 0)
    if g.size < 16: return r0
    c = g[int(y - y0), int(x - x0)] if 0 <= int(y - y0) < g.shape[0] and 0 <= int(x - x0) < g.shape[1] else g.mean()
    _, t = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if c < np.median(g): t = 255 - t
    n, l, st, _ = cv2.connectedComponentsWithStats(t)
    lab = l[int(y - y0), int(x - x0)] if 0 <= int(y - y0) < l.shape[0] and 0 <= int(x - x0) < l.shape[1] else 0
    if lab == 0: return r0
    r = math.sqrt(st[lab, 4] / math.pi)
    return float(np.clip(r, 0.4 * r0, 2.5 * r0))

def recount(iid, added, removed):
    """Few-shot correction on THIS plate: learn what the user says was missed (and what was wrong),
    look again more sensitively, and propose only candidates that resemble the user's corrections."""
    d = item_dir(iid); pred = _json(f'{d}/prediction.json'); r = pred['result']
    img = load_img(iid)
    cols = r['colonies']; removed = set(int(i) for i in removed or [])
    kept = [c for c in cols if c['id'] not in removed]
    med = (r.get('typical_size_px') or 12) / 2
    plate = r['plate']
    add_boxes = []
    for p in added or []:
        rad = _blob_radius(img, p['x'], p['y'], med)
        add_boxes.append([p['x'] - rad, p['y'] - rad, p['x'] + rad, p['y'] + rad])
    # ---- explain the corrections
    def ctx(b):
        cxb, cyb = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2; s = math.sqrt(max(1, (b[2] - b[0]) * (b[3] - b[1])))
        rim = plate['found'] and math.hypot(cxb - plate['cx'], cyb - plate['cy']) > 0.85 * plate['r']
        near = any(math.hypot(cxb - (k['box'][0] + k['box'][2]) / 2, cyb - (k['box'][1] + k['box'][3]) / 2) < 1.6 * s for k in kept)
        return s, rim, near
    expl = []
    if add_boxes:
        cats = dict(tiny=0, touching=0, rim=0, other=0)
        for b in add_boxes:
            s, rim, near = ctx(b)
            if s < 1.2 * med: cats['tiny'] += 1
            elif near: cats['touching'] += 1
            elif rim: cats['rim'] += 1
            else: cats['other'] += 1
        words = dict(tiny='smaller than the colonies it was trained on', touching='touching a neighbour (merged into one)',
                     rim='close to the rim of the dish', other='low in contrast')
        for k, v in cats.items():
            if v: expl.append(f"{v} missed {'colony was' if v == 1 else 'colonies were'} {words[k]}")
    if removed:
        cats = dict(rim=0, big=0, other=0)
        for c in cols:
            if c['id'] not in removed: continue
            s, rim, near = ctx(c['box'])
            if rim: cats['rim'] += 1
            elif s > 2.5 * med: cats['big'] += 1
            else: cats['other'] += 1
        words = dict(rim='at the rim (reflection or condensation)', big='too large: probably a merged clump, ink or debris',
                     other='not a colony (bubble, dust or marker)')
        for k, v in cats.items():
            if v: expl.append(f"{v} false {'detection was' if v == 1 else 'detections were'} {words[k]}")
    # ---- look again, more sensitively and at a zoom suited to the missed colonies
    suggestions = []
    with _lock:
        model = C.load(COLONY_W)
        H, W = img.shape[:2]
        sc = r.get('scale') or (C.NORM_PLATE / (2 * plate['r']) if plate['found'] else 1280 / max(H, W))
        if add_boxes:
            amed = np.median([math.sqrt((b[2] - b[0]) * (b[3] - b[1])) for b in add_boxes]) * sc
            if amed < 15: sc *= min(2.0, 18 / max(amed, 4))
        im = cv2.resize(img, (round(W * sc), round(H * sc)), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
        found = []
        for k, fl in C.D4[:2]:
            B, S = C.detect_once(model, C._tf(im, k, fl), 0.05)
            B = C._inv_boxes(B, k, fl, im.shape[:2]) / sc
            found += list(zip(B, S))
    have = np.array([c['box'] for c in kept] + add_boxes) if (kept or add_boxes) else np.zeros((0, 4))
    pos = [_desc(img, b) for b in add_boxes] or [_desc(img, c['box']) for c in kept[:200]]
    neg = [_desc(img, c['box']) for c in cols if c['id'] in removed]
    seen = []
    for b, s in sorted(found, key=lambda t: -t[1]):
        if len(have) and C._iou(b, have).max() > 0.15: continue
        if seen and C._iou(b, np.array(seen)).max() > 0.3: continue
        cxb, cyb = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        if plate['found'] and math.hypot(cxb - plate['cx'], cyb - plate['cy']) > 0.97 * plate['r']: continue
        dsc = _desc(img, b)
        dp = min(np.linalg.norm(dsc - p) for p in pos) if pos else 0
        dn = min(np.linalg.norm(dsc - n) for n in neg) if neg else 1e9
        if neg and dn < dp: continue                               # looks like something the user rejected
        if add_boxes and dp > 25 and s < 0.3: continue              # unlike anything the user says was missed
        seen.append(b)
        suggestions.append(dict(box=[round(float(v), 1) for v in b], score=round(float(s), 3),
                                similarity=round(float(1 / (1 + dp / 10)), 3)))
    suggestions = suggestions[:300]
    msg = (f'Found {len(suggestions)} more spots that look like what you corrected. Accept or reject each one.'
           if suggestions else 'No further colonies like your corrections were found. The count looks complete.')
    out = dict(explanation=expl, suggestions=suggestions, message=msg, added_boxes=add_boxes)
    json.dump(dict(added=added, removed=sorted(removed), result=out, t=time.time()), open(f'{d}/recount.json', 'w'), default=float)
    return out

# ------------------------------------------------------------------ verification -> training data
def verify(iid, payload):
    d = item_dir(iid); pred = _json(f'{d}/prediction.json')
    payload['verified_at'] = time.time(); payload['kind'] = pred['kind']
    cmp = {}
    if pred['kind'] == 'colony':
        n_model = pred['result']['count']; n_true = len(payload.get('colonies', []))
        cmp = dict(model=n_model, verified=n_true, difference=n_true - n_model,
                   error_pct=round(100 * abs(n_true - n_model) / max(n_true, 1), 1))
        hand = payload.get('hand_count')
        if hand:
            lo, hi = C.statistics(n_true, [0, 0, 0, 0], [n_true], [], None, None)['poisson_ci95']
            cmp['hand_count'] = hand
            cmp['hand_vs_verified'] = 'agrees' if abs(hand - n_true) <= max(2, 0.05 * n_true) else \
                ('within counting noise' if lo <= hand <= hi else 'differs: recount by hand or check the review list')
    else:
        diffs = [abs(z['mm'] - z['model_mm']) for z in payload.get('disks', []) if z.get('model_mm') is not None]
        cmp = dict(disks=len(payload.get('disks', [])), adjusted=sum(x > 0.5 for x in diffs),
                   mean_adjustment_mm=round(float(np.mean(diffs)), 2) if diffs else 0)
    payload['comparison'] = cmp
    json.dump(payload, open(f'{d}/verified.json', 'w'), default=float)
    payload['learned_plate_type'] = _remember_type(d, pred['kind'])
    return dict(saved=True, comparison=cmp, training_pool=pool_stats(), learned_plate_type=payload['learned_plate_type'])

def _last_training():
    """when each model file last changed = last promotion of a fine-tuned model (or the original training)"""
    return dict(colony=os.path.getmtime(COLONY_W) if os.path.exists(COLONY_W) else None,
                zones=os.path.getmtime(SEG_W) if os.path.exists(SEG_W) else None)

def pool_stats():
    items = glob.glob(f'{STORE}/*/meta.json')
    ver = [p for p in items if os.path.exists(os.path.join(os.path.dirname(p), 'verified.json'))]
    kinds, new = {}, {}
    lt = _last_training()
    for p in ver:
        v = _json(os.path.join(os.path.dirname(p), 'verified.json')) or {}
        k = v.get('kind', '?'); kinds[k] = kinds.get(k, 0) + 1
        mt = lt['colony' if k == 'colony' else 'zones']
        if not mt or v.get('verified_at', 0) > mt: new[k] = new.get(k, 0) + 1
    return dict(collected=len(items), verified=len(ver), verified_by_kind=kinds, new_since_training=new, last_training=lt)

def library(limit=200):
    out = []
    lt = _last_training()
    for m in sorted(glob.glob(f'{STORE}/*/meta.json'), reverse=True)[:limit]:
        d = os.path.dirname(m); meta = _json(m, {}); pred = _json(f'{d}/prediction.json')
        if not pred or 'id' not in meta: continue
        summ = ('Not a dish' if pred['kind'] == 'none' or not pred.get('result') else
                f"{pred['result']['count']} colonies" if pred['kind'] == 'colony' else f"{len(pred['result'].get('disks', []))} disks")
        v = _json(f'{d}/verified.json')
        status = 'rejected' if pred['kind'] == 'none' else 'unchecked'
        if v:
            mt = lt['colony' if v.get('kind') == 'colony' else 'zones']
            status = 'trained' if (mt and v.get('verified_at', 0) <= mt) else 'ready'
        out.append(dict(id=meta['id'], filename=meta.get('filename'), created=meta.get('created'), kind=pred['kind'],
                        summary=summ, verified=bool(v), status=status, comparison=(v or {}).get('comparison')))
    return out

def accuracy():
    """validated numbers, read from the evaluation files (shown in the app, never hard-coded)"""
    ce = _json(f'{ROOT}/runs/colony_eval/metrics.json', {}); ke = _json(f'{ROOT}/runs/kb_eval/metrics.json', {})
    rep = _json(f'{RD}/report.json', {})
    return dict(colony=ce.get('test'), colony_by_range=ce.get('by_range'), zones=ke.get('test'),
                probability=rep.get('sir_probability'), mechanisms=rep.get('mechanisms'))
