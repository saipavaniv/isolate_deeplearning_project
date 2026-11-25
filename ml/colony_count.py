"""Colony counting with a consensus of independent looks.

1. find the plate (circle) -> ignore everything outside it (rim, labels on the bench)
2. normalise scale (plate ~1150 px, same as training), 640 px tiles with overlap
3. PASSES: the same detector looks at the plate under the 8 symmetries of a square (rotations/flips).
   Passes run one at a time; we stop once the last 3 running estimates agree (or after 8).
4. FUSION: a colony counts if it was found in at least half of the passes (boxes matched by IoU).
5. Statistics: Poisson 95% CI, agreement between passes, per-quadrant counts, chi-square evenness test,
   30-300 countable-range flag, CFU/mL when dilution + plated volume are given.
"""
import cv2, numpy as np, json, math, os

NORM_PLATE = 1150; TILE = 640; STRIDE = 480
_model = {}

def load(weights):
    key = (weights, os.path.getmtime(weights))       # a promoted model (new mtime) is picked up without a restart
    if key not in _model:
        from ultralytics import YOLO
        _model.clear(); _model[key] = YOLO(weights)
    return _model[key]

def find_plate(img):
    H, W = img.shape[:2]; f = 600 / max(H, W)
    g = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(img, None, fx=f, fy=f), cv2.COLOR_BGR2GRAY), (9, 9), 2)
    c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1.5, minDist=2000, param1=60, param2=50,
                         minRadius=int(0.3 * min(g.shape)), maxRadius=int(0.55 * max(g.shape)))
    if c is None:
        return W / 2, H / 2, 0.48 * min(H, W), False
    x, y, r = c[0][0] / f
    return float(x), float(y), float(r), True

def dish_evidence(img):
    """How much does this photo look like a Petri dish? A dish has a strong, continuous circular rim that
    fills a good part of the frame. Returns (rim support 0-1, share of the image inside that rim)."""
    H, W = img.shape[:2]; f = 600 / max(H, W)
    g = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY), (5, 5), 1.5)
    e = cv2.dilate(cv2.Canny(g, 30, 90), np.ones((3, 3), np.uint8)); h, w = g.shape
    c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1.5, minDist=20, param1=90, param2=30,
                         minRadius=int(0.25 * min(h, w)), maxRadius=int(0.6 * max(h, w)))
    if c is None: return 0.0, 0.0
    t = np.linspace(0, 2 * np.pi, 360, endpoint=False); best = (0.0, 0.0)
    for x, y, r in c[0][:15]:
        hit = np.zeros(360, bool)
        for dr in (-2, 0, 2):
            px, py = (x + (r + dr) * np.cos(t)).astype(int), (y + (r + dr) * np.sin(t)).astype(int)
            ok = (px >= 0) & (px < w) & (py >= 0) & (py < h)
            hit |= np.where(ok, e[py.clip(0, h - 1), px.clip(0, w - 1)] > 0, False)
        if hit.mean() > best[0]: best = (float(hit.mean()), float(min(1.0, np.pi * r * r / (h * w))))
    return best

def _tiles(w, h):
    xs = sorted(set(list(range(0, max(1, w - TILE + 1), STRIDE)) + [max(0, w - TILE)]))
    ys = sorted(set(list(range(0, max(1, h - TILE + 1), STRIDE)) + [max(0, h - TILE)]))
    return [(x, y) for y in ys for x in xs]

def _nms(b, s, iou=0.5):
    if len(b) == 0: return np.zeros(0, int)
    import torch, torchvision
    return torchvision.ops.nms(torch.tensor(b, dtype=torch.float32), torch.tensor(s, dtype=torch.float32), iou).numpy()

def detect_once(model, im, conf):
    """Tiled detection on an already normalised image -> boxes (x0,y0,x1,y1), scores."""
    h, w = im.shape[:2]; B, S = [], []
    tl = _tiles(w, h)
    crops = [im[y:y + TILE, x:x + TILE] for x, y in tl]
    res = model.predict(crops, imgsz=TILE, conf=conf, iou=0.5, max_det=1500, verbose=False)
    for (x, y), r in zip(tl, res):
        bb = r.boxes.xyxy.cpu().numpy(); sc = r.boxes.conf.cpu().numpy()
        th, tw = r.orig_shape
        # drop boxes cut by an inner tile border (the neighbouring tile sees them whole)
        keep = np.ones(len(bb), bool)
        if x > 0: keep &= bb[:, 0] > 4
        if y > 0: keep &= bb[:, 1] > 4
        if x + tw < w: keep &= bb[:, 2] < tw - 4
        if y + th < h: keep &= bb[:, 3] < th - 4
        bb = bb[keep] + [x, y, x, y]; B.append(bb); S.append(sc[keep])
    B = np.concatenate(B) if B else np.zeros((0, 4)); S = np.concatenate(S) if S else np.zeros(0)
    k = _nms(B, S, 0.5)
    return B[k], S[k]

# the 8 symmetries of the square (dihedral group D4): (k rotations of 90 deg, flip)
D4 = [(0, False), (2, False), (1, False), (3, False), (0, True), (2, True), (1, True), (3, True)]

def _tf(im, k, fl):
    o = np.rot90(im, k)
    return np.ascontiguousarray(o[:, ::-1] if fl else o)

def _inv_boxes(b, k, fl, shape):
    """map boxes from transformed image back to the original orientation. shape = original (h,w)."""
    h, w = shape
    b = b.copy()
    hh, ww = (h, w) if k % 2 == 0 else (w, h)               # transformed image size
    if fl: b[:, [0, 2]] = ww - b[:, [2, 0]]
    for _ in range(k % 4):                                   # undo one 90deg CCW rotation at a time
        # np.rot90 (CCW): x' = y, y' = Wprev - x, and Wprev = current height hh
        x0, y0, x1, y1 = b[:, 0].copy(), b[:, 1].copy(), b[:, 2].copy(), b[:, 3].copy()
        b = np.stack([hh - y1, x0, hh - y0, x1], 1)
        hh, ww = ww, hh
    return b

def _iou(a, B):
    x0 = np.maximum(a[0], B[:, 0]); y0 = np.maximum(a[1], B[:, 1]); x1 = np.minimum(a[2], B[:, 2]); y1 = np.minimum(a[3], B[:, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]) - inter + 1e-9)

def fuse(passes, min_frac=0.5, iou=0.4):
    """Cluster boxes across passes; keep clusters seen in >= min_frac of passes."""
    allb = [(i, b, s) for i, (B, S) in enumerate(passes) for b, s in zip(B, S)]
    allb.sort(key=lambda t: -t[2])
    used = np.zeros(len(allb), bool); out = []
    arr = np.array([t[1] for t in allb]) if allb else np.zeros((0, 4))
    for j, (i, b, s) in enumerate(allb):
        if used[j]: continue
        m = (~used) & (_iou(b, arr) >= iou)
        members = np.nonzero(m)[0]
        src = {allb[t][0] for t in members}
        used[members] = True
        votes = len(src) / len(passes)
        if votes >= min_frac:
            bx = arr[members].mean(0)
            out.append(dict(box=[round(float(v), 1) for v in bx], score=round(float(np.mean([allb[t][2] for t in members])), 3),
                            agreement=round(votes, 3)))
    return out

def count(img, weights, conf=0.25, max_passes=8, min_passes=3, quadrant_angle_deg=0.0,
          dilution=None, volume_ml=None, use_plate_mask=True, progress=None, cand_conf=0.08):
    model = load(weights)
    say = progress or (lambda *a, **k: None)
    say('plate')
    H, W = img.shape[:2]
    cx, cy, R, found = find_plate(img)
    sc = NORM_PLATE / (2 * R) if found else 1280 / max(H, W)
    # AUTO-ZOOM: the detector learned colonies of ~15-60 px at this scale. A quick probe measures the
    # colonies in this photo; tiny colonies (high-resolution photos, pin-point growth) -> zoom in.
    zoom = 1.0
    im = cv2.resize(img, (round(W * sc), round(H * sc)), interpolation=cv2.INTER_AREA)
    pb, _ = detect_once(model, im, conf)
    if len(pb) >= 3:
        med = float(np.median(((pb[:, 2] - pb[:, 0]) + (pb[:, 3] - pb[:, 1])) / 2))
        if med < 15: zoom = min(2.0, 4000 / max(H * sc, W * sc))
    if zoom != 1.0:
        sc *= zoom
        im = cv2.resize(img, (round(W * sc), round(H * sc)), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
    h, w = im.shape[:2]
    passes, running = [], []
    low = None
    for k, fl in D4[:max_passes]:
        t = _tf(im, k, fl)
        B, S = detect_once(model, t, min(conf, cand_conf) if low is None else conf)
        B = _inv_boxes(B, k, fl, (h, w))
        if low is None:                                  # first look also keeps faint candidates for review
            low = (B[S < conf], S[S < conf]); B, S = B[S >= conf], S[S >= conf]
        passes.append((B, S))
        fused_n = len(fuse(passes)) if len(passes) > 1 else len(B)
        running.append(fused_n)
        say('pass', len(passes), max_passes, fused_n, int(len(B)))
        if len(passes) >= min_passes:
            last = running[-3:]
            if max(last) - min(last) <= max(1, 0.02 * np.median(last)): break
    say('fuse')
    col = fuse(passes)
    # back to original pixels; plate mask
    for c in col: c['box'] = [round(v / sc, 1) for v in c['box']]
    cands = []
    if low is not None and len(low[0]):
        have = np.array([c['box'] for c in col]) if col else np.zeros((0, 4))
        for b, s_ in zip(low[0] / sc, low[1]):
            if len(have) and _iou(b, have).max() > 0.2: continue
            if found and math.hypot((b[0] + b[2]) / 2 - cx, (b[1] + b[3]) / 2 - cy) > 0.97 * R: continue
            cands.append(dict(box=[round(float(v), 1) for v in b], score=round(float(s_), 3)))
    if use_plate_mask and found:
        col = [c for c in col if math.hypot((c['box'][0] + c['box'][2]) / 2 - cx, (c['box'][1] + c['box'][3]) / 2 - cy) < 0.97 * R]
    n = len(col)
    per_pass = []
    for B, S in passes:
        Bo = B / sc
        if use_plate_mask and found:
            ctr = np.stack([(Bo[:, 0] + Bo[:, 2]) / 2, (Bo[:, 1] + Bo[:, 3]) / 2], 1) if len(Bo) else np.zeros((0, 2))
            per_pass.append(int((np.hypot(ctr[:, 0] - cx, ctr[:, 1] - cy) < 0.97 * R).sum()))
        else: per_pass.append(int(len(Bo)))
    # quadrants (rotate by the angle of the marker lines if given)
    a = math.radians(quadrant_angle_deg); q = [0, 0, 0, 0]
    for c in col:
        x = (c['box'][0] + c['box'][2]) / 2 - cx; y = (c['box'][1] + c['box'][3]) / 2 - cy
        xr, yr = x * math.cos(a) + y * math.sin(a), -x * math.sin(a) + y * math.cos(a)
        q[(0 if xr >= 0 else 1) if yr < 0 else (2 if xr < 0 else 3)] += 1      # Q1 top-right, Q2 top-left, Q3 bottom-left, Q4 bottom-right
    stats = statistics(n, q, per_pass, col, dilution, volume_ml)
    sizes = [((c['box'][2] - c['box'][0]) + (c['box'][3] - c['box'][1])) / 2 for c in col]
    return dict(count=n, colonies=col, candidates=cands, plate=dict(cx=cx, cy=cy, r=R, found=found), passes_used=len(passes), zoom=zoom, scale=sc,
                per_pass_counts=per_pass, running_estimates=running, quadrants=q,
                colony_size_px=dict(median=float(np.median(sizes)) if sizes else None,
                                    p90=float(np.percentile(sizes, 90)) if sizes else None), **stats)

def statistics(n, q, per_pass, col, dilution, volume_ml):
    # Poisson 95% CI (exact, Garwood) for the true mean count on this plate
    from scipy.stats import chi2, chisquare
    lo = 0.0 if n == 0 else chi2.ppf(0.025, 2 * n) / 2; hi = chi2.ppf(0.975, 2 * n + 2) / 2
    pp = np.array(per_pass, float)
    agree = float(np.mean([c['agreement'] for c in col])) if col else 1.0
    even = None
    if n >= 20:
        st, p = chisquare(q); even = dict(chi2=round(float(st), 2), p_value=round(float(p), 4), even=bool(p > 0.05))
    flag = 'TFTC (<30, too few to count reliably)' if n < 30 else 'TNTC (>300, too numerous: use a higher dilution)' if n > 300 else 'countable (30-300)'
    cfu = None
    if dilution and volume_ml:
        f = float(dilution); f = f if f < 1 else 1 / f          # accept 1e-3 or 1000
        cfu = dict(cfu_per_ml=n / (f * float(volume_ml)), ci95=[lo / (f * float(volume_ml)), hi / (f * float(volume_ml))])
    return dict(poisson_ci95=[round(lo, 1), round(hi, 1)], pass_spread=dict(min=int(pp.min()), max=int(pp.max()), sd=round(float(pp.std()), 2)),
                mean_agreement=round(agree, 3), uncertain_colonies=int(sum(c['agreement'] < 0.75 for c in col)),
                quadrant_evenness=even, countable_range=flag, cfu=cfu)

def draw(img, res):
    out = img.copy()
    for c in res['colonies']:
        x0, y0, x1, y1 = map(int, c['box'])
        col = (80, 220, 80) if c['agreement'] >= 0.75 else (0, 200, 255)
        cv2.circle(out, ((x0 + x1) // 2, (y0 + y1) // 2), max(3, (x1 - x0 + y1 - y0) // 4), col, 2, cv2.LINE_AA)
    p = res['plate']; cv2.circle(out, (int(p['cx']), int(p['cy'])), int(p['r']), (255, 200, 0), 2)
    cv2.putText(out, f"{res['count']} colonies", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
    return out

if __name__ == '__main__':
    import sys
    r = count(cv2.imread(sys.argv[1]), sys.argv[2])
    print(json.dumps({k: v for k, v in r.items() if k != 'colonies'}, indent=1))
