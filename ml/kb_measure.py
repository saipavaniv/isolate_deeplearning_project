"""Kirby-Bauer zone measurement.

Pipeline (per image):
  1. plate mask (big circle, else whole frame)              -> zones that reach the rim are flagged
  2. antibiotic disks  (YOLO disk detector if trained, else a photometric detector)
  3. calibration: every disk is 6.00 mm -> mm per pixel, measured on the image itself
  4. growth-probability map: 2-cluster model (lawn vs clear agar) on intensity + texture, fitted per plate
  5. per disk, 360 rays: first radius where growth starts (CLEAR-ZONE edge, the clinical reading)
     and where growth is complete (OUTER edge; the band between = partial / hazy inhibition)
     - a ray that leaves the plate first  -> 'edge'      (truncated, gives a lower bound)
     - a ray that enters a neighbour's zone first (Voronoi) -> 'overlap' (not used for the fit)
  6. robust radius = trimmed median over valid rays; diameter in mm; S/I/R from a breakpoint table.
"""
import cv2, numpy as np, json, os, warnings
warnings.filterwarnings('ignore', message='Mean of empty slice')
warnings.filterwarnings('ignore', message='All-NaN slice')

DISK_MM = 6.0
# A 6 mm disk *appears* larger in images (blur, paper halo). Calibrated against microbiologist-validated
# SIRscan readings (kb_eval.py prints the fitted value); used for px/mm when no other scale is known.
DISK_MM_APPARENT = 6.5

# ---------------------------------------------------------------- plate
def plate_mask(img):
    H, W = img.shape[:2]
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    f = 512 / max(H, W); s = cv2.resize(g, None, fx=f, fy=f)
    c = cv2.HoughCircles(cv2.GaussianBlur(s, (7, 7), 2), cv2.HOUGH_GRADIENT, dp=1.5, minDist=1000,
                         param1=60, param2=60, minRadius=int(0.38 * min(s.shape)), maxRadius=int(0.56 * max(s.shape)))
    m = np.zeros((H, W), np.uint8)
    ok = False
    if c is not None:
        x, y, r = c[0][0]
        e = cv2.Canny(cv2.GaussianBlur(s, (5, 5), 1.5), 40, 100)
        e = cv2.dilate(e, np.ones((5, 5), np.uint8))
        t = np.linspace(0, 2 * np.pi, 360, endpoint=False)
        px, py = (x + r * np.cos(t)).astype(int), (y + r * np.sin(t)).astype(int)
        ins = (px >= 0) & (px < s.shape[1]) & (py >= 0) & (py < s.shape[0])
        support = (e[py[ins], px[ins]] > 0).sum() / 360
        centred = abs(x - s.shape[1] / 2) < 0.2 * s.shape[1] and abs(y - s.shape[0] / 2) < 0.2 * s.shape[0]
        ok = support > 0.55 and centred and ins.mean() > 0.9
    if ok:
        x, y, r = c[0][0] / f
        cv2.circle(m, (int(x), int(y)), int(r * 0.985), 1, -1)
        return m, ('circle', float(x), float(y), float(r))
    mg = int(0.025 * min(H, W))
    m[mg:H - mg, mg:W - mg] = 1
    return m, ('frame', mg)

# ---------------------------------------------------------------- disks
def whiteness(img):
    if img.ndim == 2: return img
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return (hsv[..., 2].astype(np.float32) * (1 - hsv[..., 1].astype(np.float32) / 255 * 0.8)).clip(0, 255).astype(np.uint8)

def find_disks_classic(img, pmask=None, r_range=None):
    """Bright, round paper disks. Proposals from Hough, strict photometric checks, NMS."""
    w = whiteness(img); H, W = w.shape
    if r_range is None:
        r_range = (int(0.018 * min(H, W)), int(0.032 * min(H, W)))   # 6 mm disk on a 90-150 mm plate
    ref = np.percentile(w[pmask > 0] if pmask is not None else w, 99.8)
    hi = 0.86 * ref
    g = cv2.GaussianBlur(w, (5, 5), 1.2)
    cands = []
    for p2 in (18, 12):
        c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1, minDist=2.2 * r_range[0], param1=60, param2=p2,
                             minRadius=r_range[0], maxRadius=r_range[1])
        if c is not None: cands += [(p2, *v) for v in c[0]]
    out = []
    for p2, x, y, r in cands:
        x0, x1, y0, y1 = int(max(0, x - r - 16)), int(min(W, x + r + 17)), int(max(0, y - r - 16)), int(min(H, y + r + 17))
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d = np.hypot(xx - x, yy - y); sub = w[y0:y1, x0:x1].astype(float)
        inner = sub[d < r * 0.85]; ring = sub[(d > r + 4) & (d < r + 14)]
        if inner.size < 50 or ring.size < 30: continue
        frac = (inner > hi - 20).mean()
        if frac < 0.65 or np.median(inner) < hi or np.median(inner) - np.median(ring) < 25: continue
        out.append([float(x), float(y), float(r), frac + (0.5 if p2 == 18 else 0)])
    out.sort(key=lambda d: -d[3]); keep = []
    for d in out:
        if all(np.hypot(d[0] - k[0], d[1] - k[1]) > 1.6 * r_range[1] for k in keep): keep.append(d)
    return [refine_disk(w, x, y, r) for x, y, r, _ in keep]

def refine_disk(w, x, y, r):
    """Re-centre and measure the disk radius from its edge on 72 rays (sub-pixel-ish)."""
    H, W = w.shape
    th = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    for _ in range(2):
        h2 = max(1.0, r / 2)
        patch = w[max(0, int(y - h2)):max(1, int(y + h2) + 1), max(0, int(x - h2)):max(1, int(x + h2) + 1)]
        if patch.size == 0: return [x, y, r]          # tiny image / disk on the border: keep the estimate
        inner = np.percentile(patch, 90)
        rr = np.arange(0.4 * r, 1.6 * r, 0.5)
        xs = (x + rr[:, None] * np.cos(th)).clip(0, W - 1).astype(int); ys = (y + rr[:, None] * np.sin(th)).clip(0, H - 1).astype(int)
        prof = w[ys, xs].astype(float)                       # (radii, angles)
        outer = np.median(prof[-4:], axis=0)
        thr = (inner + outer) / 2
        bright = prof >= thr[None, :]
        # outermost bright sample before the first long dark run (printed letters are inside the disk)
        rev = bright[::-1]
        last = len(rr) - 1 - np.where(rev.any(0), rev.argmax(0), len(rr) - 1)
        edge = rr[np.clip(last, 0, len(rr) - 1)] + 0.25
        ok = np.abs(edge - np.median(edge)) < 0.25 * r     # printed letters / zone edges -> outliers
        ex, ey = x + edge * np.cos(th), y + edge * np.sin(th)
        if ok.sum() > 20:
            x, y = float(ex[ok].mean()), float(ey[ok].mean())
            r = float(np.median(edge[ok]))
    return [x, y, r]


# ---------------------------------------------------------------- growth map
def growth_probability(img, pmask, disks, px_mm):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    g = g.astype(np.float32).copy()
    # paint disks out (ring median) so their sharp edges do not look like textured lawn
    for x, y, r in disks:
        ring = np.zeros(g.shape, np.uint8)
        cv2.circle(ring, (int(x), int(y)), int(r * 1.6), 1, -1); cv2.circle(ring, (int(x), int(y)), int(r * 1.25), 0, -1)
        val = float(np.median(g[ring > 0])) if ring.any() else float(np.median(g))
        cv2.circle(g, (int(x), int(y)), int(r * 1.2), val, -1)
    # median filter removes thin bright scratches / lid reflections (1-3 px) but keeps lawn vs clear agar
    km = max(3, int(round(0.9 * px_mm)) | 1)
    g = cv2.medianBlur(g.clip(0, 255).astype(np.uint8), min(km, 255 if km < 256 else 255)).astype(np.float32)
    k = max(3, int(round(0.6 * px_mm)) | 1)
    mean = cv2.blur(g, (k, k)); sq = cv2.blur(g * g, (k, k))
    tex = np.sqrt(np.maximum(sq - mean * mean, 0))
    mean2 = cv2.GaussianBlur(g, (0, 0), 0.5 * px_mm)
    tex2 = cv2.GaussianBlur(tex, (0, 0), 0.6 * px_mm)
    valid = cv2.erode(pmask, np.ones((int(4 * px_mm) | 1,) * 2, np.uint8))   # skip the wall / rim band
    for x, y, r in disks: cv2.circle(valid, (int(x), int(y)), int(r * 1.35), 0, -1)
    F = np.stack([mean2[valid > 0], tex2[valid > 0]], 1)
    mu, sd = F.mean(0), F.std(0) + 1e-6
    Z = (F - mu) / sd
    # 2-component GMM (EM) on standardized features
    from sklearn.mixture import GaussianMixture
    sub = Z[np.random.RandomState(0).choice(len(Z), min(len(Z), 60000), replace=False)]
    gm = GaussianMixture(2, covariance_type='full', random_state=0).fit(sub)
    lawn = int(np.argmax(gm.means_.sum(1)))         # lawn = brighter + more textured component
    sep = float(np.abs(gm.means_[0] - gm.means_[1]).sum())
    allZ = np.stack([(mean2.ravel() - mu[0]) / sd[0], (tex2.ravel() - mu[1]) / sd[1]], 1)
    P = gm.predict_proba(allZ)[:, lawn].reshape(g.shape).astype(np.float32)
    rmed = float(np.median([d[2] for d in disks]))
    for x, y, r in disks: cv2.circle(P, (int(x), int(y)), int(max(r, rmed) * 1.1), 0.0, -1)   # paper is not lawn
    lawn_frac = float(gm.weights_[lawn])
    return P, dict(separation=round(sep, 2), lawn_fraction=round(lawn_frac, 3))

# ---------------------------------------------------------------- zones
def neighbour_links(P, pm, disks, px_mm):
    """For every pair of nearby disks: how far the clear zone of A reaches along the line towards B,
    and whether the two zones are joined by a clear corridor ('bridge': no lawn between them)."""
    if len(disks) < 2: return {}
    C = np.array([[d[0], d[1]] for d in disks]); D = np.hypot(*(C[:, None] - C[None]).transpose(2, 0, 1))
    np.fill_diagonal(D, np.inf); nn = float(np.median(D.min(1)))
    H, W = P.shape; out = {}
    for i in range(len(disks)):
        for j in range(len(disks)):
            if i == j or D[i, j] > 1.5 * nn: continue
            (xa, ya, ra), (xb, yb, rb) = disks[i], disks[j]
            L = D[i, j]; t = np.arange(ra * 1.12, L - rb * 1.12, 0.5)
            if len(t) < 4: continue
            xs = xa + (xb - xa) * t / L; ys = ya + (yb - ya) * t / L
            ok = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
            pv = np.where(ok, P[ys.clip(0, H - 1).astype(int), xs.clip(0, W - 1).astype(int)], 1.0)
            run = max(2, int(round(0.5 * px_mm / 0.5)))
            g = pv > 0.5
            cs = np.concatenate([[0], np.cumsum(g)])
            sus = (cs[run:] - cs[:-run]) >= run
            first = int(np.argmax(sus)) if sus.any() else len(t) - 1
            growth_mm = float(g.sum() * 0.5 / px_mm)
            out.setdefault(i, []).append(dict(id=j + 1, angle_deg=round(float(np.degrees(np.arctan2(yb - ya, xb - xa)) % 360), 1),
                                              centre_distance_mm=round(L / px_mm, 1),
                                              clear_reach_mm=round(float(t[first]) / px_mm, 2),
                                              lawn_between_mm=round(growth_mm, 2), bridged=bool(growth_mm < 0.6)))
    return out

def measure_zone(P, pmask, disks, i, px_mm, n_ang=360, max_mm=48):
    """Radial step fit. For every candidate radius R the score is the mean, over rays, of
    (growth just outside R) - (growth inside R). The clear-zone edge is the R that best separates a
    clear disc from surrounding lawn *on the rays where that evidence exists*:
      - samples off the plate are missing          -> zones cut by the rim  -> 'edge' rays
      - clear samples in a neighbour's territory are missing (could be the other zone) -> 'overlap' rays
    Scratches, ink and single colonies inside a zone only affect a few rays and lose the vote."""
    x, y, r = disks[i]
    r_ref = float(np.median([d[2] for d in disks])); r = max(r, r_ref)
    H, W = P.shape
    th = np.linspace(0, 2 * np.pi, n_ang, endpoint=False)
    step = 0.5
    rr = np.arange(r * 1.12, max_mm / 2 * px_mm, step)
    X = x + rr[:, None] * np.cos(th); Y = y + rr[:, None] * np.sin(th)
    inside = (X >= 0) & (X < W) & (Y >= 0) & (Y < H)
    Xi, Yi = X.clip(0, W - 1).astype(int), Y.clip(0, H - 1).astype(int)
    onplate = inside & (pmask[Yi, Xi] > 0)
    p = np.where(onplate, P[Yi, Xi], np.nan)
    mine = np.ones(p.shape, bool)
    for j, (xj, yj, rj) in enumerate(disks):
        if j != i: mine &= np.hypot(X - x, Y - y) <= np.hypot(X - xj, Y - yj) + 1e-6
    p = np.where(~mine & (p < 0.5), np.nan, p)          # clear agar in a neighbour's territory: ambiguous
    v = ~np.isnan(p); pv = np.nan_to_num(p)
    cs = np.vstack([np.zeros((1, n_ang)), np.cumsum(pv, 0)]); cn = np.vstack([np.zeros((1, n_ang)), np.cumsum(v, 0)])
    band = max(3, int(round(1.5 * px_mm / step)))
    nR = len(rr)
    K = np.arange(1, nR - band)
    in_m = (cs[K] / np.maximum(cn[K], 1))                                    # (k, angles)
    out_n = cn[K + band] - cn[K]; out_m = (cs[K + band] - cs[K]) / np.maximum(out_n, 1)
    usable = (out_n >= 0.6 * band) & (cn[K] >= 0.6 * K[:, None])
    contrast = np.where(usable, out_m - in_m, np.nan)
    score = np.nanmean(np.where(usable, contrast, np.nan), 1)
    support = usable.mean(1)
    score = np.nan_to_num(score) * np.sqrt(support)                          # needs evidence on many rays
    near = np.where(inside[:band], P[Yi[:band], Xi[:band]], np.nan)
    start_growth = float(np.nanmedian(near)) if np.isfinite(near).any() else 0.0
    res = {}
    k_best = int(np.argmax(score))
    # lawn right at the disk -> no zone. If growth near the disk is only *uncertain* (0.5-0.75) but a
    # clear->lawn step exists further out, trust the step (pale / glare-lit zones on phone photos).
    if start_growth > 0.75 or (start_growth > 0.5 and score[k_best] < 0.3):
        R, kind, k = r, 'no_zone', 0
    else:
        k = int(np.argmax(score)); R = float(rr[K[k]])
        kind = 'measured' if support[k] >= 0.2 and score[k] > 0.25 else 'lower_bound'
        if kind == 'lower_bound':                                             # merged/truncated everywhere
            lim = np.where(v, rr[:, None], 0).max(0)
            R = float(np.median(lim[lim > 0])) if (lim > 0).any() else float(rr[-1])
    # per-ray status at the chosen radius (for drawing dashed arcs / UI)
    status = np.full(n_ang, 'ok', object)
    if kind != 'no_zone':
        kk = int(np.clip(np.searchsorted(rr, R), 0, nR - 1)); b1 = min(nR, kk + band)
        off = ~onplate[kk:b1].all(0) | ~inside[kk:b1].all(0)
        amb = (~mine[kk:b1] & (np.nan_to_num(P[Yi[kk:b1], Xi[kk:b1]], nan=0) < 0.5)).any(0)
        status[off] = 'edge'; status[amb & ~off] = 'overlap'
    # outer edge: where growth becomes complete (>=0.85) beyond the clear edge, median over 'ok' rays
    ok = status == 'ok'
    k0 = int(np.searchsorted(rr, R))
    full = (np.nan_to_num(p, nan=1.0) >= 0.85)
    run = max(2, int(round(0.8 * px_mm / step)))
    c2 = np.vstack([np.zeros((1, n_ang)), np.cumsum(full, 0)])
    sus = (c2[run:] - c2[:-run]) >= run
    sus[:max(0, k0 - 2)] = False
    e = np.where(sus.any(0), sus.argmax(0), -1)
    good = ok & (e >= 0)
    R_out = float(np.median(rr[e[good]])) if good.sum() >= 10 else R
    R_out = max(R_out, R)
    # spread of per-ray edges near R (uncertainty)
    first = np.where((np.nan_to_num(p) > 0.5), 1, 0)
    fe = np.where(first.any(0), first.argmax(0), -1)
    near = ok & (fe >= 0) & (np.abs(rr[np.clip(fe, 0, nR - 1)] - R) < 0.2 * R)
    unc = float(np.std(rr[fe[near]]) / px_mm) if near.sum() >= 8 else None
    # zone SHAPE: first sustained growth along each ray on the raw map (may extend past the Voronoi line)
    raw = np.where(inside & onplate, P[Yi, Xi], np.nan)
    g2 = np.nan_to_num(raw, nan=1.0) > 0.5
    c3 = np.vstack([np.zeros((1, n_ang)), np.cumsum(g2, 0)]); rr2 = max(2, int(round(0.5 * px_mm / step)))
    sus2 = (c3[rr2:] - c3[:-rr2]) >= rr2
    e2 = np.where(sus2.any(0), sus2.argmax(0), len(rr) - 1)
    ray_edge = rr[np.clip(e2, 0, len(rr) - 1)]
    offp = ~(inside & onplate)[np.clip(e2, 0, len(rr) - 1), np.arange(n_ang)]
    def pack(Rv, kd):
        return dict(r_px=Rv, diameter_mm=round(2 * Rv / px_mm, 1), kind=kd,
                    rays_ok=round(float(ok.mean()), 3), rays_edge=round(float((status == 'edge').mean()), 3),
                    rays_overlap=round(float((status == 'overlap').mean()), 3),
                    ray_std_mm=None if unc is None else round(unc, 2),
                    fit_score=round(float(score[k]) if kind != 'no_zone' else 1.0, 3),
                    ray_status=[str(t) for t in status[::5]],
                    ray_edge_mm=[round(float(v) / px_mm, 2) for v in ray_edge[::5]],     # 72 rays, 5 deg apart
                    ray_edge_offplate=[bool(v) for v in offp[::5]])
    res['inner'] = pack(R, kind)
    res['outer'] = pack(R_out, kind if R_out == R else 'measured')
    return res

# ---------------------------------------------------------------- interpretation
def interpret(d_mm, bp):
    """bp = dict(S=..., R=...) EUCAST style: S if d >= S, R if d < R, else I."""
    if bp is None or d_mm is None: return None
    if d_mm >= bp['S']: return 'S'
    if d_mm < bp['R']: return 'R'
    return 'I'

_seg = {}
def seg_predict(img, weights):
    """U-Net (kb_seg_train.py) -> per-pixel probabilities (lawn, zone, disk) at image resolution.
    Test-time augmentation: average over 4 flips (another 'several looks before answering')."""
    import torch
    key = (weights, os.path.getmtime(weights))       # a promoted model (new mtime) is picked up without a restart
    if key not in _seg:
        ck = torch.load(weights, map_location='cpu', weights_only=False)
        import segmentation_models_pytorch as smp
        m = smp.Unet(ck['encoder'], encoder_weights=None, classes=3); m.load_state_dict(ck['state']); m.eval()
        _seg.clear(); _seg[key] = (m, ck['input'])
    m, S = _seg[key]
    H, W = img.shape[:2]; sc = S / max(H, W)
    im = cv2.resize(img, (round(W * sc), round(H * sc)), interpolation=cv2.INTER_AREA)
    h, w = im.shape[:2]
    im = cv2.copyMakeBorder(im, 0, S - h, 0, S - w, cv2.BORDER_REFLECT)
    x = torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255).permute(2, 0, 1)
    x = ((x - torch.tensor([0.485, 0.456, 0.406])[:, None, None]) / torch.tensor([0.229, 0.224, 0.225])[:, None, None])[None]
    with torch.no_grad():
        p = 0
        for fl in ([], [3], [2], [2, 3]):
            xi = x.flip(fl) if fl else x
            o = m(xi).softmax(1)
            p = p + (o.flip(fl) if fl else o)
        p = (p / 4)[0].permute(1, 2, 0).numpy()[:h, :w]
    return cv2.resize(p, (W, H), interpolation=cv2.INTER_LINEAR)

def disks_from_seg(prob, img):
    m = (prob[..., 2] > 0.5).astype(np.uint8)
    n, l, st, c = cv2.connectedComponentsWithStats(m)
    if n < 2: return []
    areas = st[1:, 4]; med = np.median(areas)
    w = whiteness(img); out = []
    for i in range(1, n):
        if 0.35 * med < st[i, 4] < 2.5 * med:
            r = np.sqrt(st[i, 4] / np.pi)
            out.append(refine_disk(w, float(c[i][0]), float(c[i][1]), r))
    return out

def _disk_cues(prob, img):
    """Per disk-like object: printed-ink fraction (letters on antibiotic disks) and clear-zone probability
    in the ring just outside it (inhibition). Colonies have neither."""
    m = (prob[..., 2] > 0.5).astype(np.uint8)
    n, l, st, c = cv2.connectedComponentsWithStats(m)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    H, W = g.shape; ink, ring = [], []
    for i in range(1, n):
        if st[i, 4] < 30: continue
        r = float(np.sqrt(st[i, 4] / np.pi)); x, y = c[i]
        R = int(2.6 * r) + 2
        x0, x1, y0, y1 = int(max(0, x - R)), int(min(W, x + R)), int(max(0, y - R)), int(min(H, y + R))
        Y, X = np.mgrid[y0:y1, x0:x1]; d = np.hypot(X - x, Y - y)
        v = g[y0:y1, x0:x1][d < 0.7 * r].astype(float)
        if v.size >= 20: ink.append(float((v < 0.72 * np.percentile(v, 90)).mean()))
        zr = prob[y0:y1, x0:x1, 1][(d > 1.3 * r) & (d < 2.5 * r)]
        if zr.size: ring.append(float(zr.mean()))
    return ink, ring

def looks_like_disk_plate(prob, img):
    """Is this a disk-diffusion plate? Real antibiotic disks are all the SAME size (one 6 mm punch) and
    are 3-10 % of the plate radius. Colonies vary in size and are usually smaller.
    Measured on test photos: disk plates cv <= 0.09, colony plates cv >= 0.16."""
    m = (prob[..., 2] > 0.5).astype(np.uint8)
    n, l, st, c = cv2.connectedComponentsWithStats(m)
    if n < 3: return False, dict(reason='fewer than 2 disk-like objects')
    r = np.sqrt(st[1:, 4] / np.pi); med = float(np.median(r))
    keep = (r > 0.75 * med) & (r < 1.33 * med)
    cv = float(r[keep].std() / r[keep].mean())
    H, W = img.shape[:2]
    _, pinfo = plate_mask(img)
    pr = pinfo[3] if pinfo[0] == 'circle' else min(H, W) / 2
    rel = med / pr
    geom = keep.sum() >= 2 and cv < 0.12 and 0.03 <= rel <= 0.10 and keep.sum() <= 24 and keep.sum() >= 0.6 * (n - 1)
    ink, ring = _disk_cues(prob, img)
    printed = float(np.mean(np.array(ink) > 0.03)) if ink else 0.0       # share of disks with printed letters
    zoned = float(np.mean(np.array(ring) > 0.5)) if ring else 0.0         # share with a clear zone around them
    # same-size round objects alone are not enough (sparse colonies can be uniform): need letters or zones
    ok = geom and (printed >= 0.5 or zoned >= 0.5)
    return bool(ok), dict(objects=int(n - 1), same_size=int(keep.sum()), size_cv=round(cv, 3), disk_to_plate=round(rel, 3),
                          printed=round(printed, 2), zoned=round(zoned, 2))

def analyse(img, seg_weights=None, px_mm=None, plate_mm=None):
    """px_mm: known scale. plate_mm: known plate diameter (e.g. 90) -> scale from the detected rim."""
    pm, pinfo = plate_mask(img)
    prob = seg_predict(img, seg_weights) if seg_weights else None
    disks = disks_from_seg(prob, img) if prob is not None else []
    # second opinion: the photometric detector catches disks the network misses on very bright lawns
    extra = find_disks_classic(img, pm)
    if disks:
        rmed = float(np.median([d[2] for d in disks]))
        for x, y, r in extra:
            if 0.75 * rmed < r < 1.3 * rmed and all(np.hypot(x - a, y - b) > 2.5 * rmed for a, b, _ in disks):
                if prob is None or prob[int(y), int(x), 2] > 0.15 or prob[int(y), int(x), 0] < 0.5:
                    disks.append([x, y, r])
    else:
        disks = extra
    if not disks: return dict(error='no antibiotic disks found', plate=pinfo, disks=[])
    # A circle that leaves a disk outside is wrong (square plates, lids): use the whole frame instead
    if pinfo[0] == 'circle':
        _, cxp, cyp, rp = pinfo
        if any(np.hypot(x - cxp, y - cyp) > 0.97 * rp - r for x, y, r in disks):
            H, W = img.shape[:2]; mg = int(0.025 * min(H, W))
            pm = np.zeros((H, W), np.uint8); pm[mg:H - mg, mg:W - mg] = 1; pinfo = ('frame', mg)
    rads = np.array([d[2] for d in disks])
    cal = float(2 * np.median(rads) / DISK_MM_APPARENT)
    if px_mm is None and plate_mm and pinfo[0] == 'circle': px_mm = 2 * pinfo[3] / plate_mm
    px_mm = px_mm or cal
    if prob is not None:
        P = (prob[..., 0] / np.maximum(prob[..., 0] + prob[..., 1], 1e-6)).astype(np.float32)
        rmed = float(np.median(rads))
        for x, y, r in disks: cv2.circle(P, (int(x), int(y)), int(max(r, rmed) * 1.1), 0.0, -1)
        gstats = dict(model='unet')
    else:
        P, gstats = growth_probability(img, pm, disks, px_mm)
    res = []
    links = neighbour_links(P, pm, disks, px_mm)
    for i, (x, y, r) in enumerate(disks):
        z = measure_zone(P, pm, disks, i, px_mm)
        z['neighbours'] = links.get(i, [])
        res.append(dict(id=i + 1, x=round(x, 1), y=round(y, 1), disk_r_px=round(r, 2), **z))
    warn = None
    if prob is not None:
        ok, info = looks_like_disk_plate(prob, img)
        if not ok: warn = ('No antibiotic disks were recognised on this plate (no printed codes or clear zones around the round objects). '
                          'The circles below are probably colonies, so these zone readings are not meaningful.')
    return dict(warning=warn, px_per_mm=round(px_mm, 3), px_per_mm_from_disks=round(cal, 3),
                disk_radius_cv=round(float(rads.std() / rads.mean()), 3), plate=pinfo, growth_model=gstats, disks=res)

def draw(img, result):
    out = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    for d in result['disks']:
        for name, col in (('outer', (0, 200, 255)), ('inner', (60, 255, 60))):
            z = d[name]; R = int(round(z['r_px']))
            th = cv2.LINE_AA
            if z['kind'] == 'lower_bound':
                cv2.circle(out, (int(d['x']), int(d['y'])), R, col, 2, th)
            else:
                cv2.circle(out, (int(d['x']), int(d['y'])), R, col, 2, th)
        cv2.putText(out, f"{d['id']}:{d['inner']['diameter_mm']}", (int(d['x']) - 20, int(d['y']) - int(d['disk_r_px']) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    return out

if __name__ == '__main__':
    import sys
    im = cv2.imread(sys.argv[1])
    r = analyse(im)
    print(json.dumps({k: v for k, v in r.items() if k != 'disks'}, indent=1))
    for d in r['disks']: print(d['id'], d['x'], d['y'], d['inner']['diameter_mm'], d['inner']['kind'], d['outer']['diameter_mm'], d['inner']['rays_ok'], d['inner']['rays_overlap'], d['inner']['rays_edge'])
    if len(sys.argv) > 2: cv2.imwrite(sys.argv[2], draw(im, r))
