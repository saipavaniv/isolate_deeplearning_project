"""Recover Kirby-Bauer ground truth (disk centres + zone circles) from SIRscan overlay screenshots.
Overlay circle colours encode the call (green S, yellow I, red R, purple not-read); we only use geometry."""
import cv2, numpy as np, sys, json

DISK_R_RANGE = (19, 31)   # px, 6 mm disk in the 1024 px SIRscan originals

_K = None
def _disk_kernel(r=22):
    k = np.zeros((2 * r + 1, 2 * r + 1), np.float32); cv2.circle(k, (r, r), r, 1, -1); return k / k.sum()

def find_disks(gray):
    """Antibiotic disks = near-saturated round paper of fixed size (6 mm ~ 52 px here).
    Score map = fraction of saturated pixels inside a 6 mm-ish disk; Hough gives proposals,
    each is snapped to the local score maximum, then strict photometric checks + NMS."""
    H, W = gray.shape
    sat = (gray > 232).astype(np.float32)
    score = cv2.filter2D(sat, -1, _disk_kernel(20))
    ring = cv2.filter2D(gray.astype(np.float32), -1, _ring_kernel(30, 40))
    g = cv2.GaussianBlur(gray, (5, 5), 1.2)
    cands = []
    for p2 in (18, 12):
        c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1, minDist=30, param1=60, param2=p2,
                             minRadius=DISK_R_RANGE[0], maxRadius=DISK_R_RANGE[1])
        if c is not None: cands += [tuple(v) for v in c[0]]
    # also seeds from strong score maxima (handles disks Hough misses)
    mx = cv2.dilate(score, np.ones((41, 41), np.uint8))
    ys, xs = np.nonzero((score == mx) & (score > 0.75))
    cands += [(float(x), float(y), 26.0) for x, y in zip(xs, ys)]
    out = []
    for x, y, r in cands:
        x0, x1 = int(max(0, x - 14)), int(min(W, x + 15)); y0, y1 = int(max(0, y - 14)), int(min(H, y + 15))
        win = score[y0:y1, x0:x1]
        iy, ix = np.unravel_index(int(win.argmax()), win.shape)
        cx, cy, sc = x0 + ix, y0 + iy, float(win.max())
        if sc < 0.75: continue
        if gray[int(cy), int(cx)] < 120 and sc < 0.85: continue
        contrast = float(np.mean(gray[max(0,int(cy)-15):int(cy)+16, max(0,int(cx)-15):int(cx)+16])) - float(ring[int(cy), int(cx)])
        if contrast < 20: continue
        out.append([float(cx), float(cy), 26.0, sc])
    out.sort(key=lambda d: -d[3]); keep = []
    for d in out:
        if all(np.hypot(d[0] - k[0], d[1] - k[1]) > 40 for k in keep): keep.append(d)
    # radius: edge of saturated paper along 64 rays
    res = []
    th = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    for x, y, _, sc in keep:
        rs = []
        for t in th:
            for rr in range(16, 36):
                px, py = int(round(x + rr * np.cos(t))), int(round(y + rr * np.sin(t)))
                if not (0 <= px < W and 0 <= py < H) or gray[py, px] < 200: rs.append(rr); break
        res.append([x, y, float(np.median(rs)) if rs else 26.0])
    return res

def _ring_kernel(r0, r1):
    k = np.zeros((2 * r1 + 1, 2 * r1 + 1), np.float32)
    cv2.circle(k, (r1, r1), r1, 1, -1); cv2.circle(k, (r1, r1), r0, 0, -1); return k / k.sum()

def overlay_mask(m):
    hsv = cv2.cvtColor(m, cv2.COLOR_BGR2HSV)
    return ((hsv[..., 1] > 90) & (hsv[..., 2] > 90)).astype(np.uint8)

def register(o, m, mask):
    """Similarity (scale+shift) of the 1024 original inside the screenshot via multi-scale NCC."""
    mg = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mg[cv2.dilate(mask, np.ones((5, 5), np.uint8)) > 0] = np.median(mg)
    of = o.astype(np.float32)
    def search(scales, f):
        ms = cv2.resize(mg, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        best = None
        for s in scales:
            tw = int(round(1024 * s * f))
            c0, c1 = int(tw * .08), int(tw * .92)
            if c1 - c0 >= min(ms.shape) - 2: continue
            tpl = cv2.resize(of, (tw, tw), interpolation=cv2.INTER_AREA)[c0:c1, c0:c1]
            res = cv2.matchTemplate(ms, tpl, cv2.TM_CCOEFF_NORMED)
            _, v, _, loc = cv2.minMaxLoc(res)
            if best is None or v > best[0]:
                best = (v, s, ((loc[0] - c0) / f, (loc[1] - c0) / f))
        return best
    b = search(np.arange(1.5, 3.2, 0.02), 0.2)
    b = search(np.arange(b[1] - 0.025, b[1] + 0.026, 0.004), 0.4)
    return b

TH = np.linspace(0, 2 * np.pi, 720, endpoint=False)
def radius_from_mask(maskd, cx, cy, rmin, rmax):
    H, W = maskd.shape
    r = np.arange(rmin, rmax, 1.0)[:, None]
    xs = np.round(cx + r * np.cos(TH)).astype(int); ys = np.round(cy + r * np.sin(TH)).astype(int)
    ok = (xs >= 2) & (xs < W - 2) & (ys >= 2) & (ys < H - 2)
    hit = maskd[np.clip(ys, 0, H - 1), np.clip(xs, 0, W - 1)] > 0
    n = ok.sum(1)
    cov = np.where(n >= 90, (hit & ok).sum(1) / np.maximum(n, 1) * np.sqrt(n / 720), 0)
    i = int(cov.argmax())
    return (float(cov[i]), float(r[i, 0]) if cov[i] > 0 else None)

def process(orig_path, meas_path):
    """Circles are found directly in the overlay (centre = disk centre), then mapped into the
    1024 px original via the registration. Disk detection in the original is only a cross-check."""
    o = cv2.imread(orig_path, 0); m = cv2.imread(meas_path)
    mask = overlay_mask(m)
    score, s, (tx, ty) = register(o, m, mask)
    pm = np.zeros_like(mask); x0, y0 = int(max(0, tx)), int(max(0, ty))
    pm[y0:int(ty + 1024 * s), x0:int(tx + 1024 * s)] = 1
    mk = mask * pm
    # thin rings only: drop filled label boxes (they would attract the accumulator)
    n, l, st, _ = cv2.connectedComponentsWithStats(mk)
    fill = st[:, 4] / np.maximum(st[:, 2] * st[:, 3], 1)
    boxes = np.isin(l, np.nonzero((fill > 0.5) & (st[:, 4] > 200))[0]) & (l > 0)
    ring = mk.copy(); ring[boxes] = 0
    maskd = cv2.dilate(ring, np.ones((3, 3), np.uint8))
    f = 0.5
    small = cv2.GaussianBlur(cv2.resize(ring * 255, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), (5, 5), 1.5)
    disk_r = 26 * s * f
    c = cv2.HoughCircles(small, cv2.HOUGH_GRADIENT, dp=1, minDist=int(disk_r * 4), param1=50, param2=22,
                         minRadius=int(disk_r * 0.9), maxRadius=int(560 * f))
    circles = [] if c is None else [(x / f, y / f, r / f) for x, y, r in c[0]]
    # snap each to the best-supported circle nearby (centre +-6 px, full radius search)
    res = []
    for mx, my, r0 in circles:
        best = (0, None, mx, my)
        for step in (3, 1):
            c0x, c0y = best[2], best[3]
            for dx in range(-2 * step, 2 * step + 1, step):
                for dy in range(-2 * step, 2 * step + 1, step):
                    cov, r = radius_from_mask(maskd, c0x + dx, c0y + dy, disk_r / f * 0.9, 600)
                    if cov > best[0]: best = (cov, r, c0x + dx, c0y + dy)
        cov, r, fx, fy = best
        if r is None or cov < 0.5: continue
        # circle colour = SIRscan call: green S, yellow I, red R, purple/other = not read
        t = np.linspace(0, 2 * np.pi, 360, endpoint=False)
        px = np.round(fx + r * np.cos(t)).astype(int); py = np.round(fy + r * np.sin(t)).astype(int)
        okp = (px >= 0) & (px < m.shape[1]) & (py >= 0) & (py < m.shape[0])
        px, py = px[okp], py[okp]
        hit = maskd[py, px] > 0
        call = None
        if hit.sum() > 20:
            hsv = cv2.cvtColor(m[py[hit], px[hit]][None], cv2.COLOR_BGR2HSV)[0]
            h = float(np.median(hsv[:, 0]))
            call = 'S' if 35 <= h <= 90 else 'I' if 18 <= h < 35 else 'R' if (h < 12 or h > 168) else 'N'
        res.append(dict(cx=(fx - tx) / s, cy=(fy - ty) / s, zone_r_px=r / s, coverage=round(cov, 3), call_color=call))
    # dedupe (same circle found twice)
    res.sort(key=lambda d: -d['coverage']); keep = []
    for d in res:
        if all(np.hypot(d['cx'] - k['cx'], d['cy'] - k['cy']) > 60 for k in keep): keep.append(d)
    # cross-check: snap to nearest disk detection in the original if close
    seen = find_disks(o)
    for d in keep:
        for x, y, r in seen:
            if np.hypot(x - d['cx'], y - d['cy']) < 12: d['disk_seen'] = True
    return dict(reg_score=round(float(score), 3), scale=round(float(s), 4), tx=float(tx), ty=float(ty), disks=keep)

if __name__ == '__main__':
    print(json.dumps(process(sys.argv[1], sys.argv[2]), indent=1))
