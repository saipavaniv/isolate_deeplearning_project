"""Run the trained models on any photo.

  python ml\\predict.py colony  path\\to\\plate.jpg   [--dilution 1e-3 --volume 0.1]
  python ml\\predict.py kb      path\\to\\plate.jpg   [--plate-mm 90]
  python ml\\predict.py auto    path\\to\\plate.jpg   (decides which test it is)
  python ml\\predict.py colony  path\\to\\folder      (every image in the folder)

Writes  runs\\predict\\<name>_result.jpg  (annotated) and  <name>_result.json  (all numbers)."""
import os, sys, json, glob, argparse, time
import cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..'); sys.path.insert(0, HERE)
COLONY_W = f'{ROOT}/runs/colony_det/weights/best.pt'
SEG_W = f'{ROOT}/runs/kb_seg/best.pt'

def colony(img, a):
    import colony_count as C
    conf = json.load(open(f'{ROOT}/runs/colony_det/count_config.json'))['conf'] if os.path.exists(f'{ROOT}/runs/colony_det/count_config.json') else 0.25
    r = C.count(img, COLONY_W, conf=conf, dilution=a.dilution, volume_ml=a.volume)
    lines = [f"COLONIES: {r['count']}   (95% range {r['poisson_ci95'][0]:.0f}-{r['poisson_ci95'][1]:.0f})",
             f"checked {r['passes_used']} times (rotated/flipped views): {r['per_pass_counts']}  -> agreement {100*r['mean_agreement']:.0f}%",
             f"quadrants (top-right, top-left, bottom-left, bottom-right): {r['quadrants']}",
             f"range check: {r['countable_range']}"]
    if r['quadrant_evenness']: lines.append(f"spread across plate: {'even' if r['quadrant_evenness']['even'] else 'UNEVEN'} (chi-square p={r['quadrant_evenness']['p_value']})")
    if r['uncertain_colonies']: lines.append(f"{r['uncertain_colonies']} colonies were seen in only some views (shown orange) - check them")
    if r['cfu']: lines.append(f"CFU/mL: {r['cfu']['cfu_per_ml']:.3g}  (95%: {r['cfu']['ci95'][0]:.3g}-{r['cfu']['ci95'][1]:.3g})")
    if r.get('zoom', 1) != 1: lines.append(f"auto-zoom x{r['zoom']:.1f} (small colonies)")
    return r, C.draw(img, r), lines

def kb(img, a):
    import kb_measure as K
    r = K.analyse(img, seg_weights=SEG_W if os.path.exists(SEG_W) else None, plate_mm=a.plate_mm)
    r['_reasoning_args'] = (a.antibiotics, a.species)
    if 'error' in r: return r, img, [r['error']]
    cal = json.load(open(f'{ROOT}/runs/kb_eval/calibration.json')) if os.path.exists(f'{ROOT}/runs/kb_eval/calibration.json') else dict(a=1, b=0)
    lines = [f"{len(r['disks'])} antibiotic disks, scale {r['px_per_mm']:.2f} px/mm (from the 6 mm disks)"]
    if r.get('warning'): lines.insert(0, 'WARNING: ' + r['warning'])
    out = img.copy()
    for d in r['disks']:
        for key in ('inner', 'outer'):
            z = d[key]; mm = 6.0 if z['kind'] == 'no_zone' else round(cal['a'] * z['diameter_mm'] + cal['b'], 1)
            z['diameter_mm_calibrated'] = mm
        zi, zo = d['inner'], d['outer']
        note = {'no_zone': 'no inhibition (resistant pattern)', 'lower_bound': 'zone cut by plate edge/neighbour -> at least',
                'measured': ''}[zi['kind']]
        if zi['rays_overlap'] > 0.15: note += ' overlaps a neighbour (fitted on free arc)'
        if zi['rays_edge'] > 0.15: note += ' reaches plate edge'
        pref = '>=' if zi['kind'] == 'lower_bound' else ''
        lines.append(f"disk {d['id']:>2}: clear zone {pref}{zi['diameter_mm_calibrated']:>5} mm | outer (full growth) {zo['diameter_mm_calibrated']:>5} mm | "
                     f"spread {round(zo['diameter_mm_calibrated'] - zi['diameter_mm_calibrated'], 1)} mm  {note}")
        c = (int(d['x']), int(d['y']))
        th = max(2, int(img.shape[0] / 500))
        cv2.circle(out, c, int(zo['r_px']), (0, 190, 255), th, cv2.LINE_AA)
        # inner circle: solid where measured, dashed where it hits the edge / a neighbour
        st = zi['ray_status']; n = len(st)
        for i, s in enumerate(st):
            a0, a1 = 360 * i / n, 360 * (i + 1) / n
            if s == 'ok' or (i % 2 == 0):
                cv2.ellipse(out, c, (int(zi['r_px']),) * 2, 0, a0, a1, (60, 230, 60) if s == 'ok' else (60, 60, 255), th + 1, cv2.LINE_AA)
        cv2.putText(out, f"{d['id']}: {pref}{zi['diameter_mm_calibrated']}", (c[0] - 30, c[1] - int(d['disk_r_px']) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, max(0.5, img.shape[0] / 1500), (255, 255, 255), th, cv2.LINE_AA)
    lines.append('green = clear-zone edge (dashed red = cut by edge / overlapping zone), orange = full-growth edge')
    lines += reasoning(r, *r.pop('_reasoning_args'))
    return r, out, lines

def reasoning(r, antibiotics, species):
    """Extra intelligence (never changes the measurements): calibrated P(S/I/R), resistance mechanisms,
    zone-shape findings. Needs to know which antibiotic is on which disk: --antibiotics "1=CRO,2=AMC,..." """
    import kb_reasoning as KR
    RD = f'{ROOT}/runs/reasoning'
    if not antibiotics or not os.path.exists(f'{RD}/mechanism_model.json'):
        return ['(add --antibiotics "1=CRO,2=AMC,..." and --species "E. coli" for S/I/R probabilities and mechanism prediction)']
    ids = {int(k): v.strip().upper() for k, v in (x.split('=') for x in antibiotics.split(','))}
    bps = json.load(open(f'{RD}/breakpoints.json')); err = json.load(open(f'{RD}/error_model.json'))
    model = json.load(open(f'{RD}/mechanism_model.json'))
    L = ['', 'SUSCEPTIBILITY (probabilities include the measured error of this system):']
    zones = {}
    for d in r['disks']:
        ab = ids.get(d['id'])
        if not ab: continue
        z = d['inner']; mm = z['diameter_mm_calibrated']; zones[ab] = mm
        kind = 'overlap' if (z['kind'] == 'measured' and z['rays_overlap'] > 0.15) else z['kind']
        P = KR.sir_probabilities(mm, kind, bps.get(ab), err)
        d['antibiotic'] = ab; d['sir'] = P
        if P:
            L.append(f"  disk {d['id']:>2} {ab:<5} {mm:>5} mm -> {P['call']}  (S {P['S']:.2f} | I {P['I']:.2f} | R {P['R']:.2f})"
                     + ('   <- borderline, confirm' if P['needs_review'] else ''))
        else:
            L.append(f"  disk {d['id']:>2} {ab:<5} {mm:>5} mm -> no breakpoint on file for {ab}")
    sh = KR.zone_shape_findings(r, ids); r['shape_findings'] = sh
    L.append('ZONE-SHAPE FINDINGS:' if sh else 'ZONE-SHAPE FINDINGS: none (no keyhole, no D-zone, edges regular)')
    for f in sh: L.append(f"  disk {f['disk']} ({f['antibiotic']}): {f['type']} - {f['meaning']}")
    mech = KR.mechanism_probabilities(zones, species, model); r['mechanisms'] = mech
    L.append('RESISTANCE MECHANISMS (decision support, confirm with combination-disk / PCR test):')
    for k, v in mech.items():
        drv = ', '.join(f"{x['feature'].replace('zone_', '')} {x['value']} {x['effect']}" for x in v['drivers'])
        L.append(f"  {k:<14} {100*v['probability']:5.1f}%  {'FLAG' if v['flag'] else '    '}  because: {drv}   "
                 f"[validated: sens {v['validated']['sensitivity']:.2f}, spec {v['validated']['specificity']:.2f}]")
    return L

def auto_kind(img):
    import kb_measure as K
    if os.path.exists(SEG_W):
        p = K.seg_predict(img, SEG_W); return 'kb' if K.looks_like_disk_plate(p, img)[0] else 'colony'
    return 'colony'

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['colony', 'kb', 'auto']); ap.add_argument('path')
    ap.add_argument('--dilution', type=float); ap.add_argument('--volume', type=float, help='plated volume in mL')
    ap.add_argument('--plate-mm', type=float, help='plate diameter, e.g. 90 (optional, extra calibration)')
    ap.add_argument('--antibiotics', help='disk id = antibiotic code, e.g. "1=CRO,2=AMC,3=MEM" (ids as printed)')
    ap.add_argument('--species', help='organism, e.g. "E. coli" (used by the mechanism predictor)')
    a = ap.parse_args()
    if os.path.isdir(a.path):   # Windows globbing is case-insensitive: dedupe so each photo runs once
        exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp')
        files = sorted(os.path.join(a.path, f) for f in os.listdir(a.path) if f.lower().endswith(exts))
    else:
        files = [a.path]
    out = f'{ROOT}/runs/predict'; os.makedirs(out, exist_ok=True)
    for f in files:
        img = cv2.imread(f)
        if img is None: print('cannot read', f); continue
        try:
            run_one(f, img, a, out)
        except Exception as e:
            print(f'\n=== {os.path.basename(f)}: failed ({e.__class__.__name__}: {e}) - skipping')

def run_one(f, img, a, out):
    if True:
        if min(img.shape[:2]) < 600: print(f'NOTE: {os.path.basename(f)} is only {img.shape[1]}x{img.shape[0]} px; use the original photo for reliable results')
        mode = auto_kind(img) if a.mode == 'auto' else a.mode
        t = time.time()
        r, vis, lines = (colony if mode == 'colony' else kb)(img, a)
        stem = os.path.splitext(os.path.basename(f))[0]
        cv2.imwrite(f'{out}/{stem}_result.jpg', vis)
        json.dump(r, open(f'{out}/{stem}_result.json', 'w'), indent=1, default=float)
        print(f'\n=== {os.path.basename(f)}  [{mode}]  {time.time()-t:.1f}s ===')
        for l in lines: print('  ' + l)
        print(f'  -> {out}/{stem}_result.jpg')

if __name__ == '__main__':
    main()
