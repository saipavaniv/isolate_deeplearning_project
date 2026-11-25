"""Evaluate Kirby-Bauer measurement against microbiologist-validated SIRscan readings.
Plates are split 60/40 (train/test, by plate, fixed seed). On TRAIN plates we fit a linear correction
d_true = a*d_raw + b (systematic edge-definition offset); TEST plates are scored with it.
Writes runs/kb_eval/{per_disk.csv, metrics.json, calibration.json, overlays/*.jpg}
Usage: python ml/kb_eval.py [--seg-weights runs/kb_seg/best.pt] [--limit N]"""
import os, sys, json, argparse, random
import cv2, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..')
sys.path.insert(0, HERE)
import kb_measure as K

def bp_of(row):
    try:
        R = float(str(row.R_breakpoint).replace('<', '').strip()); S = float(str(row.S_breakpoint).replace('>', '').replace('=', '').strip())
        return dict(R=R, S=S)
    except Exception:
        return None

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--seg-weights', default=f'{ROOT}/runs/kb_seg/best.pt'); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    D = f'{ROOT}/data/kb'; out = f'{ROOT}/runs/kb_eval'; os.makedirs(f'{out}/overlays', exist_ok=True)
    gt = json.load(open(f'{D}/gt_geometry.json'))
    z = pd.read_csv(f'{D}/zones_table.csv')
    pids = sorted(p for p in gt if 'disks' in gt[p])
    from splits import kb_split
    split = kb_split(pids)
    # 3 screenshots could not be aligned with their photo (registration score < 0.5): no reliable truth
    pids = [p for p in pids if gt[p].get('reg_score', 0) > 0.5]
    if a.limit: pids = pids[:a.limit]
    rows = []
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(p, a.seg_weights if os.path.exists(a.seg_weights) else None) for p in pids]
    print('zone model:', jobs[0][1] or 'none (classical growth model)')
    with ProcessPoolExecutor(a.workers) as ex:
        for p, res in zip(pids, ex.map(_run, jobs)):
            g = gt[p]; t = z[z.plate == p]
            if 'error' in res: print(p, res['error']); continue
            # one-to-one matching (Hungarian). Some scanner screenshots are registered a few mm off
            # (series 7), so a generous radius is used; disks are >= 25 mm apart, so it stays unambiguous.
            from scipy.optimize import linear_sum_assignment
            G = [gd for gd in g['disks'] if gd.get('overlay_mm') is not None and gd.get('coverage', 0) >= 0.6]
            Dm = np.array([[np.hypot(d['x'] - gd['cx'], d['y'] - gd['cy']) for d in res['disks']] for gd in G]) if G and res['disks'] else np.zeros((len(G), 0))
            match = {}
            if Dm.size:
                ri, ci = linear_sum_assignment(Dm)
                match = {a: res['disks'][b] for a, b in zip(ri, ci) if Dm[a, b] < 75}
            for gi, gd in enumerate(G):
                best = match.get(gi); found = best is not None
                tr = t[t.abbrev == gd['abbrev']]
                bp = bp_of(tr.iloc[0]) if len(tr) else None
                cons = g.get('table_consistent', False)
                if not cons: bp = None
                # truth = the SIRscan reading drawn on THIS photo (validated: +-0.15 mm vs reported values)
                rows.append(dict(plate=p, split=split[p], abbrev=gd.get('abbrev') if cons else None,
                                 truth_mm=round(float(gd['overlay_mm']), 1), truth_call=gd.get('call_color'),
                                 table_consistent=cons, found=found,
                                 raw_mm=best['inner']['diameter_mm'] if found else None,
                                 outer_mm=best['outer']['diameter_mm'] if found else None,
                                 kind=best['inner']['kind'] if found else None,
                                 rays_overlap=best['inner']['rays_overlap'] if found else None,
                                 rays_edge=best['inner']['rays_edge'] if found else None,
                                 px_per_mm=res['px_per_mm'], R_bp=bp and bp['R'], S_bp=bp and bp['S']))
            print(f'{p}: {len(res["disks"])} disks', flush=True)
    df = pd.DataFrame(rows)
    # ---- calibration on TRAIN plates (measured zones only; 6 mm = no zone handled exactly)
    tr = df[(df.split == 'train') & df.found & (df.kind == 'measured') & (df.truth_mm > 6)]
    A = np.vstack([tr.raw_mm, np.ones(len(tr))]).T
    # robust (Huber-ish) fit: 2 passes dropping >3 mm residuals
    coef = np.linalg.lstsq(A, tr.truth_mm, rcond=None)[0]
    keep = np.abs(A @ coef - tr.truth_mm) < 3
    coef = np.linalg.lstsq(A[keep], tr.truth_mm[keep], rcond=None)[0]
    cal = dict(a=float(coef[0]), b=float(coef[1]), n_train=int(keep.sum()))
    json.dump(cal, open(f'{out}/calibration.json', 'w'), indent=1)
    def corr(r):
        if r.raw_mm is None or pd.isna(r.raw_mm): return np.nan
        if r.kind == 'no_zone': return 6.0
        return round(cal['a'] * r.raw_mm + cal['b'], 1)
    df['pred_mm'] = df.apply(corr, axis=1)
    def call(d, R, S):
        if pd.isna(d) or pd.isna(R) or pd.isna(S): return None
        return 'S' if d >= S else 'R' if d < R else 'I'
    df['pred_call'] = [call(d, R, S) for d, R, S in zip(df.pred_mm, df.R_bp, df.S_bp)]
    df['ref_call'] = df.truth_call.where(df.truth_call.isin(['S', 'I', 'R']))
    # same breakpoints applied to the scanner's diameter: isolates MEASUREMENT agreement from the
    # scanner's expert rules (e.g. ESBL -> report cephalosporins R whatever the zone size)
    df['bp_call'] = [call(d, R, S) for d, R, S in zip(df.truth_mm, df.R_bp, df.S_bp)]
    df['borderline'] = [(not pd.isna(S)) and (abs(d - S) <= 1 or abs(d - R) <= 1) if not pd.isna(d) else False
                        for d, R, S in zip(df.pred_mm, df.R_bp, df.S_bp)]
    df.to_csv(f'{out}/per_disk.csv', index=False)
    M = {}
    for sp in ('train', 'test'):
        d = df[df.split == sp]; f = d[d.found]
        meas = f[f.kind != 'lower_bound']
        err = (meas.pred_mm - meas.truth_mm).abs()
        cc = f.dropna(subset=['pred_call', 'ref_call'])
        bb = f.dropna(subset=['pred_call', 'bp_call'])
        M[sp] = dict(plates=int(d.plate.nunique()), disks=int(len(d)), disk_detection_recall=round(float(d.found.mean()), 4),
                     measured=int(len(meas)), lower_bound_flagged=int((f.kind == 'lower_bound').sum()),
                     MAE_mm=round(float(err.mean()), 2), median_abs_err_mm=round(float(err.median()), 2),
                     within_1mm=round(float((err <= 1).mean()), 3), within_2mm=round(float((err <= 2).mean()), 3),
                     within_3mm=round(float((err <= 3).mean()), 3),
                     SIR_agreement=round(float((cc.pred_call == cc.ref_call).mean()), 3),
                     very_major_errors=int(((cc.ref_call == 'R') & (cc.pred_call == 'S')).sum()),
                     major_errors=int(((cc.ref_call == 'S') & (cc.pred_call == 'R')).sum()),
                     SIR_agreement_same_breakpoints=round(float((bb.pred_call == bb.bp_call).mean()), 3),
                     VME_rate_same_breakpoints=round(float(((bb.bp_call == 'R') & (bb.pred_call == 'S')).sum() / max((bb.bp_call == 'R').sum(), 1)), 4),
                     ME_rate_same_breakpoints=round(float(((bb.bp_call == 'S') & (bb.pred_call == 'R')).sum() / max((bb.bp_call == 'S').sum(), 1)), 4),
                     SIR_agreement_outside_1mm_of_breakpoint=round(float((bb[~bb.borderline].pred_call == bb[~bb.borderline].bp_call).mean()), 3),
                     borderline_flagged=int(bb.borderline.sum()),
                     MAE_no_overlap_no_edge=round(float(err[(meas.rays_overlap < 0.15) & (meas.rays_edge < 0.05)].mean()), 2))
    M['calibration'] = cal
    json.dump(M, open(f'{out}/metrics.json', 'w'), indent=1)
    print(json.dumps(M, indent=1))

def _run(job):
    p, w = job
    cv2.setNumThreads(1)
    im = cv2.imread(f'{ROOT}/data/kb/images/{p}.jpg')
    try:
        r = K.analyse(im, seg_weights=w)
        if int(p.split('.')[1]) % 5 == 0:
            cv2.imwrite(f'{ROOT}/runs/kb_eval/overlays/{p}.jpg', K.draw(im, r))
        return r
    except Exception as e:
        return {'error': repr(e)}

if __name__ == '__main__':
    main()
