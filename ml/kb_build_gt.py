"""Batch: build Kirby-Bauer ground truth from SIRscan overlays.
Output data/kb/gt_geometry.json : per plate -> disks with centre, zone radius (px in 1024 original), matched antibiotic + table mm.
Usage: python ml/kb_build_gt.py [n_workers]"""
import json, os, sys, glob
import numpy as np, pandas as pd
import cv2
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, os.path.dirname(__file__))
from kb_extract_gt import process

ROOT = os.path.join(os.path.dirname(__file__), '..', 'data', 'kb')

def one(pid):
    try:
        return pid, process(f'{ROOT}/images/{pid}.jpg', f'{ROOT}/overlays/{pid}.jpg')
    except Exception as e:
        return pid, {'error': repr(e)}

def _init():
    cv2.setNumThreads(1)

if __name__ == '__main__':
    from _awake import keep_awake; keep_awake()
    import time, cv2
    from concurrent.futures import ProcessPoolExecutor
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else max(1, (os.cpu_count() or 2) - 1)
    cache = f'{ROOT}/_gt_cache_v3'; os.makedirs(cache, exist_ok=True)
    pids = sorted(os.path.basename(f)[:-4] for f in glob.glob(f'{ROOT}/images/*.jpg'))
    todo = [p for p in pids if not os.path.exists(f'{cache}/{p}.json')]
    print(f'{len(todo)} plates to process with {nw} workers', flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(nw, initializer=_init) as ex:
        for i, (pid, d) in enumerate(ex.map(one, todo)):
            json.dump(d, open(f'{cache}/{pid}.json', 'w'))
            if i % 10 == 0: print(f'  {i+1}/{len(todo)}  {time.time()-t0:.0f}s', flush=True)
    raw = {p: json.load(open(f'{cache}/{p}.json')) for p in pids}
    z = pd.read_csv(f'{ROOT}/zones_table.csv')
    z['mm'] = pd.to_numeric(z.zone_mm, errors='coerce')
    # global calibration px/mm from all confident circles matched by rank (first pass: 8.09 prior)
    PXMM = 8.09
    out = {}
    for pid, d in raw.items():
        if 'error' in d: out[pid] = d; continue
        t = z[z.plate == pid].reset_index(drop=True)
        ds = d['disks']
        if len(ds) and len(t):
            pred = np.array([2 * k['zone_r_px'] / PXMM if k['zone_r_px'] else 6 for k in ds])
            tm = t.mm.fillna(6).values
            C = np.abs(pred[:, None] - tm[None, :])
            ri, ci = linear_sum_assignment(C)
            for a, b in zip(ri, ci):
                ds[a].update(abbrev=t.abbrev[b], table_mm=None if np.isnan(t.mm[b]) else float(t.mm[b]),
                             interp=t.interp[b], overlay_mm=round(float(pred[a]), 2),
                             ambiguous=int((np.abs(tm - tm[b]) < 0.5).sum() > 1))
        # the per-plate Word tables are sometimes from a different plate than the photo: flag consistency
        mm = [abs(k['overlay_mm'] - k['table_mm']) for k in ds if k.get('table_mm') is not None]
        d['table_consistent'] = bool(mm) and float(np.mean(np.array(mm) <= 1.5)) >= 0.8
        out[pid] = d
    json.dump(out, open(f'{ROOT}/gt_geometry.json', 'w'), indent=1)
    # report
    err = [k['overlay_mm'] - k['table_mm'] for d in out.values() if 'disks' in d for k in d['disks'] if k.get('table_mm')]
    err = np.array(err)
    nd = [len(d.get('disks', [])) for d in out.values()]
    print('plates', len(out), 'disks/plate', pd.Series(nd).value_counts().to_dict())
    print('overlay vs table mm: MAE %.3f  |err|<=1mm %.1f%%  max %.2f' % (np.abs(err).mean(), 100 * (np.abs(err) <= 1).mean(), np.abs(err).max()))
    print('plates whose Word table matches the photo:', sum(d.get('table_consistent', False) for d in out.values()), '/', len(out))
    print('reg scores min', min(d.get('reg_score', 0) for d in out.values()))
