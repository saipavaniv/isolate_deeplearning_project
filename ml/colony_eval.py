"""Evaluate colony counting.
1. VAL plates: choose the detection-confidence threshold that minimises count error (consensus included).
2. TEST plates (never seen in training or tuning): full pipeline, compare with the hand-annotated count.
Also runs the AGAR sample images (different lab / camera) as an out-of-domain check.
Writes runs/colony_eval/{metrics.json, per_image.csv, overlays/*.jpg} and runs/colony_det/count_config.json
Usage: python ml/colony_eval.py [weights=runs/colony_det/weights/best.pt]"""
import os, sys, json, glob
import cv2, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..'); sys.path.insert(0, HERE)
import colony_count as C

def passes_raw(model, img, n_passes=4):
    cx, cy, R, found = C.find_plate(img)
    H, W = img.shape[:2]; sc = C.NORM_PLATE / (2 * R) if found else 1280 / max(H, W)
    im = cv2.resize(img, (round(W * sc), round(H * sc)), interpolation=cv2.INTER_AREA); h, w = im.shape[:2]
    out = []
    for k, fl in C.D4[:n_passes]:
        B, S = C.detect_once(model, C._tf(im, k, fl), 0.05)
        out.append((C._inv_boxes(B, k, fl, (h, w)), S))
    return out, (cx * sc, cy * sc, R * sc, found)

def count_at(raw, plate, thr):
    ps = [(B[S >= thr], S[S >= thr]) for B, S in raw]
    col = C.fuse(ps)
    cx, cy, R, found = plate
    if found:
        col = [c for c in col if np.hypot((c['box'][0] + c['box'][2]) / 2 - cx, (c['box'][1] + c['box'][3]) / 2 - cy) < 0.97 * R]
    return len(col)

def metrics(df):
    e = df.pred - df.truth; ae = e.abs(); rel = ae / df.truth.clip(lower=1)
    return dict(images=int(len(df)), MAE=round(float(ae.mean()), 2), median_AE=round(float(ae.median()), 1),
                MAPE_pct=round(float(100 * rel.mean()), 2), bias=round(float(e.mean()), 2),
                within_5pct=round(float((rel <= 0.05).mean()), 3), within_10pct=round(float((rel <= 0.10).mean()), 3),
                within_1_or_5pct=round(float(((ae <= 1) | (rel <= 0.05)).mean()), 3),
                pearson_r=round(float(np.corrcoef(df.pred, df.truth)[0, 1]), 4) if len(df) > 2 else None)

def main():
    w = sys.argv[1] if len(sys.argv) > 1 else f'{ROOT}/runs/colony_det/weights/best.pt'
    D = f'{ROOT}/data/colony'; out = f'{ROOT}/runs/colony_eval'; os.makedirs(f'{out}/overlays', exist_ok=True)
    sp = pd.read_csv(f'{D}/splits.csv')
    model = C.load(w)
    # 1) tune on val
    val = sp[sp.split == 'val']; thrs = np.round(np.arange(0.10, 0.71, 0.025), 3)
    tab = []
    for i, r in enumerate(val.itertuples()):
        raw, plate = passes_raw(model, cv2.imread(f'{D}/images/{r.image}'))
        tab.append([count_at(raw, plate, t) for t in thrs])
        print(f'val {i+1}/{len(val)}', flush=True)
    tab = np.array(tab); truth = val.n_boxes.values[:, None]
    mae = np.abs(tab - truth).mean(0); mape = (np.abs(tab - truth) / np.maximum(truth, 1)).mean(0)
    best = float(thrs[int(np.argmin(mape + mae / max(truth.mean(), 1)))])
    cfg = dict(conf=best, val_MAE_at_best=round(float(mae[thrs == best][0]), 2), val_MAPE_at_best=round(float(100 * mape[thrs == best][0]), 2),
               sweep={str(t): round(float(m), 2) for t, m in zip(thrs, mae)})
    json.dump(cfg, open(f'{ROOT}/runs/colony_det/count_config.json', 'w'), indent=1)
    print('chosen confidence threshold', best, flush=True)
    # 2) test
    rows = []
    test = sp[sp.split == 'test']
    for i, r in enumerate(test.itertuples()):
        img = cv2.imread(f'{D}/images/{r.image}')
        res = C.count(img, w, conf=best)
        rows.append(dict(image=r.image, species=r.species, background=r.background, truth=int(r.n_boxes), pred=res['count'],
                         passes=res['passes_used'], per_pass=res['per_pass_counts'], ci_lo=res['poisson_ci95'][0], ci_hi=res['poisson_ci95'][1],
                         agreement=res['mean_agreement'], plate_found=res['plate']['found']))
        if i % 4 == 0: cv2.imwrite(f'{out}/overlays/{r.image}', C.draw(img, res))
        print(f'test {i+1}/{len(test)} {r.image}: truth {r.n_boxes} pred {res["count"]} ({res["passes_used"]} passes)', flush=True)
    if not rows: print('no test images'); return
    df = pd.DataFrame(rows); df.to_csv(f'{out}/per_image.csv', index=False)
    M = dict(test=metrics(df), by_background={b: metrics(g) for b, g in df.groupby('background')},
             by_range={k: metrics(g) for k, g in df.groupby(pd.cut(df.truth, [0, 30, 100, 300, 2000], labels=['<30', '30-100', '100-300', '>300'])) if len(g)},
             truth_inside_poisson_ci=round(float(((df.truth >= df.ci_lo) & (df.truth <= df.ci_hi)).mean()), 3),
             mean_passes=round(float(df.passes.mean()), 2), confidence_threshold=best)
    # 3) AGAR samples (other lab) - only those with a numeric count
    ag = []
    for j in glob.glob(f'{D}/agar_samples/**/*.json', recursive=True):
        m = json.load(open(j))
        if m.get('colonies_number', -1) < 0: continue
        img = cv2.imread(j[:-5] + '.jpg'); res = C.count(img, w, conf=best)
        ag.append(dict(image=os.path.basename(j), truth=int(m['colonies_number']), pred=res['count']))
    if ag: M['AGAR_out_of_domain'] = metrics(pd.DataFrame(ag))
    json.dump(M, open(f'{out}/metrics.json', 'w'), indent=1)
    print(json.dumps(M, indent=1))

if __name__ == '__main__':
    main()
