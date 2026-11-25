"""Train + validate the resistance-mechanism predictor and the S/I/R probability model.

Inputs : model measurements of every plate (runs/kb_full/<plate>.json, made by kb_measure_all in this file),
         lab labels (data/kb/plates.csv), scanner truth (data/kb/gt_geometry.json).
Outputs: runs/reasoning/mechanism_model.json, runs/reasoning/error_model.json, runs/reasoning/report.json
Validation: (a) 5x repeated 5-fold CV on all plates, (b) the fixed train/test split used everywhere else.
Compared against EUCAST-style screening rules a microbiologist would apply by hand.
Usage: python ml/mech_train.py [results_dir]"""
import os, sys, json, glob
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..'); sys.path.insert(0, HERE)
from splits import kb_split
import kb_reasoning as KR

# fixed SIRscan panel layout (verified: 98.6 % of 2,339 disks match the lab table)
LAYOUT = {(0, 0): 'AM10', (0, 1): 'FEP', (0, 2): 'FOX', (0, 3): 'MEM', (1, 0): 'CPD', (1, 1): 'AMC', (1, 2): 'CRO', (1, 3): 'TPZ',
          (2, 0): 'CAZ', (2, 3): 'CN', (3, 0): 'ETP', (3, 1): 'CIP', (3, 2): 'PEF', (3, 3): 'SXT'}
CELL = 256

def plate_zones(res, cal):
    zones, ids = {}, {}
    for d in res['disks']:
        c = (int(d['y'] // CELL), int(d['x'] // CELL))
        if c not in LAYOUT: continue
        ab = LAYOUT[c]; ids[d['id']] = ab
        k = d['inner']['kind']
        zones[ab] = 6.0 if k == 'no_zone' else round(cal['a'] * d['inner']['diameter_mm'] + cal['b'], 1)
    return zones, ids

def shape_features(res, ids):
    f = KR.zone_shape_findings(res, ids)
    ext = [x['extension_mm'] for x in f if x['type'] == 'synergy_keyhole']
    # continuous version for the model: max extension of any cephalosporin towards AMC
    best = 0.0
    for d in res['disks']:
        a = ids.get(d['id'])
        if a not in KR.CEPHALOSPORINS: continue
        r, angs, base, free = KR._shape(d)
        for n in d.get('neighbours', []):
            if ids.get(n['id']) in KR.INHIBITOR_COMBOS:
                sel = np.array([KR._ang_diff(x, n['angle_deg']) < 12 for x in angs])
                if sel.any(): best = max(best, float(np.median(r[sel])) - base)
    return dict(syn_ext_mm=best, syn_flag=float(bool(ext))), f

def auc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if len(set(y)) == 2 else float('nan')

def sens_spec(y, yhat):
    y, yhat = np.asarray(y, bool), np.asarray(yhat, bool)
    return float((yhat & y).sum() / max(y.sum(), 1)), float((~yhat & ~y).sum() / max((~y).sum(), 1))

def main():
    rdir = sys.argv[1] if len(sys.argv) > 1 else f'{ROOT}/runs/kb_full'
    if not os.path.isdir(rdir) or len(glob.glob(f'{rdir}/*.json')) < 200:     # measure every plate once (~8 min)
        import cv2, kb_measure as K
        os.makedirs(rdir, exist_ok=True)
        imgs = sorted(glob.glob(f'{ROOT}/data/kb/images/*.jpg'))
        for i, f in enumerate(imgs):
            p = os.path.basename(f)[:-4]
            if os.path.exists(f'{rdir}/{p}.json'): continue
            json.dump(K.analyse(cv2.imread(f), seg_weights=f'{ROOT}/runs/kb_seg/best.pt'), open(f'{rdir}/{p}.json', 'w'), default=float)
            if i % 25 == 0: print(f'measuring plates {i}/{len(imgs)}', flush=True)
    out = f'{ROOT}/runs/reasoning'; os.makedirs(out, exist_ok=True)
    D = f'{ROOT}/data/kb'
    cal = json.load(open(f'{ROOT}/runs/kb_eval/calibration.json'))
    gt = json.load(open(f'{D}/gt_geometry.json'))
    labs = pd.read_csv(f'{D}/plates.csv'); labs['plate'] = labs.plate.astype(str)
    split = kb_split(sorted(p for p in gt if 'disks' in gt[p]))
    rows, resid, nozone, findings_all = [], [], [], {}
    from scipy.optimize import linear_sum_assignment
    for f in sorted(glob.glob(f'{rdir}/*.json')):
        p = os.path.basename(f)[:-5]
        if p not in gt or gt[p].get('reg_score', 0) <= 0.5: continue
        res = json.load(open(f))
        if 'error' in res: continue
        zones, ids = plate_zones(res, cal)
        sf, findings = shape_features(res, ids); findings_all[p] = findings
        lab = labs[labs.plate == p]
        if len(lab) == 0: continue
        lab = lab.iloc[0]
        rows.append(dict(plate=p, split=split[p], species=str(lab.species), genus=KR._genus(str(lab.species)),
                         esbl=str(lab.esbl).lower().strip(), ampc=str(lab.ampc).lower().strip(), carb=str(lab.carbapenemase).lower().strip(),
                         **{f'zone_{k}': v for k, v in zones.items()}, **sf))
        # residuals for the S/I/R probability model (model vs scanner reading of the same disk)
        G = [g for g in gt[p]['disks'] if g.get('coverage', 0) >= 0.6]
        if G and res['disks']:
            M = np.array([[np.hypot(d['x'] - g['cx'], d['y'] - g['cy']) for d in res['disks']] for g in G])
            for a, b in zip(*linear_sum_assignment(M)):
                if M[a, b] > 75: continue
                d = res['disks'][b]; t = G[a]['overlay_mm']; k = d['inner']['kind']
                pred = 6.0 if k == 'no_zone' else cal['a'] * d['inner']['diameter_mm'] + cal['b']
                resid.append(dict(plate=p, split=split[p], kind=k, overlap=d['inner']['rays_overlap'] > 0.15,
                                  pred=pred, truth=t))
    df = pd.DataFrame(rows); R = pd.DataFrame(resid)
    df.to_csv(f'{out}/plate_features.csv', index=False)
    report = dict(plates=int(len(df)))

    # ---------------- S/I/R probability (error) model: fitted on TRAIN plates, checked on TEST plates
    tr = R[R.split == 'train']
    err = dict(measured=sorted((tr[(tr.kind == 'measured') & ~tr.overlap].pred - tr[(tr.kind == 'measured') & ~tr.overlap].truth).round(2).tolist()),
               measured_overlap=sorted((tr[(tr.kind == 'measured') & tr.overlap].pred - tr[(tr.kind == 'measured') & tr.overlap].truth).round(2).tolist()),
               no_zone=sorted(tr[tr.kind == 'no_zone'].truth.round(2).tolist()))
    json.dump(err, open(f'{out}/error_model.json', 'w'))
    # calibration check: P(zone < 18 mm), P(< 22), P(< 25) etc. against the scanner truth on TEST plates
    te = R[(R.split == 'test') & (R.kind != 'lower_bound')]
    pr, ob, hard = [], [], []
    for bp in (12, 15, 18, 21, 25):                           # spread of real-world breakpoints
        for _, r in te.iterrows():
            kind = 'overlap' if (r.kind == 'measured' and r.overlap) else r.kind
            P = KR.sir_probabilities(r.pred, kind, dict(S=bp, R=bp), err)
            pr.append(P['R']); ob.append(float(r.truth < bp)); hard.append(float(r.pred < bp))
    pr, ob, hard = map(np.array, (pr, ob, hard))
    bins = np.linspace(0, 1, 6); rel = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (pr >= lo) & (pr < hi + (hi == 1))
        if m.sum(): rel.append(dict(predicted=f'{lo:.1f}-{hi:.1f}', n=int(m.sum()), mean_pred=round(float(pr[m].mean()), 3), observed=round(float(ob[m].mean()), 3)))
    conf = np.maximum(pr, 1 - pr)
    sure = conf >= 0.9
    report['sir_probability'] = dict(brier_probabilistic=round(float(np.mean((pr - ob) ** 2)), 4), brier_hard_call=round(float(np.mean((hard - ob) ** 2)), 4),
                                     reliability=rel, share_confident_090=round(float(sure.mean()), 3),
                                     accuracy_when_confident=round(float(((pr[sure] >= 0.5) == (ob[sure] == 1)).mean()), 4),
                                     accuracy_when_flagged=round(float(((pr[~sure] >= 0.5) == (ob[~sure] == 1)).mean()), 4) if (~sure).any() else None)

    # ---------------- mechanism models
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import RepeatedStratifiedKFold
    zone_cols = [c for c in df.columns if c.startswith('zone_')]
    df[zone_cols] = df[zone_cols].fillna(df[zone_cols].median())
    for g in ('ecoli', 'klebsiella', 'ampc_chromosomal', 'proteus'): df[f'genus_{g}'] = (df.genus == g).astype(float)
    base_feats = zone_cols + [c for c in df.columns if c.startswith('genus_')]
    full_feats = base_feats + ['syn_ext_mm']
    targets = dict(esbl='esbl', ampc='ampc', carbapenemase='carb')
    # EUCAST-style screening rules (what a microbiologist would apply by hand)
    rules = dict(esbl=lambda d: (d.zone_CRO < 21) | (d.zone_CAZ < 22) | (d.zone_CPD < 21),
                 ampc=lambda d: (d.zone_FOX < 19) & ((d.zone_CAZ < 22) | (d.zone_CRO < 21)),
                 carbapenemase=lambda d: (d.zone_MEM < 28))
    heads, report['mechanisms'] = {}, {}
    for mech, col in targets.items():
        m = df[df[col].isin(['yes', 'no'])].reset_index(drop=True)
        y = (m[col] == 'yes').values.astype(int)
        res_m = dict(n=int(len(m)), positives=int(y.sum()))
        if y.sum() < 8 or (len(y) - y.sum()) < 8:
            res_m['skipped'] = 'too few labelled examples'; report['mechanisms'][mech] = res_m; continue
        rs = rules[mech](m).values
        res_m['eucast_screen_rule'] = dict(zip(('sensitivity', 'specificity'), map(lambda v: round(v, 3), sens_spec(y, rs))))
        for name, feats in (('zones_only', base_feats), ('zones_plus_shape', full_feats)):
            X = m[feats].values.astype(float)
            cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)
            oof = np.zeros((5, len(y))); cnt = np.zeros((5, len(y)))
            for k, (a, b) in enumerate(cv.split(X, y)):
                sc = StandardScaler().fit(X[a]); lr = LogisticRegression(C=0.3, class_weight='balanced', max_iter=2000).fit(sc.transform(X[a]), y[a])
                oof[k // 5, b] = lr.predict_proba(sc.transform(X[b]))[:, 1]
            s = oof.mean(0)
            # operating point: keep the rule's sensitivity (screening must not miss), maximise specificity
            # never less sensitive than the hand rule a lab would use (missing a carbapenemase is the costly error)
            target_sens = max(0.9, res_m['eucast_screen_rule']['sensitivity'] - 1e-9)
            ths = np.unique(s); best = None
            for t in ths[::-1]:
                se, sp = sens_spec(y, s >= t)
                if se >= target_sens: best = (t, se, sp); break
            t, se, sp = best if best else (0.5, *sens_spec(y, s >= 0.5))
            # fixed split as a second view
            trm, tem = (m.split == 'train').values, (m.split == 'test').values
            sc = StandardScaler().fit(X[trm]); lr = LogisticRegression(C=0.3, class_weight='balanced', max_iter=2000).fit(sc.transform(X[trm]), y[trm])
            st = lr.predict_proba(sc.transform(X[tem]))[:, 1]
            res_m[name] = dict(cv_auc=round(auc(y, s), 3), threshold=round(float(t), 3), cv_sensitivity=round(se, 3), cv_specificity=round(sp, 3),
                               test_split_auc=round(auc(y[tem], st), 3), test_split_n=int(tem.sum()))
        report['mechanisms'][mech] = res_m
        # final model on all labelled plates, exported as plain JSON (no pickle, runs anywhere)
        best_name = 'zones_plus_shape' if res_m['zones_plus_shape']['cv_auc'] >= res_m['zones_only']['cv_auc'] else 'zones_only'
        feats = full_feats if best_name == 'zones_plus_shape' else base_feats
        X = m[feats].values.astype(float); sc = StandardScaler().fit(X)
        lr = LogisticRegression(C=0.3, class_weight='balanced', max_iter=2000).fit(sc.transform(X), y)
        heads[mech] = dict(features=feats, mean=sc.mean_.tolist(), scale=sc.scale_.tolist(), coef=lr.coef_[0].tolist(),
                           intercept=float(lr.intercept_[0]), threshold=res_m[best_name]['threshold'],
                           cv_auc=res_m[best_name]['cv_auc'], cv_sens=res_m[best_name]['cv_sensitivity'], cv_spec=res_m[best_name]['cv_specificity'],
                           variant=best_name)
    impute = {c: float(df[c].median()) for c in full_feats}
    json.dump(dict(heads=heads, impute=impute, layout={f'{k[0]},{k[1]}': v for k, v in LAYOUT.items()},
                   note='Decision support only: confirm mechanisms with combination-disk / PCR tests.'),
              open(f'{out}/mechanism_model.json', 'w'), indent=1)
    # synergy finding vs ESBL label
    e = df[df.esbl.isin(['yes', 'no'])]; ye = (e.esbl == 'yes').values
    report['synergy_keyhole_vs_esbl'] = dict(auc_of_extension=round(auc(ye.astype(int), e.syn_ext_mm.values), 3),
                                             flag_sens_spec=list(map(lambda v: round(v, 3), sens_spec(ye, e.syn_flag.values > 0))),
                                             plates_flagged=int((e.syn_flag > 0).sum()))
    json.dump(report, open(f'{out}/report.json', 'w'), indent=1)
    print(json.dumps(report, indent=1))

if __name__ == '__main__':
    main()
