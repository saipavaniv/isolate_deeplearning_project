"""Microbiologist-style reasoning on top of the measured plate (added on top; never changes the measurements).

  zone_shape_findings(result, ids)  -> synergy 'keyhole' / bridge (ESBL double-disk synergy),
                                       D-zone flattening (inducible clindamycin resistance), irregular zones
  sir_probabilities(d_mm, kind, bp, err_model) -> P(S), P(I), P(R) from the measured error distribution
  mechanism_probabilities(zones, species, model) -> P(ESBL), P(AmpC), P(carbapenemase) + top drivers

`ids` maps disk id -> antibiotic code (from the fixed SIRscan layout, OCR, or the user picking in the app)."""
import numpy as np, json, math

CEPHALOSPORINS = {'CPD', 'CRO', 'CTX', 'CAZ', 'FEP', 'CXM', 'CPM', 'CFM', 'ATM'}   # incl. aztreonam (monobactam)
INHIBITOR_COMBOS = {'AMC', 'AUG', 'SAM', 'TZP', 'TPZ'}                               # clavulanate / tazobactam / sulbactam
CLINDAMYCIN = {'DA', 'CD', 'CLI', 'CC'}; ERYTHROMYCIN = {'E', 'ERY', 'EM'}

def _ang_diff(a, b): return abs((a - b + 180) % 360 - 180)

def _shape(d):
    z = d['inner']; r = np.array(z['ray_edge_mm'], float); off = np.array(z.get('ray_edge_offplate', [False] * len(r)))
    angs = np.arange(len(r)) * (360 / len(r))
    nb = d.get('neighbours', [])
    toward = np.zeros(len(r), bool)
    for n in nb: toward |= np.array([_ang_diff(a, n['angle_deg']) < 35 for a in angs])
    free = ~toward & ~off
    base = float(np.median(r[free])) if free.sum() >= 8 else float(np.median(r))
    return r, angs, base, free

def zone_shape_findings(result, ids):
    """Returns a list of human-readable findings with evidence numbers."""
    out = []
    byid = {d['id']: d for d in result['disks']}
    for d in result['disks']:
        if d['inner']['kind'] == 'no_zone' and not d.get('neighbours'): continue
        r, angs, base, free = _shape(d)
        a = ids.get(d['id'], '').upper()
        for n in d.get('neighbours', []):
            b = ids.get(n['id'], '').upper()
            sel = np.array([_ang_diff(x, n['angle_deg']) < 12 for x in angs])
            reach = float(np.median(r[sel])) if sel.any() else n['clear_reach_mm']
            ext = reach - base
            # 1) synergy / keyhole: a cephalosporin zone stretched towards a beta-lactamase inhibitor disk
            if a in CEPHALOSPORINS and b in INHIBITOR_COMBOS and (ext > max(2.0, 0.2 * base) or (n['bridged'] and base < 0.4 * n['centre_distance_mm'])):
                out.append(dict(type='synergy_keyhole', disk=d['id'], antibiotic=a, toward=n['id'], toward_antibiotic=b,
                                extension_mm=round(ext, 1), bridged=n['bridged'],
                                meaning='Zone enhanced towards the inhibitor disk (double-disk synergy): classic phenotype of an ESBL. '
                                        'Confirm with a combination-disk test.'))
            # 2) D-zone: clindamycin zone flattened on the side facing erythromycin
            if a in CLINDAMYCIN and b in ERYTHROMYCIN and base > 8 and ext < -max(2.0, 0.2 * base):
                out.append(dict(type='D_zone', disk=d['id'], antibiotic=a, toward=n['id'], toward_antibiotic=b, flattening_mm=round(-ext, 1),
                                meaning='Clindamycin zone flattened next to erythromycin (D-test positive): inducible MLSb resistance - '
                                        'report clindamycin as resistant.'))
        # 3) irregular zone (swarming, mixed culture, uneven inoculum)
        if free.sum() >= 12 and base > 8:
            cv = float(np.std(r[free]) / max(base, 1e-6))
            if cv > 0.18:
                out.append(dict(type='irregular_zone', disk=d['id'], antibiotic=a, irregularity=round(cv, 2),
                                meaning='Zone edge is uneven: check for swarming, a mixed culture or an uneven lawn before reporting.'))
    return out

# ------------------------------------------------------------------ probabilities
def sir_probabilities(d_mm, kind, bp, err):
    """err: {'measured': sorted residuals (pred - true, mm), 'no_zone': list of true mm when we said 6}"""
    if bp is None or d_mm is None: return None
    S, R = bp['S'], bp['R']
    if kind == 'no_zone':
        t = np.array(err['no_zone'])
    else:
        e = np.array(err['measured_overlap' if kind == 'overlap' else 'measured'])
        t = d_mm - e
    pS = float(np.mean(t >= S)); pR = float(np.mean(t < R)); pI = max(0.0, 1 - pS - pR)
    call = max((('S', pS), ('I', pI), ('R', pR)), key=lambda x: x[1])
    return dict(S=round(pS, 3), I=round(pI, 3), R=round(pR, 3), call=call[0], confidence=round(call[1], 3),
                needs_review=call[1] < 0.9)

# ------------------------------------------------------------------ mechanisms
def mechanism_probabilities(zones, species, model, shape=None):
    """zones: {abbrev: diameter_mm}; species: free text; shape: {'syn_ext_mm': ..}; model: mechanism_model.json"""
    shape = shape or {}
    res = {}
    for mech, m in model['heads'].items():
        x, imputed = [], set()
        for f in m['features']:
            if f.startswith('zone_'):
                v = zones.get(f[5:])
                if v is None: imputed.add(f)
                x.append(model['impute'][f] if v is None else float(v))
            elif f.startswith('genus_'):
                x.append(1.0 if _genus(species) == f[6:] else 0.0)
            else:
                x.append(float(shape.get(f, model['impute'].get(f, 0.0))))
        x = np.array(x, float)
        z = (x - np.array(m['mean'])) / np.array(m['scale'])
        contrib = z * np.array(m['coef'])
        p = 1 / (1 + math.exp(-(contrib.sum() + m['intercept'])))
        top = [i for i in np.argsort(-np.abs(contrib)) if m['features'][i] not in imputed][:3]   # only real measurements explain
        res[mech] = dict(probability=round(p, 3), flag=bool(p >= m['threshold']),
                         missing=sorted(f[5:] for f in imputed),
                         drivers=[dict(feature=m['features'][i], value=round(float(x[i]), 1),
                                       effect='raises' if contrib[i] > 0 else 'lowers') for i in top],
                         validated=dict(cv_auc=m['cv_auc'], sensitivity=m['cv_sens'], specificity=m['cv_spec']))
    return res

def _genus(s):
    s = (s or '').lower()
    for k, v in (('coli', 'ecoli'), ('klebsiella', 'klebsiella'), ('pneumoniae', 'klebsiella'), ('enterobacter', 'ampc_chromosomal'),
                 ('citrobacter', 'ampc_chromosomal'), ('serratia', 'ampc_chromosomal'), ('morganella', 'ampc_chromosomal'),
                 ('hafnia', 'ampc_chromosomal'), ('proteus', 'proteus')):
        if k in s: return v
    return 'other'
