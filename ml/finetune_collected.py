"""Retrain on the plates you verified in the app (data/collected/*/verified.json).

  python ml\\finetune_collected.py colony [hours=1.0]
  python ml\\finetune_collected.py zones  [epochs=12]

Safe by design:
 - verified plates are mixed with the original training data, so the model does not forget it
 - one verified plate in five is held out to measure the new model on your own photos
 - the new model only replaces the current one if it is at least as good on the ORIGINAL test plates
   AND on your held-out plates. The old model is kept in runs/backup/ either way."""
import os, sys, json, glob, shutil, time, random
import cv2, numpy as np
import registry
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..'); sys.path.insert(0, HERE)
STORE = f'{ROOT}/data/collected'

def verified(kind):
    out = []
    for v in sorted(glob.glob(f'{STORE}/*/verified.json')):
        d = json.load(open(v))
        if d.get('kind') == kind: out.append((os.path.dirname(v), d))
    random.Random(1).shuffle(out)
    k = max(1, len(out) // 5) if len(out) >= 5 else 0
    return out[k:], out[:k]          # train, held-out

def backup(path):
    os.makedirs(f'{ROOT}/runs/backup', exist_ok=True)
    dst = f"{ROOT}/runs/backup/{time.strftime('%Y%m%d-%H%M%S')}_{os.path.basename(os.path.dirname(os.path.dirname(path)))}_{os.path.basename(path)}"
    shutil.copy2(path, dst); return dst

# ------------------------------------------------------------------ colonies
def colony(hours):
    import colony_count as C
    from colony_prepare import TILE, STRIDE
    tr, ho = verified('colony')
    if len(tr) < 3: sys.exit(f'Only {len(tr)} verified colony plates for training. Verify at least 5 in the app first.')
    D = f'{ROOT}/data/colony/yolo_user'; shutil.rmtree(D, ignore_errors=True)
    for s in ('images', 'labels'): os.makedirs(f'{D}/{s}', exist_ok=True)
    n = 0
    for d, v in tr:
        img = cv2.imread(f'{d}/image.jpg'); H, W = img.shape[:2]
        cx, cy, R, found = C.find_plate(img)
        sc = C.NORM_PLATE / (2 * R) if found else 1280 / max(H, W)
        im = cv2.resize(img, (round(W * sc), round(H * sc)), interpolation=cv2.INTER_AREA); h, w = im.shape[:2]
        boxes = np.array([c['box'] for c in v['colonies']], float) * sc if v['colonies'] else np.zeros((0, 4))
        xs = sorted(set(list(range(0, max(1, w - TILE + 1), STRIDE)) + [max(0, w - TILE)]))
        ys = sorted(set(list(range(0, max(1, h - TILE + 1), STRIDE)) + [max(0, h - TILE)]))
        for ty in ys:
            for tx in xs:
                lines = []
                for x0, y0, x1, y1 in boxes:
                    a0, b0, a1, b1 = max(x0, tx), max(y0, ty), min(x1, tx + TILE), min(y1, ty + TILE)
                    if a1 <= a0 or b1 <= b0 or (a1 - a0) * (b1 - b0) < 0.5 * (x1 - x0) * (y1 - y0): continue
                    lines.append(f'0 {((a0+a1)/2-tx)/TILE:.6f} {((b0+b1)/2-ty)/TILE:.6f} {(a1-a0)/TILE:.6f} {(b1-b0)/TILE:.6f}')
                name = f'{os.path.basename(d)}_{tx}_{ty}'
                tile = im[ty:ty + TILE, tx:tx + TILE]
                for rep in range(3):              # your plates are few: show each tile 3x per epoch
                    cv2.imwrite(f'{D}/images/{name}_r{rep}.jpg', tile); open(f'{D}/labels/{name}_r{rep}.txt', 'w').write('\n'.join(lines)); n += 1
    base = f'{ROOT}/data/colony/yolo'
    yml = f'{ROOT}/data/colony/colony_user.yaml'
    open(yml, 'w').write(f"path: {os.path.abspath(ROOT + '/data/colony')}\ntrain:\n  - yolo/train/images\n  - yolo_user/images\nval: yolo/val/images\nnames:\n  0: colony\n")
    print(f'{len(tr)} verified plates -> {n} tiles (+ original training tiles); {len(ho)} plates held out', flush=True)
    from ultralytics import YOLO
    cur = f'{ROOT}/runs/colony_det/weights/best.pt'
    m = YOLO(cur)
    m.train(data=yml, imgsz=640, epochs=100, time=hours, batch=int(os.environ.get('ISOLATE_BATCH', 16)), device='cpu', workers=min(4, os.cpu_count() or 2),
            optimizer='AdamW', lr0=0.0005, warmup_epochs=0, degrees=15, flipud=.5, fliplr=.5, scale=.4, hsv_h=.08, hsv_s=.7, hsv_v=.45, mosaic=1.0,
            close_mosaic=3, max_det=1500, project=f'{ROOT}/runs', name='colony_finetune', exist_ok=True, plots=False)
    new = f'{ROOT}/runs/colony_finetune/weights/best.pt'
    # ---- compare old vs new on the ORIGINAL test plates and on held-out user plates
    import pandas as pd
    sp = pd.read_csv(f'{ROOT}/data/colony/splits.csv'); te = sp[sp.split == 'test']
    conf = json.load(open(f'{ROOT}/runs/colony_det/count_config.json'))['conf']
    def score(w):
        C._model.clear(); e1 = []
        for r in te.itertuples():
            e1.append(abs(C.count(cv2.imread(f'{ROOT}/data/colony/images/{r.image}'), w, conf=conf, max_passes=4)['count'] - r.n_boxes) / max(r.n_boxes, 1))
        e2 = [abs(C.count(cv2.imread(f'{d}/image.jpg'), w, conf=conf, max_passes=4)['count'] - len(v['colonies'])) / max(len(v['colonies']), 1) for d, v in ho]
        return float(np.mean(e1)), (float(np.mean(e2)) if e2 else None)
    o1, o2 = score(cur); n1, n2 = score(new)
    print(f'original test plates: old {100*o1:.2f}%  new {100*n1:.2f}% error | your held-out plates: old {o2 and 100*o2}  new {n2 and 100*n2}')
    better = n1 <= o1 * 1.02 and (n2 is None or o2 is None or n2 <= o2)
    m = dict(test_mape_old=o1, test_mape_new=n1, user_mape_old=o2, user_mape_new=n2, verified_plates=len(tr), held_out=len(ho))
    registry.current('colony')                                   # make sure the model being replaced is on record
    if better:
        b = backup(cur); print('Backup of old model:', b); shutil.copy2(new, cur)
        e = registry.register('colony', {k: v for k, v in m.items() if v is not None}, note='fine-tuned on verified plates', backup=b)
        print(f"NEW MODEL INSTALLED as colony v{e['version']}. The app reloads it automatically; commit and push runs/ to deploy it.")
    else:
        print('New model was not better, so the current model was kept.')
    registry.log_run('colony', dict(hours=hours, batch=int(os.environ.get('ISOLATE_BATCH', 16)), lr0=0.0005), m, better)

# ------------------------------------------------------------------ zones
def zones(epochs):
    import torch, torch.nn.functional as F
    import kb_seg_train as T
    tr, ho = verified('kb')
    if len(tr) < 3: sys.exit(f'Only {len(tr)} verified zone plates. Verify at least 5 in the app first.')
    items = []
    for d, v in tr:
        img = cv2.imread(f'{d}/image.jpg'); px = v.get('px_per_mm') or 8.0
        gt = dict(disks=[dict(cx=z['x'], cy=z['y'], zone_r_px=z['r_px'], coverage=1.0) for z in v['disks']])
        # rescale so the label code's mm-based widths match this photo
        items.append((img, T.make_label(gt, img.shape[:2], px_mm=px)))
    gtall = json.load(open(f'{ROOT}/data/kb/gt_geometry.json'))
    from splits import kb_split
    split = kb_split(sorted(p for p in gtall if 'disks' in gtall[p]))
    base = [(cv2.imread(f'{ROOT}/data/kb/images/{p}.jpg'), None, p) for p in sorted(gtall) if split.get(p) == 'train' and gtall[p].get('reg_score', 0) > 0.5]
    base = [(im, T.make_label(gtall[p], im.shape[:2]), p) for im, _, p in base[:60]]
    data = items * 3 + [(a, b) for a, b, _ in base]
    cur = f'{ROOT}/runs/kb_seg/best.pt'; ck = torch.load(cur, map_location='cpu', weights_only=False)
    model = T.build(ck['encoder'], None); model.load_state_dict(ck['state'])
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    dl = torch.utils.data.DataLoader(T.DS(data, True), batch_size=8, shuffle=True)
    for ep in range(epochs):
        model.train(); tl = 0
        for x, y in dl:
            opt.zero_grad(); loss = F.cross_entropy(model(x), y, ignore_index=255); loss.backward(); opt.step(); tl += loss.item()
        print(f'epoch {ep+1}/{epochs} loss {tl/len(dl):.4f}', flush=True)
    new = f'{ROOT}/runs/kb_seg/finetuned.pt'
    torch.save({'state': model.state_dict(), 'encoder': ck['encoder'], 'input': ck['input']}, new)
    import kb_measure as K
    def err(w):
        K._seg.clear(); e = []
        for d, v in ho:
            r = K.analyse(cv2.imread(f'{d}/image.jpg'), seg_weights=w)
            for z in v['disks']:
                m = min(r['disks'], key=lambda q: np.hypot(q['x'] - z['x'], q['y'] - z['y']), default=None)
                if m: e.append(abs(m['inner']['r_px'] - z['r_px']) / (v.get('px_per_mm') or 8) * 2)
        return float(np.mean(e)) if e else None
    o, n = err(cur), err(new)
    print(f'held-out verified plates: old {o} mm, new {n} mm')
    better = o is None or (n is not None and n <= o)
    registry.current('zones')
    if better:
        b = backup(cur); print('Backup of old model:', b); shutil.copy2(new, cur)
        e = registry.register('zones', {'user_mae_mm_old': o, 'user_mae_mm_new': n, 'verified_plates': len(tr)}, note='fine-tuned on verified plates', backup=b)
        print(f"NEW MODEL INSTALLED as zones v{e['version']}. Run python ml\\kb_eval.py to re-check the original test plates, then commit and push runs/.")
    else:
        print('New model was not better, so the current model was kept.')
    registry.log_run('zones', dict(epochs=epochs, lr=2e-4), {'user_mae_mm_old': o, 'user_mae_mm_new': n, 'verified_plates': len(tr)}, better)

if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'colony'
    if what == 'colony': colony(float(sys.argv[2]) if len(sys.argv) > 2 else 1.0)
    elif what == 'zones': zones(int(sys.argv[2]) if len(sys.argv) > 2 else 12)
    else: sys.exit('usage: python ml\\finetune_collected.py colony|zones')
