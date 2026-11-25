"""Train the Kirby-Bauer segmentation network (U-Net, ImageNet encoder).
Classes: 0 lawn/growth, 1 inhibition zone (clear agar), 2 antibiotic disk, 255 ignore (off-plate).
Labels come from the SIRscan circles drawn on each photo (data/kb/gt_geometry.json), TRAIN plates only.
Heavy colour/blur/scale augmentation so it transfers from the grey scanner images to colour phone photos.
Usage: python ml/kb_seg_train.py [epochs=40] [encoder=resnet18]"""
import os, sys, json, time, math
import cv2, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..'); sys.path.insert(0, HERE)
from splits import kb_split
S = 512   # network input (long side)

def make_label(gt, shape, px_mm=8.09):
    H, W = shape
    lab = np.zeros((H, W), np.uint8)                       # lawn by default
    for d in gt['disks']:
        if d.get('zone_r_px') and d.get('coverage', 0) >= 0.6:
            cv2.circle(lab, (int(round(d['cx'])), int(round(d['cy']))), int(round(d['zone_r_px'])), 1, -1)
    for d in gt['disks']:
        cv2.circle(lab, (int(round(d['cx'])), int(round(d['cy']))), int(round(3.0 * px_mm)), 2, -1)
    # a thin band at every zone edge is ambiguous (edge definition) -> ignore 0.4 mm either side
    edge = np.zeros((H, W), np.uint8)
    for d in gt['disks']:
        if d.get('zone_r_px'):
            cv2.circle(edge, (int(round(d['cx'])), int(round(d['cy']))), int(round(d['zone_r_px'])), 1, max(1, int(0.8 * px_mm)))
    lab[(edge > 0) & (lab != 2)] = 255
    m = int(0.02 * min(H, W)); lab[:m] = 255; lab[-m:] = 255; lab[:, :m] = 255; lab[:, -m:] = 255
    return lab

def augment(img, lab, rng):
    H, W = img.shape[:2]
    s = rng.uniform(0.55, 1.1) * S / max(H, W)             # scale jitter (phone photos vary in size)
    ang = rng.uniform(0, 360)
    M = cv2.getRotationMatrix2D((W / 2, H / 2), ang, s); M[:, 2] += (S / 2 - W / 2, S / 2 - H / 2)
    M[:, 2] += rng.uniform(-0.12, 0.12, 2) * S
    im = cv2.warpAffine(img, M, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    lb = cv2.warpAffine(lab, M, (S, S), flags=cv2.INTER_NEAREST, borderValue=255)
    if rng.random() < 0.5: im, lb = im[:, ::-1], lb[:, ::-1]
    im = im.astype(np.float32)
    # colour: tint grey scans like amber Mueller-Hinton / blood agar, random gamma/contrast, invert sometimes
    if rng.random() < 0.7:
        tint = np.array([rng.uniform(0.35, 1.0), rng.uniform(0.5, 1.0), rng.uniform(0.8, 1.2)])  # BGR
        im = im * tint[None, None]
    im = 255 * (np.clip(im, 0, 255) / 255) ** rng.uniform(0.6, 1.6)
    im = (im - im.mean()) * rng.uniform(0.6, 1.4) + im.mean() + rng.uniform(-30, 30)
    if rng.random() < 0.3: im = cv2.GaussianBlur(im, (0, 0), rng.uniform(0.5, 1.8))
    if rng.random() < 0.3: im = im + rng.normal(0, rng.uniform(2, 8), im.shape)
    if rng.random() < 0.2:                                   # specular glare blob
        g = np.zeros(im.shape[:2], np.float32); cv2.circle(g, tuple(rng.integers(0, S, 2).tolist()), int(rng.uniform(20, 90)), 1, -1)
        im += cv2.GaussianBlur(g, (0, 0), 25)[..., None] * rng.uniform(40, 120)
    return np.clip(im, 0, 255).astype(np.uint8), np.ascontiguousarray(lb)

def to_tensor(im):
    x = torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255).permute(2, 0, 1)
    return (x - torch.tensor([0.485, 0.456, 0.406])[:, None, None]) / torch.tensor([0.229, 0.224, 0.225])[:, None, None]

def build(encoder='resnet18', weights='imagenet'):
    import segmentation_models_pytorch as smp
    return smp.Unet(encoder, encoder_weights=weights, classes=3)

class DS(torch.utils.data.Dataset):
    def __init__(self, items, train): self.items, self.train = items, train
    def __len__(self): return len(self.items) * (6 if self.train else 1)
    def __getitem__(self, i):
        img, lab = self.items[i % len(self.items)]
        rng = np.random.default_rng((i * 7919 + int(time.time() * 1000)) % 2**32 if self.train else i)
        if self.train: im, lb = augment(img, lab, rng)
        else:
            sc = S / max(img.shape[:2]); im = cv2.resize(img, (S, S), interpolation=cv2.INTER_AREA)
            lb = cv2.resize(lab, (S, S), interpolation=cv2.INTER_NEAREST)
        return to_tensor(im), torch.from_numpy(lb.astype(np.int64))

def main():
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    enc = sys.argv[2] if len(sys.argv) > 2 else 'resnet18'
    torch.set_num_threads(os.cpu_count() or 4)
    try:
        from _awake import keep_awake; keep_awake()
    except Exception: pass
    gt = json.load(open(f'{ROOT}/data/kb/gt_geometry.json'))
    pids = sorted(p for p in gt if 'disks' in gt[p] and gt[p].get('reg_score', 0) > 0.5)
    split = kb_split(sorted(p for p in gt if 'disks' in gt[p]))
    tr, va = [], []
    for p in pids:
        img = cv2.imread(f'{ROOT}/data/kb/images/{p}.jpg')
        lab = make_label(gt[p], img.shape[:2])
        (tr if split[p] == 'train' else va).append((img, lab))
    va = va[:30]                                             # small monitor set (test plates are scored by kb_eval)
    print(f'train plates {len(tr)}  monitor plates {len(va)}', flush=True)
    model = build(enc)
    w = torch.tensor([1.0, 1.0, 0.5])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    dl = torch.utils.data.DataLoader(DS(tr, True), batch_size=8, shuffle=True, num_workers=0)
    dv = torch.utils.data.DataLoader(DS(va, False), batch_size=4, num_workers=0)
    total = epochs * len(dl); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=total, pct_start=0.1)
    out = f'{ROOT}/runs/kb_seg'; os.makedirs(out, exist_ok=True)
    best = -1; t0 = time.time()
    for ep in range(epochs):
        model.train(); tl = 0
        for x, y in dl:
            opt.zero_grad()
            o = model(x)
            ce = F.cross_entropy(o, y, weight=w, ignore_index=255)
            # soft dice on the zone class: sharper, better-shaped zone boundaries
            pr = o.softmax(1)[:, 1]; m = (y != 255).float(); t = (y == 1).float()
            dice = 1 - (2 * (pr * t * m).sum() + 1) / ((pr * m).sum() + (t * m).sum() + 1)
            loss = ce + 0.5 * dice; loss.backward(); opt.step(); sched.step(); tl += loss.item()
        model.eval(); inter = union = 0
        with torch.no_grad():
            for x, y in dv:
                p = model(x).argmax(1); m = y != 255
                inter += ((p == 1) & (y == 1) & m).sum().item(); union += (((p == 1) | (y == 1)) & m).sum().item()
        iou = inter / max(union, 1)
        print(f'epoch {ep+1}/{epochs} loss {tl/len(dl):.4f} zone-IoU {iou:.4f}  {(time.time()-t0)/60:.1f} min', flush=True)
        if iou > best:
            best = iou; torch.save({'state': model.state_dict(), 'encoder': enc, 'input': S, 'iou': iou}, f'{out}/best.pt')
    torch.save({'state': model.state_dict(), 'encoder': enc, 'input': S, 'iou': iou}, f'{out}/last.pt')
    print('TRAINING_DONE best zone IoU', round(best, 4), flush=True)

if __name__ == '__main__':
    main()
