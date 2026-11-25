"""Build the colony-detection dataset.
- One class 'colony' (species kept as metadata).
- Split by PHYSICAL PLATE: each plate was photographed twice (black + white background), the two
  photos must land in the same split or the test score is inflated.
- Images normalised to 1280 px long side, cut into 640 px tiles (stride 480) so small colonies stay visible.
Outputs data/colony/splits.csv and data/colony/yolo/{train,val}/{images,labels}, data/colony/colony.yaml"""
import os, cv2, json, random
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, '..', 'data', 'colony')
NORM = 1280; TILE = 640; STRIDE = 480

def main():
    ann = pd.read_table(f'{D}/annotations_boxes.tsv')
    meta = pd.read_excel(f'{D}/source_images_meta.xls', sheet_name='Sheet1')
    meta.columns = ['species', 'image', 'background', 'cfu_reported']
    meta['n'] = meta.image.str.extract(r'img(\d+)').astype(int)
    # The same plate was photographed several times (black/white background, re-shots): consecutive
    # images of a species with (almost) the same CFU are one physical plate. Chain them into groups;
    # over-grouping is the safe direction (it can only make the test harder, never leak).
    meta = meta.sort_values(['species', 'n']).reset_index(drop=True)
    gid, prev = [], None
    for _, r in meta.iterrows():
        same = prev is not None and prev.species == r.species and \
            abs(prev.cfu_reported - r.cfu_reported) <= max(3, 0.06 * max(prev.cfu_reported, r.cfu_reported))
        gid.append(gid[-1] if same else (gid[-1] + 1 if gid else 0)); prev = r
    meta['plate'] = meta.species + '_g' + pd.Series(gid).astype(str)
    bad = []
    cnt = ann.groupby('image_name').size()
    meta['n_boxes'] = meta.image.map(cnt).fillna(0).astype(int)
    rng = random.Random(42)
    split = {}
    for sp, g in meta.groupby('species'):
        plates = sorted(g.plate.unique()); rng.shuffle(plates)
        n = len(plates); nt = max(1, round(n * .15)) if n >= 3 else 0; nv = max(1, round(n * .15)) if n >= 3 else 0
        for i, p in enumerate(plates):
            split[p] = 'test' if i < nt else 'val' if i < nt + nv else 'train'
    meta['split'] = meta.plate.map(split)
    meta.to_csv(f'{D}/splits.csv', index=False)
    print(meta.groupby('split').agg(images=('image', 'count'), colonies=('n_boxes', 'sum')))
    print('physical plate groups:', meta.plate.nunique(), 'from', len(meta), 'photos')

    for s in ('train', 'val'):
        for k in ('images', 'labels'): os.makedirs(f'{D}/yolo/{s}/{k}', exist_ok=True)
    ntiles = {'train': 0, 'val': 0}; empty_kept = 0
    for _, r in meta[meta.split != 'test'].iterrows():
        im = cv2.imread(f'{D}/images/{r.image}')
        H, W = im.shape[:2]; sc = NORM / max(H, W)
        im = cv2.resize(im, (round(W * sc), round(H * sc)), interpolation=cv2.INTER_AREA)
        h, w = im.shape[:2]
        b = ann[ann.image_name == r.image][['bbox_x', 'bbox_y', 'bbox_width', 'bbox_height']].values.astype(float) * sc
        xs = sorted(set(list(range(0, max(1, w - TILE + 1), STRIDE)) + [max(0, w - TILE)]))
        ys = sorted(set(list(range(0, max(1, h - TILE + 1), STRIDE)) + [max(0, h - TILE)]))
        for ty in ys:
            for tx in xs:
                tile = im[ty:ty + TILE, tx:tx + TILE]
                th, tw = tile.shape[:2]
                lines = []
                for x, y, bw, bh in b:
                    x0, y0, x1, y1 = max(x, tx), max(y, ty), min(x + bw, tx + tw), min(y + bh, ty + th)
                    if x1 <= x0 or y1 <= y0: continue
                    if (x1 - x0) * (y1 - y0) < 0.5 * bw * bh: continue   # mostly outside this tile
                    if (x1 - x0) < 2 or (y1 - y0) < 2: continue
                    lines.append(f'0 {((x0+x1)/2-tx)/tw:.6f} {((y0+y1)/2-ty)/th:.6f} {(x1-x0)/tw:.6f} {(y1-y0)/th:.6f}')
                if not lines:
                    # keep some empty tiles: they teach "ink / rim / glare is not a colony"
                    if random.Random(hash((r.image, tx, ty))).random() > 0.35: continue
                    empty_kept += 1
                name = f'{r.image[:-4]}_{tx}_{ty}'
                cv2.imwrite(f'{D}/yolo/{r.split}/images/{name}.jpg', tile, [cv2.IMWRITE_JPEG_QUALITY, 95])
                open(f'{D}/yolo/{r.split}/labels/{name}.txt', 'w').write('\n'.join(lines))
                ntiles[r.split] += 1
    yml = f"path: {os.path.abspath(D + '/yolo')}\ntrain: train/images\nval: val/images\nnames:\n  0: colony\n"
    open(f'{D}/colony.yaml', 'w').write(yml)
    print('tiles', ntiles, 'empty tiles kept', empty_kept)

if __name__ == '__main__':
    main()
