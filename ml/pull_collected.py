"""Bring the plates users confirmed on the LIVE server to this computer, so they can be used for fine-tuning.

  python ml\\pull_collected.py https://<your-server> <ISOLATE_ADMIN_TOKEN>

Then:  python ml\\finetune_collected.py colony     (and/or zones)
       git add runs && git commit -m "colony model vN" && git push     -> CI tests the model, CD deploys it.

Plates already on this computer are skipped; nothing here is ever deleted."""
import io, os, sys, zipfile, urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
STORE = f'{ROOT}/data/collected'

def main(url, token):
    req = urllib.request.Request(url.rstrip('/') + '/api/data/export', headers={'X-Admin-Token': token, 'User-Agent': 'isolate-pull'})
    try:
        data = urllib.request.urlopen(req, timeout=600).read()
    except urllib.error.HTTPError as e:
        sys.exit(f'Server said {e.code}: {e.read()[:200].decode(errors="replace")}')
    z = zipfile.ZipFile(io.BytesIO(data)); new = skipped = 0
    for name in z.namelist():
        parts = name.split('/')
        if len(parts) != 3 or parts[2] not in ('image.jpg', 'meta.json', 'prediction.json', 'verified.json'): continue
        iid = parts[1]
        if not iid.replace('-', '').isalnum() or len(iid) > 40: continue          # never trust paths inside an archive
        d = os.path.join(STORE, iid); dst = os.path.join(d, parts[2])
        if os.path.exists(dst): skipped += parts[2] == 'image.jpg'; continue
        os.makedirs(d, exist_ok=True); open(dst, 'wb').write(z.read(name)); new += parts[2] == 'image.jpg'
        if parts[2] == 'image.jpg' and not os.path.exists(f'{d}/thumb.jpg'):
            try:
                from PIL import Image
                t = Image.open(dst).convert('RGB'); t.thumbnail((360, 360)); t.save(f'{d}/thumb.jpg', quality=85)
            except Exception: pass
    print(f'{new} new confirmed plates copied to data/collected ({skipped} already here).')

if __name__ == '__main__':
    if len(sys.argv) != 3: sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
