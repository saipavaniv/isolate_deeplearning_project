"""Isolate security layer.

Everything here is on by default; set environment variables (see .env.example) to tune it for a public deployment.

  - Rate limiting per client IP. Uses Redis when REDIS_URL is set (shared across workers / restarts),
    otherwise an in-memory sliding window. Separate budgets for uploads, admin actions and everything else.
  - Upload checks: size cap streamed (never reads more than the cap), file signature ("magic bytes") must be a real
    image, decompression-bomb guard (pixel cap), filename sanitising.
  - Request body cap for JSON endpoints, strict input validation helpers.
  - Security headers: Content-Security-Policy, frame blocking, no MIME sniffing, referrer and permissions policy,
    HSTS when served over HTTPS.
  - Admin actions (delete data, export dataset, start training) need ISOLATE_ADMIN_TOKEN, or come from this computer
    when no token is configured.
  - Queue limits so one client cannot flood the single analysis worker.
  - Audit log of refused requests in data/security.log (no image content, no tokens).
"""
import os, time, hmac, json, re, threading, logging, ipaddress
from collections import defaultdict, deque
from fastapi import Request, HTTPException
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
ENV = os.environ.get

MAX_UPLOAD_MB = float(ENV('ISOLATE_MAX_UPLOAD_MB', '25'))
MAX_PIXELS = int(float(ENV('ISOLATE_MAX_PIXELS', '60e6')))          # ~ 9000 x 6600; bigger = likely a decompression bomb
MAX_JSON_KB = int(ENV('ISOLATE_MAX_JSON_KB', '512'))
ADMIN_TOKEN = ENV('ISOLATE_ADMIN_TOKEN', '')
TRUST_PROXY = ENV('ISOLATE_TRUST_PROXY', '0') == '1'                 # set to 1 only behind your own reverse proxy
# Exact origins (scheme + host, no path, no wildcard) of separately hosted front ends, e.g. https://you.github.io.
# Empty (default) = same-origin only. No cookies are used, so these origins get no more access than any API client.
CORS_ORIGINS = [o.strip().rstrip('/') for o in ENV('ISOLATE_CORS_ORIGINS', '').split(',') if o.strip() and o.strip() != '*']
LIMITS = {                                                           # (requests, window seconds) per IP
    'upload': (int(ENV('ISOLATE_RATE_UPLOAD', '30')), 60),
    'admin': (int(ENV('ISOLATE_RATE_ADMIN', '20')), 60),
    'api': (int(ENV('ISOLATE_RATE_API', '600')), 60),
}
MAX_QUEUED_PER_IP = int(ENV('ISOLATE_MAX_QUEUED_PER_IP', '25'))
MAX_QUEUED_TOTAL = int(ENV('ISOLATE_MAX_QUEUED', '200'))

DATA = os.environ.get('ISOLATE_DATA_DIR') or f'{ROOT}/data'
os.makedirs(DATA, exist_ok=True)
log = logging.getLogger('isolate.security')
if not log.handlers:
    h = logging.FileHandler(f'{DATA}/security.log', encoding='utf-8')
    h.setFormatter(logging.Formatter('%(asctime)s %(message)s')); log.addHandler(h); log.setLevel(logging.INFO)

def audit(event, ip, **kw):
    log.info(json.dumps(dict(event=event, ip=ip, **{k: str(v)[:200] for k, v in kw.items()})))

# ------------------------------------------------------------------ client identity
def client_ip(request: Request):
    if TRUST_PROXY:
        # the RIGHTMOST address was added by our own proxy (Traefik / Caddy); anything left of it is client-supplied
        # and could be forged to dodge rate limits, so it is ignored
        xff = [p.strip() for p in request.headers.get('x-forwarded-for', '').split(',') if p.strip()]
        if xff: return xff[-1][:64]
    return (request.client.host if request.client else 'unknown')[:64]

def is_local(ip):
    try: return ipaddress.ip_address(ip).is_loopback
    except ValueError: return ip in ('localhost', 'testclient')

def is_internal(request: Request):
    """direct connection from inside the cluster / this machine (not through the public ingress)"""
    if request.headers.get('x-forwarded-for'): return False
    ip = request.client.host if request.client else ''
    try: a = ipaddress.ip_address(ip); return a.is_loopback or a.is_private
    except ValueError: return ip in ('localhost', 'testclient')

def has_admin_token(request: Request):
    tok = request.headers.get('x-admin-token', '')
    return bool(ADMIN_TOKEN and tok and hmac.compare_digest(tok.encode(), ADMIN_TOKEN.encode()))

# ------------------------------------------------------------------ rate limiting
class _MemoryLimiter:
    def __init__(self): self.hits = defaultdict(deque); self.lock = threading.Lock()
    def hit(self, key, limit, window):
        now = time.time()
        with self.lock:
            q = self.hits[key]
            while q and q[0] <= now - window: q.popleft()
            if len(q) >= limit: return False, int(q[0] + window - now) + 1
            q.append(now)
            if len(self.hits) > 50000:                       # bound memory under a spray of fake IPs
                for k in list(self.hits)[:10000]: self.hits.pop(k, None)
            return True, 0

class _RedisLimiter:
    def __init__(self, url):
        import redis
        self.r = redis.Redis.from_url(url, socket_timeout=0.5, socket_connect_timeout=0.5); self.r.ping()
    def hit(self, key, limit, window):
        b = int(time.time() // window); k = f'isolate:rl:{key}:{b}'
        p = self.r.pipeline(); p.incr(k); p.expire(k, window + 1); n = p.execute()[0]
        return (n <= limit), (window - int(time.time() % window))

def _make_limiter():
    url = ENV('REDIS_URL')
    if url:
        try:
            lim = _RedisLimiter(url); print('[security] rate limiting: Redis', url.split('@')[-1]); return lim
        except Exception as e:
            print(f'[security] Redis not reachable ({e.__class__.__name__}); using in-memory rate limiting')
    return _MemoryLimiter()

LIMITER = _make_limiter()
_fallback = _MemoryLimiter()

def rate_check(ip, bucket):
    limit, window = LIMITS[bucket]
    try: ok, retry = LIMITER.hit(f'{bucket}:{ip}', limit, window)
    except Exception: ok, retry = _fallback.hit(f'{bucket}:{ip}', limit, window)   # Redis hiccup: keep protecting
    if not ok:
        audit('rate_limited', ip, bucket=bucket)
        raise HTTPException(429, f'Too many requests. Wait {retry} s and try again.', headers={'Retry-After': str(retry)})

# ------------------------------------------------------------------ uploads
_SIGS = ((b'\xff\xd8\xff', 'jpeg'), (b'\x89PNG\r\n\x1a\n', 'png'), (b'BM', 'bmp'), (b'II*\x00', 'tiff'), (b'MM\x00*', 'tiff'))
def image_kind(head: bytes):
    for sig, k in _SIGS:
        if head.startswith(sig): return k
    if head[:4] == b'RIFF' and head[8:12] == b'WEBP': return 'webp'
    return None

async def read_upload(file, ip):
    cap = int(MAX_UPLOAD_MB * 2**20); buf = bytearray()
    while True:
        chunk = await file.read(1 << 20)
        if not chunk: break
        buf += chunk
        if len(buf) > cap:
            audit('upload_too_large', ip); raise HTTPException(413, f'Photo is larger than {MAX_UPLOAD_MB:g} MB.')
    data = bytes(buf)
    if not image_kind(data[:16]):
        audit('upload_not_image', ip, name=file.filename)
        raise HTTPException(415, 'This file is not a JPG, PNG, BMP, TIFF or WebP image.')
    from PIL import Image
    import io
    Image.MAX_IMAGE_PIXELS = MAX_PIXELS
    try:
        with Image.open(io.BytesIO(data)) as im:
            w, h = im.size
            if w * h > MAX_PIXELS: raise HTTPException(413, 'Image dimensions are too large.')
            im.verify()                                          # truncated / corrupt / crafted files fail here
    except HTTPException: raise
    except Exception:
        audit('upload_corrupt', ip, name=file.filename)
        raise HTTPException(415, 'This image file is damaged or not a real image.')
    return data

def safe_filename(name):
    base = os.path.basename((name or 'photo.jpg').replace('\\', '/'))
    base = re.sub(r'[^\w.\- ()]+', '_', base).strip(' .')[:100]
    return base or 'photo.jpg'

# ------------------------------------------------------------------ validation helpers
ID_RE = re.compile(r'^[0-9A-Za-z-]{6,40}$')
def valid_id(x):
    if not isinstance(x, str) or not ID_RE.fullmatch(x): raise HTTPException(404, 'Unknown item')
    return x

def short_str(x, n=60):
    return x[:n] if isinstance(x, str) else ''

def clean_reason_body(body):
    if not isinstance(body, dict): raise HTTPException(422, 'Expected a JSON object.')
    abx = body.get('antibiotics') or {}
    ov = body.get('overrides') or {}
    if not isinstance(abx, dict) or not isinstance(ov, dict) or len(abx) > 64 or len(ov) > 64:
        raise HTTPException(422, 'Too many disks in the request.')
    abx = {short_str(str(k), 6): short_str(v, 40) for k, v in abx.items()}
    clean_ov = {}
    for k, v in ov.items():
        try:
            f = float(v)
            if 0 <= f <= 120: clean_ov[short_str(str(k), 6)] = f
        except (TypeError, ValueError): pass
    std = body.get('standard') if body.get('standard') in ('eucast16', 'course2022') else 'eucast16'
    return abx, short_str(body.get('species'), 80), clean_ov, std

def clean_boxes(lst, cap=5000):
    if not isinstance(lst, list) or len(lst) > cap: raise HTTPException(422, 'Too many marks in the request.')
    out = []
    for b in lst:
        if isinstance(b, (list, tuple)) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b): out.append([float(v) for v in b])
        elif isinstance(b, dict) and all(isinstance(b.get(k), (int, float)) for k in ('x', 'y')): out.append(dict(x=float(b['x']), y=float(b['y'])))
        elif isinstance(b, (int, float)) and not isinstance(b, bool): out.append(b)
    return out

# ------------------------------------------------------------------ admin
def require_admin(request: Request):
    ip = client_ip(request)
    rate_check(ip, 'admin')
    tok = request.headers.get('x-admin-token', '')
    if ADMIN_TOKEN:
        if tok and hmac.compare_digest(tok.encode(), ADMIN_TOKEN.encode()): return ip
        audit('admin_denied', ip, path=request.url.path)
        raise HTTPException(403, 'This action needs the admin key. Enter it in Training data → Admin key.')
    if is_local(ip): return ip
    audit('admin_denied_remote', ip, path=request.url.path)
    raise HTTPException(403, 'Admin actions are only allowed from this computer. Set ISOLATE_ADMIN_TOKEN to allow them remotely.')

# ------------------------------------------------------------------ middleware
CSP = ("default-src 'self'; img-src 'self' blob: data:; media-src 'self' blob:; "
       "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; font-src https://fonts.gstatic.com; "
       "script-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'")

class SecurityMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        ip = client_ip(request); path = request.url.path
        try:
            if path.startswith('/api/'):
                if request.method in ('POST', 'PUT', 'DELETE', 'PATCH'):
                    origin = request.headers.get('origin')            # block cross-site form / fetch posts (CSRF)
                    if origin and origin not in CORS_ORIGINS and origin.split('://', 1)[-1] != request.headers.get('host', ''):
                        audit('cross_origin_blocked', ip, origin=origin)
                        return JSONResponse({'detail': 'Cross-site request blocked.'}, 403)
                    ct = request.headers.get('content-type', '')
                    cl = int(request.headers.get('content-length') or 0)
                    if ct.startswith('application/json') and cl > MAX_JSON_KB * 1024:
                        return JSONResponse({'detail': 'Request body too large.'}, 413)
                    if ct.startswith('multipart/') and cl > (MAX_UPLOAD_MB + 1) * 2**20:
                        audit('upload_too_large', ip); return JSONResponse({'detail': f'Photo is larger than {MAX_UPLOAD_MB:g} MB.'}, 413)
                if not path.startswith('/api/jobs/') and not path.endswith(('/thumb', '/image')):
                    rate_check(ip, 'api')                              # job polling and images are cheap and frequent
            resp = await call_next(request)
        except HTTPException as e:
            return JSONResponse({'detail': e.detail}, e.status_code, headers=getattr(e, 'headers', None))
        h = resp.headers
        h['Content-Security-Policy'] = CSP
        h['X-Content-Type-Options'] = 'nosniff'
        h['X-Frame-Options'] = 'DENY'
        h['Referrer-Policy'] = 'no-referrer'
        h['Permissions-Policy'] = 'camera=(self), microphone=(), geolocation=(), payment=(), usb=()'
        h['Cross-Origin-Opener-Policy'] = 'same-origin'
        h['Cross-Origin-Resource-Policy'] = 'same-origin'
        if request.url.scheme == 'https' or request.headers.get('x-forwarded-proto') == 'https':
            h['Strict-Transport-Security'] = 'max-age=31536000; includeSubDomains'
        if path.startswith('/api/'): h['Cache-Control'] = 'no-store'
        return resp
