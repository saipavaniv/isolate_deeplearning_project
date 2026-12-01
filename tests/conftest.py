import os, sys, tempfile
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'ml'))
os.environ.setdefault('ISOLATE_RATE_UPLOAD', '1000')       # tests upload many photos quickly
os.environ.setdefault('ISOLATE_RATE_API', '100000')
os.environ.pop('ISOLATE_ADMIN_TOKEN', None)
os.environ['ISOLATE_CORS_ORIGINS'] = 'https://pages.example'      # the GitHub Pages front end
os.environ.pop('REDIS_URL', None)
os.environ['ISOLATE_DATA_DIR'] = tempfile.mkdtemp(prefix='isolate-test-')   # never touch real data
FIX = os.path.join(ROOT, 'tests', 'fixtures')
SAMPLES = os.path.join(ROOT, 'app', 'static', 'samples')
