"""API tests through the real app (models load once per session)."""
import io, time, pytest
from fastapi.testclient import TestClient
from conftest import SAMPLES

@pytest.fixture(scope='session')
def client():
    from app.server import app
    with TestClient(app) as c:
        for _ in range(240):                                 # wait for model warm-up (readiness probe)
            if c.get('/readyz').status_code == 200: break
            time.sleep(0.5)
        yield c

def wait(client, job):
    for _ in range(600):
        j = client.get(f'/api/jobs/{job}').json()
        if j['status'] != 'running': return j
        time.sleep(0.3)
    raise TimeoutError(job)

def test_health_and_ready(client):
    assert client.get('/healthz').json() == {'status': 'ok'}
    r = client.get('/readyz'); assert r.status_code == 200 and r.json()['ready']

def test_index_has_security_headers(client):
    r = client.get('/')
    assert r.status_code == 200
    for h in ('content-security-policy', 'x-frame-options', 'x-content-type-options'): assert h in r.headers

def test_meta_reports_build_and_models(client):
    m = client.get('/api/meta').json()
    assert m['models'] == {'colony': True, 'zones': True, 'reasoning': True}
    assert m['model_versions']['colony']['version'] >= 1 and len(m['antibiotics']) > 50

def test_rejects_non_image(client):
    r = client.post('/api/analyze', files={'file': ('x.jpg', b'MZ not an image at all', 'image/jpeg')})
    assert r.status_code == 415

def test_blocks_cross_site_post(client):
    r = client.post('/api/analyze', headers={'Origin': 'https://evil.example'}, files={'file': ('x.jpg', b'\xff\xd8\xff', 'image/jpeg')})
    assert r.status_code == 403

def test_allowed_front_end_origin_can_post(client):
    # the GitHub Pages site is on the allow-list: not blocked as cross-site (the bogus file then fails on its own merits)
    r = client.post('/api/analyze', headers={'Origin': 'https://pages.example'}, files={'file': ('x.jpg', b'MZ nope', 'image/jpeg')})
    assert r.status_code == 415 and r.headers['access-control-allow-origin'] == 'https://pages.example'

def test_cors_preflight_and_reads(client):
    pre = client.options('/api/analyze', headers={'Origin': 'https://pages.example', 'Access-Control-Request-Method': 'POST',
                                                  'Access-Control-Request-Headers': 'x-admin-token'})
    assert pre.status_code == 200 and pre.headers['access-control-allow-origin'] == 'https://pages.example'
    assert 'x-admin-token' in pre.headers['access-control-allow-headers'].lower()
    ok = client.get('/api/meta', headers={'Origin': 'https://pages.example'})
    assert ok.headers['access-control-allow-origin'] == 'https://pages.example' and 'access-control-allow-credentials' not in ok.headers

def test_unlisted_origin_gets_no_cors(client):
    r = client.get('/api/meta', headers={'Origin': 'https://evil.example'})
    assert 'access-control-allow-origin' not in r.headers
    pre = client.options('/api/analyze', headers={'Origin': 'https://evil.example', 'Access-Control-Request-Method': 'POST'})
    assert 'access-control-allow-origin' not in pre.headers

def test_unknown_and_traversal_ids(client):
    assert client.get('/api/items/does-not-exist-123/image').status_code == 404
    assert client.get('/api/items/..%2F..%2Fapp/image').status_code == 404

def test_no_api_explorer(client):
    assert client.get('/docs').status_code == 404 and client.get('/openapi.json').status_code == 404

def test_metrics_hidden_from_public(client):
    assert client.get('/metrics', headers={'X-Forwarded-For': '8.8.8.8'}).status_code == 404

def _analyse(client, path, mode='auto'):
    r = client.post('/api/analyze', files={'file': ('p.jpg', open(path, 'rb').read(), 'image/jpeg')}, data={'mode': mode}).json()
    return r['item'], wait(client, r['job'])['result']

def test_end_to_end_colony_analysis(client):
    iid, res = _analyse(client, f'{SAMPLES}/sample_colonies.jpg')
    assert res['kind'] == 'colony' and abs(res['result']['count'] - 24) <= 2

def test_plate_type_correction_learns_only_after_confirmation(client):
    path = f'{SAMPLES}/sample_zones.jpg'
    iid, res = _analyse(client, path)
    assert res['kind'] == 'kb'
    j = client.post(f'/api/items/{iid}/plate_type', json={'kind': 'colony'}).json()
    res2 = wait(client, j['job'])['result']
    assert res2['kind'] == 'colony' and res2['notice']['type'] == 'corrected'
    # a correction alone must NOT change how other uploads are read (anti-poisoning)
    _, again = _analyse(client, path)
    assert again['kind'] == 'kb'
    # once the user confirms the corrected result, similar plates follow it
    cols = [{'box': c['box'], 'source': 'model'} for c in res2['result']['colonies']]
    v = client.post(f'/api/items/{iid}/verify', json={'colonies': cols}).json()
    assert v['saved'] and v['learned_plate_type']
    _, learned = _analyse(client, path)
    assert learned['kind'] == 'colony' and learned['notice']['type'] == 'learned'
    assert 'isolate_plate_type_corrections_total' in client.get('/metrics').text
    import os; from app import engine as E
    os.remove(E.TYPE_MEM)                                   # leave no memory behind for other tests
