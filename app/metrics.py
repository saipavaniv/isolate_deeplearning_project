"""Prometheus metrics, no extra dependency. Scraped at /metrics (cluster-internal or admin key).

Besides the usual traffic numbers this exports MODEL-QUALITY signals from production, the core of MLOps monitoring:
  isolate_plate_type_corrections_total  users saying "wrong plate type"  -> classifier drift
  isolate_verified_total / isolate_colony_verify_abs_error_*  model count vs user-confirmed count -> counting drift
  isolate_zone_adjust_mm_*  how far users drag zone edges -> zone-measurement drift
"""
import threading, time

_lock = threading.Lock()
_counters, _sums = {}, {}
BUCKETS = (1, 2, 5, 10, 20, 30, 60, 120)
_hist = {}
_info = {}
START = time.time()

def _key(name, labels): return (name, tuple(sorted((labels or {}).items())))

def inc(name, labels=None, v=1.0):
    with _lock: k = _key(name, labels); _counters[k] = _counters.get(k, 0.0) + v

def observe(name, value, labels=None):
    with _lock:
        k = _key(name, labels); h = _hist.setdefault(k, [0] * len(BUCKETS) + [0, 0.0])   # buckets..., count, sum
        for i, b in enumerate(BUCKETS):
            if value <= b: h[i] += 1
        h[-2] += 1; h[-1] += value

def summary(name, value, labels=None):
    with _lock: k = _key(name, labels); s = _sums.setdefault(k, [0, 0.0]); s[0] += 1; s[1] += value

def info(name, labels): _info[(name, tuple(sorted(labels.items())))] = 1

def _fmt(labels):
    return '{' + ','.join(f'{a}="{str(b).replace(chr(34), "")}"' for a, b in labels) + '}' if labels else ''

def render(gauges=None):
    out = []
    with _lock:
        for (n, l), v in sorted(_counters.items()): out.append(f'{n}{_fmt(l)} {v}')
        for (n, l), s in sorted(_sums.items()):
            out.append(f'{n}_count{_fmt(l)} {s[0]}'); out.append(f'{n}_sum{_fmt(l)} {s[1]}')
        for (n, l), h in sorted(_hist.items()):
            for i, b in enumerate(BUCKETS): out.append(f'{n}_bucket{_fmt(l + (("le", str(b)),))} {h[i]}')
            out.append(f'{n}_bucket{_fmt(l + (("le", "+Inf"),))} {h[-2]}')
            out.append(f'{n}_count{_fmt(l)} {h[-2]}'); out.append(f'{n}_sum{_fmt(l)} {h[-1]}')
    for (n, l) in _info: out.append(f'{n}{_fmt(l)} 1')
    for n, v in (gauges or {}).items(): out.append(f'{n} {v}')
    out.append(f'isolate_uptime_seconds {time.time() - START:.0f}')
    return '\n'.join(out) + '\n'
