"""Model regression tests: CI fails (and nothing is deployed) if a model change breaks these known plates."""
import cv2, pytest
from conftest import SAMPLES, FIX
from app import engine as E

def test_colony_sample_matches_hand_count():
    img = cv2.imread(f'{SAMPLES}/sample_colonies.jpg')
    assert E.classify(img)['kind'] == 'colony'
    n = E.C.count(img, E.COLONY_W, conf=E.CONF)['count']
    assert abs(n - 24) <= 2, f'hand count 24, model {n}'

def test_dense_blood_agar_is_counted_not_read_as_disks():
    """the plate that used to be mistaken for an antibiotic plate (dataset hand count 747)"""
    img = cv2.imread(f'{FIX}/dense_blood_agar_sp05_img18.jpg')
    assert E.classify(img)['kind'] == 'colony'
    n = E.C.count(img, E.COLONY_W, conf=E.CONF)['count']
    assert abs(n - 747) / 747 <= 0.05, f'hand count 747, model {n}'

def test_zone_plate_reads_16_disks_with_stable_zones():
    img = cv2.imread(f'{SAMPLES}/sample_zones.jpg')
    assert E.classify(img)['kind'] == 'kb'
    r = E.zones(img, {}, lambda *a, **k: None)
    mm = [d['inner']['mm'] for d in r['disks']]
    assert len(mm) == 16
    ref = [24.4, 31.2, 16.7, 6.0, 21.5, 6.0, 6.0, 14.4, 21.9, 18.1, 26.0, 11.7, 25.0, 23.5, 14.9, 28.6]
    off = [abs(a - b) for a, b in zip(mm, ref)]
    assert max(off) <= 2.0 and sum(off) / len(off) <= 0.6, f'zone diameters drifted: {mm}'
