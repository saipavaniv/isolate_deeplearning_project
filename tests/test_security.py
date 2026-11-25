"""Unit tests for the security layer (fast, no models)."""
import pytest
from fastapi import HTTPException
from app import security as S

def test_image_signatures():
    assert S.image_kind(b'\xff\xd8\xff\xe0' + b'0' * 12) == 'jpeg'
    assert S.image_kind(b'\x89PNG\r\n\x1a\n' + b'0' * 8) == 'png'
    assert S.image_kind(b'RIFF1234WEBPVP8 ') == 'webp'
    assert S.image_kind(b'MZ\x90\x00 this is an exe') is None
    assert S.image_kind(b'<svg xmlns=') is None

@pytest.mark.parametrize('name,expected', [('../../etc/passwd', 'passwd'), ('C:\\evil\\x.jpg', 'x.jpg'),
                                           ('<script>.jpg', '_script_.jpg'), ('', 'photo.jpg'), ('a' * 300 + '.jpg', 'a' * 100)])
def test_safe_filename(name, expected):
    assert S.safe_filename(name) == expected

@pytest.mark.parametrize('bad', ['../x', 'abc', 'a/b/c/d/e/f', '20261125-..-x', 'x' * 60, None])
def test_valid_id_rejects(bad):
    with pytest.raises(HTTPException): S.valid_id(bad)

def test_memory_rate_limiter():
    lim = S._MemoryLimiter()
    assert all(lim.hit('k', 3, 60)[0] for _ in range(3))
    ok, retry = lim.hit('k', 3, 60)
    assert not ok and retry >= 1

def test_reason_body_is_sanitised():
    abx, sp, ov, std = S.clean_reason_body({'antibiotics': {'1': 'CN 10' * 50}, 'species': 'E. coli',
                                            'overrides': {'1': 'abc', '2': 999, '3': 18.5}, 'standard': 'evil'})
    assert len(abx['1']) <= 40 and ov == {'3': 18.5} and std == 'eucast16'
    with pytest.raises(HTTPException): S.clean_reason_body({'antibiotics': {str(i): 'x' for i in range(100)}})
