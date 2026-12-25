import hashlib
import io
import zipfile

import pytest

import addons
from util import UserError

URL = addons.ALLOWED_HOST + "packages/x/fake.whl"


def fake_open(data):
    return lambda url: io.BytesIO(data)


def test_good_download_is_kept(tmp_path, monkeypatch):
    data = b"wheel bytes" * 100
    monkeypatch.setattr(addons, "_open", fake_open(data))
    addons.download(URL, hashlib.sha256(data).hexdigest(), len(data), tmp_path / "a.whl")
    assert (tmp_path / "a.whl").read_bytes() == data


def test_hash_mismatch_is_refused_and_deleted(tmp_path, monkeypatch):
    data = b"tampered"
    monkeypatch.setattr(addons, "_open", fake_open(data))
    with pytest.raises(UserError, match="verified"):
        addons.download(URL, "0" * 64, len(data), tmp_path / "a.whl")
    assert not (tmp_path / "a.whl").exists()


def test_oversized_download_is_refused(tmp_path, monkeypatch):
    data = b"x" * 1000
    monkeypatch.setattr(addons, "_open", fake_open(data))
    with pytest.raises(UserError, match="larger"):
        addons.download(URL, hashlib.sha256(data).hexdigest(), 10, tmp_path / "a.whl")
    assert not (tmp_path / "a.whl").exists()


def test_other_hosts_are_refused(tmp_path):
    with pytest.raises(UserError):
        addons.download("http://example.com/x.whl", "0" * 64, 1, tmp_path / "a.whl")


@pytest.mark.parametrize("bad", ["../evil.py", "pkg/../../evil.py", "/abs/evil.py", "C:/evil.py", "..\\evil.py"])
def test_zip_slip_is_refused(tmp_path, bad):
    zp = tmp_path / "bad.whl"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("pkg/__init__.py", "")
        z.writestr(bad, "print('owned')")
    dest = tmp_path / "out"
    dest.mkdir()
    with pytest.raises(UserError, match="unsafe"):
        addons.safe_extract(zp, dest)
    assert not any(dest.iterdir())  # nothing was extracted
    assert not (tmp_path / "evil.py").exists()


def test_safe_zip_extracts(tmp_path):
    zp = tmp_path / "ok.whl"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("pkg/__init__.py", "X = 1")
    addons.safe_extract(zp, tmp_path / "out")
    assert (tmp_path / "out" / "pkg" / "__init__.py").read_text() == "X = 1"


def test_manifest_is_pinned_and_https():
    for m in addons.MANIFEST.values():
        for wheels in m["wheels"].values():
            assert m["version"] in wheels[0][0]  # the add-on's own package comes first
            for url, sha, size in wheels:
                assert url.startswith(addons.ALLOWED_HOST) and len(sha) == 64 and size > 0
