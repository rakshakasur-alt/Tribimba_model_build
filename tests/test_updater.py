import updater


def test_version_compare():
    assert updater.newer("v1.0.1", "1.0.0")
    assert updater.newer("1.10.0", "1.9.9")
    assert not updater.newer("1.0.0", "1.0.0")
    assert not updater.newer("v0.9", "1.0.0")


def test_checksums_parse():
    sha = "a" * 64
    sums = updater.parse_checksums(f"{sha}  PhotogrammetrySetup-1.0.1.exe\n{sha} *other.zip\nbad line\n")
    assert sums == {"PhotogrammetrySetup-1.0.1.exe": sha, "other.zip": sha}


def test_disabled_without_repo(monkeypatch):
    monkeypatch.setattr(updater, "UPDATE_REPO", "")
    assert updater.check(force=True) is None


def test_unsigned_is_refused_without_publisher(tmp_path, monkeypatch):
    monkeypatch.setattr(updater, "PUBLISHER", "")
    f = tmp_path / "x.exe"
    f.write_bytes(b"MZ")
    assert not updater.signature_ok(f)
