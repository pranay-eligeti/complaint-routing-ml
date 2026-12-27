import hashlib
import json

import pytest

from complaints import data


def manifest(tmp_path, **entry):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"files": [{"name": "a.zip", "url": "https://example.com/a.zip", **entry}]}))
    return path


def fake_get(content):
    def get(url, target):
        target.write_bytes(content)

    return get


def test_first_download_records_size_and_hash(tmp_path):
    path = manifest(tmp_path)

    data.download(path, tmp_path / "raw", get=fake_get(b"abc"))

    [entry] = json.loads(path.read_text())["files"]
    assert entry["bytes"] == 3
    assert entry["sha256"] == hashlib.sha256(b"abc").hexdigest()


def test_a_file_that_differs_from_the_recorded_hash_is_rejected_and_removed(tmp_path):
    path = manifest(tmp_path, sha256=hashlib.sha256(b"abc").hexdigest(), bytes=3)

    with pytest.raises(data.IntegrityError, match="a.zip"):
        data.download(path, tmp_path / "raw", get=fake_get(b"tampered"))

    assert list((tmp_path / "raw").iterdir()) == []


def test_a_verified_file_is_not_downloaded_again(tmp_path):
    path = manifest(tmp_path, sha256=hashlib.sha256(b"abc").hexdigest(), bytes=3)
    data.download(path, tmp_path / "raw", get=fake_get(b"abc"))

    def refuse(url, target):
        raise AssertionError("downloaded again")

    data.download(path, tmp_path / "raw", get=refuse)


@pytest.mark.parametrize("name", ["../escape.zip", "sub/a.zip", "a.exe"])
def test_a_manifest_name_that_is_not_a_plain_zip_name_is_refused(tmp_path, name):
    path = manifest(tmp_path, name=name)

    with pytest.raises(data.IntegrityError):
        data.download(path, tmp_path / "raw", get=fake_get(b"abc"))
