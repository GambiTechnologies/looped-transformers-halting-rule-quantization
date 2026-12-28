"""Offline CPU tests for energy4_bundle.fetch and energy4_bundle.archive."""

import hashlib
from urllib.parse import urlparse

import pytest
import requests

import energy4_bundle

PAYLOAD = b"ok-payload"
DIGEST = hashlib.sha256(PAYLOAD).hexdigest()
ALLOWED_HOSTS = {
    "huggingface.co",
    "hf.co",
    "cdn-lfs.huggingface.co",
    "cdn-lfs-us-1.hf.co",
}
SOURCES = {name: DIGEST for name in energy4_bundle.SOURCES}


class _FakeResponse:
    def __init__(self, body: bytes):
        self._body = body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def raise_for_status(self):
        return None

    def iter_content(self, chunk_size=8192):
        for i in range(0, len(self._body), chunk_size):
            yield self._body[i : i + chunk_size]


def _isolate(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(energy4_bundle, "ROOT", tmp_path)
    monkeypatch.setattr(energy4_bundle, "MANIFEST", tmp_path / "sources.sha256")
    monkeypatch.setattr(energy4_bundle, "A_DIR", tmp_path / "results" / "energy4" / "A")
    (tmp_path / "sources.sha256").write_text(
        "".join(f"{digest}  {name}\n" for name, digest in SOURCES.items())
    )


def _mock_requests(monkeypatch, body: bytes):
    calls = []

    def fake_get(*args, **kwargs):
        url = args[0] if args else kwargs.get("url")
        if not isinstance(url, str):
            url = args[1] if len(args) > 1 else kwargs.get("url", "")
        calls.append((url, kwargs))
        return _FakeResponse(body)

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr(requests.Session, "get", fake_get)
    return calls


def test_fetch_streams_https_allowed_hosts_and_verifies_sha256(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)
    calls = _mock_requests(monkeypatch, PAYLOAD)

    assert len(SOURCES) == 10
    energy4_bundle.fetch(dict(SOURCES))

    assert len(calls) == len(SOURCES)
    for url, kwargs in calls:
        parsed = urlparse(url)
        assert parsed.scheme == "https"
        assert parsed.hostname in ALLOWED_HOSTS
        assert kwargs.get("stream") is True
    for rel, expected in SOURCES.items():
        assert hashlib.sha256((tmp_path / rel).read_bytes()).hexdigest() == expected


def test_fetch_rejects_corrupt_payload(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)
    _mock_requests(monkeypatch, b"corrupt")

    with pytest.raises(ValueError, match="hash mismatch"):
        energy4_bundle.fetch(dict(SOURCES))

    first_target = tmp_path / energy4_bundle.SOURCES[0]
    assert not first_target.exists()
    assert list(first_target.parent.iterdir()) == []


@pytest.mark.parametrize(
    "bad_sources",
    [
        {".cache/other/unlisted.bin": DIGEST},
        {k: v for i, (k, v) in enumerate(SOURCES.items()) if i > 0},
        {**SOURCES, energy4_bundle.SOURCES[0]: "0" * 64},
    ],
)
def test_fetch_rejects_unapproved_source_list_without_download(monkeypatch, tmp_path, bad_sources):
    _isolate(monkeypatch, tmp_path)
    calls = _mock_requests(monkeypatch, PAYLOAD)

    with pytest.raises(ValueError, match="Unapproved or changed"):
        energy4_bundle.fetch(bad_sources)

    assert calls == []


@pytest.mark.parametrize("present", [(), ("events.json.gz",), ("decision.json",)])
def test_archive_fails_closed_without_phase_a_receipt(monkeypatch, tmp_path, present):
    _isolate(monkeypatch, tmp_path)
    phase_a = tmp_path / "results" / "energy4" / "A"
    for name in present:
        phase_a.mkdir(parents=True, exist_ok=True)
        (phase_a / name).write_bytes(b"stub")

    with pytest.raises((FileNotFoundError, ValueError, RuntimeError)):
        energy4_bundle.archive()
