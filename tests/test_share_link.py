"""Share link + QR (issue #5): host abstraction, URL validation,
consent gate, bundling, local QR, UI wiring. Hosts mocked — no
network in tests."""
from __future__ import annotations

import base64
import io
import zipfile
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

import app.database as database
import app.share as share
import app.share_link as share_link
from app.share import ShareError, stage_share_files

ROOT = Path(__file__).resolve().parent.parent
JS = (ROOT / "app/static/app.js").read_text(encoding="utf-8")
TOKEN = "test-token-share-link"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
GPX = b'<gpx version="1.1"><trk><name>T</name></trk></gpx>'


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "library.db")
    monkeypatch.setattr(database, "DATA_DIR", tmp_path)
    monkeypatch.setattr(share, "SHARES_DIR", tmp_path / "shares")
    monkeypatch.setenv("FINDTRAILS_API_TOKEN", TOKEN)
    database.init_db()
    return tmp_path


def _client():
    from app.main import app
    return TestClient(app, base_url="http://127.0.0.1:8765",
                      raise_server_exceptions=False)


def test_validate_link_url_allowlist():
    assert share_link.validate_link_url("https://litter.catbox.moe/abc.gpx")
    assert share_link.validate_link_url("https://gofile.io/d/xyz")
    for bad in ("http://litter.catbox.moe/a.gpx", "https://evil.example/a.gpx",
                "javascript:alert(1)", "", "https://litter.catbox.moe.evil.example/x"):
        with pytest.raises(ShareError):
            share_link.validate_link_url(bad)


def test_litterbox_upload_mocked():
    def handler(request):
        assert request.url.host == "litterbox.catbox.moe"
        body = request.read()
        assert b"72h" in body and b"trail.gpx" in body
        return httpx.Response(200, text="https://litter.catbox.moe/x7k2.gpx\n")
    client = httpx.Client(transport=httpx.MockTransport(handler))
    out = share_link.upload_litterbox("trail.gpx", GPX, 72, client=client)
    assert out["url"] == "https://litter.catbox.moe/x7k2.gpx"
    assert out["expiry_label"] == "Expires in 72 hours"
    with pytest.raises(ShareError):
        share_link.upload_litterbox("t.gpx", GPX, 999, client=client)


def test_gofile_fallback_mocked():
    def handler(request):
        if request.url.path == "/servers":
            return httpx.Response(200, json={
                "status": "ok", "data": {"servers": [{"name": "store1"}]}})
        assert request.url.host == "store1.gofile.io"
        return httpx.Response(200, json={
            "status": "ok", "data": {"downloadPage": "https://gofile.io/d/AbC"}})
    client = httpx.Client(transport=httpx.MockTransport(handler))
    out = share_link.upload_gofile("trail.gpx", GPX, client=client)
    assert out["host"] == "Gofile" and out["url"].endswith("/d/AbC")


def test_create_link_fallback_and_qr(env):
    manifest = stage_share_files([("trail.gpx", GPX)], title="Trail")
    _, paths = share.get_staged_share(manifest["share_id"])

    def fail(name, data, expiry_h):
        raise ShareError("primary down")

    def ok(name, data, expiry_h):
        return {"url": "https://litter.catbox.moe/zz.gpx", "host": "Litterbox",
                "expiry_hours": expiry_h, "expiry_label": "Expires in 72 hours"}

    out = share_link.create_share_link(manifest, paths, hosts=[fail, ok])
    assert out["filename"] == "trail.gpx"
    assert out["qr_svg_data_uri"].startswith("data:image/svg+xml;base64,")
    svg = base64.b64decode(out["qr_svg_data_uri"].split(",", 1)[1])
    assert b"<svg" in svg
    with pytest.raises(ShareError):
        share_link.create_share_link(manifest, paths, hosts=[fail, fail])


def test_multi_file_bundled_as_zip(env):
    manifest = stage_share_files(
        [("a.gpx", GPX), ("b.gpx", GPX)], title="Moab Trip")
    _, paths = share.get_staged_share(manifest["share_id"])
    name, data = share_link.bundle_for_link(manifest, paths)
    assert name == "Moab Trip.zip"
    assert zipfile.ZipFile(io.BytesIO(data)).namelist() == ["a.gpx", "b.gpx"]


def test_trip_share_link_uploads_single_gpx_not_zip(env, monkeypatch):
    import app.trips as trips

    p1 = env / "a.gpx"
    p2 = env / "b.gpx"
    p1.write_bytes(GPX)
    p2.write_bytes(GPX)
    t1 = database.insert_trail({
        "name": "Cholla", "filename": "a.gpx", "file_path": str(p1),
        "country": "USA", "state": "Arizona", "source": "file", "source_id": "a",
        "source_url": None, "sha256": "a", "distance_km": 2.0,
        "elevation_gain_m": 100.0, "elevation_loss_m": 50.0, "route_type": "One-Way",
        "difficulty": "", "activities": ["Hiking"], "gpx_date": "",
        "min_lat": 38.57, "max_lat": 38.58, "min_lon": -109.55, "max_lon": -109.54,
        "center_lat": 38.575, "center_lon": -109.545,
        "start_lat": 38.57, "start_lon": -109.55, "end_lat": 38.58, "end_lon": -109.54,
        "point_count": 2,
        "geojson": '{"type":"LineString","coordinates":[[-109.55,38.57],[-109.54,38.58]]}',
    })
    t2 = database.insert_trail({
        "name": "Summit", "filename": "b.gpx", "file_path": str(p2),
        "country": "USA", "state": "Arizona", "source": "file", "source_id": "b",
        "source_url": None, "sha256": "b", "distance_km": 2.0,
        "elevation_gain_m": 100.0, "elevation_loss_m": 50.0, "route_type": "One-Way",
        "difficulty": "", "activities": ["Hiking"], "gpx_date": "",
        "min_lat": 38.57, "max_lat": 38.58, "min_lon": -109.55, "max_lon": -109.54,
        "center_lat": 38.575, "center_lon": -109.545,
        "start_lat": 38.57, "start_lon": -109.55, "end_lat": 38.58, "end_lon": -109.54,
        "point_count": 2,
        "geojson": '{"type":"LineString","coordinates":[[-109.55,38.57],[-109.54,38.58]]}',
    })
    trip = trips.create_trip("Complete Cholla")
    trips.add_trails_to_trip(trip["id"], [t1["id"], t2["id"]])
    c = _client()
    staged = c.post("/api/share/stage", headers=AUTH,
                    json={"kind": "trip", "trip_id": trip["id"]})
    assert staged.status_code == 200, staged.text
    sid = staged.json()["share"]["share_id"]
    uploaded = {}

    def _fake_host(name, data, expiry_h):
        uploaded["name"] = name
        uploaded["data"] = data
        return {"url": "https://litter.catbox.moe/cholla.gpx", "host": "Litterbox",
                "expiry_hours": expiry_h, "expiry_label": "Expires in 72 hours"}

    monkeypatch.setattr(share_link, "HOSTS", [_fake_host])
    r = c.post(f"/api/share/{sid}/link", headers=AUTH,
               json={"confirm": True, "expiry_hours": 72})
    assert r.status_code == 200, r.text
    assert uploaded["name"] == "Complete Cholla.gpx"
    assert not uploaded["name"].endswith(".zip")
    assert b"<gpx" in uploaded["data"]


def test_link_endpoint_requires_consent_and_auth(env, monkeypatch):
    manifest = stage_share_files([("trail.gpx", GPX)], title="Trail")
    sid = manifest["share_id"]
    c = _client()
    assert c.post(f"/api/share/{sid}/link", json={"confirm": True}).status_code == 401
    r = c.post(f"/api/share/{sid}/link", json={"confirm": False}, headers=AUTH)
    assert r.status_code == 400
    monkeypatch.setattr(
        share_link, "HOSTS",
        [lambda name, data, expiry_h: {
            "url": "https://litter.catbox.moe/ok.gpx", "host": "Litterbox",
            "expiry_hours": expiry_h, "expiry_label": "Expires in 72 hours"}],
    )
    r = c.post(f"/api/share/{sid}/link",
               json={"confirm": True, "expiry_hours": 72}, headers=AUTH)
    assert r.status_code == 200, r.text
    assert r.json()["qr_svg_data_uri"].startswith("data:image/svg+xml")


def test_ui_wiring():
    assert "Share link + QR…" in JS
    assert "Anyone with the link" in JS
    assert "GPS coordinates" in JS
    assert "confirm: true" in JS
    assert "share-link-expiry" in JS
    assert "segno" in (ROOT / "requirements.txt").read_text()


def test_text_it_and_copy_qr_wiring():
    assert "Copy QR image" in JS
    assert "Text it" in JS
    assert "sms:&body=" in JS  # macOS Messages
    assert "sms:?&body=" in JS  # Windows Phone Link / default
    assert "Phone Link" in JS and "iMessage" in JS
    assert "ClipboardItem" in JS
