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
    monkeypatch.setattr(share_link, "LINKS_FILE", tmp_path / "share_links.json")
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


def test_trip_card_share_button_and_reshare_lifecycle(env, monkeypatch):
    import app.trips as trips

    # UI wiring for Share button directly on each My Trips card + re-share controls.
    assert 'data-trip-action="share-trip"' in JS
    assert "trip-card-share-btn" in JS
    assert "trip-live-link-badge" in JS
    assert "share-link-reuse-banner" in JS
    assert "share-link-older-notice" in JS
    assert "Upload fresh link" in JS
    assert "Forget saved link" in JS

    p1 = env / "c1.gpx"
    p2 = env / "c2.gpx"
    p1.write_bytes(
        b'<gpx version="1.1"><trk><trkseg>'
        b'<trkpt lat="33.50" lon="-112.00"><ele>400</ele></trkpt>'
        b'<trkpt lat="33.51" lon="-111.99"><ele>460</ele></trkpt>'
        b"</trkseg></trk></gpx>"
    )
    p2.write_bytes(
        b'<gpx version="1.1"><trk><trkseg>'
        b'<trkpt lat="33.51" lon="-111.99"><ele>460</ele></trkpt>'
        b'<trkpt lat="33.52" lon="-111.98"><ele>530</ele></trkpt>'
        b"</trkseg></trk></gpx>"
    )
    t1 = database.insert_trail({
        "name": "Leg One", "filename": "c1.gpx", "file_path": str(p1),
        "country": "USA", "state": "Arizona", "source": "file", "source_id": "c1",
        "source_url": None, "sha256": "c1", "distance_km": 1.5,
        "elevation_gain_m": 60.0, "elevation_loss_m": 0.0, "route_type": "One-Way",
        "difficulty": "", "activities": ["Hiking"], "gpx_date": "",
        "min_lat": 33.50, "max_lat": 33.51, "min_lon": -112.00, "max_lon": -111.99,
        "center_lat": 33.505, "center_lon": -111.995,
        "start_lat": 33.50, "start_lon": -112.00, "end_lat": 33.51, "end_lon": -111.99,
        "point_count": 2,
        "geojson": '{"type":"LineString","coordinates":[[-112.00,33.50],[-111.99,33.51]]}',
    })
    t2 = database.insert_trail({
        "name": "Leg Two", "filename": "c2.gpx", "file_path": str(p2),
        "country": "USA", "state": "Arizona", "source": "file", "source_id": "c2",
        "source_url": None, "sha256": "c2", "distance_km": 1.5,
        "elevation_gain_m": 70.0, "elevation_loss_m": 0.0, "route_type": "One-Way",
        "difficulty": "", "activities": ["Hiking"], "gpx_date": "",
        "min_lat": 33.51, "max_lat": 33.52, "min_lon": -111.99, "max_lon": -111.98,
        "center_lat": 33.515, "center_lon": -111.985,
        "start_lat": 33.51, "start_lon": -111.99, "end_lat": 33.52, "end_lon": -111.98,
        "point_count": 2,
        "geojson": '{"type":"LineString","coordinates":[[-111.99,33.51],[-111.98,33.52]]}',
    })
    trip = trips.create_trip("Desert Traverse")
    trips.add_trails_to_trip(trip["id"], [t1["id"], t2["id"]])

    upload_calls = []

    def _fake_host(name, data, expiry_h):
        idx = len(upload_calls) + 1
        upload_calls.append((name, len(data), expiry_h))
        return {
            "url": f"https://litter.catbox.moe/traverse{idx}.gpx",
            "host": "Litterbox",
            "expiry_hours": expiry_h,
            "expiry_label": f"Expires in {expiry_h} hours",
        }

    monkeypatch.setattr(share_link, "HOSTS", [_fake_host])
    c = _client()

    # 1) First share: no existing link yet -> uploads once & records in local registry.
    s1 = c.post("/api/share/stage", headers=AUTH, json={"kind": "trip", "trip_id": trip["id"]})
    assert s1.status_code == 200
    assert s1.json()["existing_links"] == {"exact": [], "older": []}
    sid1 = s1.json()["share"]["share_id"]

    r1 = c.post(f"/api/share/{sid1}/link", headers=AUTH, json={"confirm": True, "expiry_hours": 72})
    assert r1.status_code == 200
    link1 = r1.json()
    assert link1["url"] == "https://litter.catbox.moe/traverse1.gpx"
    assert link1["reused"] is False
    assert len(upload_calls) == 1

    # /api/trips surfaces the active link summary for the trip card badge.
    trips_res = c.get("/api/trips", headers=AUTH)
    assert trips_res.status_code == 200
    assert trips_res.json()["active_share_links"][str(trip["id"])]["url"] == link1["url"]

    # 2) Re-sharing the UNCHANGED trip finds the exact live link at stage time AND reuses it without re-uploading.
    s2 = c.post("/api/share/stage", headers=AUTH, json={"kind": "trip", "trip_id": trip["id"]})
    assert s2.status_code == 200
    ex2 = s2.json()["existing_links"]
    assert len(ex2["exact"]) == 1 and ex2["exact"][0]["url"] == link1["url"]
    assert ex2["exact"][0]["qr_svg_data_uri"].startswith("data:image/svg+xml;base64,")
    assert ex2["older"] == []

    r2 = c.post(
        f"/api/share/{s2.json()['share']['share_id']}/link",
        headers=AUTH,
        json={"confirm": True, "expiry_hours": 72},
    )
    assert r2.status_code == 200
    assert r2.json()["reused"] is True
    assert r2.json()["url"] == link1["url"]
    assert len(upload_calls) == 1  # zero extra third-party uploads!

    # 3) Explicit force_new=True uploads a fresh link even when an exact match exists.
    r_fresh = c.post(
        f"/api/share/{s2.json()['share']['share_id']}/link",
        headers=AUTH,
        json={"confirm": True, "expiry_hours": 24, "force_new": True},
    )
    assert r_fresh.status_code == 200
    link2 = r_fresh.json()
    assert link2["reused"] is False
    assert link2["url"] == "https://litter.catbox.moe/traverse2.gpx"
    assert len(upload_calls) == 2

    # 4) Modifying the trip (e.g., reversing a trail) moves prior links into `older`
    #    so the user never unknowingly sends an outdated GPX route.
    trips.update_trip_trail(trip["id"], t2["id"], {"reversed": True})
    s3 = c.post("/api/share/stage", headers=AUTH, json={"kind": "trip", "trip_id": trip["id"]})
    assert s3.status_code == 200
    ex3 = s3.json()["existing_links"]
    assert ex3["exact"] == []
    assert len(ex3["older"]) == 2
    assert ex3["older"][0]["url"] == link2["url"]

    # 5) Remote liveness verification forgets a link if the host evicted it early (HTTP 404).
    gone_client = httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(404)))
    v = share_link.verify_or_forget_link(link2["id"], client=gone_client)
    assert v["alive"] is False and v["reason"] == "remote_gone"

    # 6) Explicit forget endpoint drops remaining saved link from local registry.
    del_res = c.delete(f"/api/share/links/{link1['id']}", headers=AUTH)
    assert del_res.status_code == 200 and del_res.json()["deleted"] is True
    assert c.get("/api/share/links?subject_prefix=trip:", headers=AUTH).json()["links"] == []


def test_garmin_compatible_single_trkseg_export_and_custom_badge(env, monkeypatch):
    import gpxpy
    import app.organizer as organizer
    import app.trips as trips

    p1 = env / "seg1.gpx"
    p2 = env / "seg2.gpx"
    p1.write_bytes(
        b'<gpx version="1.1"><trk><name>Trail A</name><trkseg>'
        b'<trkpt lat="33.5000" lon="-112.0000"><ele>410</ele></trkpt>'
        b'<trkpt lat="33.5050" lon="-111.9950"><ele>455</ele></trkpt>'
        b"</trkseg></trk></gpx>"
    )
    p2.write_bytes(
        b'<gpx version="1.1"><trk><name>Trail B</name><trkseg>'
        b'<trkpt lat="33.5100" lon="-111.9900"><ele>500</ele></trkpt>'
        b'<trkpt lat="33.5160" lon="-111.9840"><ele>560</ele></trkpt>'
        b"</trkseg></trk></gpx>"
    )
    t1 = database.insert_trail({
        "name": "Trail A", "filename": "seg1.gpx", "file_path": str(p1),
        "country": "USA", "state": "Arizona", "source": "osm", "source_id": "w1",
        "source_url": None, "sha256": "seg1_sha", "distance_km": 0.75,
        "elevation_gain_m": 45.0, "elevation_loss_m": 0.0, "route_type": "One-Way",
        "difficulty": "", "activities": ["Hiking"], "gpx_date": "",
        "min_lat": 33.500, "max_lat": 33.505, "min_lon": -112.000, "max_lon": -111.995,
        "center_lat": 33.5025, "center_lon": -111.9975,
        "start_lat": 33.500, "start_lon": -112.000, "end_lat": 33.505, "end_lon": -111.995,
        "point_count": 2,
        "geojson": '{"type":"LineString","coordinates":[[-112.000,33.500],[-111.995,33.505]]}',
    })
    t2 = database.insert_trail({
        "name": "Trail B", "filename": "seg2.gpx", "file_path": str(p2),
        "country": "USA", "state": "Arizona", "source": "osm", "source_id": "w2",
        "source_url": None, "sha256": "seg2_sha", "distance_km": 0.85,
        "elevation_gain_m": 60.0, "elevation_loss_m": 0.0, "route_type": "One-Way",
        "difficulty": "", "activities": ["Hiking"], "gpx_date": "",
        "min_lat": 33.510, "max_lat": 33.516, "min_lon": -111.990, "max_lon": -111.984,
        "center_lat": 33.513, "center_lon": -111.987,
        "start_lat": 33.510, "start_lon": -111.990, "end_lat": 33.516, "end_lon": -111.984,
        "point_count": 2,
        "geojson": '{"type":"LineString","coordinates":[[-111.990,33.510],[-111.984,33.516]]}',
    })
    assert t1["is_custom"] is False and t2["is_custom"] is False

    trip = trips.create_trip("Garmin Multi-Segment Test")
    trips.add_trails_to_trip(trip["id"], [t1["id"], t2["id"]])
    # Attach a connector whose start/end meet Trail A's end and Trail B's start
    with database.get_db() as conn:
        conn.execute(
            """
            INSERT INTO trip_connectors (
                trip_id, leg_index, from_trail_id, to_trail_id, status,
                distance_km, elevation_gain_m, elevation_loss_m, max_grade_pct,
                on_network_pct, summary, warnings_json, geojson, updated_at
            ) VALUES (?, 0, ?, ?, 'ok', 0.72, 45.0, 0.0, 8.0, 100.0, 'Trail link', '[]', ?, '2026-12-28T00:00:00Z')
            """,
            (
                trip["id"],
                t1["id"],
                t2["id"],
                '{"type":"LineString","coordinates":[[-111.9950,33.5050,455],[-111.9925,33.5075,478],[-111.9900,33.5100,500]]}',
            ),
        )

    c = _client()

    # 1) External trip share & download produce ONE continuous <trkseg> (Garmin Connect compatible!)
    #    with duplicate seam points deduplicated (2 + 3 + 2 - 2 seams = 5 points) and no <trail_origin>.
    dl_trip = c.get(f"/api/trips/{trip['id']}/combined-gpx", headers=AUTH)
    assert dl_trip.status_code == 200
    assert b"trail_origin" not in dl_trip.content
    parsed_dl = gpxpy.parse(dl_trip.content.decode("utf-8"))
    assert len(parsed_dl.tracks) == 1
    assert len(parsed_dl.tracks[0].segments) == 1
    pts = parsed_dl.tracks[0].segments[0].points
    assert len(pts) == 5
    assert abs(pts[0].latitude - 33.5000) < 1e-5
    assert abs(pts[2].latitude - 33.5075) < 1e-5
    assert abs(pts[-1].latitude - 33.5160) < 1e-5
    assert len(parsed_dl.waypoints) == 4

    staged_trip = c.post("/api/share/stage", headers=AUTH, json={"kind": "trip", "trip_id": trip["id"]})
    assert staged_trip.status_code == 200
    sid = staged_trip.json()["share"]["share_id"]
    shared_bytes = c.get(f"/api/share/{sid}/files/0", headers=AUTH).content
    assert b"trail_origin" not in shared_bytes
    assert len(gpxpy.parse(shared_bytes.decode("utf-8")).tracks[0].segments) == 1

    # 2) Saving Complete Plan into My Trails keeps 3 internal segments on disk for FindTrails' GPX Editor,
    #    marks the saved trail `is_custom=True`, AND flattens to 1 <trkseg> when downloaded/shared externally!
    from app.config import AppSettings
    import app.gpx_health as gpx_health

    lib_dir = env / "lib"
    lib_dir.mkdir(parents=True, exist_ok=True)
    settings = AppSettings(trails_dir=str(lib_dir))
    monkeypatch.setattr("app.config.load_settings", lambda: settings)
    monkeypatch.setattr("app.trips.load_settings", lambda: settings)
    monkeypatch.setattr("app.main.load_settings", lambda: settings)
    monkeypatch.setattr(gpx_health.gpx_health_checker, "schedule_check", lambda **_kw: None)
    monkeypatch.setattr(organizer, "enrich_gpx_elevation_detailed", lambda data: (data, False, 0, 0))
    saved_plan = trips.save_trip_combined_gpx_to_library(trip["id"], new_name="Saved Cholla Linkup")
    super_id = saved_plan["trail"]["id"]
    super_row = database.get_trail_by_id(super_id, include_geojson=False)
    assert super_row is not None and super_row["is_custom"] is True
    assert len(gpxpy.parse(Path(super_row["file_path"]).read_text(encoding="utf-8")).tracks[0].segments) == 3

    ext_dl = c.get(f"/api/trails/{super_id}/download?fmt=gpx", headers=AUTH)
    assert ext_dl.status_code == 200
    assert b"trail_origin" not in ext_dl.content
    assert len(gpxpy.parse(ext_dl.content.decode("utf-8")).tracks[0].segments) == 1

    # 3) Overwriting a non-custom OSM trail in-place marks it `is_custom=True`, and GET /api/trails
    #    exposes both `is_custom` and `created_at` for the Custom filter chip & Date Added sort.
    edited_xml = (
        b'<gpx version="1.1"><trk><name>Trail A Mod</name><trkseg>'
        b'<trkpt lat="33.5000" lon="-112.0000"><ele>410</ele></trkpt>'
        b'<trkpt lat="33.5030" lon="-111.9970"><ele>432</ele></trkpt>'
        b'<trkpt lat="33.5050" lon="-111.9950"><ele>455</ele></trkpt>'
        b"</trkseg></trk></gpx>"
    )
    rep = organizer.replace_trail_gpx_bytes(t1["id"], edited_xml, override_name="Trail A Mod")
    assert rep.status in ("imported", "updated") or rep.trail is not None

    list_res = c.get("/api/trails", headers=AUTH)
    assert list_res.status_code == 200
    by_id = {row["id"]: row for row in list_res.json()["trails"]}
    assert by_id[t1["id"]]["is_custom"] is True
    assert by_id[t2["id"]]["is_custom"] is False
    assert by_id[super_id]["is_custom"] is True
    assert all(bool(row.get("created_at")) for row in by_id.values())

    html = (ROOT / "app/static/index.html").read_text(encoding="utf-8")
    css = (ROOT / "app/static/styles.css").read_text(encoding="utf-8")
    js_now = (ROOT / "app/static/app.js").read_text(encoding="utf-8")
    assert 'data-chip="custom"' in html
    assert 'id="lib-sort"' in html and 'value="added_desc"' in html and 'value="added_asc"' in html
    assert ".mini-tag.custom-badge" in css
    assert "function _isCustomTrail" in js_now and "function _sortLibraryTrails" in js_now

    # Multi-trail Send -> Temp Link & QR staging zips 2+ selected trails
    staged_multi = c.post(
        "/api/share/stage",
        headers=AUTH,
        json={"kind": "trails", "trail_ids": [t1["id"], t2["id"]], "fmt": "gpx"},
    )
    assert staged_multi.status_code == 200
    manifest = staged_multi.json()["share"]
    assert len(manifest["files"]) == 2
    found_share = share.get_staged_share(manifest["share_id"])
    assert found_share is not None
    zip_name, zip_bytes = share_link.bundle_for_link(found_share[0], found_share[1])
    assert zip_name.endswith(".zip")
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        assert len(zf.namelist()) == 2
    assert 'id="btn-send-temp-link"' in html
    assert '"btn-send-temp-link"' in js_now
