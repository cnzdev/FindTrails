"""Tests for saved map Pins, Explore coordinate search, drag/coord move, and Pin-to-Pin / Pin-to-Trail Trips."""
from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import AppSettings
from app.connector import ConnectorResult
from app.main import _parse_direct_coordinates, app


def test_parse_direct_coordinates_formats() -> None:
    # Decimal degrees
    assert _parse_direct_coordinates("33.5142, -112.0123") == (33.5142, -112.0123)
    assert _parse_direct_coordinates("33.5142 -112.0123") == (33.5142, -112.0123)
    assert _parse_direct_coordinates("33.5142° N, 112.0123° W") == (33.5142, -112.0123)
    assert _parse_direct_coordinates("N33.5142 W112.0123") == (33.5142, -112.0123)
    assert _parse_direct_coordinates("lat: 33.5142, lon: -112.0123") == (33.5142, -112.0123)
    # DMS
    dms = _parse_direct_coordinates("""33°30'51.1"N 112°00'44.3"W""")
    assert dms is not None
    assert abs(dms[0] - 33.514194) < 1e-4
    assert abs(dms[1] - (-112.012306)) < 1e-4
    # DM
    dm = _parse_direct_coordinates("33° 30.85' N, 112° 00.74' W")
    assert dm is not None
    assert abs(dm[0] - 33.514167) < 1e-4
    assert abs(dm[1] - (-112.012333)) < 1e-4
    # Non-coordinates rejected
    assert _parse_direct_coordinates("Sedona, Arizona") is None
    assert _parse_direct_coordinates("10 20") is None
    assert _parse_direct_coordinates("95.0, -112.0") is None


def test_pin_crud_geocode_and_pin_to_pin_trip_gpx(tmp_path: Path, monkeypatch) -> None:
    import app.database as database
    import app.trips as trips

    monkeypatch.setattr(database, "DB_PATH", tmp_path / "library.db")
    monkeypatch.setattr(database, "DATA_DIR", tmp_path)
    database.init_db()

    tok = "test-pin-token-1234567890"
    trails_dir = tmp_path / "trails"
    trails_dir.mkdir(parents=True, exist_ok=True)
    settings = AppSettings(trails_dir=str(trails_dir))
    monkeypatch.setenv("FINDTRAILS_API_TOKEN", tok)
    monkeypatch.setattr("app.config.load_settings", lambda: settings)
    monkeypatch.setattr("app.main.load_settings", lambda: settings)
    monkeypatch.setattr("app.trips.load_settings", lambda: settings)
    hdr = {"Authorization": f"Bearer {tok}"}
    client = TestClient(app, base_url="http://127.0.0.1")

    # 1. Direct coordinate search in /api/geocode works offline without Nominatim
    geo = client.get("/api/geocode?q=33.51420, -112.01230", headers=hdr)
    assert geo.status_code == 200
    gbody = geo.json()
    assert len(gbody["results"]) == 1
    assert gbody["results"][0]["is_coordinates"] is True
    assert abs(gbody["results"][0]["lat"] - 33.5142) < 1e-5
    assert abs(gbody["results"][0]["lon"] - (-112.0123)) < 1e-5

    # 2. Pin name is required (blank name rejected with 422)
    bad = client.post("/api/pins", headers=hdr, json={"name": "   ", "lat": 33.51, "lon": -112.01})
    assert bad.status_code == 422

    # 3. Create two pins
    r1 = client.post(
        "/api/pins",
        headers=hdr,
        json={"name": "Trailhead Parking", "lat": 33.5100, "lon": -112.0100, "notes": "Free lot"},
    )
    assert r1.status_code == 200, r1.text
    pin1 = r1.json()["pin"]
    assert pin1["source"] == "pin"
    assert pin1["route_type"] == "Pin"
    assert Path(pin1["file_path"]).is_file()

    r2 = client.post(
        "/api/pins",
        headers=hdr,
        json={"name": "Summit Overlook", "lat": 33.5200, "lon": -112.0000},
    )
    assert r2.status_code == 200, r2.text
    pin2 = r2.json()["pin"]

    # 4. /api/trails/geojson puts pins in point_features with pin=1 and NOT in line_features
    gj = client.get("/api/trails/geojson", headers=hdr).json()
    pin_pts = [f for f in gj["points"]["features"] if f["properties"].get("pin") == 1]
    assert len(pin_pts) == 2
    assert len(gj["lines"]["features"]) == 0

    # 5. Add both pins to a Trip, route a connector between them, and export combined GPX
    trip = trips.create_trip("Pin-to-Pin Plan")
    trips.add_trails_to_trip(trip["id"], [pin1["id"], pin2["id"]])

    async def _fake_variants(start, end, rules):
        return [
            ConnectorResult(
                status="ok",
                coordinates=[[start[1], start[0], 400.0], [end[1], end[0], 520.0]],
                distance_km=1.45,
                elevation_gain_m=120.0,
                elevation_loss_m=0.0,
                max_grade_pct=9.0,
                on_network_pct=100.0,
                summary="0.90 mi • follows mapped paths",
                profile="most_mapped",
                profile_label="Most mapped",
            )
        ]

    monkeypatch.setattr(trips, "compute_connector_variants", _fake_variants)
    out = asyncio.run(trips.generate_trip_connectors(trip["id"]))
    assert len(out["connectors"]) == 1
    assert out["connectors"][0]["status"] == "ok"

    xml_bytes, _title, meta = trips.build_trip_combined_gpx_bytes(trip["id"], single_segment=True)
    xml = xml_bytes.decode("utf-8")
    assert meta["connector_segments"] == 1
    assert "Trailhead Parking" in xml
    assert "Summit Overlook" in xml
    assert "<wpt " in xml
    assert "<trkpt " in xml

    # 6. Moving pin2 via PATCH /api/pins/{id} updates coordinates, GPX file, and clears stale adjacent connector
    upd = client.patch(
        f"/api/pins/{pin2['id']}",
        headers=hdr,
        json={"name": "Summit Overlook (Moved)", "lat": 33.5250, "lon": -111.9950},
    )
    assert upd.status_code == 200, upd.text
    ubody = upd.json()
    assert ubody["moved"] is True
    assert ubody["pin"]["name"] == "Summit Overlook (Moved)"
    assert abs(ubody["pin"]["start_lat"] - 33.5250) < 1e-6
    assert abs(ubody["pin"]["start_lon"] - (-111.9950)) < 1e-6
    assert "33.525" in Path(ubody["pin"]["file_path"]).read_text(encoding="utf-8")

    # Stale connector touching moved pin2 was cleared so user can re-route
    trip_after = trips.get_trip(trip["id"], include_geojson=False)
    assert trip_after["connectors"] == []

    # Blank name update rejected
    bad_upd = client.patch(f"/api/pins/{pin2['id']}", headers=hdr, json={"name": "   "})
    assert bad_upd.status_code == 422

    # Pins must never surface in GPX Health "Needs Attention" even if a legacy health row exists
    database.upsert_gpx_health(
        pin1["id"], pin1["sha256"], "error",
        [{"code": "too_few_points", "severity": "error", "message": "Contains fewer than 2 valid GPS points"}],
        False,
    )
    assert database.list_gpx_health_issues(include_dismissed=True) == []


def test_frontend_pin_ui_and_drag_wiring() -> None:
    root = Path(__file__).resolve().parents[1]
    html = (root / "app" / "static" / "index.html").read_text(encoding="utf-8")
    js = (root / "app" / "static" / "app.js").read_text(encoding="utf-8")
    assert 'id="pin-modal"' in html
    assert 'id="pin-name-input"' in html
    assert 'data-act="drop-pin"' in html
    assert 'data-trip-ctx="drop-pin"' in js
    assert "_attachPinDragHandlers" in js
    assert "trail-pins-layer" in js
    assert "explore-pins-layer" in js
    assert "trip-pins-layer" in js
    assert "is_coordinates" in js
