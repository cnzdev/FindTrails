"""Integration tests for Explore -> Trip Area Candidates, Loop Slicing,
User-Confirmed Reversals, 3D/OSM Connector Generation, Super-Set GPX, and
GPX Editor 'connector' segment-origin round-trip.
"""
from __future__ import annotations

import json
from pathlib import Path

import gpxpy
import pytest
from fastapi.testclient import TestClient

import app.connector as connector_mod
import app.database as database
import app.gpx_health as gpx_health
import app.organizer as organizer
from app.config import AppSettings
from app.connector import ConnectorResult
from app.main import app

TOKEN = "test-token-trip-planner-1234567890"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def _make_gpx(name: str, pts: list[tuple[float, float, float]]) -> bytes:
    trkpts = "\n".join(
        f'<trkpt lat="{lat:.6f}" lon="{lon:.6f}"><ele>{ele:.1f}</ele></trkpt>'
        for lat, lon, ele in pts
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<gpx version="1.1" creator="test" xmlns="http://www.topografix.com/GPX/1/1">\n'
        f"<trk><name>{name}</name><trkseg>\n{trkpts}\n</trkseg></trk></gpx>\n"
    ).encode("utf-8")


@pytest.fixture()
def planner_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    trails_dir = tmp_path / "trails"
    trails_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "library.db")
    monkeypatch.setattr(database, "DATA_DIR", tmp_path)
    monkeypatch.setenv("FINDTRAILS_API_TOKEN", TOKEN)
    database.init_db()

    settings = AppSettings(trails_dir=str(trails_dir))
    monkeypatch.setattr("app.config.load_settings", lambda: settings)
    monkeypatch.setattr("app.trips.load_settings", lambda: settings)
    monkeypatch.setattr("app.main.load_settings", lambda: settings)
    monkeypatch.setattr(gpx_health.gpx_health_checker, "schedule_check", lambda **_kw: None)
    monkeypatch.setattr(
        organizer,
        "enrich_gpx_elevation_detailed",
        lambda data: (data, False, 0, 0),
    )
    return tmp_path, settings


def test_area_candidates_and_auto_materialize_discovered_trail(planner_env) -> None:
    _tmp, settings = planner_env
    # 1 library trail + 1 discovered_cache-only Explore trail inside Sedona bbox
    lib_gpx = _make_gpx(
        "Bell Rock Path",
        [(34.800, -111.765, 1300.0), (34.805, -111.760, 1330.0)],
    )
    lib_res = organizer.ingest_gpx_bytes(
        lib_gpx, "Bell Rock Path.gpx", "file", None, None, "Bell Rock Path", False, settings
    )
    assert lib_res.trail is not None

    database.upsert_discovered_trails(
        [
            {
                "cache_key": "osm_park::way/999001",
                "source": "osm_park",
                "source_id": "way/999001",
                "source_label": "OSM Trail",
                "name": "Courthouse Butte Loop",
                "country": "United States",
                "state": "Arizona",
                "region": "Sedona",
                "distance_km": 6.2,
                "route_type": "Loop",
                "difficulty": "Blue (Intermediate)",
                "surface": "dirt",
                "activities": json.dumps(["Hiking"]),
                "description": "",
                "url": "",
                "min_lat": 34.795,
                "max_lat": 34.812,
                "min_lon": -111.762,
                "max_lon": -111.748,
                "start_lat": 34.805,
                "start_lon": -111.760,
                "geojson": json.dumps(
                    {
                        "type": "LineString",
                        "coordinates": [
                            [-111.760, 34.805],
                            [-111.750, 34.810],
                            [-111.749, 34.798],
                            [-111.755, 34.796],
                            [-111.760, 34.805],
                        ],
                    }
                ),
            }
        ]
    )

    client = TestClient(app, base_url="http://127.0.0.1")
    resp = client.post(
        "/api/trips",
        headers=AUTH,
        json={
            "name": "Sedona Traverse",
            "area_bbox": {"south": 34.78, "north": 34.83, "west": -111.78, "east": -111.73},
            "area_label": "Sedona, Arizona",
        },
    )
    assert resp.status_code == 200
    trip = resp.json()["trip"]
    trip_id = trip["id"]
    assert trip["area_bbox"]["south"] == 34.78
    assert trip["area_label"] == "Sedona, Arizona"

    cands_resp = client.get(f"/api/trips/{trip_id}/area-candidates", headers=AUTH)
    assert cands_resp.status_code == 200
    cands = cands_resp.json()["candidates"]
    names = {c["name"]: c for c in cands}
    assert "Bell Rock Path" in names and names["Bell Rock Path"]["in_library"] is True
    assert "Courthouse Butte Loop" in names and names["Courthouse Butte Loop"]["in_library"] is False

    # Adding the discovered Explore trail auto-imports it into My Trails and appends it to the trip!
    add_resp = client.post(
        f"/api/trips/{trip_id}/area-trails",
        headers=AUTH,
        json={
            "trail_ids": [lib_res.trail["id"]],
            "cache_keys": ["osm_park::way/999001"],
        },
    )
    assert add_resp.status_code == 200
    updated_trip = add_resp.json()["trip"]
    assert [m["name"] for m in updated_trip["trails"]] == [
        "Bell Rock Path",
        "Courthouse Butte Loop",
    ]
    # Verify Courthouse Butte Loop now exists in My Trails library
    loop_member = updated_trip["trails"][1]
    assert database.get_trail_by_id(loop_member["id"], include_geojson=False) is not None


def test_loop_cut_reversal_connectors_and_superset_gpx_editor_roundtrip(
    planner_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    _tmp, settings = planner_env
    # Trail 1: Loop starting/ending at (-111.800, 34.800) with far eastern apex at index 2 (-111.770, 34.800)
    loop_pts = [
        (34.800, -111.800, 1300.0),
        (34.806, -111.785, 1340.0),
        (34.800, -111.770, 1380.0),  # index 2: far apex!
        (34.794, -111.785, 1330.0),
        (34.800, -111.800, 1300.0),
    ]
    t1 = organizer.ingest_gpx_bytes(
        _make_gpx("Mesa Loop", loop_pts), "Mesa Loop.gpx", "file", None, None, "Mesa Loop", False, settings
    ).trail
    # Trail 2: Stored East -> West ((-111.730, 34.800) -> (-111.758, 34.800)), so reversing makes its start right near (-111.758, 34.800)!
    t2_pts = [
        (34.800, -111.730, 1450.0),
        (34.800, -111.744, 1420.0),
        (34.800, -111.758, 1395.0),
    ]
    t2 = organizer.ingest_gpx_bytes(
        _make_gpx("Canyon Spur", t2_pts), "Canyon Spur.gpx", "file", None, None, "Canyon Spur", False, settings
    ).trail
    assert t1 and t2

    client = TestClient(app, base_url="http://127.0.0.1")
    trip_id = client.post("/api/trips", headers=AUTH, json={"name": "Cut & Connect"}).json()["trip"]["id"]
    client.post(f"/api/trips/{trip_id}/trails", headers=AUTH, json={"trail_ids": [t1["id"], t2["id"]]})

    # Fetch canonical geometry for the loop cut tool
    geom_info = client.get(
        f"/api/trips/{trip_id}/trails/{t1['id']}/geometry", headers=AUTH
    ).json()
    assert geom_info["total_vertex_count"] == 5

    # Cut loop at apex (keep indices 0..2, discarding the return half 2..4!)
    cut_resp = client.patch(
        f"/api/trips/{trip_id}/trails/{t1['id']}",
        headers=AUTH,
        json={"trim_start_idx": 0, "trim_end_idx": 2},
    )
    assert cut_resp.status_code == 200
    m1_after_cut = client.get(f"/api/trips/{trip_id}", headers=AUTH).json()["trip"]["trails"][0]
    assert m1_after_cut["is_trimmed"] is True
    assert abs(m1_after_cut["effective_end_lon"] - (-111.770)) < 1e-4
    assert m1_after_cut["distance_km"] < m1_after_cut["full_distance_km"] * 0.65

    # Original Mesa Loop in My Trails is completely untouched!
    orig_t1 = database.get_trail_by_id(t1["id"], include_geojson=True)
    assert orig_t1 is not None and len(orig_t1["geojson"]["coordinates"]) == 5

    # Preview reversals: Trail 2 should be proposed for reversal!
    prev_resp = client.post(f"/api/trips/{trip_id}/connectors/preview-reversals", headers=AUTH)
    assert prev_resp.status_code == 200
    proposals = prev_resp.json()["proposals"]
    assert len(proposals) == 1
    assert proposals[0]["trail_id"] == t2["id"]
    assert proposals[0]["proposed_reversed"] is True

    # User approves reversing Trail 2
    app_rev = client.post(
        f"/api/trips/{trip_id}/connectors/apply-reversals",
        headers=AUTH,
        json={"reversals": {str(t2["id"]): True}},
    )
    assert app_rev.status_code == 200
    assert app_rev.json()["trip"]["trails"][1]["reversed"] is True

    # Stub async compute_connector so test runs 100% offline while verifying endpoint wiring
    async def _fake_compute(start, end, rules):
        return ConnectorResult(
            status="ok",
            coordinates=[
                [start[1], start[0], 1380.0],
                [0.5 * (start[1] + end[1]), 0.5 * (start[0] + end[0]) + 0.001, 1388.0],
                [end[1], end[0], 1395.0],
            ],
            distance_km=1.12,
            elevation_gain_m=15.0,
            elevation_loss_m=0.0,
            max_grade_pct=11.5,
            on_network_pct=65.0,
            summary="0.70 mi • 65% mapped path/road • 35% off-trail 3D terrain • ↗ 49 ft • max 12% grade",
            warnings=[],
        )

    async def _fake_variants(start, end, rules):
        return [await _fake_compute(start, end, rules)]
    monkeypatch.setattr("app.trips.compute_connector_variants", _fake_variants)

    gen_resp = client.post(
        f"/api/trips/{trip_id}/connectors/generate",
        headers=AUTH,
        json={"rules": {"activity": "hiking", "max_grade_pct": 30.0}},
    )
    assert gen_resp.status_code == 200
    gtrip = gen_resp.json()["trip"]
    assert len(gtrip["connectors"]) == 1
    assert gtrip["connectors"][0]["status"] == "ok"
    assert gtrip["connector_distance_km"] == 1.12
    assert gtrip["combined_distance_km"] > gtrip["total_distance_km"]

    # Save Complete Plan as Single Super-Set GPX
    save_resp = client.post(
        f"/api/trips/{trip_id}/save-combined-gpx",
        headers=AUTH,
        json={"new_name": "Sedona Grand Linkup"},
    )
    assert save_resp.status_code == 200
    saved_data = save_resp.json()
    assert saved_data["real_segments"] == 2
    assert saved_data["connector_segments"] == 1
    assert saved_data["waypoints"] == 4
    super_id = saved_data["trail"]["id"]

    # Inspect raw GPX XML on disk: verify sliced loop (3 pts), connector segment, reversed Trail 2, and waypoints!
    super_row = database.get_trail_by_id(super_id, include_geojson=False)
    assert super_row is not None
    parsed_super = gpxpy.parse(Path(super_row["file_path"]).read_text(encoding="utf-8"))
    segs = parsed_super.tracks[0].segments
    assert len(segs) == 3
    assert len(segs[0].points) == 3  # Cut loop kept 3 of 5 points!
    assert abs(segs[0].points[-1].longitude - (-111.770)) < 1e-4
    # Reversed Trail 2 starts at -111.758 and finishes at -111.730
    assert abs(segs[2].points[0].longitude - (-111.758)) < 1e-4
    assert abs(segs[2].points[-1].longitude - (-111.730)) < 1e-4

    wpt_names = [w.name for w in parsed_super.waypoints]
    assert any("Start #1: Mesa Loop" in n for n in wpt_names)
    assert any("Connector 1->2 Start" in n for n in wpt_names)
    assert any("Trail #2 Start: Canyon Spur" in n for n in wpt_names)
    assert any("Finish: Canyon Spur" in n for n in wpt_names)

    # Open Super-Set GPX in GPX Trail Editor (/editable) -> verify segment_origins == ["original", "connector", "original"]!
    ed_resp = client.get(f"/api/trails/{super_id}/editable", headers=AUTH)
    assert ed_resp.status_code == 200
    ed_body = ed_resp.json()
    assert ed_body["segment_origins"] == ["original", "connector", "original"]
    assert len(ed_body["waypoints"]) == 4

    # Reorder invalidates connectors automatically so stale legs never persist
    reord = client.post(
        f"/api/trips/{trip_id}/reorder",
        headers=AUTH,
        json={"trail_ids": [t2["id"], t1["id"]]},
    )
    assert reord.status_code == 200
    assert reord.json()["trip"]["connectors"] == []


def test_frontend_wiring_and_standalone_pyinstaller_safety() -> None:
    root = Path(__file__).resolve().parent.parent
    html = (root / "app/static/index.html").read_text(encoding="utf-8")
    js = (root / "app/static/app.js").read_text(encoding="utf-8")
    css = (root / "app/static/styles.css").read_text(encoding="utf-8")
    conn_src = (root / "app/connector.py").read_text(encoding="utf-8")

    # Explore right-click Plan Here + Area Trails + Loop Cut + Reversals + Editor Connector layer
    assert 'data-act="plan-here"' in html
    assert 'data-act="plan-existing"' in html
    assert 'id="trip-area-panel"' in html
    assert 'id="trip-cut-banner"' in html
    assert 'id="trip-reversal-banner"' in html
    assert 'id="trip-connector-panel"' in html
    assert 'id="set-max-connector-mi"' in html
    assert "editor-legend-connector" in html and ".editor-legend-connector" in css
    assert 'id: "ed-lines-connector"' in js
    assert "function startPlanFromMapSpot(" in js
    assert "function startTripTrailCut(" in js
    assert "function requestGenerateTripConnectors(" in js
    assert "function saveTripCombinedGpx(" in js

    # Standalone Windows (.spec) and macOS (_macos.spec) exclude PIL/matplotlib/tkinter
    # and ship zero C-based GIS libraries: verify connector.py imports none of them.
    import ast

    tree = ast.parse(conn_src)
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])

    forbidden = {"PIL", "Pillow", "matplotlib", "tkinter", "rasterio", "osgeo", "gdal", "shapely", "pyproj"}
    assert imported_roots.isdisjoint(forbidden), f"Forbidden dependency imported: {imported_roots & forbidden}"

