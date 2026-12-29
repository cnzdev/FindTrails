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
    m1_from_patch = cut_resp.json()["trip"]["trails"][0]
    assert m1_from_patch["is_trimmed"] is True
    assert m1_from_patch.get("geojson") is not None
    assert abs(m1_from_patch["effective_end_lon"] - (-111.770)) < 1e-4

    # Reversing via PATCH immediately returns swapped effective start/end + geojson
    rev_resp = client.patch(
        f"/api/trips/{trip_id}/trails/{t1['id']}",
        headers=AUTH,
        json={"reversed": True},
    )
    assert rev_resp.status_code == 200
    m1_rev = rev_resp.json()["trip"]["trails"][0]
    assert m1_rev["reversed"] is True
    assert abs(m1_rev["effective_start_lon"] - (-111.770)) < 1e-4
    assert abs(m1_rev["effective_end_lon"] - (-111.800)) < 1e-4
    # Restore non-reversed so the downstream reversal-proposal test sees original orientation
    client.patch(
        f"/api/trips/{trip_id}/trails/{t1['id']}",
        headers=AUTH,
        json={"reversed": False},
    )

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
    assert 'id="trip-workspace-resizer"' in html
    assert 'id="trip-right-pane"' in html
    assert 'id="trip-selected-section"' in html
    assert 'id="trip-map-context-menu"' in html
    assert 'id="btn-trip-terrain"' in html
    assert 'id="btn-trip-box-zoom"' in html
    assert 'id="trip-cut-banner"' in html
    assert 'id="trip-reversal-banner"' in html
    assert 'id="trip-connector-panel"' in html
    # Reversal & step-by-step wizard banners must sit directly inside the connector panel
    # right beneath the Find Connecting Paths button so clicking it never looks silent.
    assert 'id="trip-connect-wizard"' in html
    assert html.index('id="trip-connector-panel"') < html.index('id="btn-trip-generate-connectors"') < html.index('id="trip-connect-wizard"') < html.index('id="trip-reversal-banner"') < html.index('id="trip-area-panel"')
    assert 'id="set-max-connector-mi"' in html
    assert "editor-legend-connector" in html and ".editor-legend-connector" in css
    assert ".trip-workspace-resizer" in css and ".trip-right-pane" in css
    assert ".trip-inline-banner.banner-attention" in css
    assert ".trip-connector-leg.leg-placeholder" in css
    assert ".trip-card-updated" in css
    assert ".trip-card-actions" in css
    assert "function _fmtTripModifiedCompact(" in js
    assert 'data-trip-action="delete-trip-card"' in js
    # Never pass e.currentTarget to _setBtnBusy after an await (DOM resets it to null)
    assert "_setBtnBusy(e.currentTarget, false)" not in js
    assert 'id: "ed-lines-connector"' in js
    assert 'id: "trip-lines-selected"' in js
    assert 'id: "trip-placeholders-layer"' in js
    assert 'data-trip-action="edit-trail"' in js
    assert "function startPlanFromMapSpot(" in js
    assert "function startTripTrailCut(" in js
    assert "function requestGenerateTripConnectors(" in js
    assert "function startStepByStepConnect(" in js
    assert "function _advanceConnectWizard(" in js
    assert "function _routeWizardLeg(" in js
    assert "function _tripPlaceholderLegHtml(" in js
    assert "function _tripWizardInlineHtml(" in js
    assert "function _focusActiveWizardBox(" in js
    assert "function _focusTripPlaceholder(" in js
    assert ".trip-leg-wizard-inline" in css
    assert ".trip-connector-leg.wizard-reversal" in css
    assert ".trip-connector-leg.leg-done" in css
    assert ".trip-outback-glow" in css
    assert "trip-outback-glow" in js
    assert "_renderTripConnectWizardBanner({ focus: true })" in js
    assert "function saveTripCombinedGpx(" in js
    assert "function _initTripWorkspaceResizer(" in js
    assert "function _buildCutGeometry(" in js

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


def test_multilinestring_slice_and_reverse_preserves_segment_breaks() -> None:
    from app.trips import _apply_member_slice_and_direction, _flatten_geojson_with_breaks

    raw_multi = {
        "type": "MultiLineString",
        "coordinates": [
            [[-111.950, 33.510], [-111.960, 33.515], [-111.970, 33.520]],
            [[-112.020, 33.540], [-112.025, 33.545], [-112.030, 33.550]],
        ],
    }
    flat, breaks = _flatten_geojson_with_breaks(raw_multi)
    assert len(flat) == 6
    assert breaks == [3]

    # Reversing a MultiLineString keeps it a MultiLineString (no straight jump line!)
    item_rev = {"distance_km": 4.0, "elevation_gain_m": 200.0, "reversed": True}
    _apply_member_slice_and_direction(item_rev, raw_multi, include_geojson=True)
    assert item_rev["geojson"]["type"] == "MultiLineString"
    assert len(item_rev["geojson"]["coordinates"]) == 2
    assert item_rev["geojson"]["coordinates"][0][0] == [-112.030, 33.550]
    assert item_rev["geojson"]["coordinates"][1][-1] == [-111.950, 33.510]

    # Slicing across the gap (indices 1..4) still preserves the 2 separate segments
    item_cut = {
        "distance_km": 4.0,
        "elevation_gain_m": 200.0,
        "reversed": False,
        "trim_start_idx": 1,
        "trim_end_idx": 4,
    }
    _apply_member_slice_and_direction(item_cut, raw_multi, include_geojson=True)
    assert item_cut["geojson"]["type"] == "MultiLineString"
    assert len(item_cut["geojson"]["coordinates"]) == 2
    assert len(item_cut["geojson"]["coordinates"][0]) == 2
    assert len(item_cut["geojson"]["coordinates"][1]) == 2
    # Distance must NOT include the ~5.5 km air gap between disconnected segments
    assert item_cut["distance_km"] < 3.0


def test_scan_area_candidates_fetches_non_library_public_trails(
    planner_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    _tmp, _settings = planner_env
    client = TestClient(app, base_url="http://127.0.0.1")
    trip_id = client.post("/api/trips", headers=AUTH, json={"name": "Live Scan Plan"}).json()["trip"]["id"]

    scanned_keys: list[str] = []

    async def _fake_explore_bbox(south, north, west, east, refresh=False, tile_key=None, zoom=None):
        scanned_keys.append(str(tile_key))
        database.upsert_discovered_trails(
            [
                {
                    "cache_key": "osm_park::way/777123",
                    "source": "osm_park",
                    "source_id": "way/777123",
                    "source_label": "OSM Trail",
                    "name": "Echo Ridge Connector Trail",
                    "country": "United States",
                    "state": "Arizona",
                    "region": "Phoenix",
                    "distance_km": 3.4,
                    "route_type": "One-Way",
                    "difficulty": "",
                    "surface": "dirt",
                    "activities": json.dumps(["Hiking"]),
                    "description": "",
                    "url": "",
                    "min_lat": 33.510,
                    "max_lat": 33.530,
                    "min_lon": -112.010,
                    "max_lon": -111.980,
                    "start_lat": 33.510,
                    "start_lon": -111.980,
                    "geojson": json.dumps(
                        {
                            "type": "LineString",
                            "coordinates": [[-111.980, 33.510], [-112.010, 33.530]],
                        }
                    ),
                }
            ]
        )
        return {"count": 1, "from_cache": False, "newly_cached": 1}

    monkeypatch.setattr("app.explore.explore_bbox", _fake_explore_bbox)

    resp = client.post(
        f"/api/trips/{trip_id}/area-candidates/scan",
        headers=AUTH,
        json={"area_bbox": {"south": 33.50, "north": 33.54, "west": -112.03, "east": -111.96}},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["scanned_tiles"] >= 1
    assert len(scanned_keys) >= 1
    assert body["newly_discovered"] >= 1
    names = {c["name"]: c for c in body["candidates"]}
    assert "Echo Ridge Connector Trail" in names
    assert names["Echo Ridge Connector Trail"]["in_library"] is False


def test_cut_out_and_back_updates_route_type_and_exact_elevation_stats(planner_env) -> None:
    _tmp, settings = planner_env
    # Out & Back summit hike: 0 -> 5 climbs +400m from 1000m to 1400m; 5 -> 10 descends -400m back to 1000m
    up = [(33.500 + i * 0.002, -112.020, 1000.0 + i * 80.0) for i in range(6)]
    down = list(reversed(up[:-1]))
    oob_pts = up + down
    res = organizer.ingest_gpx_bytes(
        _make_gpx("Summit Out and Back", oob_pts),
        "Summit Out and Back.gpx",
        "file",
        None,
        None,
        "Summit Out and Back",
        False,
        settings,
    )
    t = res.trail
    assert t is not None
    with database.get_db() as conn:
        conn.execute("UPDATE trails SET route_type = 'Out & Back' WHERE id = ?", (t["id"],))

    client = TestClient(app, base_url="http://127.0.0.1")
    trip_id = client.post("/api/trips", headers=AUTH, json={"name": "OOB Cut Test"}).json()["trip"]["id"]
    client.post(f"/api/trips/{trip_id}/trails", headers=AUTH, json={"trail_ids": [t["id"]]})

    # Keep Part 1 (Trailhead -> Summit): should become One-Way, ~half distance, FULL +400m climb, ~0m loss
    p1 = client.patch(
        f"/api/trips/{trip_id}/trails/{t['id']}",
        headers=AUTH,
        json={"trim_start_idx": 0, "trim_end_idx": 5},
    ).json()["trip"]["trails"][0]
    assert p1["route_type"] == "One-Way"
    assert abs(p1["distance_km"] - p1["full_distance_km"] * 0.5) < 0.05
    assert p1["elevation_gain_m"] > 350.0
    assert p1["elevation_loss_m"] < 20.0

    # Keep Part 2 (Summit -> Trailhead, downhill): One-Way, ~0m climb, FULL ~400m loss
    p2 = client.patch(
        f"/api/trips/{trip_id}/trails/{t['id']}",
        headers=AUTH,
        json={"trim_start_idx": 5, "trim_end_idx": 10},
    ).json()["trip"]["trails"][0]
    assert p2["route_type"] == "One-Way"
    assert p2["elevation_gain_m"] < 20.0
    assert p2["elevation_loss_m"] > 350.0

    # Reverse Part 2 (now going uphill Trailhead -> Summit): gain & loss swap!
    p2_rev = client.patch(
        f"/api/trips/{trip_id}/trails/{t['id']}",
        headers=AUTH,
        json={"reversed": True},
    ).json()["trip"]["trails"][0]
    assert p2_rev["elevation_gain_m"] > 350.0
    assert p2_rev["elevation_loss_m"] < 20.0

    # Replace trail slot in-place (GPX Editor edit -> swap -> Undo back to original)
    edited_res = organizer.ingest_gpx_bytes(
        _make_gpx("Summit Out and Back (Edited)", up),
        "Summit Out and Back (Edited).gpx",
        "edited",
        None,
        None,
        "Summit Out and Back (Edited)",
        True,
        settings,
    )
    edited_id = edited_res.trail["id"]
    rep = client.post(
        f"/api/trips/{trip_id}/trails/{t['id']}/replace",
        headers=AUTH,
        json={"new_trail_id": edited_id},
    )
    assert rep.status_code == 200
    assert rep.json()["trip"]["trails"][0]["id"] == edited_id

    # Step back via replace (Undo GPX Edit) restores original trail + prior cut/reverse state
    undo_rep = client.post(
        f"/api/trips/{trip_id}/trails/{edited_id}/replace",
        headers=AUTH,
        json={"new_trail_id": t["id"], "reversed": True, "trim_start_idx": 5, "trim_end_idx": 10},
    )
    assert undo_rep.status_code == 200
    restored = undo_rep.json()["trip"]["trails"][0]
    assert restored["id"] == t["id"]
    assert restored["reversed"] is True
    assert restored["is_trimmed"] is True


def test_connector_reverse_promote_to_custom_gpx_and_delete(
    planner_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    _tmp, settings = planner_env
    t1 = organizer.ingest_gpx_bytes(
        _make_gpx("West Trail", [(33.500, -112.000, 1000.0), (33.500, -111.990, 1050.0)]),
        "West Trail.gpx", "file", None, None, "West Trail", False, settings,
    ).trail
    t2 = organizer.ingest_gpx_bytes(
        _make_gpx("Mid Trail", [(33.500, -111.970, 1100.0), (33.500, -111.960, 1120.0)]),
        "Mid Trail.gpx", "file", None, None, "Mid Trail", False, settings,
    ).trail
    t3 = organizer.ingest_gpx_bytes(
        _make_gpx("East Trail", [(33.500, -111.940, 1150.0), (33.500, -111.930, 1200.0)]),
        "East Trail.gpx", "file", None, None, "East Trail", False, settings,
    ).trail
    assert t1 and t2 and t3

    client = TestClient(app, base_url="http://127.0.0.1")
    trip_id = client.post("/api/trips", headers=AUTH, json={"name": "Connector Actions"}).json()["trip"]["id"]
    client.post(f"/api/trips/{trip_id}/trails", headers=AUTH, json={"trail_ids": [t1["id"], t2["id"], t3["id"]]})

    async def _fake_compute(start, end, rules):
        return ConnectorResult(
            status="ok",
            coordinates=[
                [start[1], start[0], 1050.0],
                [0.5 * (start[1] + end[1]), 0.5 * (start[0] + end[0]), 1080.0],
                [end[1], end[0], 1100.0],
            ],
            distance_km=1.8,
            elevation_gain_m=50.0,
            elevation_loss_m=10.0,
            max_grade_pct=6.0,
            on_network_pct=100.0,
            summary="1.12 mi • follows mapped paths • ↗ 164 ft • max 6% grade",
        )

    async def _fake_variants(start, end, rules):
        return [await _fake_compute(start, end, rules)]

    monkeypatch.setattr("app.trips.compute_connector_variants", _fake_variants)
    gen = client.post(f"/api/trips/{trip_id}/connectors/generate", headers=AUTH, json={})
    assert gen.status_code == 200
    assert len(gen.json()["trip"]["connectors"]) == 2

    # 1. Reverse Connector 0 (1->2)
    rev = client.post(f"/api/trips/{trip_id}/connectors/0/reverse", headers=AUTH)
    assert rev.status_code == 200
    c0 = rev.json()["trip"]["connectors"][0]
    assert c0["elevation_gain_m"] == 10.0
    assert c0["elevation_loss_m"] == 50.0
    assert abs(c0["geojson"]["coordinates"][0][0] - (-111.970)) < 1e-4

    # 2. Promote Connector 0 to a real custom GPX inserted between West Trail and Mid Trail
    prom = client.post(f"/api/trips/{trip_id}/connectors/0/promote", headers=AUTH, json={})
    assert prom.status_code == 200
    pbody = prom.json()
    new_trail = pbody["trail"]
    assert new_trail["source"] == "connector"
    assert Path(database.get_trail_by_id(new_trail["id"], include_geojson=False)["file_path"]).is_file()
    ptrip = pbody["trip"]
    assert [m["id"] for m in ptrip["trails"]] == [t1["id"], new_trail["id"], t2["id"], t3["id"]]
    # Leg 0 removed; original Leg 1 (Mid->East) shifted cleanly to Leg 2!
    assert [c["leg_index"] for c in ptrip["connectors"]] == [2]

    # 3. Delete remaining Connector leg 2 individually
    del_resp = client.delete(f"/api/trips/{trip_id}/connectors/2", headers=AUTH)
    assert del_resp.status_code == 200
    assert del_resp.json()["trip"]["connectors"] == []


def test_step_by_step_single_leg_generation_and_scoped_reversals(
    planner_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Single-leg connector generation solves one leg at a time without disturbing
    already-chosen earlier legs, and leg-scoped reversals preserve earlier connected legs."""
    _tmp, settings = planner_env
    t1 = organizer.ingest_gpx_bytes(
        _make_gpx("Leg1 Start", [(33.500, -112.000, 1000.0), (33.500, -111.990, 1010.0)]),
        "Leg1 Start.gpx", "file", None, None, "Leg1 Start", False, settings,
    ).trail
    t2 = organizer.ingest_gpx_bytes(
        _make_gpx("Leg2 Mid", [(33.500, -111.970, 1050.0), (33.500, -111.960, 1060.0)]),
        "Leg2 Mid.gpx", "file", None, None, "Leg2 Mid", False, settings,
    ).trail
    # t3 faces backwards relative to t2's end (-111.960): t3 starts at -111.930 and ends right at -111.960!
    t3 = organizer.ingest_gpx_bytes(
        _make_gpx("Leg3 Backwards", [(33.500, -111.930, 1120.0), (33.500, -111.960, 1060.0)]),
        "Leg3 Backwards.gpx", "file", None, None, "Leg3 Backwards", False, settings,
    ).trail
    assert t1 and t2 and t3

    client = TestClient(app, base_url="http://127.0.0.1")
    trip_id = client.post("/api/trips", headers=AUTH, json={"name": "Step By Step"}).json()["trip"]["id"]
    client.post(f"/api/trips/{trip_id}/trails", headers=AUTH, json={"trail_ids": [t1["id"], t2["id"], t3["id"]]})

    async def _fake_variants(start, end, rules):
        return [
            ConnectorResult(
                status="ok",
                profile="most_mapped",
                coordinates=[[start[1], start[0], 1010.0], [end[1], end[0], 1050.0]],
                distance_km=1.6,
                elevation_gain_m=40.0,
                elevation_loss_m=0.0,
                max_grade_pct=5.0,
                on_network_pct=95.0,
                summary="Most mapped route",
            ),
            ConnectorResult(
                status="ok",
                profile="balanced",
                coordinates=[[start[1], start[0], 1010.0], [end[1], end[0], 1050.0]],
                distance_km=1.4,
                elevation_gain_m=30.0,
                elevation_loss_m=0.0,
                max_grade_pct=4.0,
                on_network_pct=80.0,
                summary="Balanced route",
            ),
        ]

    monkeypatch.setattr("app.trips.compute_connector_variants", _fake_variants)

    # Out-of-range leg returns 400
    bad = client.post(f"/api/trips/{trip_id}/connectors/leg/5/generate", headers=AUTH, json={})
    assert bad.status_code == 400

    # Step 1: Route ONLY leg 0 (t1 -> t2); leg 1 stays unconnected
    leg0 = client.post(f"/api/trips/{trip_id}/connectors/leg/0/generate", headers=AUTH, json={})
    assert leg0.status_code == 200
    conns = leg0.json()["trip"]["connectors"]
    assert [c["leg_index"] for c in conns] == [0]
    assert conns[0]["selected_profile"] == "most_mapped"

    # User chooses "balanced" for leg 0
    sel0 = client.post(
        f"/api/trips/{trip_id}/connectors/0/select",
        headers=AUTH,
        json={"profile": "balanced"},
    )
    assert sel0.status_code == 200
    assert sel0.json()["trip"]["connectors"][0]["selected_profile"] == "balanced"

    # Step 2: Check leg-scoped reversals for leg 1 (t2 -> t3): should propose reversing t3, NOT t2
    prev1 = client.post(f"/api/trips/{trip_id}/connectors/preview-reversals?leg_index=1", headers=AUTH)
    assert prev1.status_code == 200
    props = prev1.json()["proposals"]
    assert [p["trail_id"] for p in props] == [t3["id"]]
    assert props[0]["proposed_reversed"] is True

    # Applying reversal on t3 MUST preserve already-chosen leg 0 connector!
    applied = client.post(
        f"/api/trips/{trip_id}/connectors/apply-reversals",
        headers=AUTH,
        json={"reversals": {str(t3["id"]): True}},
    )
    assert applied.status_code == 200
    conns_after_rev = applied.json()["trip"]["connectors"]
    assert [c["leg_index"] for c in conns_after_rev] == [0]
    assert conns_after_rev[0]["selected_profile"] == "balanced"

    # Now route leg 1 (t2 -> reversed t3): leg 0 choice remains untouched
    leg1 = client.post(f"/api/trips/{trip_id}/connectors/leg/1/generate", headers=AUTH, json={})
    assert leg1.status_code == 200
    final_conns = leg1.json()["trip"]["connectors"]
    assert [c["leg_index"] for c in final_conns] == [0, 1]
    assert final_conns[0]["selected_profile"] == "balanced"

    # Step 3: Optional return-to-start leg (leg_index = len(trails) - 1 = 2: t3 end -> t1 start)
    corrs = client.post(
        f"/api/trips/{trip_id}/connectors/corridors?include_return=true",
        headers=AUTH,
        json={},
    )
    assert corrs.status_code == 200
    assert any(c.get("is_return") and c["leg_index"] == 2 for c in corrs.json()["corridors"])

    ret = client.post(f"/api/trips/{trip_id}/connectors/leg/2/generate", headers=AUTH, json={})
    assert ret.status_code == 200
    ret_conns = ret.json()["trip"]["connectors"]
    assert [c["leg_index"] for c in ret_conns] == [0, 1, 2]
    assert ret_conns[2]["from_trail_id"] == t3["id"]
    assert ret_conns[2]["to_trail_id"] == t1["id"]

    # Combined GPX includes the return-to-start connector and Finish (Back at Start) waypoint
    from app.trips import build_trip_combined_gpx_bytes

    gpx_bytes, _fname, meta = build_trip_combined_gpx_bytes(trip_id, single_segment=False)
    xml = gpx_bytes.decode("utf-8")
    assert "Return to Start" in xml
    assert "Finish (Back at Start)" in xml
    assert meta["connector_segments"] >= 1



