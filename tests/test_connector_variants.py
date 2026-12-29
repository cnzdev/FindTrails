"""Issue #3 slice: labeled cost-profile connector variants + pick-one."""
import asyncio
import json
import math
import pathlib

from app.connector import (
    PROFILE_ORDER,
    ConnectorRules,
    solve_connector_on_data,
    solve_connector_variants_on_data,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
JS = (ROOT / "app/static/app.js").read_text()
HTML = (ROOT / "app/static/index.html").read_text()

START = (33.500, -112.000)
END = (33.500, -111.980)


def _dem(lat, lon):
    ridge = 75 * math.exp(-((lon + 111.990) / 0.0022) ** 2)
    gap = 1 / (1 + math.exp(-(lat - 33.4975) / 0.0006))
    return 400 + ridge * gap


def _way(id_, pts, hw, name=None):
    els, ids = [], []
    for i, (lat, lon) in enumerate(pts):
        nid = id_ * 100 + i
        ids.append(nid)
        els.append({"type": "node", "id": nid, "lat": lat, "lon": lon})
    tags = {"highway": hw}
    if name:
        tags["name"] = name
    els.append({"type": "way", "id": id_, "nodes": ids, "tags": tags})
    return els


def _osm():
    return (
        _way(1, [START, (33.4945, -112.000), (33.4945, -111.980), END], "residential")
        + _way(2, [START, (33.504, -111.995), (33.504, -111.985), END], "path", name="North Trail")
    )


def _variants(**kw):
    return solve_connector_variants_on_data(
        START, END, ConnectorRules(**kw), dem_sampler=_dem, osm_elements=_osm())


def test_profiles_diverge_with_expected_ordering():
    vs = {v.profile: v for v in _variants()}
    assert tuple(vs) == PROFILE_ORDER
    bal, short, least = vs["balanced"], vs["shortest"], vs["least_climb"]
    assert bal.status == short.status == least.status == "ok"
    # Shortest cuts straight over the ridge; Balanced takes the north path;
    # Least climb detours south through the flat gap.
    assert short.distance_km < bal.distance_km < least.distance_km
    assert least.elevation_gain_m < bal.elevation_gain_m
    assert short.on_network_pct < bal.on_network_pct
    # Most mapped converged to Balanced here and is disclosed, not hidden.
    mm = vs["most_mapped"]
    assert mm.status == "deduped" and mm.deduped_into == "balanced"
    assert "Same route as Balanced" in mm.summary and mm.coordinates == []


def test_balanced_matches_historical_single_route():
    single = solve_connector_on_data(START, END, ConnectorRules(),
                                     dem_sampler=_dem, osm_elements=_osm())
    bal = _variants()[0]
    assert bal.coordinates == single.coordinates
    assert bal.distance_km == single.distance_km
    assert bal.summary == single.summary


def test_flat_no_network_all_dedupe_to_balanced():
    vs = solve_connector_variants_on_data(
        START, END, ConnectorRules(), dem_sampler=lambda lat, lon: 400.0)
    assert vs[0].status == "ok"
    assert all(v.status == "deduped" and v.deduped_into == "balanced" for v in vs[1:])


def test_climb_cap_leg_ok_when_a_variant_fits():
    # Balanced gains ~75 m; cap 30 m. Least climb (~0 m) keeps leg feasible.
    vs = {v.profile: v for v in _variants(max_elevation_gain_m=30.0)}
    # Balanced's historical climb-cap rerun (penalty x6) lands on the
    # Least-climb route, so Least climb dedupes into it -- disclosed.
    assert vs["balanced"].status == "ok"
    assert vs["balanced"].elevation_gain_m <= 30.0
    assert vs["least_climb"].status == "deduped"
    assert vs["least_climb"].deduped_into == "balanced"


def _setup_trip(tmp_path, monkeypatch):
    import app.database as database
    import app.trips as trips

    monkeypatch.setattr(database, "DB_PATH", tmp_path / "library.db")
    monkeypatch.setattr(database, "DATA_DIR", tmp_path)
    database.init_db()

    def _trail(name, sha, start, end):
        path = tmp_path / f"{sha}.gpx"
        path.write_text(
            '<gpx version="1.1"><trk><name>%s</name><trkseg>'
            '<trkpt lat="%f" lon="%f"><ele>400</ele></trkpt>'
            '<trkpt lat="%f" lon="%f"><ele>410</ele></trkpt>'
            "</trkseg></trk></gpx>" % (name, start[0], start[1], end[0], end[1]))
        return database.insert_trail({
            "name": name, "filename": path.name, "file_path": str(path),
            "country": "USA", "state": "Arizona", "source": "file",
            "source_id": sha, "source_url": None, "sha256": sha,
            "distance_km": 1.0, "elevation_gain_m": 10.0,
            "elevation_loss_m": 10.0, "route_type": "One-Way",
            "difficulty": "", "activities": ["Hiking"], "gpx_date": "",
            "min_lat": min(start[0], end[0]), "max_lat": max(start[0], end[0]),
            "min_lon": min(start[1], end[1]), "max_lon": max(start[1], end[1]),
            "center_lat": start[0], "center_lon": start[1],
            "start_lat": start[0], "start_lon": start[1],
            "end_lat": end[0], "end_lon": end[1], "point_count": 2,
            "geojson": json.dumps({"type": "LineString", "coordinates": [
                [start[1], start[0]], [end[1], end[0]]]}),
        })

    a = _trail("Alpha", "alpha", (33.500, -112.010), START)
    b = _trail("Beta", "beta", END, (33.500, -111.970))
    trip = trips.create_trip("Variant plan")
    trips.add_trails_to_trip(trip["id"], [a["id"], b["id"]])

    async def _fake_variants(start, end, rules):
        return solve_connector_variants_on_data(
            start, end, rules, dem_sampler=_dem, osm_elements=_osm())

    monkeypatch.setattr(trips, "compute_connector_variants", _fake_variants)
    return database, trips, trip


def test_generate_select_gpx_and_regen_preserves_choice(tmp_path, monkeypatch):
    _db, trips, trip = _setup_trip(tmp_path, monkeypatch)
    out = asyncio.run(trips.generate_trip_connectors(trip["id"]))
    conn = out["connectors"][0]
    assert conn["selected_profile"] == "balanced"
    assert [v["profile"] for v in conn["variants"]] == list(PROFILE_ORDER)
    bal_dist = conn["distance_km"]
    assert out["connector_distance_km"] == bal_dist

    # Pick Least climb: totals + mirror row follow the selection.
    out = trips.select_connector_variant(trip["id"], 0, "least_climb")
    conn = out["connectors"][0]
    assert conn["selected_profile"] == "least_climb"
    assert conn["distance_km"] > bal_dist
    assert out["connector_distance_km"] == conn["distance_km"]
    sel = [v for v in conn["variants"] if v["selected"]]
    assert len(sel) == 1 and sel[0]["profile"] == "least_climb"

    # Combined GPX contains the selected (south detour) connector only.
    xml, _title, meta = trips.build_trip_combined_gpx_bytes(trip["id"])
    assert meta["connector_segments"] == 1
    assert b"33.494" in xml  # south detour latitude present
    assert b"33.504" not in xml  # north Balanced path absent

    # Deduped profile is not selectable; unknown profile rejected.
    for bad in ("most_mapped", "nope"):
        try:
            trips.select_connector_variant(trip["id"], 0, bad)
            raise AssertionError(bad)
        except ValueError:
            pass

    # Re-generation preserves the user's profile choice for the same leg.
    out = asyncio.run(trips.generate_trip_connectors(trip["id"]))
    assert out["connectors"][0]["selected_profile"] == "least_climb"


def test_legacy_connector_backfilled_as_balanced_variant(tmp_path, monkeypatch):
    import app.database as database
    import app.trips as trips

    monkeypatch.setattr(database, "DB_PATH", tmp_path / "library.db")
    monkeypatch.setattr(database, "DATA_DIR", tmp_path)
    database.init_db()
    _db, trips2, trip = _setup_trip(tmp_path, monkeypatch)
    out = asyncio.run(trips2.generate_trip_connectors(trip["id"]))
    assert out["connectors"][0]["variants"]
    # Simulate a pre-variants DB row: drop variants, re-init (migration).
    with database.get_db() as conn:
        conn.execute("DELETE FROM trip_connector_variants")
    database.init_db()
    out = trips.get_trip(trip["id"], include_geojson=True)
    vs = out["connectors"][0]["variants"]
    assert len(vs) == 1 and vs[0]["profile"] == "balanced" and vs[0]["selected"]


def test_default_selects_most_mapped_when_distinct():
    from app.connector import ConnectorResult
    from app.trips import _pick_default_variant

    variants = [
        ConnectorResult(status="ok", profile="balanced", profile_label="Balanced",
                        distance_km=1.2, elevation_gain_m=40.0, on_network_pct=65.0),
        ConnectorResult(status="ok", profile="shortest", profile_label="Shortest",
                        distance_km=1.0, elevation_gain_m=60.0, on_network_pct=40.0),
        ConnectorResult(status="ok", profile="least_climb", profile_label="Least climb",
                        distance_km=1.5, elevation_gain_m=15.0, on_network_pct=80.0),
        ConnectorResult(status="ok", profile="most_mapped", profile_label="Most mapped",
                        distance_km=1.6, elevation_gain_m=50.0, on_network_pct=98.0),
    ]
    picked = _pick_default_variant(variants, ConnectorRules())
    assert picked.profile == "most_mapped"
    # If climb cap excludes most_mapped (50m > 30m), falls back to least_climb within cap.
    capped = _pick_default_variant(variants, ConnectorRules(max_elevation_gain_m=30.0))
    assert capped.profile == "least_climb"
    # If most_mapped deduped into balanced, falls back to balanced.
    variants[3].status = "deduped"
    variants[3].deduped_into = "balanced"
    assert _pick_default_variant(variants, ConnectorRules()).profile == "balanced"


def test_frontend_variant_colors_chips_legend():
    for color in ("#c084fc", "#38bdf8", "#4ade80", "#fbbf24", "#2dd4bf", "#f472b6"):
        assert color in JS and color in HTML
    for label in ("Balanced", "Shortest", "Least climb", "Most mapped", "Prefer trails", "Unnamed trails"):
        assert label in JS and label in HTML
    # All variants drawn; selected thicker/brighter, unselected translucent.
    assert '"line-color": ["get", "color"]' in JS
    assert '["==", ["get", "selected"], 1], 4.2, 2.4' in JS
    assert '["==", ["get", "selected"], 1], 0.98, 0.55' in JS
    # Chips with stats + select action; popup names profile (not color-alone).
    assert "connector-variant-chip" in JS
    assert "select-connector-variant" in JS
    assert "/select`" in JS
    # Selecting a variant must send JSON Content-Type so FastAPI parses TripConnectorSelectRequest.
    sel_fn = JS.split("async function _selectConnectorVariant", 1)[1].split("async function ", 1)[0]
    assert '"Content-Type": "application/json"' in sel_fn
    # Variant list order: Most mapped first, Prefer trails second, Balanced third, rest by % mapped descending.
    assert "function _sortConnectorVariants" in JS
    assert "_sortConnectorVariants(" in JS
    assert "on_network_pct" in JS.split("function _sortConnectorVariants", 1)[1].split("}", 1)[0]
    assert HTML.index("Most mapped") < HTML.index("Prefer trails") < HTML.index("Balanced")
    # Named trail links & one-click real trail swap UI.
    assert "_connectorUsedTrailsHtml" in JS
    assert "focus-connector-trail" in JS
    assert "swap-connector-trail" in JS
    assert "/swap-trail`" in JS
    assert "profile_label" in JS


def test_named_trail_segments_summary_and_one_click_swap(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from app.connector import ConnectorResult
    from app.main import app

    db, trips, trip = _setup_trip(tmp_path, monkeypatch)
    # 1. Verify solver extracts named OSM trails into summary + used_trails.
    named_osm = (
        [
            {"type": "node", "id": 10, "lat": START[0], "lon": START[1]},
            {"type": "node", "id": 11, "lat": 33.504, "lon": -111.995},
            {"type": "node", "id": 12, "lat": 33.504, "lon": -111.985},
            {"type": "node", "id": 13, "lat": END[0], "lon": END[1]},
            {
                "type": "way",
                "id": 100,
                "nodes": [10, 11, 12, 13],
                "tags": {"highway": "path", "name": "Quartz Ridge Trail"},
            },
        ]
    )
    res = solve_connector_on_data(
        START, END, ConnectorRules(), dem_sampler=lambda _lat, _lon: 400.0, osm_elements=named_osm
    )
    assert res.status == "ok"
    assert "via Quartz Ridge Trail" in res.summary
    assert len(res.used_trails) == 1
    ut0 = res.used_trails[0]
    assert ut0["name"] == "Quartz Ridge Trail"
    assert ut0["kind"] == "osm"
    assert ut0["distance_km"] > 0.5
    assert len(ut0["coordinates"]) >= 2

    # 2. Verify end-to-end swap-trail endpoint inserts real trail, re-numbers plan, and removes replaced connector.
    # Add a 3rd trail Gamma so we can verify leg 1 shifts cleanly to leg 2 after swapping into leg 0.
    gamma_path = tmp_path / "gamma.gpx"
    gamma_path.write_text(
        '<gpx version="1.1"><trk><name>Gamma</name><trkseg>'
        '<trkpt lat="33.500" lon="-111.960"><ele>400</ele></trkpt>'
        '<trkpt lat="33.500" lon="-111.950"><ele>410</ele></trkpt>'
        "</trkseg></trk></gpx>",
        encoding="utf-8",
    )
    gamma = db.insert_trail({
        "name": "Gamma", "filename": gamma_path.name, "file_path": str(gamma_path),
        "country": "USA", "state": "Arizona", "source": "file",
        "source_id": "gamma", "source_url": None, "sha256": "gamma",
        "distance_km": 1.0, "elevation_gain_m": 10.0,
        "elevation_loss_m": 10.0, "route_type": "One-Way",
        "difficulty": "", "activities": ["Hiking"], "gpx_date": "",
        "min_lat": 33.500, "max_lat": 33.500, "min_lon": -111.960, "max_lon": -111.950,
        "center_lat": 33.500, "center_lon": -111.955,
        "start_lat": 33.500, "start_lon": -111.960,
        "end_lat": 33.500, "end_lon": -111.950, "point_count": 2,
        "geojson": json.dumps({"type": "LineString", "coordinates": [[-111.960, 33.500], [-111.950, 33.500]]}),
    })
    trips.add_trails_to_trip(trip["id"], [gamma["id"]])

    async def _fake_named_variants(start, end, rules):
        return [
            ConnectorResult(
                status="ok",
                coordinates=[[start[1], start[0], 400.0], [end[1], end[0], 405.0]],
                distance_km=1.4,
                elevation_gain_m=5.0,
                elevation_loss_m=0.0,
                max_grade_pct=3.0,
                on_network_pct=100.0,
                summary="0.87 mi • follows mapped paths • via Quartz Ridge Trail",
                used_trails=[{
                    "name": "Quartz Ridge Trail",
                    "kind": "osm",
                    "trail_id": None,
                    "cache_key": None,
                    "distance_km": 1.2,
                    "entry_lat": start[0],
                    "entry_lon": start[1],
                    "exit_lat": end[0],
                    "exit_lon": end[1],
                    "bbox": [min(start[1], end[1]), min(start[0], end[0]), max(start[1], end[1]), max(start[0], end[0])],
                    "coordinates": [
                        [start[1] - 0.005, start[0]],
                        [start[1], start[0]],
                        [0.5 * (start[1] + end[1]), 33.504],
                        [end[1], end[0]],
                        [end[1] + 0.005, end[0]],
                    ],
                }],
                profile="most_mapped",
                profile_label="Most mapped",
            )
        ]

    monkeypatch.setattr(trips, "compute_connector_variants", _fake_named_variants)
    import app.gpx_health as gpx_health
    import app.organizer as organizer
    from app.config import AppSettings

    tok = "test-swap-token-1234567890"
    trails_dir = tmp_path / "trails"
    trails_dir.mkdir(parents=True, exist_ok=True)
    settings = AppSettings(trails_dir=str(trails_dir))
    monkeypatch.setenv("FINDTRAILS_API_TOKEN", tok)
    monkeypatch.setattr("app.config.load_settings", lambda: settings)
    monkeypatch.setattr("app.trips.load_settings", lambda: settings)
    monkeypatch.setattr("app.main.load_settings", lambda: settings)
    monkeypatch.setattr(gpx_health.gpx_health_checker, "schedule_check", lambda **_kw: None)
    monkeypatch.setattr(organizer, "enrich_gpx_elevation_detailed", lambda data: (data, False, 0, 0))
    hdr = {"Authorization": f"Bearer {tok}"}
    client = TestClient(app, base_url="http://127.0.0.1")

    gen = client.post(f"/api/trips/{trip['id']}/connectors/generate", headers=hdr, json={})
    assert gen.status_code == 200
    gconn0 = gen.json()["trip"]["connectors"][0]
    assert gconn0["used_trails"][0]["name"] == "Quartz Ridge Trail"

    swap = client.post(
        f"/api/trips/{trip['id']}/connectors/0/swap-trail",
        headers=hdr,
        json={"trail_index": 0},
    )
    assert swap.status_code == 200, swap.text
    sbody = swap.json()
    assert sbody["trail"]["name"] == "Quartz Ridge Trail"
    assert sbody["inserted_position"] == 1
    assert sbody["is_trimmed"] is True
    names_after = [m["name"] for m in sbody["trip"]["trails"]]
    assert names_after == ["Alpha", "Quartz Ridge Trail", "Beta", "Gamma"]
    # Leg 0 removed; leg 1 shifted cleanly to leg 2!
    assert [c["leg_index"] for c in sbody["trip"]["connectors"]] == [2]


def test_street_grazing_trailhead_not_listed_as_used_trail():
    """A connector following a street past a trailhead (or crossing a trail) must
    NOT falsely list that grazed trail in used_trails or summary."""
    # Straight east-west street from START to END; a perpendicular side trail
    # ("#8A - Quartz Ridge Trail") touches the street at one midpoint and heads north.
    mid_lon = 0.5 * (START[1] + END[1])
    osm = [
        # Street running directly START -> END
        {"type": "node", "id": 1, "lat": START[0], "lon": START[1]},
        {"type": "node", "id": 2, "lat": START[0], "lon": mid_lon},
        {"type": "node", "id": 3, "lat": END[0], "lon": END[1]},
        {"type": "way", "id": 10, "nodes": [1, 2, 3], "tags": {"highway": "residential", "name": "E Lincoln Dr"}},
        # Side trail whose trailhead grazes/meets the street at (START[0], mid_lon) and goes north
        {"type": "node", "id": 4, "lat": START[0] + 0.0002, "lon": mid_lon},
        {"type": "node", "id": 5, "lat": START[0] + 0.005, "lon": mid_lon},
        {"type": "way", "id": 20, "nodes": [4, 5], "tags": {"highway": "path", "name": "#8A - Quartz Ridge Trail"}},
    ]
    res = solve_connector_on_data(
        START, END, ConnectorRules(), dem_sampler=lambda _lat, _lon: 400.0, osm_elements=osm
    )
    assert res.status == "ok"
    names = [u["name"] for u in res.used_trails]
    assert "#8A - Quartz Ridge Trail" not in names
    assert "Quartz Ridge" not in res.summary


def test_prefer_trails_detours_onto_dirt_trail_over_flat_paved_street():
    """Prefer trails (least_paved) should detour onto a dirt mountain trail over
    a flat paved residential street, while Balanced takes the flatter street."""
    # Direct flat residential street START -> END at elevation 400 m;
    # slightly longer dirt trail arcs north over a small 45 m hill.
    osm = (
        _way(1, [START, (33.500, -111.990), END], "residential")
        + _way(2, [START, (33.5055, -111.995), (33.5055, -111.985), END], "path")
    )
    # Name the dirt trail so we also verify attribution!
    osm[-1]["tags"]["name"] = "Quartz Ridge Trail"

    def _hill_dem(lat, lon):
        # Smooth ~18% grade climbing +120 m onto the north ridge trail
        return 400.0 + 120.0 * max(0.0, min(1.0, (lat - 33.500) / 0.0055))

    vs = {
        v.profile: v
        for v in solve_connector_variants_on_data(
            START, END, ConnectorRules(), dem_sampler=_hill_dem, osm_elements=osm
        )
    }
    assert "least_paved" in vs
    bal = vs["balanced"]
    pt = vs["least_paved"]
    assert bal.status == "ok" and pt.status == "ok"
    assert pt.profile_label == "Prefer trails"
    # Balanced takes the flat residential street; Prefer trails climbs onto Quartz Ridge Trail!
    assert "Quartz Ridge Trail" not in [u["name"] for u in bal.used_trails]
    assert "Quartz Ridge Trail" in [u["name"] for u in pt.used_trails]
    assert "dirt trail" in pt.summary
    assert "deduped" in JS


def test_unnamed_dirt_trail_produces_its_own_variant_pill():
    """When unnamed dirt trails are enabled and provide a distinct route, they
    appear as their own 'Unnamed trails' pill alongside the standard profiles,
    while the standard profiles stay on official named trails / mapped roads."""
    from app.trips import _pick_default_variant

    # Official paved residential detour to the south + unnamed dirt path shortcut to the north.
    osm = (
        _way(1, [START, (33.4945, -112.000), (33.4945, -111.980), END], "residential", name="South Rd")
        + _way(2, [START, (33.5015, -111.995), (33.5015, -111.985), END], "path")  # unnamed dirt trail!
    )
    vs_on = {
        v.profile: v
        for v in solve_connector_variants_on_data(
            START, END,
            ConnectorRules(allow_offtrail=False, include_unnamed_trails=True),
            dem_sampler=lambda _lat, _lon: 400.0,
            osm_elements=osm,
        )
    }
    assert "unnamed_trails" in vs_on
    un = vs_on["unnamed_trails"]
    bal = vs_on["balanced"]
    assert un.status == "ok" and bal.status == "ok"
    assert un.profile_label == "Unnamed trails"
    assert "unnamed dirt trail" in un.summary
    # Unnamed trails took the shorter north dirt shortcut; Balanced stayed on the south road.
    assert un.distance_km < bal.distance_km
    assert any(c[1] > 33.5008 for c in un.coordinates)
    assert all(c[1] < 33.5005 for c in bal.coordinates)

    # With include_unnamed_trails=False, no Unnamed trails pill is returned.
    vs_off = {
        v.profile: v
        for v in solve_connector_variants_on_data(
            START, END,
            ConnectorRules(allow_offtrail=False, include_unnamed_trails=False),
            dem_sampler=lambda _lat, _lon: 400.0,
            osm_elements=osm,
        )
    }
    assert "unnamed_trails" not in vs_off

    # When ONLY an unnamed dirt trail connects start -> end (with allow_offtrail=False),
    # standard profiles are blocked and _pick_default_variant selects unnamed_trails.
    only_unnamed = _way(2, [START, (33.5015, -111.995), (33.5015, -111.985), END], "path")
    vs_only = solve_connector_variants_on_data(
        START, END,
        ConnectorRules(allow_offtrail=False, include_unnamed_trails=True),
        dem_sampler=lambda _lat, _lon: 400.0,
        osm_elements=only_unnamed,
    )
    by_p = {v.profile: v for v in vs_only}
    assert by_p["balanced"].status == "blocked"
    assert by_p["unnamed_trails"].status == "ok"
    picked = _pick_default_variant(vs_only, ConnectorRules(allow_offtrail=False, include_unnamed_trails=True))
    assert picked.profile == "unnamed_trails"
