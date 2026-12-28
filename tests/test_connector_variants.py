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


def _way(id_, pts, hw):
    els, ids = [], []
    for i, (lat, lon) in enumerate(pts):
        nid = id_ * 100 + i
        ids.append(nid)
        els.append({"type": "node", "id": nid, "lat": lat, "lon": lon})
    els.append({"type": "way", "id": id_, "nodes": ids, "tags": {"highway": hw}})
    return els


def _osm():
    return (
        _way(1, [START, (33.4945, -112.000), (33.4945, -111.980), END], "residential")
        + _way(2, [START, (33.504, -111.995), (33.504, -111.985), END], "path")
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
    for color in ("#c084fc", "#38bdf8", "#4ade80", "#fbbf24"):
        assert color in JS and color in HTML
    for label in ("Balanced", "Shortest", "Least climb", "Most mapped"):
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
    # Variant list order: Most mapped first, Balanced second, rest by % mapped descending.
    assert "function _sortConnectorVariants" in JS
    assert "_sortConnectorVariants(" in JS
    assert "on_network_pct" in JS.split("function _sortConnectorVariants", 1)[1].split("}", 1)[0]
    assert HTML.index("Most mapped") < HTML.index("Balanced")
    assert "profile_label" in JS
    assert "deduped" in JS
