"""Real search-corridor outline: backend bounds, persistence, UI wiring.

The planner outlines the actual corridor the A* searches (one outline per
leg, Explore scan-tile style) -- no artificial 1-sq-mi chunks.
"""
import pathlib

from app.connector import ConnectorRules, search_corridor_bounds, solve_connector_on_data

ROOT = pathlib.Path(__file__).resolve().parent.parent
JS = (ROOT / "app/static/app.js").read_text()
HTML = (ROOT / "app/static/index.html").read_text()

ECHO_WEST = (33.52086, -111.97215)
PIESTEWA = (33.5395, -112.0135)


def test_corridor_bounds_contain_endpoints_with_padding():
    c = search_corridor_bounds(ECHO_WEST, PIESTEWA, ConnectorRules())
    assert c is not None
    assert c["south"] < min(ECHO_WEST[0], PIESTEWA[0])
    assert c["north"] > max(ECHO_WEST[0], PIESTEWA[0])
    assert c["west"] < min(ECHO_WEST[1], PIESTEWA[1])
    assert c["east"] > max(ECHO_WEST[1], PIESTEWA[1])
    assert 14.0 <= c["cell_m"] <= 55.0
    assert c["rows"] >= 8 and c["cols"] >= 8


def test_no_corridor_when_no_search_runs():
    rules = ConnectorRules(max_distance_miles=1.0)
    assert search_corridor_bounds(ECHO_WEST, PIESTEWA, rules) is None  # over cap
    near = (ECHO_WEST[0] + 0.00005, ECHO_WEST[1])  # ~5.5 m (under 8 m direct threshold)
    assert search_corridor_bounds(ECHO_WEST, near, ConnectorRules()) is None  # direct


def test_solver_result_carries_the_searched_corridor():
    res = solve_connector_on_data(ECHO_WEST, PIESTEWA, ConnectorRules())
    assert res.status == "ok"
    assert res.search_corridor == search_corridor_bounds(
        ECHO_WEST, PIESTEWA, ConnectorRules()
    ) | {"rows": res.search_corridor["rows"], "cols": res.search_corridor["cols"]}


def test_blocked_result_still_reports_corridor():
    freeway = [
        {"type": "node", "id": 1, "lat": 33.485, "lon": -111.900},
        {"type": "node", "id": 2, "lat": 33.515, "lon": -111.900},
        {"type": "way", "id": 100, "nodes": [1, 2], "tags": {"highway": "motorway"}},
    ]
    res = solve_connector_on_data(
        (33.500, -111.910), (33.500, -111.890), ConnectorRules(),
        osm_elements=freeway,
    )
    assert res.status == "blocked"
    assert res.search_corridor is not None


def test_corridor_persisted_and_previewed(tmp_path, monkeypatch):
    import asyncio
    import json

    import app.database as database
    import app.trips as trips

    monkeypatch.setattr(database, "DB_PATH", tmp_path / "library.db")
    monkeypatch.setattr(database, "DATA_DIR", tmp_path)
    database.init_db()

    def _trail(name, sha, start, end):
        path = tmp_path / f"{sha}.gpx"
        path.write_bytes(b"<gpx/>")
        return database.insert_trail({
            "name": name, "filename": path.name, "file_path": str(path),
            "country": "USA", "state": "Arizona", "source": "file",
            "source_id": sha, "source_url": None, "sha256": sha,
            "distance_km": 2.0, "elevation_gain_m": 200.0,
            "elevation_loss_m": 200.0, "route_type": "One-Way",
            "difficulty": "", "activities": ["Hiking"], "gpx_date": "",
            "min_lat": min(start[0], end[0]), "max_lat": max(start[0], end[0]),
            "min_lon": min(start[1], end[1]), "max_lon": max(start[1], end[1]),
            "center_lat": start[0], "center_lon": start[1],
            "start_lat": start[0], "start_lon": start[1],
            "end_lat": end[0], "end_lon": end[1], "point_count": 2,
            "geojson": json.dumps({"type": "LineString", "coordinates": [
                [start[1], start[0]], [end[1], end[0]]]}),
        })

    a = _trail("Echo Canyon", "echo", (33.515, -111.960), ECHO_WEST)
    b = _trail("Piestewa Peak", "pies", PIESTEWA, (33.545, -112.020))
    trip = trips.create_trip("Phoenix linkup")
    trips.add_trails_to_trip(trip["id"], [a["id"], b["id"]])

    preview = trips.preview_trip_corridors(trip["id"])
    assert preview[0]["leg_index"] == 0 and preview[0]["corridor"] is not None
    assert trips.preview_trip_corridors(999999) is None

    async def _pure(start, end, rules):
        return [solve_connector_on_data(start, end, rules)]

    monkeypatch.setattr(trips, "compute_connector_variants", _pure)
    out = asyncio.run(trips.generate_trip_connectors(trip["id"]))
    conn = out["connectors"][0]
    assert conn["status"] == "ok"
    assert conn["search_corridor"]["south"] == preview[0]["corridor"]["south"]
    assert conn["search_corridor"]["rows"] >= 8
    assert "search_south" not in conn  # raw columns folded into search_corridor
    with database.get_db() as db:
        cols = {r["name"] for r in db.execute("PRAGMA table_info(trip_connectors)")}
    assert {"search_south", "search_north", "search_west", "search_east",
            "search_cell_m", "search_rows", "search_cols"} <= cols


def test_frontend_outline_wiring_no_chunks():
    # Explore scan-tile style, marching ants, reduced-motion static
    assert '"trip-corridors-fill"' in JS and '"#facc15"' in JS
    assert "0.11" in JS and "EXPLORE_ANTS_FRAMES" in JS
    assert "_syncTripCorridorAnts" in JS and "prefersReducedMotion()" in JS
    assert "}, 110);" in JS
    # Active while generating via backend corridors; faint after; hide toggle
    assert "/connectors/corridors" in JS
    assert "activeCorridors" in JS and "search_corridor" in JS
    assert 'id="trip-show-corridors"' in HTML
    assert "Search corridor" in HTML
    # No artificial chunk grid
    assert "sq mi" not in JS.split("_tripCorridorFeatures")[1].split("function renderTripMap")[0]
