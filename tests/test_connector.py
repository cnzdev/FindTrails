"""Unit tests for the pure-Python 3D Terrain + OSM Vector Connector Router."""
from __future__ import annotations

import math
import pytest

from app.connector import (
    ConnectorRules,
    decode_terrarium_png,
    encode_terrarium_png,
    solve_connector_on_data,
    suggest_trail_reversals,
)


@pytest.mark.parametrize("filter_type", [0, 1, 2, 3, 4])
def test_terrarium_png_roundtrip_all_filters(filter_type: int) -> None:
    w, h = 32, 24
    expected = [
        -120.5 + (r * 73.25) + (c * 19.125)
        for r in range(h)
        for c in range(w)
    ]
    png_bytes = encode_terrarium_png(w, h, expected, filter_type=filter_type)
    dw, dh, actual = decode_terrarium_png(png_bytes)
    assert (dw, dh) == (w, h)
    for exp, got in zip(expected, actual):
        # Terrarium encodes 1/256 m (~3.9 mm) resolution
        assert abs(exp - got) < 0.01


def test_exceeds_distance_cap_returns_shuttle_notice() -> None:
    rules = ConnectorRules(activity="hiking", max_distance_miles=10.0)
    # ~35 miles apart in Arizona
    res = solve_connector_on_data((33.40, -111.90), (33.90, -111.90), rules)
    assert res.status == "exceeds_cap"
    assert "10 mi" in res.summary


def test_contours_around_steep_peak_and_respects_altitude_ceiling() -> None:
    # Start West (34.000, -111.820), End East (34.000, -111.790) (~2.76 km gap)
    # Place a steep 1,100 m volcanic cone directly on the centerline at (34.000, -111.805)
    start = (34.000, -111.820)
    end = (34.000, -111.790)

    def cone_dem(lat: float, lon: float) -> float:
        dy = (lat - 34.000) * 111132.0
        dx = (lon - (-111.805)) * 92000.0
        r = math.hypot(dx, dy)
        # Base plain at 1000m; steep cone rising to 1900m within r < 550m (>150% grade!)
        return 1000.0 + 900.0 * math.exp(-(r * r) / (2.0 * 240.0 * 240.0))

    rules = ConnectorRules(
        activity="hiking",
        max_grade_pct=25.0,
        max_altitude_m=1250.0,
    )
    res = solve_connector_on_data(start, end, rules, dem_sampler=cone_dem)
    assert res.status == "ok"
    assert len(res.coordinates) >= 3
    # Every vertex must stay below the 1250m ceiling and detour around the center peak!
    max_ele = max(pt[2] for pt in res.coordinates)
    assert max_ele <= 1250.0
    # Center peak at (34.000, -111.805) has ele=1900m, so route must bend North or South
    max_lat_dev = max(abs(pt[1] - 34.000) for pt in res.coordinates)
    assert max_lat_dev > 0.003  # > 330m lateral detour around the cone!


def test_freeway_blocks_at_grade_but_overpass_bridge_carves_across() -> None:
    start = (33.500, -111.910)
    end = (33.500, -111.890)
    # North-South freeway running right between start and end at lon=-111.900
    freeway_only = [
        {"type": "node", "id": 1, "lat": 33.485, "lon": -111.900},
        {"type": "node", "id": 2, "lat": 33.515, "lon": -111.900},
        {"type": "way", "id": 100, "nodes": [1, 2], "tags": {"highway": "motorway"}},
    ]
    rules = ConnectorRules(activity="hiking")
    blocked = solve_connector_on_data(start, end, rules, osm_elements=freeway_only)
    assert blocked.status == "blocked"
    assert "freeway" in blocked.summary.lower()

    # Now add a pedestrian overpass bridge at lat=33.504 crossing the freeway!
    with_overpass = freeway_only + [
        {"type": "node", "id": 3, "lat": 33.504, "lon": -111.902},
        {"type": "node", "id": 4, "lat": 33.504, "lon": -111.898},
        {
            "type": "way",
            "id": 101,
            "nodes": [3, 4],
            "tags": {"highway": "footway", "bridge": "yes"},
        },
    ]
    routed = solve_connector_on_data(start, end, rules, osm_elements=with_overpass)
    assert routed.status == "ok"
    # Verify the path detoured north to lat ~33.504 to use the overpass!
    assert any(abs(pt[1] - 33.504) < 0.001 for pt in routed.coordinates)


def test_river_crossing_bridges_only_vs_allow_fords() -> None:
    start = (33.500, -111.910)
    end = (33.500, -111.890)
    river_with_ford = [
        {"type": "node", "id": 1, "lat": 33.485, "lon": -111.900},
        {"type": "node", "id": 2, "lat": 33.515, "lon": -111.900},
        {"type": "way", "id": 100, "nodes": [1, 2], "tags": {"waterway": "river"}},
        {
            "type": "node",
            "id": 5,
            "lat": 33.502,
            "lon": -111.900,
            "tags": {"ford": "yes"},
        },
    ]
    strict = solve_connector_on_data(
        start,
        end,
        ConnectorRules(activity="hiking", water_crossing="bridges_only"),
        osm_elements=river_with_ford,
    )
    assert strict.status == "blocked"
    assert "river" in strict.summary.lower()

    fords_ok = solve_connector_on_data(
        start,
        end,
        ConnectorRules(activity="hiking", water_crossing="allow_fords"),
        osm_elements=river_with_ford,
    )
    assert fords_ok.status == "ok"


def test_ohv_disables_offtrail_and_requires_motor_legal_track() -> None:
    start = (33.500, -111.910)
    end = (33.500, -111.895)
    # Footpath only: blocked for OHV
    footpath_osm = [
        {"type": "node", "id": 1, "lat": 33.500, "lon": -111.910},
        {"type": "node", "id": 2, "lat": 33.500, "lon": -111.895},
        {"type": "way", "id": 10, "nodes": [1, 2], "tags": {"highway": "footway"}},
    ]
    ohv_rules = ConnectorRules(activity="ohv")
    assert ohv_rules.normalized().allow_offtrail is False
    blocked = solve_connector_on_data(start, end, ohv_rules, osm_elements=footpath_osm)
    assert blocked.status == "blocked"
    assert "4wd / ohv" in blocked.summary.lower()

    # Dirt 4WD track: succeeds with ~100% on-network
    track_osm = [
        {"type": "node", "id": 1, "lat": 33.500, "lon": -111.910},
        {"type": "node", "id": 2, "lat": 33.503, "lon": -111.902},
        {"type": "node", "id": 3, "lat": 33.500, "lon": -111.895},
        {"type": "way", "id": 11, "nodes": [1, 2, 3], "tags": {"highway": "track"}},
    ]
    ok = solve_connector_on_data(start, end, ohv_rules, osm_elements=track_osm)
    assert ok.status == "ok"
    assert ok.on_network_pct >= 85.0


def test_suggest_trail_reversals_finds_flipped_middle_trail() -> None:
    # Trail 1 goes West -> East: (-111.90, -111.85)
    # Trail 2 is stored backwards (East -> West): start=-111.80, end=-111.849
    # Trail 3 goes West -> East: (-111.799, -111.75)
    chain = [
        {
            "id": 1,
            "name": "Canyon Approach",
            "raw_start": (33.50, -111.90),
            "raw_end": (33.50, -111.85),
            "reversed": False,
            "is_loop": False,
        },
        {
            "id": 2,
            "name": "Ridge Traverse",
            "raw_start": (33.50, -111.80),
            "raw_end": (33.50, -111.849),
            "reversed": False,
            "is_loop": False,
        },
        {
            "id": 3,
            "name": "Summit Spur",
            "raw_start": (33.50, -111.799),
            "raw_end": (33.50, -111.75),
            "reversed": False,
            "is_loop": False,
        },
    ]
    proposals = suggest_trail_reversals(chain)
    assert len(proposals) == 1
    assert proposals[0]["trail_id"] == 2
    assert proposals[0]["proposed_reversed"] is True
    assert proposals[0]["after_gap_km"] < 0.3
    assert proposals[0]["saved_km"] > 8.0


def test_load_terrarium_mosaic_unpacks_tile_cache_six_tuple(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio
    from app.connector import _load_terrarium_mosaic
    import app.tile_cache as tile_cache_mod

    png = encode_terrarium_png(256, 256, [1234.5] * (256 * 256), filter_type=0)

    async def _fake_get_tile(source_name, z, x, y, *, enabled, cap_bytes):
        return 200, png, "image/png", "hit", 86400, '"abc123"'

    monkeypatch.setattr(tile_cache_mod.tile_cache, "get_tile", _fake_get_tile)
    mosaic = asyncio.run(_load_terrarium_mosaic(33.50, 33.52, -112.02, -111.98, 25.0))
    assert mosaic is not None
    ele = mosaic.sample(33.51, -112.00)
    assert ele is not None and abs(ele - 1234.5) < 0.05


def test_intermittent_desert_wash_and_adjacent_wall_do_not_sever_public_trail() -> None:
    start = (33.520, -112.000)
    end = (33.520, -111.985)
    osm = [
        # Public dirt trail running West -> East
        {"type": "node", "id": 1, "lat": 33.520, "lon": -112.000},
        {"type": "node", "id": 2, "lat": 33.520, "lon": -111.992},
        {"type": "node", "id": 3, "lat": 33.520, "lon": -111.985},
        {"type": "way", "id": 10, "nodes": [1, 2, 3], "tags": {"highway": "path", "foot": "yes"}},
        # Dry intermittent desert wash crossing the trail at grade (no bridge tag)
        {"type": "node", "id": 4, "lat": 33.515, "lon": -111.994},
        {"type": "node", "id": 5, "lat": 33.525, "lon": -111.994},
        {"type": "way", "id": 11, "nodes": [4, 5], "tags": {"waterway": "stream", "intermittent": "yes"}},
        # Neighborhood wall 8 m south of the public trail (shares the same ~20m grid cell)
        {"type": "node", "id": 6, "lat": 33.51993, "lon": -111.997},
        {"type": "node", "id": 7, "lat": 33.51993, "lon": -111.988},
        {"type": "way", "id": 12, "nodes": [6, 7], "tags": {"barrier": "wall"}},
    ]
    rules = ConnectorRules(activity="hiking", water_crossing="bridges_only", allow_offtrail=False)
    res = solve_connector_on_data(start, end, rules, osm_elements=osm)
    assert res.status == "ok"
    assert res.on_network_pct >= 90.0


def test_avoid_highways_allows_crossing_at_real_street_intersection() -> None:
    start = (33.520, -112.000)
    end = (33.520, -111.985)
    # North-South secondary arterial at lon=-111.992, intersected at node 2 by an East-West residential street
    osm = [
        {"type": "node", "id": 1, "lat": 33.520, "lon": -112.000},
        {"type": "node", "id": 2, "lat": 33.520, "lon": -111.992},
        {"type": "node", "id": 3, "lat": 33.520, "lon": -111.985},
        {"type": "node", "id": 4, "lat": 33.510, "lon": -111.992},
        {"type": "node", "id": 5, "lat": 33.530, "lon": -111.992},
        {"type": "way", "id": 20, "nodes": [4, 2, 5], "tags": {"highway": "secondary"}},
        {"type": "way", "id": 21, "nodes": [1, 2, 3], "tags": {"highway": "residential"}},
    ]
    rules = ConnectorRules(activity="hiking", avoid_highways=True, allow_offtrail=False)
    res = solve_connector_on_data(start, end, rules, osm_elements=osm)
    assert res.status == "ok"
    assert res.on_network_pct >= 90.0


def _way(wid, nodes, tags):
    return {"type": "way", "id": wid, "nodes": nodes, "tags": tags}


def test_city_connector_crosses_arterial_private_streets_and_wash() -> None:
    """Phoenix regression (Echo Canyon -> Piestewa): a public residential
    street crossing a primary arterial, private gated-community streets, a
    fence line, and an intermittent desert wash must route on-network even
    with avoid_highways on and off-trail off. Previously private streets and
    washes were leak-proof walls and the arterial could only be crossed at
    mapped crosswalks, sealing city blocks."""
    lat = 33.500
    nodes = []
    nid = 0

    def node(la, lo, tags=None):
        nonlocal nid
        nid += 1
        n = {"type": "node", "id": nid, "lat": la, "lon": lo}
        if tags:
            n["tags"] = tags
        nodes.append(n)
        return nid

    # East-west public residential street (the connector corridor)
    street = [node(lat, -111.920 + 0.004 * i) for i in range(11)]
    els = list(nodes)
    els.append(_way(1000, street, {"highway": "residential", "name": "E Test St"}))
    # North-south barriers crossing the street
    barriers = [
        ({"highway": "primary", "name": "N Arterial Rd"}, -111.912),
        ({"highway": "residential", "access": "private"}, -111.908),
        ({"highway": "service", "access": "private"}, -111.904),
        ({"barrier": "fence"}, -111.900),
        ({"waterway": "stream", "intermittent": "yes"}, -111.896),
        ({"waterway": "stream"}, -111.892),  # perennial: road culvert carves
        ({"natural": "cliff"}, -111.888),
    ]
    for i, (tags, lon) in enumerate(barriers):
        a = node(33.485, lon)
        b = node(33.515, lon)
        els.extend(nodes[-2:])
        els.append(_way(1100 + i, [a, b], tags))
    # Private parcel polygon straddling the street
    poly = [node(33.498, -111.886), node(33.502, -111.886),
            node(33.502, -111.884), node(33.498, -111.884)]
    els.extend(nodes[-4:])
    els.append(_way(1200, poly + [poly[0]],
                    {"landuse": "residential", "access": "private"}))

    rules = ConnectorRules(activity="hiking", avoid_highways=True, allow_offtrail=False)
    res = solve_connector_on_data((lat, -111.920), (lat, -111.880), rules, osm_elements=els)
    assert res.status == "ok", res.summary
    assert res.on_network_pct >= 85.0


def test_perennial_stream_still_blocks_path_under_bridges_only() -> None:
    # A footpath crossing a perennial stream with no bridge/ford stays blocked.
    els = [
        {"type": "node", "id": 1, "lat": 33.485, "lon": -111.900},
        {"type": "node", "id": 2, "lat": 33.515, "lon": -111.900},
        _way(100, [1, 2], {"waterway": "stream"}),
        {"type": "node", "id": 3, "lat": 33.500, "lon": -111.910},
        {"type": "node", "id": 4, "lat": 33.500, "lon": -111.890},
        _way(101, [3, 4], {"highway": "path"}),
    ]
    rules = ConnectorRules(activity="hiking", allow_offtrail=False,
                           water_crossing="bridges_only")
    res = solve_connector_on_data((33.500, -111.910), (33.500, -111.890),
                                  rules, osm_elements=els)
    assert res.status == "blocked"


def test_include_unnamed_trails_toggle() -> None:
    """When include_unnamed_trails is False, unnamed dirt paths/tracks are excluded
    from connector routing while named/ref trails and paved paths remain allowed."""
    from pathlib import Path
    from app.connector import _way_legal_and_cost

    rules_on = ConnectorRules.from_dict({"activity": "hiking", "allow_offtrail": False, "include_unnamed_trails": True})
    rules_off = ConnectorRules.from_dict({"activity": "hiking", "allow_offtrail": False, "include_unnamed_trails": False})
    assert rules_on.include_unnamed_trails is True
    assert rules_off.include_unnamed_trails is False

    # Unnamed dirt path / track: allowed when True, excluded when False
    assert _way_legal_and_cost({"highway": "path"}, rules_on)[0] is True
    assert _way_legal_and_cost({"highway": "path"}, rules_off)[0] is False
    assert _way_legal_and_cost({"highway": "track", "surface": "dirt"}, rules_on)[0] is True
    assert _way_legal_and_cost({"highway": "track", "surface": "dirt"}, rules_off)[0] is False

    # Named or ref-numbered trails remain allowed even when include_unnamed_trails is False
    assert _way_legal_and_cost({"highway": "path", "name": "Quartz Ridge Trail"}, rules_off)[0] is True
    assert _way_legal_and_cost({"highway": "path", "ref": "200A"}, rules_off)[0] is True
    # Paved paths/sidewalks and residential streets remain allowed
    assert _way_legal_and_cost({"highway": "path", "surface": "asphalt"}, rules_off)[0] is True
    assert _way_legal_and_cost({"highway": "residential"}, rules_off)[0] is True

    # End-to-end solve over an unnamed dirt path
    els = [
        {"type": "node", "id": 1, "lat": 33.500, "lon": -111.910},
        {"type": "node", "id": 2, "lat": 33.500, "lon": -111.900},
        {"type": "node", "id": 3, "lat": 33.500, "lon": -111.890},
        _way(101, [1, 2, 3], {"highway": "path", "surface": "dirt"}),
    ]
    res_on = solve_connector_on_data((33.500, -111.910), (33.500, -111.890), rules_on, osm_elements=els)
    assert res_on.status == "ok"
    res_off = solve_connector_on_data((33.500, -111.910), (33.500, -111.890), rules_off, osm_elements=els)
    assert res_off.status == "blocked"

    # UI checkbox is wired in index.html
    html = (Path(__file__).resolve().parents[1] / "app" / "static" / "index.html").read_text(encoding="utf-8")
    assert 'id="trip-rule-unnamed-trails"' in html
