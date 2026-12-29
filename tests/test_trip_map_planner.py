import pathlib
ROOT = pathlib.Path(__file__).resolve().parent.parent
JS = (ROOT/"app/static/app.js").read_text(); HTML=(ROOT/"app/static/index.html").read_text(); CSS=(ROOT/"app/static/styles.css").read_text()

def test_resize_handle_keyboard_persist():
    assert 'id="trip-map-resize"' in HTML and 'role="separator"' in HTML
    assert "findtrails.tripMapHeight" in JS and "localStorage.setItem(TRIP_MAP_H_KEY" in JS
    for k in ("ArrowDown","ArrowUp","Home","End","pointerdown","dblclick"): assert k in JS
    assert "var(--trip-map-height, 390px)" in CSS

def test_planner_map_explore_features():
    assert 'attachMapContextMenu(tripsState.map, "trip")' in JS  # Street View etc.
    assert 'data-layer="osm"' in HTML and "trip-osm" in JS       # Streets basemap
    assert 'id="btn-trip-terrain"' in HTML and "trip-terrain-dem" in JS
    assert "ScaleControl" in JS and "FullscreenControl" in JS
    assert 'id="btn-trip-fit"' in HTML
    assert "attachCameraFloorGuard(tripsState.map" in JS
    # trail click popup: globe + elevation + street view
    assert "globeButtonHtml(member.name" in JS and "streetViewUrl(e.lngLat.lat" in JS


def test_planner_3d_terrain_performance_guards():
    # No unguarded 60fps setData() storm on trip-scan-tiles during 3D pitch/pan moves.
    assert "if (tripScanActiveTiles.size > 0) renderTripScanActiveTiles();" in JS
    assert "if (tripScanActiveTiles.size === 0 && !_tripScanTilesHadFeatures) return;" in JS
    # Hover raycast skips active drags/animations and throttles under 3D terrain.
    assert "e.originalEvent?.buttons || tripsState.map.isMoving()" in JS
    assert "tripsState.terrain3d ? 120 : 60" in JS
    # Planner DEM stays at maxzoom 13 (~16x fewer tiles/triangles than z15) and reuses initial mercator DEM.
    dem_block = JS.split('addSource("trip-terrain-dem"', 1)[1].split("});", 1)[0]
    assert "maxzoom: 13" in dem_block
    assert "canReuseInitial" in JS


def test_explore_filter_overlay_moveable_and_persisted():
    assert 'id="explore-top-bar"' in HTML
    assert 'id="explore-filter-drag-handle"' in HTML
    assert 'id="btn-explore-filter-reset-pos"' in HTML
    assert ".explore-filter-drag-bar" in CSS and ".explore-top-bar.dragging" in CSS
    assert "findtrails.exploreFilterPos" in JS
    assert "localStorage.setItem(EXPLORE_FILTER_POS_KEY" in JS
    assert "filterPos:" in JS and "saved.explore.filterPos" in JS
    assert "_clampExploreFilterPos" in JS and "setPointerCapture" in JS


def test_explore_sidebar_three_sections():
    # Explore left sidebar splits visible trails into My Trips, My Trails, and Other Trails in View.
    assert "function _exploreTripNamesForFeature" in JS
    assert 'renderSection("trips", "My Trips"' in JS
    assert 'renderSection("library", "My Trails"' in JS
    assert 'renderSection("other", "Other Trails in View"' in JS
    assert ".explore-section-trips" in CSS
    assert ".explore-section-library" in CSS
    assert ".explore-section-other" in CSS
    # Delete (trash) button on My Trips & My Trails rows in Explore + resizable Explore left sidebar.
    assert 'data-action="delete-explore-trail"' in JS
    assert "window.deleteExploreTrail" in JS
    assert 'id="explore-sidebar-resizer"' in HTML and 'role="separator"' in HTML
    assert "findtrails.exploreSidebarWidth" in JS and "_applyExploreSidebarWidth" in JS
    assert ".explore-sidebar-resizer" in CSS


def test_library_sidebar_groups_moveable_popups_and_local_server_badge():
    import gpxpy
    from app.trips import flatten_gpx_for_external_export

    # 1) Local Server badge rename
    assert "● Local Server: Online" in HTML
    assert "● Local Server: Online" in JS
    assert "● Local Server: Reconnecting…" in JS
    assert "● Local Server: Offline" in JS
    assert "● Server:" not in HTML and "● Server:" not in JS

    # 2) My Trails left sidebar split into My Trips & My Trails sections
    assert "function _isLibraryTripTrail" in JS
    assert 'renderLibSection("trips", "My Trips"' in JS
    assert 'renderLibSection("library", "My Trails"' in JS
    assert "data-lib-section-toggle" in JS
    assert ".lib-list-section" in CSS

    # 3) Moveable map popups across all maps
    assert "function _initDraggableMapPopups" in JS
    assert ".maplibregl-popup.popup-moved .maplibregl-popup-tip" in CSS
    assert ".maplibregl-popup.popup-dragging .maplibregl-popup-content" in CSS

    # 3b) Drone Chase elevation graph sync, "Used in:" trip badges, icon-only trash button, clean Edit
    assert "function _syncDroneElevationChart" in JS and "_syncDroneElevationChart(pose)" in JS
    assert "Used in: " in JS
    assert "const TRASH_ICON_SVG" in JS and "btn-icon-trash" in CSS
    assert "View in Explore tab" in JS

    # 4) Flattening a custom multi-segment GPX without waypoints injects <wpt> transition markers
    multi_custom = (
        b'<?xml version="1.0" encoding="UTF-8"?>'
        b'<gpx version="1.1" xmlns="http://www.topografix.com/GPX/1/1">'
        b"<trk><name>Custom Linkup</name>"
        b"<trkseg><extensions><trail_origin>original</trail_origin></extensions>"
        b'<trkpt lat="33.500" lon="-112.000"><ele>400</ele></trkpt>'
        b'<trkpt lat="33.505" lon="-111.995"><ele>450</ele></trkpt></trkseg>'
        b"<trkseg><extensions><trail_origin>connector</trail_origin></extensions>"
        b'<trkpt lat="33.505" lon="-111.995"><ele>450</ele></trkpt>'
        b'<trkpt lat="33.510" lon="-111.990"><ele>495</ele></trkpt></trkseg>'
        b"</trk></gpx>"
    )
    flat = flatten_gpx_for_external_export(multi_custom)
    parsed = gpxpy.parse(flat.decode("utf-8"))
    assert len(parsed.tracks[0].segments) == 1
    assert len(parsed.tracks[0].segments[0].points) == 3
    wpt_names = [w.name for w in parsed.waypoints]
    assert "Start: Custom Linkup" in wpt_names
    assert "Segment #2: Connector" in wpt_names
    assert "Finish: Custom Linkup" in wpt_names


def test_drone_flyover_wiring_and_pose_math():
    import json
    import shutil
    import subprocess

    for el_id in (
        "btn-map-drone",
        "btn-explore-drone",
        "btn-trip-drone",
        "drone-hud",
        "btn-drone-play",
        "btn-drone-overview",
        "btn-drone-follow",
        "btn-drone-speed",
        "drone-hud-scrubber",
        "btn-drone-exit",
    ):
        assert f'id="{el_id}"' in HTML
    assert ".drone-hud" in CSS and ".map-btn.drone-btn" in CSS
    assert ".drone-active .maplibregl-popup" in CSS
    assert "🚁 Drone Chase" in HTML and "Drone Fly" not in HTML and "Drone Fly" not in JS
    assert "function startDroneFlight" in JS and "function stopDroneFlight" in JS
    assert "drone-active" in JS and "smoothedCenter" in JS
    # Switching trails mid-drone must restore pre-drone state without flying back to the old trail.
    assert "function _droneYieldToSelection" in JS
    assert JS.count("_droneYieldToSelection(") >= 5
    assert "_droneIsRunningFor(" in JS and "sourceKey" in JS
    # Flight auto-restores the pre-drone map view on completion.
    assert "finishTimer" in JS and "restoring your previous map view" in JS
    # Flown route is always drawn via a dedicated overlay (not dependent on other layers).
    assert '"drone-route"' in JS and "_setDroneRoute(map, path)" in JS
    assert "if (sameMode) return;" not in JS
    # High-elevation / RTT black-tile guards:
    # 1) Planner raster layers disable fade so MapLibre v5 RTT never bakes opacity-0 black tiles.
    assert 'id: "trip-satellite", type: "raster", source: "satellite"' in JS
    trip_sat_line = next(ln for ln in JS.splitlines() if 'id: "trip-satellite"' in ln)
    assert '"raster-fade-duration": 0' in trip_sat_line
    # 2) Explore Drone Chase uses actual Explore basemap layer IDs (e-topo / e-satellite / e-osm).
    assert 'setLayoutProperty("e-satellite", "visibility", "visible")' in JS
    assert 'setLayoutProperty("explore-satellite"' not in JS
    # 3) No double-exaggeration of queryTerrainElevation() in Drone Chase.
    assert "Math.max(...samples) * exag" not in JS
    # 4) RTT self-healing on satellite sourcedata + topo fallback kept under satellite.
    assert "satLoadHandler" in JS and "tile.rttFingerprint?.satellite" in JS
    assert "m.queryTerrainElevation" in JS and "minAglM" in JS

    node = shutil.which("node")
    if not node:
        return
    start = JS.index("/* Pure flight-math helpers")
    end = JS.index("const _droneState = {")
    harness = JS[start:end] + """
const raw = _droneFlattenGeojson({
  type: "LineString",
  coordinates: [
    [-112.000, 33.500, 420],
    [-111.995, 33.504, 480],
    [-111.990, 33.508, 560],
    [-111.984, 33.510, 650],
  ],
});
const path = _droneBuildPath(raw);
const poses = [0.0, 0.05, 0.18, 0.33, 0.41, 0.50, 0.75, 0.98, 1.0].map((u) => _dronePoseAt(path, u));

// Build a zig-zagging trail (northward + alternating +/-18m lateral wiggles every ~22m)
// to verify the Gaussian wiggle filter damps camera jitter while keeping start/end pinned.
const zigCoords = [];
for (let i = 0; i <= 80; i++) {
  const lat = 33.500 + i * 0.0002;
  const wiggle = (i === 0 || i === 80) ? 0 : (i % 2 === 0 ? 0.00018 : -0.00018);
  zigCoords.push([-112.000 + wiggle, lat, 500 + i * 2]);
}
const zigPath = _droneBuildPath(_droneFlattenGeojson({ type: "LineString", coordinates: zigCoords }));
const midSlice = (arr) => arr.slice(Math.floor(arr.length * 0.15), Math.floor(arr.length * 0.85));
const lateralRms = (arr) => {
  const s = midSlice(arr);
  return Math.sqrt(s.reduce((acc, p) => acc + Math.pow(p.lon - (-112.000), 2), 0) / s.length);
};
console.log(JSON.stringify({
  totalM: path.totalM,
  nPts: path.pts.length,
  poses,
  rawZigRms: lateralRms(zigPath.pts),
  camZigRms: lateralRms(zigPath.camPts),
  startPinned: zigPath.camPts[0].lon === zigPath.pts[0].lon && zigPath.camPts[0].lat === zigPath.pts[0].lat,
  endPinned: zigPath.camPts[zigPath.camPts.length - 1].lon === zigPath.pts[zigPath.pts.length - 1].lon,
}));
"""
    proc = subprocess.run([node, "-e", harness], capture_output=True, text=True, timeout=20, check=False)
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    assert out["totalM"] > 1500
    assert out["nPts"] >= 20
    assert out["startPinned"] and out["endPinned"]
    # Gaussian wiggle filter should damp rapid 18m zig-zags by >75% on camera guide path.
    assert out["camZigRms"] < out["rawZigRms"] * 0.25
    phases = [p["phase"] for p in out["poses"]]
    assert "Overview • Start Arc" in phases
    assert "Overview • Wide Pan" in phases
    assert "Overview • End Arc" in phases
    assert "Returning to Start" in phases
    assert "Following Trail" in phases
    assert "Finish Reveal" in phases
    for p in out["poses"]:
        assert 10.0 <= p["zoom"] <= 17.0
        assert 45.0 <= p["pitch"] <= 65.0
        assert 0.0 <= p["bearing"] < 360.0
        assert p["minAglM"] >= 90.0
        assert len(p["center"]) == 2 and p["marker"] is not None
