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
