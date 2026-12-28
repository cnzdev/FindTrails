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
