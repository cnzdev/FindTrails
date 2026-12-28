"""Explore/My Trails right-click menu: Street View link-out."""
import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent
APP_JS = (ROOT / "app/static/app.js").read_text()
INDEX = (ROOT / "app/static/index.html").read_text()

def _url(lat, lon):
    m = re.search(r"function streetViewUrl\(lat, lon\) \{.*?\n\}", APP_JS, re.S)
    assert m, "streetViewUrl missing"
    out = subprocess.check_output(
        ["node", "-e", m.group(0) + f";console.log(streetViewUrl({lat},{lon}))"],
        text=True).strip()
    return out

def test_street_view_url_official_maps_api():
    assert _url(33.52086, -111.97215) == (
        "https://www.google.com/maps/@?api=1&map_action=pano"
        "&viewpoint=33.520860%2C-111.972150")

def test_street_view_url_clamps_and_normalizes():
    assert "viewpoint=90.000000%2C-170.000000" in _url(95, 190)
    assert "viewpoint=-90.000000%2C170.000000" in _url(-95, -190)

def test_menu_item_and_handler_wired():
    assert 'data-act="street-view"' in INDEX
    assert "Street View Here" in INDEX
    assert 'act === "street-view"' in APP_JS
    assert 'window.open(streetViewUrl(lngLat.lat, lngLat.lng), "_blank", "noopener")' in APP_JS
    # existing menu actions untouched
    for act in ("plan-here", "drive-here", "copy-coords", "explore-here"):
        assert f'data-act="{act}"' in INDEX
    # discoverability hint on Explore
    assert "Right-click map: Street View" in INDEX
