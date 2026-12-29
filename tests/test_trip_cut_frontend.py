"""Route Builder Cut tool: keep-the-middle-section frontend + API behaviour.

The pure range helper is exercised via Node extraction (same pattern as
test_editor_frontend.py); banner/dispatcher wiring via source checks; the
server side via an API test that middle-trims a two-segment GPX across the
segment boundary (the flattened-index case the Cut tool relies on).
All offline.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.database as database
import app.gpx_health as gpx_health
import app.organizer as organizer
from app.config import AppSettings
from app.main import app

ROOT = Path(__file__).parent.parent
JS = (ROOT / "app" / "static" / "app.js").read_text(encoding="utf-8")

TOKEN = "<MASKED_SECRET_002>"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def _extract(name: str) -> str:
    start = JS.index(f"function {name}(")
    depth = 0
    for i in range(JS.index("{", start), len(JS)):
        if JS[i] == "{":
            depth += 1
        elif JS[i] == "}":
            depth -= 1
            if depth == 0:
                return JS[start : i + 1]
    raise AssertionError(name)


def _node(body: str) -> dict:
    snippet = _extract("_cutRange")
    proc = subprocess.run(
        ["node", "-e", snippet + body],
        capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


# ---------------------------------------------------------------------------
# _cutRange: the only new decision logic (which indices a Keep Middle sends)
# ---------------------------------------------------------------------------

def test_cut_range_two_points_ordered_and_reversed():
    out = _node(
        """
console.log(JSON.stringify({
  ordered: _cutRange({ cutIdx: 3, cutIdx2: 9 }),
  reversed: _cutRange({ cutIdx: 9, cutIdx2: 3 }),
  fullSpan: _cutRange({ cutIdx: 0, cutIdx2: 10 }),
}));
"""
    )
    assert out["ordered"] == [3, 9]
    assert out["reversed"] == [3, 9]  # click order must not matter
    assert out["fullSpan"] == [0, 10]


def test_cut_range_single_point_or_degenerate_is_null():
    out = _node(
        """
console.log(JSON.stringify({
  single: _cutRange({ cutIdx: 5, cutIdx2: null }),
  unset: _cutRange({ cutIdx: 5 }),
  equal: _cutRange({ cutIdx: 5, cutIdx2: 5 }),
  noSession: _cutRange(null),
}));
"""
    )
    assert out["single"] is None
    assert out["unset"] is None
    assert out["equal"] is None  # a zero-length middle is not keepable
    assert out["noSession"] is None


# ---------------------------------------------------------------------------
# Wiring / surfaces
# ---------------------------------------------------------------------------

def test_cut_middle_map_layer_registered():
    assert '"trip-cut-middle"' in JS
    assert re.search(r'\["==", \["get", "part"\], 3\]', JS)
    assert "#4ade80" in JS  # green kept-middle line colour


def test_cut_banner_exposes_middle_controls():
    for action in (
        "cut-keep-middle",
        "cut-add-second",
        "cut-target-1",
        "cut-target-2",
        "cut-clear-second",
    ):
        assert f'data-trip-action="{action}"' in JS, action
    assert "Keep Green Middle" in JS


def test_cut_dispatcher_routes_middle_choice():
    assert 'action === "cut-keep-middle"' in JS
    assert '_applyTripCutChoice("middle")' in JS
    assert 'action === "cut-add-second"' in JS


def test_cut_map_click_writes_the_active_point():
    body = _extract("_handleTripCutMapClick")
    assert "cs.activeCut === 2" in body
    assert "cs.cutIdx2 = bestIdx" in body
    assert "cs.cutIdx = bestIdx" in body


def test_apply_middle_sends_both_trim_bounds_and_never_resets():
    body = _extract("_applyTripCutChoice")
    # Guard: Keep Middle without a valid range must be a no-op, not a reset.
    assert 'if (which === "middle" && !range) return;' in body
    middle = body.index('else if (which === "middle")')
    branch = body[middle:middle + 200]
    assert "trim_start_idx: lo" in branch
    assert "trim_end_idx: hi" in branch


def test_reopen_restores_two_dots_only_for_middle_trims():
    body = JS[JS.index("async function startTripTrailCut"):JS.index("function _handleTripCutMapClick")]
    assert "isMiddleTrim" in body
    assert "geom.trim_start_idx > 0" in body
    assert "geom.trim_end_idx < coords.length - 1" in body
    assert "cutIdx2: isMiddleTrim" in body


# ---------------------------------------------------------------------------
# API: middle trim across a GPX segment boundary (flattened indices)
# ---------------------------------------------------------------------------

@pytest.fixture()
def cut_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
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


def _make_two_segment_gpx(name: str) -> bytes:
    # 12 points, 0.01 deg of latitude apart (~1.112 km/step), split 6 + 6
    # across two <trkseg> elements, continuous where the segments join.
    def seg(lat0: float, count: int) -> str:
        pts = "\n".join(
            f'<trkpt lat="{lat0 + 0.01 * i:.6f}" lon="11.660000"><ele>1900.0</ele></trkpt>'
            for i in range(count)
        )
        return f"<trkseg>\n{pts}\n</trkseg>"

    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<gpx version="1.1" creator="test" xmlns="http://www.topografix.com/GPX/1/1">\n'
        f"<trk><name>{name}</name>{seg(46.55, 6)}{seg(46.61, 6)}</trk></gpx>\n"
    ).encode("utf-8")


def test_api_middle_trim_spans_segment_boundary(cut_env) -> None:
    _tmp, settings = cut_env
    res = organizer.ingest_gpx_bytes(
        _make_two_segment_gpx("Two Segment Ridge"),
        "Two Segment Ridge.gpx", "file", None, None, "Two Segment Ridge", False, settings,
    )
    trail_id = res.trail["id"]

    client = TestClient(app, base_url="http://127.0.0.1")
    trip_id = client.post("/api/trips", headers=AUTH, json={"name": "Cut Middle Plan"}).json()["trip"]["id"]
    client.post(f"/api/trips/{trip_id}/trails", headers=AUTH, json={"trail_ids": [trail_id]})

    # Keep flattened points 4..8: 2 points from segment 1, 3 from segment 2.
    # The stored full distance sums steps within each GPX segment (10 steps,
    # ~11.13 km); the member distance is recomputed over the sliced point
    # sequence (points 4..8 = 4 steps, ~4.45 km).
    member = client.patch(
        f"/api/trips/{trip_id}/trails/{trail_id}",
        headers=AUTH,
        json={"trim_start_idx": 4, "trim_end_idx": 8},
    ).json()["trip"]["trails"][0]
    assert member["is_trimmed"] is True
    assert abs(member["full_distance_km"] - 11.13) < 0.35
    assert abs(member["distance_km"] - 4.45) < 0.25

    # Restoring the full trail clears the trim again.
    restored = client.patch(
        f"/api/trips/{trip_id}/trails/{trail_id}",
        headers=AUTH,
        json={"reset_trim": True},
    ).json()["trip"]["trails"][0]
    assert restored["is_trimmed"] is False
    assert abs(restored["distance_km"] - restored["full_distance_km"]) < 0.05
