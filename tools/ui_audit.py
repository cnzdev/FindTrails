#!/usr/bin/env python3
"""
FindTrails UI Audit & Screenshot Capture Tool (Development Only)

Launches a local FindTrails server (or connects to an existing one), drives a
headless Chrome/Edge browser via Playwright across every major tab and modal,
saves screenshots to `temp_files_do_not_push_to_github/ui_audit/`, and emits
a JSON layout/console diagnostic report (`audit_report.json`).

Usage:
    python tools/ui_audit.py
    python tools/ui_audit.py --lat 34.86 --lon -111.76 --zoom 12.2
    python tools/ui_audit.py --out temp_files_do_not_push_to_github/ui_audit
"""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = REPO_ROOT / "temp_files_do_not_push_to_github" / "ui_audit"

# Ensure repo root is importable when invoked as `python tools/ui_audit.py`
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _find_free_port(start: int = 8865) -> int:
    for port in range(start, start + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_for_health(base_url: str, timeout: float = 25.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/api/health", timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.2)
    return False


def _start_local_server(port: int) -> subprocess.Popen[str]:
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "app.main:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--log-level",
        "warning",
    ]
    return subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _collect_dom_diagnostics(page: Any) -> dict[str, Any]:
    """Inspect visible buttons/tabs/headers for clipped text or viewport overflow."""
    return page.evaluate(
        """() => {
        const vw = window.innerWidth;
        const vh = window.innerHeight;
        const clipped = [];
        const offscreen = [];
        const els = document.querySelectorAll('button, .btn, .map-btn, .tab-btn, .filter-chip, h1, h2, h3, label.checkbox-inline');
        for (const el of els) {
            const st = window.getComputedStyle(el);
            if (st.display === 'none' || st.visibility === 'hidden' || st.opacity === '0') continue;
            const rect = el.getBoundingClientRect();
            if (rect.width < 2 || rect.height < 2) continue;
            if (el.scrollWidth > el.clientWidth + 3 && st.overflowX !== 'visible') {
                clipped.push({
                    tag: el.tagName.toLowerCase(),
                    id: el.id || '',
                    cls: String(el.className || '').slice(0, 60),
                    text: (el.innerText || '').trim().slice(0, 50),
                    clientW: Math.round(el.clientWidth),
                    scrollW: Math.round(el.scrollWidth),
                });
            }
            if (rect.right > vw + 4 && rect.left < vw) {
                offscreen.push({
                    tag: el.tagName.toLowerCase(),
                    id: el.id || '',
                    text: (el.innerText || '').trim().slice(0, 40),
                    right: Math.round(rect.right),
                    vw,
                });
            }
        }
        return {
            viewport: { w: vw, h: vh },
            docOverflowX: document.documentElement.scrollWidth > vw + 2,
            clippedCount: clipped.length,
            clipped: clipped.slice(0, 15),
            offscreenCount: offscreen.length,
            offscreen: offscreen.slice(0, 10),
        };
    }"""
    )


def _launch_browser(playwright: Any) -> Any:
    for channel in ("chrome", "msedge", None):
        try:
            kw: dict[str, Any] = {"headless": True}
            if channel:
                kw["channel"] = channel
            return playwright.chromium.launch(**kw)
        except Exception:
            continue
    raise RuntimeError("Could not launch Chromium/Chrome/Edge via Playwright.")


def run_audit(
    out_dir: Path,
    *,
    lat: float = 34.86,
    lon: float = -111.76,
    zoom: float = 12.2,
    base_url: str | None = None,
) -> dict[str, Any]:
    from playwright.sync_api import sync_playwright
    from app.security import get_or_create_token

    out_dir.mkdir(parents=True, exist_ok=True)
    server_proc: subprocess.Popen[str] | None = None
    if not base_url:
        port = _find_free_port(8865)
        base_url = f"http://127.0.0.1:{port}"
        server_proc = _start_local_server(port)
        if not _wait_for_health(base_url, timeout=30.0):
            server_proc.terminate()
            raise RuntimeError(f"FindTrails server failed to start at {base_url}")

    token = get_or_create_token()
    launch_url = f"{base_url}/#ft_token={token}"

    console_errors: list[str] = []
    page_errors: list[str] = []
    shots: list[dict[str, Any]] = []

    def snap(page: Any, name: str, label: str, *, full_page: bool = False) -> None:
        path = out_dir / f"{name}.png"
        page.screenshot(path=str(path), full_page=full_page)
        diag = _collect_dom_diagnostics(page)
        shots.append({"file": path.name, "label": label, "diagnostics": diag})
        print(f"  [shot] {path.name}  ({label})  clipped={diag['clippedCount']} overflowX={diag['docOverflowX']}")

    try:
        with sync_playwright() as pw:
            browser = _launch_browser(pw)
            context = browser.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
            page = context.new_page()
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            page.goto(launch_url, wait_until="domcontentloaded")
            page.wait_for_timeout(2600)

            # 1) My Trails (overview)
            page.click("#tab-btn-map")
            page.wait_for_timeout(1200)
            snap(page, "01_my_trails_overview", "My Trails — overview")

            # 2) My Trails — select first trail in sidebar & show elevation drawer
            first_trail = page.locator("#trail-list .trail-item").first
            if first_trail.count() > 0:
                first_trail.click()
                page.wait_for_timeout(1800)
                snap(page, "02_my_trails_selected_elev", "My Trails — selected trail & elevation drawer")

            # 3) GPX Trail Editor modal (open from selected trail or first edit button)
            edit_btn = page.locator('#trail-list [data-action="open-editor"]').first
            if edit_btn.count() == 0:
                edit_btn = page.locator('[data-action="open-editor"]').first
            if edit_btn.count() > 0:
                edit_btn.click()
                try:
                    page.locator("#editor-loading").wait_for(state="hidden", timeout=8000)
                except Exception:
                    pass
                page.wait_for_timeout(1200)
                snap(page, "03_gpx_editor_modal", "GPX Trail Editor modal")
                close_ed = page.locator("#btn-close-editor-modal")
                if close_ed.count() > 0 and close_ed.is_visible():
                    close_ed.click()
                    page.wait_for_timeout(400)

            # 4) Route Builder tab (list + open first route detail)
            page.click("#tab-btn-trips")
            page.wait_for_timeout(1400)
            snap(page, "04_route_builder_list", "Route Builder — routes list")
            first_trip = page.locator("#trips-grid .trip-card, .trip-card").first
            if first_trip.count() > 0:
                first_trip.click()
                page.wait_for_timeout(2000)
                snap(page, "04b_route_builder_detail", "Route Builder — active route & map")

            # 5) Explore tab zoomed to chosen region (unnamed OFF)
            page.click("#tab-btn-explore")
            page.wait_for_timeout(1500)
            page.evaluate(
                """([la, lo, zm]) => {
                const chk = document.getElementById('explore-include-unnamed');
                if (chk && chk.checked) {
                    chk.checked = false;
                    chk.dispatchEvent(new Event('change', { bubbles: true }));
                }
                if (typeof exploreMap !== 'undefined' && exploreMap) {
                    exploreMap.jumpTo({ center: [lo, la], zoom: zm, pitch: 0, bearing: 0 });
                }
            }""",
                [lat, lon, zoom],
            )
            page.wait_for_timeout(4500)
            snap(page, "05_explore_default", f"Explore — ({lat}, {lon}) z={zoom}, unnamed OFF")

            # 6) Explore tab with unnamed dirt trails ON
            page.evaluate(
                """() => {
                const chk = document.getElementById('explore-include-unnamed');
                if (chk && !chk.checked) {
                    chk.checked = true;
                    chk.dispatchEvent(new Event('change', { bubbles: true }));
                }
            }"""
            )
            page.wait_for_timeout(5000)
            snap(page, "06_explore_unnamed_on", f"Explore — ({lat}, {lon}) z={zoom}, unnamed ON")

            # 7) Explore at narrow 1024x768 viewport
            page.set_viewport_size({"width": 1024, "height": 768})
            page.evaluate("() => { if (typeof exploreMap !== 'undefined' && exploreMap) exploreMap.resize(); }")
            page.wait_for_timeout(900)
            snap(page, "07_explore_narrow_1024", "Explore — narrow 1024x768 viewport")
            page.set_viewport_size({"width": 1440, "height": 900})
            page.wait_for_timeout(400)

            # 8) Trail Search (Discover) tab
            page.click("#tab-btn-discover")
            page.wait_for_timeout(1200)
            snap(page, "08_discover_search", "Trail Search (Discover)")

            # 9) Trail Ideas tab
            page.click("#tab-btn-ideas")
            page.wait_for_timeout(1000)
            snap(page, "09_trail_ideas", "Trail Ideas")

            # 10) Settings tab
            page.click("#tab-btn-settings")
            page.wait_for_timeout(1000)
            snap(page, "10_settings_top", "Settings — top")
            page.evaluate("() => { const el = document.getElementById('tab-settings'); if (el) el.scrollTop = 900; window.scrollTo(0, 900); }")
            page.wait_for_timeout(500)
            snap(page, "11_settings_scrolled", "Settings — scrolled")

            # 11) Send to GPS modal (from header button if visible)
            send_btn = page.locator("#btn-open-send-modal")
            if send_btn.count() > 0 and send_btn.is_visible():
                send_btn.click()
                page.wait_for_timeout(700)
                snap(page, "12_send_to_gps_modal", "Send to GPS modal")
                close_send = page.locator("#btn-close-send-modal")
                if close_send.count() > 0 and close_send.is_visible():
                    close_send.click()

            browser.close()
    finally:
        if server_proc is not None:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=5)
            except Exception:
                server_proc.kill()

    report = {
        "region": {"lat": lat, "lon": lon, "zoom": zoom},
        "shots": shots,
        "console_errors": console_errors,
        "page_errors": page_errors,
    }
    report_path = out_dir / "audit_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {len(shots)} screenshots + {report_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture FindTrails UI audit screenshots")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR, help="Output directory")
    parser.add_argument("--lat", type=float, default=34.86, help="Explore focus latitude (default: Sedona AZ)")
    parser.add_argument("--lon", type=float, default=-111.76, help="Explore focus longitude (default: Sedona AZ)")
    parser.add_argument("--zoom", type=float, default=12.2, help="Explore focus zoom (default: 12.2)")
    parser.add_argument("--url", type=str, default=None, help="Existing FindTrails base URL (optional)")
    args = parser.parse_args()
    run_audit(args.out, lat=args.lat, lon=args.lon, zoom=args.zoom, base_url=args.url)


if __name__ == "__main__":
    main()
