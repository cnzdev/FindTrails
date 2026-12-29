"""Pure-Python 3D Terrain (AWS Terrarium DEM) + OSM Vector Connector Router.

First-principles guarantees:
1. Standalone Windows/macOS executable compatibility: uses 100% Python stdlib
   (zlib, struct, array, heapq, math) + existing httpx/tile_cache. Never
   imports PIL/Pillow, GDAL, rasterio, shapely, or matplotlib.
2. Separation of I/O and pure solver: ``solve_connector_on_data`` is a
   deterministic pure function suitable for worker threads and offline tests;
   ``compute_connector`` orchestrates async DEM tile & Overpass fetches.
3. Safety-first precedence:
   - Base terrain & polygons (lakes, private areas, scrub/scree)
   - Leak-proof 4-connected linear barriers (freeways, railways, rivers,
     cliffs, walls/fences, major highways)
   - At-grade activity-legal paths/tracks/roads (cannot overwrite hard barriers)
   - Grade-separated bridges, tunnels/underpasses, and permitted fords/crossings
     (carve open underlying rivers/freeways/highways).
"""
from __future__ import annotations

import asyncio
from array import array
from dataclasses import asdict, dataclass, field
import heapq
import json
import math
import struct
from typing import Any, Callable, Iterable
import zlib

from app.config import AppSettings, load_settings
from app.gpx_utils import haversine_m

MILES_TO_M = 1609.344
M_TO_MILES = 1.0 / MILES_TO_M

# Barrier codes (0 = passable)
SURFACE_OFFTRAIL = 0
SURFACE_TRAIL = 1
SURFACE_PARK_LINK = 2  # calm footways, parking aisles, low-speed (<= 20 mph) park roads
SURFACE_ROAD = 3       # city / suburban streets and higher-speed roads

BARRIER_NONE = 0
BARRIER_WATER_BODY = 1
BARRIER_WATERWAY = 2
BARRIER_FREEWAY = 3
BARRIER_MAJOR_ROAD = 4
BARRIER_CLIFF_WALL = 5
BARRIER_PRIVATE = 6
BARRIER_STREAM = 7  # stream/wash: road culverts & trail wash-crossings carve it; river/canal stay hard

# Activity presets: (default_max_grade_pct, default_allow_offtrail, climb_weight, allow_steps)
ACTIVITY_PRESETS: dict[str, dict[str, Any]] = {
    "hiking": {
        "label": "Hiking",
        "max_grade_pct": 35.0,
        "allow_offtrail": True,
        "climb_penalty": 8.0,
        "allow_steps": True,
    },
    "bike": {
        "label": "Bike / MTB",
        "max_grade_pct": 20.0,
        "allow_offtrail": False,
        "climb_penalty": 10.5,
        "allow_steps": False,
    },
    "horse": {
        "label": "Horseback",
        "max_grade_pct": 20.0,
        "allow_offtrail": True,
        "climb_penalty": 9.5,
        "allow_steps": False,
    },
    "ohv": {
        "label": "4WD / OHV",
        "max_grade_pct": 22.0,
        "allow_offtrail": False,
        "climb_penalty": 5.0,
        "allow_steps": False,
    },
    "ski": {
        "label": "Ski / Snow",
        "max_grade_pct": 28.0,
        "allow_offtrail": True,
        "climb_penalty": 9.0,
        "allow_steps": False,
    },
}


@dataclass
class ConnectorRules:
    activity: str = "hiking"
    max_distance_miles: float = 12.5
    max_grade_pct: float | None = None
    max_elevation_gain_m: float | None = None
    max_altitude_m: float | None = None
    allow_offtrail: bool | None = None
    water_crossing: str = "bridges_only"  # "bridges_only" | "allow_fords"
    avoid_highways: bool = True
    include_unnamed_trails: bool = True

    def normalized(self) -> "ConnectorRules":
        act = str(self.activity or "hiking").strip().lower()
        if act not in ACTIVITY_PRESETS:
            act = "hiking"
        preset = ACTIVITY_PRESETS[act]
        dist = max(0.25, min(50.0, float(self.max_distance_miles or 12.5)))

        if self.max_grade_pct is None or float(self.max_grade_pct) <= 0:
            grade = float(preset["max_grade_pct"])
        else:
            grade = max(4.0, min(65.0, float(self.max_grade_pct)))

        gain = None
        if self.max_elevation_gain_m is not None and str(self.max_elevation_gain_m) != "":
            val = float(self.max_elevation_gain_m)
            if math.isfinite(val) and val > 0:
                gain = max(10.0, min(20000.0, val))

        alt = None
        if self.max_altitude_m is not None and str(self.max_altitude_m) != "":
            val = float(self.max_altitude_m)
            if math.isfinite(val) and val > -500.0:
                alt = max(-400.0, min(9000.0, val))

        if act == "ohv":
            # 4WD/OHV must stay on motor-legal roads/tracks unless explicitly forced.
            offtrail = bool(self.allow_offtrail) if self.allow_offtrail is not None else False
        else:
            offtrail = (
                bool(self.allow_offtrail)
                if self.allow_offtrail is not None
                else bool(preset["allow_offtrail"])
            )

        wc = str(self.water_crossing or "bridges_only").strip().lower()
        if wc not in ("bridges_only", "allow_fords"):
            wc = "bridges_only"

        return ConnectorRules(
            activity=act,
            max_distance_miles=round(dist, 2),
            max_grade_pct=round(grade, 1),
            max_elevation_gain_m=round(gain, 1) if gain is not None else None,
            max_altitude_m=round(alt, 1) if alt is not None else None,
            allow_offtrail=offtrail,
            water_crossing=wc,
            avoid_highways=bool(self.avoid_highways),
            include_unnamed_trails=bool(self.include_unnamed_trails),
        )

    @classmethod
    def from_dict(
        cls, raw: dict[str, Any] | None, settings: AppSettings | None = None
    ) -> "ConnectorRules":
        s = settings or load_settings()
        data = raw or {}
        act = str(data.get("activity") or s.connector_default_activity or "hiking").lower()
        if act not in ACTIVITY_PRESETS:
            act = "hiking"
        preset = ACTIVITY_PRESETS[act]
        raw_off = data.get("allow_offtrail")
        if raw_off is None:
            raw_off = False if act in ("ohv", "bike") and not preset["allow_offtrail"] else bool(s.connector_allow_offtrail)
        return cls(
            activity=act,
            max_distance_miles=float(
                data.get("max_distance_miles") or s.max_connector_distance_miles or 12.5
            ),
            max_grade_pct=(
                float(data["max_grade_pct"])
                if data.get("max_grade_pct") not in (None, "")
                else float(preset["max_grade_pct"])
            ),
            max_elevation_gain_m=(
                float(data["max_elevation_gain_m"])
                if data.get("max_elevation_gain_m") not in (None, "")
                else None
            ),
            max_altitude_m=(
                float(data["max_altitude_m"])
                if data.get("max_altitude_m") not in (None, "")
                else None
            ),
            allow_offtrail=bool(raw_off),
            water_crossing=str(
                data.get("water_crossing") or s.connector_water_crossing or "bridges_only"
            ),
            avoid_highways=(
                bool(data["avoid_highways"])
                if "avoid_highways" in data and data["avoid_highways"] is not None
                else bool(s.connector_avoid_highways)
            ),
            include_unnamed_trails=(
                bool(data["include_unnamed_trails"])
                if "include_unnamed_trails" in data and data["include_unnamed_trails"] is not None
                else True
            ),
        ).normalized()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self.normalized())


# Labeled cost-profile variants (issue #3 slice): same corridor/grid/fetch,
# different weights on the existing distance/slope/surface/climb cost terms.
# Balanced is the historical single-route behavior and the default selection.
CONNECTOR_PROFILES: dict[str, dict[str, Any]] = {
    "balanced": {"label": "Balanced", "climb_scale": 1.0, "surface_compress": 0.0,
                 "offnetwork_mult": 1.0, "network_mult": 1.0, "trail_mult": 1.0,
                 "paved_mult": 1.0, "tobler_pow": 1.0,
                 "descent_scale": 0.0, "min_h_mult": 0.135},
    "shortest": {"label": "Shortest", "climb_scale": 0.08, "surface_compress": 0.85,
                 "offnetwork_mult": 1.0, "network_mult": 1.0, "trail_mult": 1.0,
                 "paved_mult": 1.0, "tobler_pow": 0.2,
                 "descent_scale": 0.0, "min_h_mult": 0.5},
    "least_climb": {"label": "Least climb", "climb_scale": 6.0, "surface_compress": 0.3,
                    "offnetwork_mult": 1.0, "network_mult": 1.0, "trail_mult": 1.0,
                    "paved_mult": 1.0, "tobler_pow": 0.7,
                    "descent_scale": 0.25, "min_h_mult": 0.12},
    "most_mapped": {"label": "Most mapped", "climb_scale": 0.6, "surface_compress": 0.0,
                    "offnetwork_mult": 10.0, "network_mult": 0.7, "trail_mult": 1.0,
                    "paved_mult": 1.0, "tobler_pow": 1.0,
                    "descent_scale": 0.0, "min_h_mult": 0.09},
    "least_paved": {"label": "Prefer trails", "climb_scale": 0.55, "surface_compress": 0.0,
                    "offnetwork_mult": 4.5, "network_mult": 1.0, "trail_mult": 0.72,
                    "park_link_mult": 0.65, "paved_mult": 2.4, "tobler_pow": 0.80,
                    "descent_scale": 0.0, "min_h_mult": 0.095},
    "unnamed_trails": {"label": "Unnamed trails", "climb_scale": 0.55, "surface_compress": 0.0,
                       "offnetwork_mult": 4.5, "network_mult": 1.0, "trail_mult": 0.68,
                       "park_link_mult": 0.72, "paved_mult": 2.4, "tobler_pow": 0.80,
                       "descent_scale": 0.0, "min_h_mult": 0.095},
}
PROFILE_ORDER = ("balanced", "shortest", "least_climb", "most_mapped", "least_paved")


@dataclass
class ConnectorResult:
    status: str  # "ok" | "exceeds_cap" | "blocked"
    coordinates: list[list[float]] = field(default_factory=list)  # [[lon, lat, ele], ...]
    distance_km: float = 0.0
    elevation_gain_m: float = 0.0
    elevation_loss_m: float = 0.0
    max_grade_pct: float = 0.0
    on_network_pct: float = 0.0
    summary: str = ""
    warnings: list[str] = field(default_factory=list)
    used_trails: list[dict[str, Any]] = field(default_factory=list)
    # Actual padded search-corridor bounds/grid the A* searched, or None
    # when no search ran (direct junction / over distance cap).
    search_corridor: dict[str, Any] | None = None
    profile: str = "balanced"
    profile_label: str = "Balanced"
    # When this profile converged to a near-identical route as an earlier
    # profile, status="deduped" and this names the profile it matched.
    deduped_into: str = ""

    def to_geojson(self) -> dict[str, Any] | None:
        if len(self.coordinates) < 2:
            return None
        return {"type": "LineString", "coordinates": self.coordinates}


# ---------------------------------------------------------------------------
# Pure-Python PNG Decoder / Encoder for AWS Terrarium DEM Tiles
# ---------------------------------------------------------------------------
_PNG_SIG = b"\x89PNG\r\n\x1a\n"


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def decode_terrarium_png(data: bytes) -> tuple[int, int, array]:
    """Decode an 8-bit non-interlaced PNG Terrarium DEM tile into meters.

    Terrarium encoding: ``elevation_m = (R * 256 + G + B / 256) - 32768``.
    Supports RGB (2), RGBA (6), Indexed Palette (3), and Grayscale (0) with
    all five standard PNG scanline filters (0..4).
    """
    if len(data) < 33 or data[:8] != _PNG_SIG:
        raise ValueError("Invalid PNG signature")

    pos = 8
    width = height = bit_depth = color_type = interlace = 0
    saw_ihdr = False
    palette: bytes = b""
    idat_parts: list[bytes] = []

    while pos + 8 <= len(data):
        length, ctype = struct.unpack(">I4s", data[pos : pos + 8])
        pos += 8
        if pos + length + 4 > len(data):
            raise ValueError("Truncated PNG chunk")
        chunk = data[pos : pos + length]
        pos += length + 4  # skip CRC

        if ctype == b"IHDR":
            if length < 13:
                raise ValueError("Invalid IHDR length")
            width, height, bit_depth, color_type, comp, filt, interlace = struct.unpack(
                ">IIBBBBB", chunk[:13]
            )
            if width <= 0 or height <= 0 or width > 2048 or height > 2048:
                raise ValueError(f"Unsupported PNG dimensions {width}x{height}")
            if bit_depth != 8 or comp != 0 or filt != 0 or interlace != 0:
                raise ValueError(
                    f"Unsupported PNG format (depth={bit_depth}, interlace={interlace})"
                )
            if color_type not in (0, 2, 3, 6):
                raise ValueError(f"Unsupported PNG color_type={color_type}")
            saw_ihdr = True
        elif ctype == b"PLTE":
            palette = chunk
        elif ctype == b"IDAT":
            idat_parts.append(chunk)
        elif ctype == b"IEND":
            break

    if not saw_ihdr or not idat_parts:
        raise ValueError("Incomplete PNG stream")

    bpp = {0: 1, 2: 3, 3: 1, 6: 4}[color_type]
    stride = width * bpp
    raw = zlib.decompress(b"".join(idat_parts))
    expected = height * (1 + stride)
    if len(raw) < expected:
        raise ValueError("Decompressed PNG payload shorter than expected")

    elevations = array("f", [0.0]) * (width * height)
    prev = bytearray(stride)
    cur = bytearray(stride)
    src_idx = 0
    out_idx = 0

    for _y in range(height):
        ftype = raw[src_idx]
        src_idx += 1
        line = raw[src_idx : src_idx + stride]
        src_idx += stride

        if ftype == 0:
            cur[:] = line
        elif ftype == 1:  # Sub
            for i in range(stride):
                a = cur[i - bpp] if i >= bpp else 0
                cur[i] = (line[i] + a) & 0xFF
        elif ftype == 2:  # Up
            for i in range(stride):
                cur[i] = (line[i] + prev[i]) & 0xFF
        elif ftype == 3:  # Average
            for i in range(stride):
                a = cur[i - bpp] if i >= bpp else 0
                cur[i] = (line[i] + ((a + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:  # Paeth
            for i in range(stride):
                if i >= bpp:
                    p = _paeth(cur[i - bpp], prev[i], prev[i - bpp])
                else:
                    p = prev[i]
                cur[i] = (line[i] + p) & 0xFF
        else:
            raise ValueError(f"Unknown PNG scanline filter {ftype}")

        if color_type == 2:
            for p in range(0, stride, 3):
                elevations[out_idx] = (
                    cur[p] * 256.0 + cur[p + 1] + cur[p + 2] * (1.0 / 256.0) - 32768.0
                )
                out_idx += 1
        elif color_type == 6:
            for p in range(0, stride, 4):
                elevations[out_idx] = (
                    cur[p] * 256.0 + cur[p + 1] + cur[p + 2] * (1.0 / 256.0) - 32768.0
                )
                out_idx += 1
        elif color_type == 3:
            plen = len(palette)
            for p in range(stride):
                base = cur[p] * 3
                if base + 2 < plen:
                    r, g, b = palette[base], palette[base + 1], palette[base + 2]
                else:
                    r = g = b = 0
                elevations[out_idx] = r * 256.0 + g + b * (1.0 / 256.0) - 32768.0
                out_idx += 1
        else:  # Grayscale fallback
            for p in range(stride):
                v = cur[p]
                elevations[out_idx] = v * 256.0 + v + v * (1.0 / 256.0) - 32768.0
                out_idx += 1

        prev, cur = cur, prev

    return width, height, elevations


def encode_terrarium_png(
    width: int, height: int, elevations: Iterable[float], filter_type: int = 0
) -> bytes:
    """Encode elevations (meters) into an 8-bit RGB Terrarium PNG (stdlib only)."""
    if filter_type not in (0, 1, 2, 3, 4):
        raise ValueError("filter_type must be 0..4")
    vals = list(elevations)
    if len(vals) != width * height:
        raise ValueError("elevations length must equal width * height")

    bpp = 3
    stride = width * bpp
    prev = bytearray(stride)
    raw_out = bytearray()

    idx = 0
    for _y in range(height):
        row = bytearray(stride)
        for x in range(width):
            shifted = max(0.0, min(65535.996, float(vals[idx]) + 32768.0))
            idx += 1
            whole = int(shifted)
            r = (whole >> 8) & 0xFF
            g = whole & 0xFF
            b = int(round((shifted - whole) * 256.0)) & 0xFF
            base = x * 3
            row[base] = r
            row[base + 1] = g
            row[base + 2] = b

        raw_out.append(filter_type)
        if filter_type == 0:
            raw_out.extend(row)
        elif filter_type == 1:
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                raw_out.append((row[i] - a) & 0xFF)
        elif filter_type == 2:
            for i in range(stride):
                raw_out.append((row[i] - prev[i]) & 0xFF)
        elif filter_type == 3:
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                raw_out.append((row[i] - ((a + prev[i]) >> 1)) & 0xFF)
        elif filter_type == 4:
            for i in range(stride):
                p = _paeth(row[i - bpp], prev[i], prev[i - bpp]) if i >= bpp else prev[i]
                raw_out.append((row[i] - p) & 0xFF)
        prev = row

    def _chunk(ctype: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
        return struct.pack(">I4s", len(payload), ctype) + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw_out), level=6)
    return _PNG_SIG + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


# ---------------------------------------------------------------------------
# Slippy-Tile DEM Mosaic & Bilinear Sampler
# ---------------------------------------------------------------------------
def latlon_to_tile_float(lat: float, lon: float, z: int) -> tuple[float, float]:
    lat_c = max(-85.05112878, min(85.05112878, float(lat)))
    lon_w = ((float(lon) + 180.0) % 360.0) - 180.0
    n = float(1 << z)
    tx = (lon_w + 180.0) / 360.0 * n
    lat_rad = math.radians(lat_c)
    ty = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) * 0.5 * n
    return tx, ty


class TerrariumMosaic:
    """Stitched slippy-tile DEM lookup with bilinear pixel interpolation."""

    def __init__(self, z: int, tiles: dict[tuple[int, int], tuple[int, int, array]]) -> None:
        self.z = z
        self.tiles = tiles
        self.n = 1 << z

    def sample(self, lat: float, lon: float) -> float | None:
        tx, ty = latlon_to_tile_float(lat, lon, self.z)
        # Pixel coordinates across the global 256*2^z pixel space (pixel centers at +0.5)
        gx = tx * 256.0 - 0.5
        gy = ty * 256.0 - 0.5
        x0 = math.floor(gx)
        y0 = math.floor(gy)
        fx = gx - x0
        fy = gy - y0

        v00 = self._pixel(x0, y0)
        v10 = self._pixel(x0 + 1, y0)
        v01 = self._pixel(x0, y0 + 1)
        v11 = self._pixel(x0 + 1, y0 + 1)
        if v00 is None or v10 is None or v01 is None or v11 is None:
            for v in (v00, v10, v01, v11):
                if v is not None:
                    return v
            return None
        top = v00 + (v10 - v00) * fx
        bot = v01 + (v11 - v01) * fx
        return top + (bot - top) * fy

    def _pixel(self, gx: int, gy: int) -> float | None:
        max_px = self.n * 256
        gx_w = gx % max_px
        gy_c = max(0, min(max_px - 1, gy))
        tx = gx_w >> 8
        ty = gy_c >> 8
        tile = self.tiles.get((tx, ty))
        if tile is None:
            return None
        w, h, arr = tile
        px = min(w - 1, gx_w & 255)
        py = min(h - 1, gy_c & 255)
        return float(arr[py * w + px])


# ---------------------------------------------------------------------------
# Local Planar Grid & Leak-Proof Vector Rasterizer
# ---------------------------------------------------------------------------
class _CorridorGrid:
    def __init__(
        self,
        south: float,
        north: float,
        west: float,
        east: float,
        cell_m: float,
    ) -> None:
        self.south = south
        self.north = north
        self.west = west
        self.east = east
        self.mid_lat = 0.5 * (south + north)
        self.m_per_deg_lat = 111132.92
        self.m_per_deg_lon = max(1000.0, 111319.49 * math.cos(math.radians(self.mid_lat)))
        span_y = max(cell_m * 4, (north - south) * self.m_per_deg_lat)
        span_x = max(cell_m * 4, (east - west) * self.m_per_deg_lon)
        self.rows = max(8, int(math.ceil(span_y / cell_m)) + 1)
        self.cols = max(8, int(math.ceil(span_x / cell_m)) + 1)
        self.dlat = (north - south) / max(1, self.rows - 1)
        self.dlon = (east - west) / max(1, self.cols - 1)
        self.dy_m = self.dlat * self.m_per_deg_lat
        self.dx_m = self.dlon * self.m_per_deg_lon
        self.diag_m = math.hypot(self.dx_m, self.dy_m)
        self.cell_m = 0.5 * (self.dx_m + self.dy_m)

        size = self.rows * self.cols
        self.ele = array("f", [0.0]) * size
        self.cost_mult = array("f", [1.0]) * size
        self.barrier = bytearray(size)
        self.is_network = bytearray(size)
        self.is_unnamed_trail = bytearray(size)
        self.has_unnamed_trails: bool = False
        self.surface_kind = bytearray(size)
        self.trail_ref = array("i", [-1]) * size
        self.trail_catalog: list[dict[str, Any]] = []
        self._trail_by_key: dict[tuple[str, Any], int] = {}
        self._trail_by_norm: dict[str, int] = {}

    def latlon_to_rc(self, lat: float, lon: float) -> tuple[int, int]:
        r = int(round((lat - self.south) / self.dlat)) if self.dlat > 0 else 0
        c = int(round((lon - self.west) / self.dlon)) if self.dlon > 0 else 0
        return (
            max(0, min(self.rows - 1, r)),
            max(0, min(self.cols - 1, c)),
        )

    def latlon_to_rc_unclamped(self, lat: float, lon: float) -> tuple[int, int]:
        r = int(round((lat - self.south) / self.dlat)) if self.dlat > 0 else 0
        c = int(round((lon - self.west) / self.dlon)) if self.dlon > 0 else 0
        return r, c

    def rc_to_latlon(self, r: int, c: int) -> tuple[float, float]:
        return self.south + r * self.dlat, self.west + c * self.dlon

    def in_bounds(self, r: int, c: int) -> bool:
        return 0 <= r < self.rows and 0 <= c < self.cols


def _iter_supercover_cells(
    r0: int, c0: int, r1: int, c1: int, rows: int, cols: int, four_connected: bool
) -> list[int]:
    """Rasterize a grid segment into flat cell indices.

    When ``four_connected=True``, diagonal steps emit both orthogonal bridge
    cells so an 8-directional A* move can NEVER leak diagonally across a
    river, cliff, or freeway barrier!
    """
    out: list[int] = []
    dr = abs(r1 - r0)
    dc = abs(c1 - c0)
    sr = 1 if r0 < r1 else -1
    sc = 1 if c0 < c1 else -1
    err = dc - dr
    r, c = r0, c0

    max_steps = (dr + dc) + 2
    for _ in range(max_steps):
        if 0 <= r < rows and 0 <= c < cols:
            out.append(r * cols + c)
        if r == r1 and c == c1:
            break
        e2 = 2 * err
        step_c = e2 > -dr
        step_r = e2 < dc
        if four_connected and step_c and step_r:
            nr = r + sr
            nc = c + sc
            if 0 <= nr < rows and 0 <= c < cols:
                out.append(nr * cols + c)
            if 0 <= r < rows and 0 <= nc < cols:
                out.append(r * cols + nc)
        if step_c:
            err -= dr
            c += sc
        if step_r:
            err += dc
            r += sr
    return out


def _fill_polygon(
    grid: _CorridorGrid, pts: list[tuple[float, float]], apply_idx: Callable[[int], None]
) -> None:
    """Scanline polygon fill over grid rows."""
    if len(pts) < 3:
        return
    rc_pts = [( (lat - grid.south) / grid.dlat, (lon - grid.west) / grid.dlon ) for lat, lon in pts]
    min_r = max(0, int(math.floor(min(p[0] for p in rc_pts))))
    max_r = min(grid.rows - 1, int(math.ceil(max(p[0] for p in rc_pts))))
    n = len(rc_pts)

    for r in range(min_r, max_r + 1):
        ry = float(r) + 1e-6  # offset avoids exact vertex double-counting
        xs: list[float] = []
        for i in range(n):
            r1, c1 = rc_pts[i]
            r2, c2 = rc_pts[(i + 1) % n]
            if (r1 <= ry < r2) or (r2 <= ry < r1):
                t = (ry - r1) / (r2 - r1)
                xs.append(c1 + t * (c2 - c1))
        if len(xs) < 2:
            continue
        xs.sort()
        for k in range(0, len(xs) - 1, 2):
            c_lo = max(0, int(math.ceil(xs[k])))
            c_hi = min(grid.cols - 1, int(math.floor(xs[k + 1])))
            base = r * grid.cols
            for c in range(c_lo, c_hi + 1):
                apply_idx(base + c)


def _way_legal_and_cost(tags: dict[str, Any], rules: ConnectorRules) -> tuple[bool, float]:
    """Return (is_usable_corridor, cost_multiplier) for an OSM highway way."""
    hw = str(tags.get("highway") or "").strip().lower()
    if not hw or hw in ("motorway", "trunk", "motorway_link", "trunk_link", "proposed", "construction"):
        return False, 1.0

    access = str(tags.get("access") or "").strip().lower()
    act = rules.activity
    act_tag_map = {
        "hiking": ("foot",),
        "bike": ("bicycle", "mtb"),
        "horse": ("horse",),
        "ohv": ("motor_vehicle", "vehicle", "4wd_only", "atv"),
        "ski": ("ski", "foot"),
    }
    specific_vals = [
        str(tags.get(k) or "").strip().lower()
        for k in act_tag_map.get(act, ("foot",))
        if tags.get(k)
    ]
    explicit_allow = any(v in ("yes", "designated", "permissive", "official", "recommended") for v in specific_vals)
    explicit_deny = any(v in ("no", "private", "discouraged") for v in specific_vals)
    if explicit_deny:
        return False, 1.0
    if access in ("private", "no") and not explicit_allow:
        return False, 1.0

    if act == "ohv":
        # 4WD/OHV cannot legally drive footpaths, bridleways, cycleways, or steps.
        if hw in ("path", "footway", "bridleway", "cycleway", "steps", "pedestrian", "corridor"):
            if not explicit_allow:
                return False, 1.0
        if hw in ("track", "unclassified", "service"):
            return True, 0.18
        if hw in ("residential", "tertiary", "tertiary_link"):
            return True, 0.28
        if hw in ("primary", "secondary", "primary_link", "secondary_link"):
            return (not rules.avoid_highways), 0.75
        return explicit_allow, 0.25

    if hw == "steps":
        if act in ("horse", "ski"):
            return False, 1.0
        if act == "bike":
            return True, 1.8  # hike-a-bike allowed only when needed
        return True, 0.24

    if hw in ("path", "track", "bridleway"):
        if not rules.include_unnamed_trails and _is_unnamed_dirt_trail_way(tags):
            return False, 1.0
        return True, 0.14

    if hw in ("footway", "cycleway", "pedestrian"):
        if act == "bike" and hw == "footway" and not explicit_allow:
            return True, 0.55
        return True, 0.20

    if hw in ("unclassified", "residential", "living_street", "tertiary", "tertiary_link"):
        return True, 0.26

    if hw == "service":
        return True, 0.36

    if hw in ("primary", "secondary", "primary_link", "secondary_link"):
        if rules.avoid_highways:
            return False, 1.0
        return True, 0.95

    return False, 1.0


_PAVED_SURFACES = frozenset(
    {"paved", "asphalt", "concrete", "concrete:plates", "concrete:lanes", "paving_stones", "cobblestone", "sett"}
)
_UNPAVED_SURFACES = frozenset(
    {"unpaved", "dirt", "earth", "gravel", "fine_gravel", "compacted", "ground", "sand", "rock", "mud", "grass", "woodchips", "pebblestone"}
)


def _way_is_dirt_trail(tags: dict[str, Any]) -> bool:
    """True when an OSM way represents a dirt/unpaved trail rather than a paved street or sidewalk."""
    hw = str(tags.get("highway") or "").strip().lower()
    surf = str(tags.get("surface") or "").strip().lower()
    if surf in _PAVED_SURFACES:
        return False
    if hw in ("path", "track", "bridleway"):
        return True
    if hw in ("footway", "cycleway", "steps") and surf in _UNPAVED_SURFACES:
        return True
    return False


def _is_unnamed_dirt_trail_way(tags: dict[str, Any]) -> bool:
    """True when an OSM way is an unnamed unpaved path/track/bridleway (no name/ref)."""
    hw = str(tags.get("highway") or "").strip().lower()
    if hw not in ("path", "track", "bridleway"):
        return False
    has_name = bool(
        str(tags.get("name") or "").strip()
        or str(tags.get("ref") or "").strip()
        or str(tags.get("official_name") or "").strip()
        or str(tags.get("alt_name") or "").strip()
    )
    return not has_name and _way_is_dirt_trail(tags)


def _parse_maxspeed_mph(raw: Any) -> float | None:
    s = str(raw or "").strip().lower()
    if not s:
        return None
    if s in ("walk", "walking", "living_street"):
        return 5.0
    digits = []
    dot_seen = False
    for ch in s:
        if ch.isdigit():
            digits.append(ch)
        elif ch == "." and not dot_seen and digits:
            dot_seen = True
            digits.append(ch)
        elif digits:
            break
    if not digits:
        return None
    try:
        val = float("".join(digits))
    except ValueError:
        return None
    if "mph" in s:
        return val
    # OSM default unit (and explicit km/h / kph) is km/h worldwide.
    return val * 0.621371


def _way_surface_kind(tags: dict[str, Any]) -> int:
    """Classify an OSM way into dirt trail, calm park/pedestrian link, or city street/sidewalk."""
    if _way_is_dirt_trail(tags):
        return SURFACE_TRAIL
    hw = str(tags.get("highway") or "").strip().lower()
    svc = str(tags.get("service") or "").strip().lower()
    if hw in ("living_street", "pedestrian"):
        return SURFACE_PARK_LINK
    if hw == "service" and svc == "parking_aisle":
        return SURFACE_PARK_LINK
    mph = _parse_maxspeed_mph(tags.get("maxspeed"))
    if hw in ("residential", "unclassified", "service") and mph is not None and mph <= 20.0:
        return SURFACE_PARK_LINK
    return SURFACE_ROAD


def _is_grade_separated(tags: dict[str, Any]) -> bool:
    br = str(tags.get("bridge") or "").strip().lower()
    tu = str(tags.get("tunnel") or "").strip().lower()
    if br and br not in ("no", "false", "0"):
        return True
    if tu and tu not in ("no", "false", "0"):
        return True
    return False


def _norm_trail_name(name: str) -> str:
    return " ".join(str(name or "").strip().lower().split())


_OSM_TRAIL_HIGHWAYS = frozenset({"path", "track", "bridleway", "footway", "cycleway", "steps"})
_IGNORED_TRAIL_NAMES = frozenset(
    {"sidewalk", "crosswalk", "walkway", "driveway", "alley", "parking", "unnamed", "unnamed trail"}
)


def _extract_osm_trail_name(tags: dict[str, Any]) -> str:
    hw = str(tags.get("highway") or "").strip().lower()
    raw_name = str(tags.get("name") or "").strip()
    if hw in _OSM_TRAIL_HIGHWAYS:
        if raw_name and _norm_trail_name(raw_name) not in _IGNORED_TRAIL_NAMES:
            return raw_name
        ref = str(tags.get("ref") or "").strip()
        if ref and hw in ("path", "track", "bridleway"):
            return ref if "trail" in ref.lower() else f"Trail {ref}"
        return ""
    if hw in ("unclassified", "service") and raw_name and "trail" in raw_name.lower():
        if _norm_trail_name(raw_name) not in _IGNORED_TRAIL_NAMES:
            return raw_name
    return ""


def _register_named_trail(
    grid: _CorridorGrid,
    *,
    name: str,
    kind: str,
    points: list[tuple[float, float]],
    trail_id: int | None = None,
    cache_key: str | None = None,
) -> int:
    clean_name = str(name or "").strip()
    norm = _norm_trail_name(clean_name)
    if not clean_name or norm in _IGNORED_TRAIL_NAMES:
        return -1

    # Prefer linking OSM ways onto a matching library or explore trail of the same name.
    if kind == "osm" and norm in grid._trail_by_norm:
        existing_idx = grid._trail_by_norm[norm]
        existing = grid.trail_catalog[existing_idx]
        if existing["kind"] in ("library", "explore"):
            return existing_idx

    key_val: Any = trail_id if kind == "library" else (cache_key if kind == "explore" else norm)
    key = (kind, key_val)
    if key in grid._trail_by_key:
        idx = grid._trail_by_key[key]
        if kind == "osm" and len(points) >= 2:
            grid.trail_catalog[idx]["segments"].append(points)
        return idx

    idx = len(grid.trail_catalog)
    entry: dict[str, Any] = {
        "name": clean_name,
        "norm_name": norm,
        "kind": kind,
        "trail_id": int(trail_id) if trail_id is not None else None,
        "cache_key": str(cache_key) if cache_key else None,
        "segments": [points] if len(points) >= 2 else [],
    }
    grid.trail_catalog.append(entry)
    grid._trail_by_key[key] = idx
    # Higher-priority kinds (library > explore > osm) win norm-name lookup.
    prev_idx = grid._trail_by_norm.get(norm)
    prio = {"library": 3, "explore": 2, "osm": 1}
    if prev_idx is None or prio.get(kind, 0) >= prio.get(grid.trail_catalog[prev_idx]["kind"], 0):
        grid._trail_by_norm[norm] = idx
    return idx


def _mark_trail_ref(grid: _CorridorGrid, idx: int, trail_idx: int) -> None:
    if trail_idx < 0:
        return
    cur = grid.trail_ref[idx]
    if cur < 0:
        grid.trail_ref[idx] = trail_idx
        return
    # Higher priority (library > explore > osm) overwrites lower priority.
    prio = {"library": 3, "explore": 2, "osm": 1}
    if prio.get(grid.trail_catalog[trail_idx]["kind"], 0) >= prio.get(
        grid.trail_catalog[cur]["kind"], 0
    ):
        grid.trail_ref[idx] = trail_idx


def _stitch_trail_segments(segments: list[list[tuple[float, float]]]) -> list[list[float]]:
    """Order OSM way segments end-to-end into one continuous [[lon, lat], ...] line."""
    valid = [list(seg) for seg in segments if len(seg) >= 2]
    if not valid:
        return []
    chain = valid.pop(0)
    while valid:
        best_i = -1
        best_d = 1e9
        best_mode = "end_fwd"
        h_lat, h_lon = chain[0]
        t_lat, t_lon = chain[-1]
        for i, seg in enumerate(valid):
            d_tf = haversine_m(t_lat, t_lon, seg[0][0], seg[0][1])
            if d_tf < best_d:
                best_d, best_i, best_mode = d_tf, i, "end_fwd"
            d_tr = haversine_m(t_lat, t_lon, seg[-1][0], seg[-1][1])
            if d_tr < best_d:
                best_d, best_i, best_mode = d_tr, i, "end_rev"
            d_hf = haversine_m(h_lat, h_lon, seg[-1][0], seg[-1][1])
            if d_hf < best_d:
                best_d, best_i, best_mode = d_hf, i, "start_fwd"
            d_hr = haversine_m(h_lat, h_lon, seg[0][0], seg[0][1])
            if d_hr < best_d:
                best_d, best_i, best_mode = d_hr, i, "start_rev"
        seg = valid.pop(best_i)
        if best_d > 350.0:
            # Too far to merge — keep longer piece so we don't draw straight jump lines.
            if len(seg) > len(chain):
                chain = seg
            continue
        if best_mode == "end_fwd":
            chain.extend(seg[1:] if best_d < 5.0 else seg)
        elif best_mode == "end_rev":
            rev = list(reversed(seg))
            chain.extend(rev[1:] if best_d < 5.0 else rev)
        elif best_mode == "start_fwd":
            chain = (seg[:-1] if best_d < 5.0 else seg) + chain
        else:
            rev = list(reversed(seg))
            chain = (rev[:-1] if best_d < 5.0 else rev) + chain

    # Cap stored OSM coordinates to <= 240 vertices so JSON stays compact.
    if len(chain) > 240:
        step = max(1, len(chain) // 240)
        sampled = chain[::step]
        if sampled[-1] != chain[-1]:
            sampled.append(chain[-1])
        chain = sampled
    return [[round(lon, 6), round(lat, 6)] for lat, lon in chain]


def _point_to_seg_m(
    lat: float, lon: float, a: tuple[float, float], b: tuple[float, float]
) -> float:
    cos_lat = math.cos(math.radians(lat))
    ax = (a[1] - lon) * 111319.49 * cos_lat
    ay = (a[0] - lat) * 111132.92
    bx = (b[1] - lon) * 111319.49 * cos_lat
    by = (b[0] - lat) * 111132.92
    dx = bx - ax
    dy = by - ay
    l2 = dx * dx + dy * dy
    t = 0.0 if l2 < 1e-9 else max(0.0, min(1.0, -(ax * dx + ay * dy) / l2))
    return math.hypot(ax + t * dx, ay + t * dy)


def _point_to_trail_segments_m(
    lat: float, lon: float, segments: list[list[tuple[float, float]]], max_check_m: float = 25.0
) -> float:
    best = 1e9
    deg_pad = max_check_m / 90000.0 + 0.0004
    for seg in segments:
        if len(seg) < 2:
            continue
        for i in range(1, len(seg)):
            a = seg[i - 1]
            b = seg[i]
            if (
                lat < min(a[0], b[0]) - deg_pad
                or lat > max(a[0], b[0]) + deg_pad
                or lon < min(a[1], b[1]) - deg_pad
                or lon > max(a[1], b[1]) + deg_pad
            ):
                continue
            d = _point_to_seg_m(lat, lon, a, b)
            if d < best:
                best = d
                if best <= 3.0:
                    return best
    return best


def _extract_used_trails(
    grid: _CorridorGrid, pts: list[tuple[float, float, float, bool]], total_dist_m: float
) -> list[dict[str, Any]]:
    """Identify named trails that the routed connector genuinely follows.

    Resamples the smoothed path every ~20 m and checks exact perpendicular
    distance (<= 22 m) against each candidate trail's real polyline so a
    street crossing a trail or passing near a trailhead never gets falsely
    credited as using that trail.
    """
    if not grid.trail_catalog or len(pts) < 2:
        return []

    # 1. Uniformly resample smoothed connector every ~20 m.
    step_m = 20.0
    samples: list[tuple[float, float, float]] = []  # (lat, lon, seg_d_from_prev)
    samples.append((pts[0][0], pts[0][1], 0.0))
    for i in range(1, len(pts)):
        plat, plon = pts[i - 1][0], pts[i - 1][1]
        lat, lon = pts[i][0], pts[i][1]
        seg_d = haversine_m(plat, plon, lat, lon)
        if seg_d <= 0.1:
            continue
        n = max(1, int(math.ceil(seg_d / step_m)))
        sub_d = seg_d / n
        for k in range(1, n + 1):
            t = k / n
            samples.append((plat + t * (lat - plat), plon + t * (lon - plon), sub_d))

    if len(samples) < 2:
        return []

    # 2. Fast grid pre-filter: collect candidate trail_ref IDs near the path.
    candidate_ids: set[int] = set()
    for lat, lon, _ in samples:
        r, c = grid.latlon_to_rc(lat, lon)
        for dr in (-1, 0, 1):
            nr = r + dr
            if nr < 0 or nr >= grid.rows:
                continue
            base = nr * grid.cols
            for dc in (-1, 0, 1):
                nc = c + dc
                if 0 <= nc < grid.cols:
                    tref = grid.trail_ref[base + nc]
                    if tref >= 0:
                        candidate_ids.add(tref)

    if not candidate_ids:
        return []

    # Precompute padded bounding box for each candidate trail for O(1) rejection.
    prio = {"library": 3, "explore": 2, "osm": 1}
    cand_info: list[tuple[int, dict[str, Any], tuple[float, float, float, float]]] = []
    for tref in candidate_ids:
        cat = grid.trail_catalog[tref]
        segs = cat.get("segments") or []
        all_pts = [p for s in segs for p in s]
        if len(all_pts) < 2:
            continue
        pad = 0.00045  # ~50 m
        bbox = (
            min(p[0] for p in all_pts) - pad,
            max(p[0] for p in all_pts) + pad,
            min(p[1] for p in all_pts) - pad,
            max(p[1] for p in all_pts) + pad,
        )
        cand_info.append((tref, cat, bbox))

    if not cand_info:
        return []

    # 3. Attribute each 20 m connector sample only if truly within <= 22 m of a real trail polyline.
    max_match_m = 22.0
    raw_runs: list[dict[str, Any]] = []
    for i in range(1, len(samples)):
        plat, plon, _ = samples[i - 1]
        lat, lon, sub_d = samples[i]
        mid_lat = 0.5 * (plat + lat)
        mid_lon = 0.5 * (plon + lon)
        best_tref = -1
        best_score = (1e9, 0)
        for tref, cat, (s_lat, n_lat, w_lon, e_lon) in cand_info:
            if mid_lat < s_lat or mid_lat > n_lat or mid_lon < w_lon or mid_lon > e_lon:
                continue
            d = _point_to_trail_segments_m(mid_lat, mid_lon, cat["segments"], max_check_m=max_match_m)
            if d <= max_match_m:
                # Prefer closer polyline; break ties within 4 m by library > explore > osm.
                bucket = round(d / 4.0)
                score = (bucket, -prio.get(cat["kind"], 0), d)
                if best_tref < 0 or score < best_score:
                    best_tref = tref
                    best_score = score

        if raw_runs and raw_runs[-1]["tref"] == best_tref:
            raw_runs[-1]["dist_m"] += sub_d
            raw_runs[-1]["samples"] += 1
            raw_runs[-1]["exit"] = (lat, lon)
        else:
            raw_runs.append(
                {
                    "tref": best_tref,
                    "dist_m": sub_d,
                    "samples": 1,
                    "entry": (plat, plon),
                    "exit": (lat, lon),
                }
            )

    # 4. Merge tiny <= 45 m gaps between consecutive runs of the same trail.
    merged: list[dict[str, Any]] = []
    for run in raw_runs:
        if (
            len(merged) >= 2
            and run["tref"] >= 0
            and merged[-1]["tref"] < 0
            and merged[-1]["dist_m"] <= 45.0
            and merged[-2]["tref"] == run["tref"]
        ):
            gap_d = merged.pop()["dist_m"]
            merged[-1]["dist_m"] += gap_d + run["dist_m"]
            merged[-1]["samples"] += run["samples"]
            merged[-1]["exit"] = run["exit"]
        elif merged and merged[-1]["tref"] == run["tref"]:
            merged[-1]["dist_m"] += run["dist_m"]
            merged[-1]["samples"] += run["samples"]
            merged[-1]["exit"] = run["exit"]
        else:
            merged.append(run)

    # 5. Require genuine trail following (reject perpendicular crossings & trailhead grazes).
    min_run_m = min(150.0, max(50.0, total_dist_m * 0.25))
    min_chord_m = min(100.0, min_run_m * 0.65)
    min_samples = 5 if min_run_m >= 100.0 else 3

    out: list[dict[str, Any]] = []
    seen_norm_idx: dict[str, int] = {}
    for run in merged:
        tref = run["tref"]
        if tref < 0 or run["dist_m"] < min_run_m or run["samples"] < min_samples:
            continue
        chord_m = haversine_m(run["entry"][0], run["entry"][1], run["exit"][0], run["exit"][1])
        if chord_m < min_chord_m:
            continue
        cat = grid.trail_catalog[tref]
        norm = cat["norm_name"]
        # If the connector leaves and later re-enters the same named trail, combine into one entry.
        if norm in seen_norm_idx:
            prev = out[seen_norm_idx[norm]]
            prev["distance_km"] = round(prev["distance_km"] + run["dist_m"] / 1000.0, 3)
            prev["exit_lat"] = round(run["exit"][0], 6)
            prev["exit_lon"] = round(run["exit"][1], 6)
            continue

        all_pts = [p for seg in cat.get("segments") or [] for p in seg]
        if all_pts:
            min_lat = min(p[0] for p in all_pts)
            max_lat = max(p[0] for p in all_pts)
            min_lon = min(p[1] for p in all_pts)
            max_lon = max(p[1] for p in all_pts)
        else:
            min_lat = min(run["entry"][0], run["exit"][0])
            max_lat = max(run["entry"][0], run["exit"][0])
            min_lon = min(run["entry"][1], run["exit"][1])
            max_lon = max(run["entry"][1], run["exit"][1])

        item: dict[str, Any] = {
            "name": cat["name"],
            "kind": cat["kind"],
            "trail_id": cat["trail_id"],
            "cache_key": cat["cache_key"],
            "distance_km": round(run["dist_m"] / 1000.0, 3),
            "entry_lat": round(run["entry"][0], 6),
            "entry_lon": round(run["entry"][1], 6),
            "exit_lat": round(run["exit"][0], 6),
            "exit_lon": round(run["exit"][1], 6),
            "bbox": [round(min_lon, 6), round(min_lat, 6), round(max_lon, 6), round(max_lat, 6)],
        }
        if cat["kind"] == "osm":
            item["coordinates"] = _stitch_trail_segments(cat.get("segments") or [])
        seen_norm_idx[norm] = len(out)
        out.append(item)
    return out


def _rasterize_vectors(
    grid: _CorridorGrid,
    rules: ConnectorRules,
    osm_elements: list[dict[str, Any]] | None,
    cached_polylines: list[Any] | None,
) -> None:
    nodes: dict[int, tuple[float, float]] = {}
    ways: list[tuple[dict[str, Any], list[tuple[float, float]], list[int]]] = []
    point_nodes: list[tuple[dict[str, Any], float, float]] = []

    for el in osm_elements or []:
        etype = el.get("type")
        if etype == "node" and "lat" in el and "lon" in el:
            lat = float(el["lat"])
            lon = float(el["lon"])
            nodes[int(el["id"])] = (lat, lon)
            if el.get("tags"):
                point_nodes.append((el["tags"], lat, lon))

    for el in osm_elements or []:
        if el.get("type") != "way":
            continue
        tags = el.get("tags") or {}
        if not tags:
            continue
        raw_nids = [int(nid) for nid in (el.get("nodes") or []) if int(nid) in nodes]
        pts = [nodes[nid] for nid in raw_nids]
        if len(pts) >= 2:
            ways.append((tags, pts, raw_nids))

    # Pass 1: Area polygons (lakes/reservoirs, private parcels, rough vegetation)
    for tags, pts, _nids in ways:
        is_closed = len(pts) >= 4 and pts[0] == pts[-1]
        if not is_closed:
            continue
        nat = str(tags.get("natural") or "").lower()
        lu = str(tags.get("landuse") or "").lower()
        ww = str(tags.get("waterway") or "").lower()
        acc = str(tags.get("access") or "").lower()
        hw = str(tags.get("highway") or "").lower()

        if nat == "water" or lu in ("reservoir", "basin") or ww == "riverbank":
            _fill_polygon(grid, pts, lambda idx: _set_barrier(grid, idx, BARRIER_WATER_BODY))
        elif not hw and acc in ("private", "no"):
            _fill_polygon(grid, pts, lambda idx: _set_barrier(grid, idx, BARRIER_PRIVATE))
        elif nat in ("scrub", "scree", "wetland"):
            def _roughen(idx: int) -> None:
                if not grid.is_network[idx] and grid.cost_mult[idx] < 1.65:
                    grid.cost_mult[idx] = 1.65
            _fill_polygon(grid, pts, _roughen)

    # Pass 2: Leak-proof 4-connected linear barriers (freeways, railways, rivers, cliffs, walls)
    major_road_node_ids: set[int] = set()
    for tags, pts, nids in ways:
        hw = str(tags.get("highway") or "").lower()
        rw = str(tags.get("railway") or "").lower()
        ww = str(tags.get("waterway") or "").lower()
        nat = str(tags.get("natural") or "").lower()
        bar = str(tags.get("barrier") or "").lower()
        acc = str(tags.get("access") or "").lower()

        bcode = BARRIER_NONE
        if hw in ("motorway", "trunk", "motorway_link", "trunk_link") or rw in (
            "rail",
            "light_rail",
            "subway",
            "narrow_gauge",
        ):
            # Ignore underground subway/rail tunnels so surface walkers can cross above them!
            if not (rw and str(tags.get("tunnel") or "").lower() not in ("", "no", "false")):
                bcode = BARRIER_FREEWAY
        elif hw in ("primary", "secondary", "primary_link", "secondary_link") and rules.avoid_highways:
            bcode = BARRIER_MAJOR_ROAD
            major_road_node_ids.update(nids)
        elif ww in ("river", "canal"):
            if str(tags.get("tunnel") or "").lower() in ("", "no", "false"):
                bcode = BARRIER_WATERWAY
        elif ww == "stream":
            if str(tags.get("tunnel") or "").lower() in ("", "no", "false"):
                # Intermittent/seasonal streams (desert washes) are dry crossings for
                # trails/roads most of the year -- burning them as walls cut
                # the Phoenix trail/road network at every wash. Perennial
                # streams stay barriers under bridges_only.
                intermittent = (
                    str(tags.get("intermittent") or "").lower() == "yes"
                    or str(tags.get("seasonal") or "").lower() == "yes"
                )
                if not intermittent:
                    bcode = BARRIER_STREAM
        elif nat == "cliff" or bar in ("wall", "fence", "city_wall", "retaining_wall"):
            bcode = BARRIER_CLIFF_WALL
        # NOTE: a private-access street/driveway is merely not a usable
        # corridor -- it is NOT a leak-proof wall. Burning it as a barrier
        # sealed whole gated-community street grids (Phoenix: thousands of
        # access=private residential/service ways) and cut every public road
        # that intersects one, making city connectors impossible. Private
        # *areas* (polygons, pass 1) remain barriers to off-trail travel.

        if bcode != BARRIER_NONE:
            _burn_polyline(grid, pts, four_connected=True, fn=lambda idx, bc=bcode: _set_barrier(grid, idx, bc))

    # Pass 3: Cached library/Explore trails + at-grade activity-legal OSM ways.
    # Public legal ways carve through adjacent neighborhood walls/private-parcel
    # grid bleed (on a ~25m cell a backyard wall beside a public sidewalk or trail
    # must not erase the public way), while still NEVER carving hard physical
    # barriers (freeways, rivers/canals, lakes) without a bridge/tunnel/ford.
    if rules.activity != "ohv":
        for item in cached_polylines or []:
            if isinstance(item, dict):
                poly = item.get("points") or []
                is_unnamed_cached = bool(item.get("is_unnamed"))
                tref = (
                    -1
                    if is_unnamed_cached
                    else _register_named_trail(
                        grid,
                        name=str(item.get("name") or ""),
                        kind=str(item.get("kind") or "explore"),
                        points=poly,
                        trail_id=item.get("trail_id"),
                        cache_key=item.get("cache_key"),
                    )
                )
            else:
                poly = item
                is_unnamed_cached = False
                tref = -1
            if len(poly) >= 2:
                def _burn_cached(
                    idx: int, tr: int = tref, un: bool = is_unnamed_cached
                ) -> None:
                    _mark_network(
                        grid,
                        idx,
                        0.14,
                        carve_barriers=(
                            BARRIER_PRIVATE,
                            BARRIER_CLIFF_WALL,
                            BARRIER_STREAM,
                            BARRIER_MAJOR_ROAD,
                        ),
                        surface_kind=SURFACE_TRAIL,
                        is_unnamed_trail=un,
                    )
                    if tr >= 0:
                        _mark_trail_ref(grid, idx, tr)

                _burn_polyline(grid, poly, four_connected=False, fn=_burn_cached)

    grade_separated_ways: list[tuple[list[tuple[float, float]], float, int, int, bool]] = []
    ford_ways: list[list[tuple[float, float]]] = []
    major_road_intersections: list[tuple[float, float]] = []

    for tags, pts, nids in ways:
        legal, mult = _way_legal_and_cost(tags, rules)
        if not legal:
            continue
        osm_surf = _way_surface_kind(tags)
        osm_is_unnamed = _is_unnamed_dirt_trail_way(tags)
        osm_trail_name = _extract_osm_trail_name(tags)
        osm_tref = (
            _register_named_trail(grid, name=osm_trail_name, kind="osm", points=pts)
            if osm_trail_name
            else -1
        )
        is_ford = str(tags.get("ford") or "").lower() not in ("", "no", "false")
        if _is_grade_separated(tags):
            grade_separated_ways.append((pts, mult, osm_tref, osm_surf, osm_is_unnamed))
        elif is_ford and rules.water_crossing == "allow_fords":
            ford_ways.append(pts)
        else:
            # A mapped legal road/path crossing a barrier line is a real
            # crossing: intersection (major road / private street), culvert
            # (road over a wash), gate (fence), switchback (cliff). Only
            # freeways, rivers/canals, and open water stay uncarved at grade.
            hw_tag = str(tags.get("highway") or "").lower()
            carve = [BARRIER_PRIVATE, BARRIER_CLIFF_WALL, BARRIER_MAJOR_ROAD]
            if hw_tag in ("residential", "tertiary", "tertiary_link", "unclassified",
                          "service", "living_street", "track", "primary", "secondary",
                          "primary_link", "secondary_link"):
                carve.append(BARRIER_STREAM)  # road over wash = culvert/bridge
            elif rules.water_crossing == "allow_fords":
                carve.append(BARRIER_STREAM)
            carve = tuple(carve)
            def _burn_osm_way(
                idx: int,
                m: float = mult,
                cv: tuple[int, ...] = carve,
                tr: int = osm_tref,
                sk: int = osm_surf,
                un: bool = osm_is_unnamed,
            ) -> None:
                _mark_network(
                    grid, idx, m, carve_barriers=cv, surface_kind=sk, is_unnamed_trail=un
                )
                if tr >= 0:
                    _mark_trail_ref(grid, idx, tr)

            _burn_polyline(grid, pts, four_connected=True, fn=_burn_osm_way)
            # Record true OSM street/sidewalk/trail intersections with major roads so
            # users can legally cross at intersections without walking along the highway.
            if major_road_node_ids:
                for nid in nids:
                    if nid in major_road_node_ids:
                        major_road_intersections.append(nodes[nid])

    # Pass 4: Overpasses, tunnels/underpasses, bridges, fords, gates, crosswalks & street intersections!
    carvable_bridge = (
        BARRIER_FREEWAY,
        BARRIER_MAJOR_ROAD,
        BARRIER_WATERWAY,
        BARRIER_WATER_BODY,
        BARRIER_STREAM,
        BARRIER_PRIVATE,
        BARRIER_CLIFF_WALL,
    )
    for pts, mult, osm_tref, osm_surf, osm_is_unnamed in grade_separated_ways:
        def _burn_bridge(
            idx: int,
            m: float = mult,
            tr: int = osm_tref,
            sk: int = osm_surf,
            un: bool = osm_is_unnamed,
        ) -> None:
            _mark_network(
                grid,
                idx,
                min(m, 0.22),
                carve_barriers=carvable_bridge,
                clear_neighbors=True,
                surface_kind=sk,
                is_unnamed_trail=un,
            )
            if tr >= 0:
                _mark_trail_ref(grid, idx, tr)

        _burn_polyline(grid, pts, four_connected=True, fn=_burn_bridge)

    for lat, lon in major_road_intersections:
        r, c = grid.latlon_to_rc_unclamped(lat, lon)
        if grid.in_bounds(r, c):
            _mark_network(
                grid, r * grid.cols + c, 0.45, carve_barriers=(BARRIER_MAJOR_ROAD,), clear_neighbors=True
            )

    if rules.water_crossing == "allow_fords":
        for pts in ford_ways:
            _burn_polyline(
                grid,
                pts,
                four_connected=True,
                fn=lambda idx: _mark_network(
                    grid, idx, 0.65, carve_barriers=(BARRIER_WATERWAY, BARRIER_STREAM), clear_neighbors=True
                ),
            )

    for tags, lat, lon in point_nodes:
        r, c = grid.latlon_to_rc_unclamped(lat, lon)
        if not grid.in_bounds(r, c):
            continue
        idx = r * grid.cols + c
        ford = str(tags.get("ford") or "").lower()
        hw = str(tags.get("highway") or "").lower()
        bar = str(tags.get("barrier") or "").lower()
        acc = str(tags.get("access") or "").lower()
        if ford not in ("", "no", "false") and rules.water_crossing == "allow_fords":
            _mark_network(grid, idx, 0.65, carve_barriers=(BARRIER_WATERWAY, BARRIER_STREAM), clear_neighbors=True)
        elif hw == "crossing":
            _mark_network(grid, idx, 0.30, carve_barriers=(BARRIER_MAJOR_ROAD, BARRIER_STREAM, BARRIER_PRIVATE), clear_neighbors=True)
        elif bar in ("gate", "lift_gate", "stile", "kissing_gate", "cattle_grid") and acc not in ("private", "no"):
            if rules.activity == "horse" and bar in ("stile", "kissing_gate", "cattle_grid"):
                continue
            if rules.activity == "ohv" and bar in ("stile", "kissing_gate"):
                continue
            _mark_network(grid, idx, 0.35, carve_barriers=(BARRIER_CLIFF_WALL,), clear_neighbors=True)


def _set_barrier(grid: _CorridorGrid, idx: int, code: int) -> None:
    cur = grid.barrier[idx]
    # Keep higher-severity barrier code if already blocked
    if cur == BARRIER_NONE or code in (BARRIER_FREEWAY, BARRIER_WATER_BODY):
        grid.barrier[idx] = code


def _mark_network(
    grid: _CorridorGrid,
    idx: int,
    mult: float,
    carve_barriers: tuple[int, ...],
    clear_neighbors: bool = False,
    surface_kind: int = SURFACE_ROAD,
    is_unnamed_trail: bool = False,
) -> None:
    b = grid.barrier[idx]
    if b != BARRIER_NONE:
        if b not in carve_barriers:
            return
        grid.barrier[idx] = BARRIER_NONE
    was_net = grid.is_network[idx]
    grid.is_network[idx] = 1
    if is_unnamed_trail:
        if not was_net:
            grid.is_unnamed_trail[idx] = 1
            grid.has_unnamed_trails = True
    else:
        grid.is_unnamed_trail[idx] = 0
    cur_sk = grid.surface_kind[idx]
    # Prefer lower-numbered (more trail-like) surface class on overlapping cells: TRAIL < PARK_LINK < ROAD.
    if cur_sk == SURFACE_OFFTRAIL or surface_kind < cur_sk:
        grid.surface_kind[idx] = surface_kind
    if mult < grid.cost_mult[idx]:
        grid.cost_mult[idx] = mult

    if clear_neighbors and carve_barriers:
        r, c = divmod(idx, grid.cols)
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if grid.in_bounds(nr, nc):
                nidx = nr * grid.cols + nc
                if grid.barrier[nidx] in carve_barriers:
                    grid.barrier[nidx] = BARRIER_NONE
                    nwas_net = grid.is_network[nidx]
                    grid.is_network[nidx] = 1
                    if is_unnamed_trail:
                        if not nwas_net:
                            grid.is_unnamed_trail[nidx] = 1
                            grid.has_unnamed_trails = True
                    else:
                        grid.is_unnamed_trail[nidx] = 0
                    ncur = grid.surface_kind[nidx]
                    if ncur == SURFACE_OFFTRAIL or surface_kind < ncur:
                        grid.surface_kind[nidx] = surface_kind
                    if mult < grid.cost_mult[nidx]:
                        grid.cost_mult[nidx] = mult


def _burn_polyline(
    grid: _CorridorGrid,
    pts: list[tuple[float, float]],
    *,
    four_connected: bool,
    fn: Callable[[int], None],
) -> None:
    r0, c0 = grid.latlon_to_rc_unclamped(pts[0][0], pts[0][1])
    for i in range(1, len(pts)):
        r1, c1 = grid.latlon_to_rc_unclamped(pts[i][0], pts[i][1])
        # Fast bbox reject if segment is completely outside grid
        if (r0 < 0 and r1 < 0) or (r0 >= grid.rows and r1 >= grid.rows):
            r0, c0 = r1, c1
            continue
        if (c0 < 0 and c1 < 0) or (c0 >= grid.cols and c1 >= grid.cols):
            r0, c0 = r1, c1
            continue
        for idx in _iter_supercover_cells(r0, c0, r1, c1, grid.rows, grid.cols, four_connected):
            fn(idx)
        r0, c0 = r1, c1


# ---------------------------------------------------------------------------
# Anisotropic 3D A* Solver & Post-Processing
# ---------------------------------------------------------------------------
def _astar_solve(
    grid: _CorridorGrid,
    start_rc: tuple[int, int],
    end_rc: tuple[int, int],
    rules: ConnectorRules,
    climb_penalty_scale: float = 1.0,
    profile: str = "balanced",
    allow_unnamed: bool = True,
) -> tuple[list[int] | None, dict[str, int], float]:
    rows, cols = grid.rows, grid.cols
    sr, sc = start_rc
    er, ec = end_rc
    start_idx = sr * cols + sc
    goal_idx = er * cols + ec

    preset = ACTIVITY_PRESETS[rules.activity]
    prof = CONNECTOR_PROFILES.get(profile, CONNECTOR_PROFILES["balanced"])
    climb_weight = float(preset["climb_penalty"]) * climb_penalty_scale * float(prof["climb_scale"])
    max_grade = float(rules.max_grade_pct or preset["max_grade_pct"])
    net_max_grade = min(48.0, max(max_grade * 1.35, max_grade + 10.0))
    if rules.activity in ("ohv", "horse"):
        net_max_grade = min(net_max_grade, 32.0)

    max_alt = rules.max_altitude_m
    allow_offtrail = bool(rules.allow_offtrail)

    # Endpoint snap halo (~80 m) so trailheads right beside a road can join it
    # even when allow_offtrail is False.
    snap_cells = max(2, int(math.ceil(80.0 / max(1.0, grid.cell_m))))
    snap_sq = snap_cells * snap_cells

    ele = grid.ele
    barrier = grid.barrier
    is_net = grid.is_network
    is_unnamed = grid.is_unnamed_trail
    surf_kind = grid.surface_kind
    cmult = grid.cost_mult
    trail_mult = float(prof.get("trail_mult", 1.0))
    park_link_mult = float(prof.get("park_link_mult", 1.0))
    paved_mult = float(prof.get("paved_mult", 1.0))

    # Ensure exact endpoints aren't blocked by 1-cell trailhead fence/stream rounding,
    # while still honoring max_altitude_m strictly.
    if max_alt is not None and (ele[start_idx] > max_alt or ele[goal_idx] > max_alt):
        return None, {"altitude_ceiling": 1}, 0.0
    barrier[start_idx] = BARRIER_NONE
    barrier[goal_idx] = BARRIER_NONE

    INF = 1e30
    size = rows * cols
    g_score = array("d", [INF]) * size
    parent = array("i", [-1]) * size
    closed = bytearray(size)

    dx_m = grid.dx_m
    dy_m = grid.dy_m
    diag_m = grid.diag_m
    min_h_mult = float(prof["min_h_mult"])

    def _heuristic(r: int, c: int) -> float:
        return min_h_mult * math.hypot((r - er) * dy_m, (c - ec) * dx_m)

    g_score[start_idx] = 0.0
    heap: list[tuple[float, int]] = [(_heuristic(sr, sc), start_idx)]

    blockers: dict[str, int] = {}
    min_rejected_grade = 9999.0

    neighbors = (
        (-1, 0, dy_m),
        (1, 0, dy_m),
        (0, -1, dx_m),
        (0, 1, dx_m),
        (-1, -1, diag_m),
        (-1, 1, diag_m),
        (1, -1, diag_m),
        (1, 1, diag_m),
    )

    while heap:
        _f, u = heapq.heappop(heap)
        if closed[u]:
            continue
        if u == goal_idx:
            path: list[int] = []
            cur = goal_idx
            while cur != -1:
                path.append(cur)
                cur = parent[cur]
            path.reverse()
            return path, blockers, min_rejected_grade

        closed[u] = 1
        ur, uc = divmod(u, cols)
        gu = g_score[u]
        eu = ele[u]

        for dr, dc, step_d in neighbors:
            vr = ur + dr
            vc = uc + dc
            if vr < 0 or vr >= rows or vc < 0 or vc >= cols:
                continue
            v = vr * cols + vc
            if closed[v]:
                continue

            b = barrier[v]
            if b != BARRIER_NONE:
                key = {
                    BARRIER_WATER_BODY: "water_body",
                    BARRIER_WATERWAY: "waterway",
                    BARRIER_FREEWAY: "freeway",
                    BARRIER_MAJOR_ROAD: "major_road",
                    BARRIER_CLIFF_WALL: "cliff_wall",
                    BARRIER_PRIVATE: "private",
                    BARRIER_STREAM: "waterway",
                }.get(b, "barrier")
                blockers[key] = blockers.get(key, 0) + 1
                continue

            ev = ele[v]
            if max_alt is not None and ev > max_alt:
                blockers["altitude_ceiling"] = blockers.get("altitude_ceiling", 0) + 1
                continue

            vnet = is_net[v]
            if vnet and not allow_unnamed and is_unnamed[v]:
                vnet = 0
            if not allow_offtrail and not vnet:
                near_start = (vr - sr) * (vr - sr) + (vc - sc) * (vc - sc) <= snap_sq
                near_goal = (vr - er) * (vr - er) + (vc - ec) * (vc - ec) <= snap_sq
                if not (near_start or near_goal):
                    blockers["offtrail_disabled"] = blockers.get("offtrail_disabled", 0) + 1
                    continue

            dz = ev - eu
            grade_frac = dz / step_d
            abs_grade_pct = abs(grade_frac) * 100.0
            unet = is_net[u] and (allow_unnamed or not is_unnamed[u])
            allowed_grade = net_max_grade if (vnet and unet) else max_grade
            if allowed_grade < net_max_grade:
                # Trailhead halo: GPX endpoints sit on steep trail tread that
                # may not rasterize onto the mapped network; don't let DEM
                # grade in the first ~80 m seal the endpoint in.
                if ((vr - sr) ** 2 + (vc - sc) ** 2 <= snap_sq
                        or (vr - er) ** 2 + (vc - ec) ** 2 <= snap_sq):
                    allowed_grade = net_max_grade
            if abs_grade_pct > allowed_grade:
                blockers["max_grade"] = blockers.get("max_grade", 0) + 1
                if abs_grade_pct < min_rejected_grade:
                    min_rejected_grade = abs_grade_pct
                continue

            # Tobler's hiking effort factor: optimal slight downhill (-5%), exponential penalty on steep slopes
            tobler = math.exp(min(6.0, 3.5 * (abs(grade_frac + 0.05) - 0.05)))
            if prof["tobler_pow"] != 1.0:
                tobler = tobler ** float(prof["tobler_pow"])
            eff_cmult = cmult[v] if vnet else (1.0 if (is_net[v] and is_unnamed[v] and not allow_unnamed) else cmult[v])
            if prof["surface_compress"]:
                k = float(prof["surface_compress"])
                eff_cmult = eff_cmult * (1.0 - k) + k
            if vnet:
                eff_cmult *= float(prof["network_mult"])
                sk = surf_kind[v]
                if sk == SURFACE_TRAIL:
                    eff_cmult *= trail_mult
                elif sk == SURFACE_PARK_LINK:
                    eff_cmult *= park_link_mult
                else:
                    eff_cmult *= paved_mult
            else:
                eff_cmult *= float(prof["offnetwork_mult"])
            step_cost = step_d * tobler * eff_cmult
            if dz > 0.0:
                step_cost += climb_weight * dz * eff_cmult
            elif dz < 0.0 and prof["descent_scale"]:
                step_cost += climb_weight * float(prof["descent_scale"]) * (-dz) * eff_cmult
            if abs_grade_pct > max_grade * 0.75 and not vnet:
                # Smooth repulsive cushion near the user's max grade ceiling
                excess = (abs_grade_pct - max_grade * 0.75) / max(1.0, max_grade * 0.25)
                step_cost *= 1.0 + 1.8 * excess * excess

            cand = gu + step_cost
            if cand < g_score[v]:
                g_score[v] = cand
                parent[v] = u
                heapq.heappush(heap, (cand + _heuristic(vr, vc), v))

    return None, blockers, min_rejected_grade


def _smooth_grid_path(
    grid: _CorridorGrid, path: list[int], rules: ConnectorRules
) -> list[int]:
    """Theta*-style line-of-sight string-pulling on off-trail spans.

    Keeps mapped network vertices faithful to actual trail/road alignment, while
    smoothing artificial 8-direction grid zig-zags on open off-trail terrain
    whenever the straight line crosses zero barriers and stays under max_grade.
    """
    if len(path) <= 2:
        return path
    max_grade = float(rules.max_grade_pct or ACTIVITY_PRESETS[rules.activity]["max_grade_pct"])
    max_alt = rules.max_altitude_m
    cols = grid.cols

    out = [path[0]]
    anchor = 0
    n = len(path)

    while anchor < n - 1:
        # Never shortcut across mapped network vertices — stay on the actual trail!
        if grid.is_network[path[anchor]] and grid.is_network[path[anchor + 1]]:
            out.append(path[anchor + 1])
            anchor += 1
            continue

        best_next = anchor + 1
        ar, ac = divmod(path[anchor], cols)
        max_look = min(n - 1, anchor + 18)
        for cand in range(anchor + 2, max_look + 1):
            if grid.is_network[path[cand]]:
                break
            cr, cc = divmod(path[cand], cols)
            cells = _iter_supercover_cells(ar, ac, cr, cc, grid.rows, grid.cols, four_connected=True)
            ok = True
            prev_idx = cells[0]
            for cidx in cells[1:]:
                if grid.barrier[cidx] != BARRIER_NONE:
                    ok = False
                    break
                if max_alt is not None and grid.ele[cidx] > max_alt:
                    ok = False
                    break
                if not rules.allow_offtrail and not grid.is_network[cidx]:
                    ok = False
                    break
                pr, pc = divmod(prev_idx, cols)
                qr, qc = divmod(cidx, cols)
                d = math.hypot((qr - pr) * grid.dy_m, (qc - pc) * grid.dx_m)
                if d > 0:
                    gpct = abs(grid.ele[cidx] - grid.ele[prev_idx]) / d * 100.0
                    if gpct > max_grade:
                        ok = False
                        break
                prev_idx = cidx
            if ok:
                best_next = cand
        out.append(path[best_next])
        anchor = best_next

    return out


def _describe_blockers(
    blockers: dict[str, int], rules: ConnectorRules, min_rejected_grade: float
) -> str:
    reasons: list[str] = []
    if blockers.get("offtrail_disabled"):
        act_lbl = ACTIVITY_PRESETS[rules.activity]["label"]
        reasons.append(f"no continuous mapped road/trail connects them (off-trail routing is off for {act_lbl})")
    if blockers.get("freeway"):
        reasons.append("freeway/railway corridor has no mapped overpass or underpass")
    if blockers.get("waterway"):
        if rules.water_crossing == "bridges_only":
            reasons.append("unbridged river/stream blocks the route (Water Crossings is set to Bridges Only)")
        else:
            reasons.append("unbridged river blocks the route with no mapped ford")
    if blockers.get("water_body"):
        reasons.append("open water body (lake/reservoir) blocks the route")
    if blockers.get("major_road"):
        reasons.append("major high-speed highway blocks the route (Avoid Major Highways is on)")
    if blockers.get("altitude_ceiling") and rules.max_altitude_m is not None:
        reasons.append(f"terrain exceeds your {round(rules.max_altitude_m)} m ({round(rules.max_altitude_m * 3.28084)} ft) altitude ceiling")
    if blockers.get("max_grade"):
        hint = f" (steepest bottleneck ~{round(min_rejected_grade)}%)" if min_rejected_grade < 900 else ""
        reasons.append(f"slopes exceed your {rules.max_grade_pct}% max grade limit{hint}")
    if blockers.get("private") or blockers.get("cliff_wall"):
        reasons.append("cliffs, fences, or private-access parcels block the corridor")

    if not reasons:
        return "No feasible connecting route found within the corridor constraints."
    return "No feasible connector within rules: " + "; ".join(reasons) + "."


def search_corridor_bounds(
    start: tuple[float, float],
    end: tuple[float, float],
    rules: ConnectorRules,
) -> dict[str, Any] | None:
    """The real corridor the connector search runs in, or None if no search.

    Single source of truth for the padded bounding box + grid resolution:
    the solver, the async data loaders, and the UI outline all use this, so
    the outlined area is exactly the area searched. Returns None for a
    direct trailhead junction (<=30 m) or a gap over the distance cap,
    where no corridor search happens.
    """
    rules = rules.normalized()
    s_lat, s_lon = float(start[0]), float(start[1])
    e_lat, e_lon = float(end[0]), float(end[1])
    direct_m = haversine_m(s_lat, s_lon, e_lat, e_lon)
    if direct_m <= 30.0 or direct_m > rules.max_distance_miles * MILES_TO_M:
        return None
    # Padded corridor bounding box gives lateral room to contour around
    # peaks or reach bridges.
    mid_lat = 0.5 * (s_lat + e_lat)
    pad_m = max(650.0, min(4200.0, direct_m * 0.42))
    pad_lat = pad_m / 111132.92
    pad_lon = pad_m / max(1000.0, 111319.49 * math.cos(math.radians(mid_lat)))
    south = max(-85.0, min(s_lat, e_lat) - pad_lat)
    north = min(85.0, max(s_lat, e_lat) + pad_lat)
    west = min(s_lon, e_lon) - pad_lon
    east = max(s_lon, e_lon) + pad_lon
    span_y = (north - south) * 111132.92
    span_x = (east - west) * max(1000.0, 111319.49 * math.cos(math.radians(mid_lat)))
    cell_m = max(14.0, min(55.0, math.sqrt((span_y * span_x) / 90000.0)))
    rows = max(8, int(math.ceil(max(cell_m * 4, span_y) / cell_m)) + 1)
    cols = max(8, int(math.ceil(max(cell_m * 4, span_x) / cell_m)) + 1)
    return {
        "south": round(south, 6),
        "north": round(north, 6),
        "west": round(west, 6),
        "east": round(east, 6),
        "cell_m": round(cell_m, 1),
        "rows": rows,
        "cols": cols,
    }


def _result_from_path(
    grid, raw_path, start, end, rules, warnings, corridor, profile, *, allow_unnamed: bool = True
):
    s_lat, s_lon = start; e_lat, e_lon = end
    smoothed = _smooth_grid_path(grid, raw_path, rules)
    coords = []; dist_m = net_m = trail_m = unnamed_m = gain_m = loss_m = max_grade_seen = 0.0
    pts = []
    trail_flags = []
    unnamed_flags = []
    for i, cidx in enumerate(smoothed):
        r, c = divmod(cidx, grid.cols)
        if i == 0: lat, lon = s_lat, s_lon
        elif i == len(smoothed) - 1: lat, lon = e_lat, e_lon
        else: lat, lon = grid.rc_to_latlon(r, c)
        is_un = bool(grid.is_unnamed_trail[cidx])
        eff_net = bool(grid.is_network[cidx]) and (allow_unnamed or not is_un)
        pts.append((lat, lon, float(grid.ele[cidx]), eff_net))
        trail_flags.append(grid.surface_kind[cidx] == SURFACE_TRAIL and (allow_unnamed or not is_un))
        unnamed_flags.append(is_un and allow_unnamed)
    for i, (lat, lon, ele, is_net) in enumerate(pts):
        coords.append([round(lon, 6), round(lat, 6), round(ele, 1)])
        if i > 0:
            plat, plon, pele, pnet = pts[i - 1]
            is_tr, ptr = trail_flags[i], trail_flags[i - 1]
            is_un, pun = unnamed_flags[i], unnamed_flags[i - 1]
            seg_d = haversine_m(plat, plon, lat, lon)
            dist_m += seg_d
            net_m += seg_d if (is_net and pnet) else (0.5 * seg_d if (is_net or pnet) else 0.0)
            trail_m += seg_d if (is_tr and ptr) else (0.5 * seg_d if (is_tr or ptr) else 0.0)
            unnamed_m += seg_d if (is_un and pun) else (0.5 * seg_d if (is_un or pun) else 0.0)
            dz = ele - pele
            if dz > 0: gain_m += dz
            else: loss_m += -dz
            if seg_d >= 5.0:
                max_grade_seen = max(max_grade_seen, abs(dz) / seg_d * 100.0)
    on_net_pct = round((net_m / dist_m * 100.0) if dist_m > 0 else 100.0, 1)
    on_trail_pct = round((trail_m / dist_m * 100.0) if dist_m > 0 else 0.0, 1)
    unnamed_pct = round((unnamed_m / dist_m * 100.0) if dist_m > 0 else 0.0, 1)
    off_pct = round(max(0.0, 100.0 - on_net_pct), 1)
    if on_net_pct >= 96.0: mix = "follows mapped paths/tracks/roads"
    elif on_net_pct <= 4.0: mix = "100% off-trail 3D terrain contour"
    else: mix = f"{round(on_net_pct)}% mapped path/road • {round(off_pct)}% off-trail 3D terrain"
    if profile == "unnamed_trails" and unnamed_m >= 15.0:
        mix = f"{mix} ({max(1, round(unnamed_pct))}% unnamed dirt trail)"
    elif profile == "least_paved" and on_trail_pct >= 1.0:
        mix = f"{mix} ({round(on_trail_pct)}% dirt trail)"
    used_trails = _extract_used_trails(grid, pts, dist_m)
    via_part = ""
    if used_trails:
        names = [ut["name"] for ut in used_trails]
        shown = " → ".join(names[:3]) + (f" (+{len(names) - 3})" if len(names) > 3 else "")
        via_part = f" • via {shown}"
    summary = f"{dist_m * M_TO_MILES:.2f} mi • {mix}{via_part} • ↗ {round(gain_m * 3.28084)} ft • max {max_grade_seen:.0f}% grade"
    warn = list(warnings)
    if rules.max_elevation_gain_m is not None and gain_m > rules.max_elevation_gain_m + 1.0:
        warn.append(f"Exceeds your climb cap (+{round(gain_m * 3.28084)} ft > +{round(rules.max_elevation_gain_m * 3.28084)} ft).")
    return ConnectorResult(
        status="ok", coordinates=coords, distance_km=round(dist_m / 1000.0, 3),
        elevation_gain_m=round(gain_m, 1), elevation_loss_m=round(loss_m, 1),
        max_grade_pct=round(max_grade_seen, 1), on_network_pct=on_net_pct,
        summary=summary, warnings=warn, used_trails=used_trails,
        search_corridor=corridor,
        profile=profile, profile_label=str(CONNECTOR_PROFILES[profile]["label"]),
    )


def _path_gain(grid, p):
    return sum(max(0.0, grid.ele[p[i]] - grid.ele[p[i - 1]]) for i in range(1, len(p)))


def _solve_profile(
    grid, start_rc, end_rc, start, end, rules, warnings, corridor, profile, *, allow_unnamed: bool = True
):
    raw_path, blockers, min_rej = _astar_solve(
        grid, start_rc, end_rc, rules, profile=profile, allow_unnamed=allow_unnamed
    )
    if raw_path is None:
        return ConnectorResult(status="blocked",
            summary=_describe_blockers(blockers, rules, min_rej), warnings=list(warnings),
            search_corridor=corridor, profile=profile,
            profile_label=str(CONNECTOR_PROFILES[profile]["label"]))
    if profile == "balanced" and rules.max_elevation_gain_m is not None \
            and _path_gain(grid, raw_path) > rules.max_elevation_gain_m:
        # Historical climb-cap retry (penalty x6) -- now also the visible
        # Least climb profile's climb weight, so Balanced keeps its old
        # behavior while the alternative is shown instead of discarded.
        alt_path, _, _ = _astar_solve(
            grid, start_rc, end_rc, rules, climb_penalty_scale=6.0, allow_unnamed=allow_unnamed
        )
        if alt_path is not None:
            raw_path = alt_path
    return _result_from_path(
        grid, raw_path, start, end, rules, warnings, corridor, profile, allow_unnamed=allow_unnamed
    )


def _route_overlap(a: ConnectorResult, b: ConnectorResult, tol_m: float = 45.0) -> float:
    """Symmetric fraction of sampled points within tol_m of the other line."""
    def samples(res):
        pts = [(c[1], c[0]) for c in res.coordinates]
        out = []
        for i in range(1, len(pts)):
            d = haversine_m(*pts[i-1], *pts[i]); n = max(1, int(d // 30))
            for k in range(n):
                t = k / n
                out.append((pts[i-1][0] + t*(pts[i][0]-pts[i-1][0]),
                            pts[i-1][1] + t*(pts[i][1]-pts[i-1][1])))
        if pts: out.append(pts[-1])
        return out
    def frac(src, dst_pts):
        if not src or not dst_pts: return 0.0
        # bucket dst by ~tol grid for speed
        cell = tol_m / 111132.92
        buckets = {}
        for lat, lon in dst_pts:
            buckets.setdefault((int(lat/cell), int(lon/cell)), []).append((lat, lon))
        hit = 0
        for lat, lon in src:
            found = False
            for dr in (-1, 0, 1):
                for dc in (-2, 0, 2):
                    for plat, plon in buckets.get((int(lat/cell)+dr, int(lon/cell)+dc), []):
                        if haversine_m(lat, lon, plat, plon) <= tol_m:
                            found = True; break
                    if found: break
                if found: break
            hit += 1 if found else 0
        return hit / len(src)
    sa, sb = samples(a), samples(b)
    return min(frac(sa, sb), frac(sb, sa))


def _dedupe_variants(results: list[ConnectorResult]) -> list[ConnectorResult]:
    kept: list[ConnectorResult] = []
    for res in results:
        if res.status != "ok":
            kept.append(res); continue
        match = None
        for other in kept:
            if other.status != "ok": continue
            dist_close = abs(res.distance_km - other.distance_km) <= max(0.03, 0.02 * other.distance_km)
            gain_close = abs(res.elevation_gain_m - other.elevation_gain_m) <= max(8.0, 0.10 * max(other.elevation_gain_m, 1.0))
            if dist_close and gain_close and _route_overlap(res, other) >= 0.92:
                match = other; break
        if match is not None:
            res.status = "deduped"
            res.deduped_into = match.profile
            res.summary = f"Same route as {match.profile_label} — {res.summary}"
            res.coordinates = []
        kept.append(res)
    return kept


def solve_connector_variants_on_data(
    start, end, rules, *, dem_sampler=None, osm_elements=None,
    cached_polylines=None, extra_warnings=None,
) -> list[ConnectorResult]:
    """All labeled profile variants sharing ONE corridor grid/fetch."""
    rules = rules.normalized()
    warnings = list(extra_warnings or [])
    s_lat, s_lon = float(start[0]), float(start[1])
    e_lat, e_lon = float(end[0]), float(end[1])
    direct_m = haversine_m(s_lat, s_lon, e_lat, e_lon)
    cap_m = rules.max_distance_miles * MILES_TO_M
    if direct_m <= 30.0 or direct_m > cap_m:
        base = solve_connector_on_data(start, end, rules, dem_sampler=dem_sampler,
                                       extra_warnings=warnings)
        out = [base]
        for prof in PROFILE_ORDER[1:]:
            out.append(ConnectorResult(
                status="deduped" if base.status == "ok" else base.status,
                summary=(f"Same route as Balanced — {base.summary}" if base.status == "ok" else base.summary),
                warnings=list(warnings), profile=prof,
                profile_label=str(CONNECTOR_PROFILES[prof]["label"]),
                deduped_into="balanced" if base.status == "ok" else ""))
        return out
    corridor = search_corridor_bounds(start, end, rules)
    assert corridor is not None
    grid = _CorridorGrid(corridor["south"], corridor["north"], corridor["west"],
                         corridor["east"], corridor["cell_m"])
    corridor["rows"], corridor["cols"] = grid.rows, grid.cols
    if dem_sampler is not None:
        idx = 0; last_valid = 0.0; missing = 0
        for r in range(grid.rows):
            lat = grid.south + r * grid.dlat
            for c in range(grid.cols):
                val = dem_sampler(lat, grid.west + c * grid.dlon)
                if val is None or not math.isfinite(val):
                    missing += 1; grid.ele[idx] = last_valid
                else:
                    last_valid = float(val); grid.ele[idx] = last_valid
                idx += 1
        if missing == grid.rows * grid.cols:
            warnings.append("3D DEM tiles unavailable — routed without terrain slope data.")
    else:
        warnings.append("3D DEM tiles unavailable — routed without terrain slope data.")
    _rasterize_vectors(grid, rules, osm_elements, cached_polylines)
    start_rc = grid.latlon_to_rc(s_lat, s_lon)
    end_rc = grid.latlon_to_rc(e_lat, e_lon)
    results = [
        _solve_profile(
            grid, start_rc, end_rc, (s_lat, s_lon), (e_lat, e_lon),
            rules, warnings, corridor, prof, allow_unnamed=False,
        )
        for prof in PROFILE_ORDER
    ]
    if rules.include_unnamed_trails and grid.has_unnamed_trails:
        unnamed_res = _solve_profile(
            grid, start_rc, end_rc, (s_lat, s_lon), (e_lat, e_lon),
            rules, warnings, corridor, "unnamed_trails", allow_unnamed=True,
        )
        if unnamed_res.status == "ok" and "unnamed dirt trail" in unnamed_res.summary:
            results.append(unnamed_res)
    results = _dedupe_variants(results)
    # Only surface the Unnamed trails pill when it yields a distinct route that uses unnamed dirt trails.
    results = [
        r for r in results
        if not (r.profile == "unnamed_trails" and r.status == "deduped")
    ]
    # Climb cap: leg is blocked only if EVERY ok variant exceeds it.
    if rules.max_elevation_gain_m is not None:
        ok = [r for r in results if r.status == "ok"]
        if ok and all(r.elevation_gain_m > rules.max_elevation_gain_m + 1.0 for r in ok):
            best = min(ok, key=lambda r: r.elevation_gain_m)
            for r in ok:
                r.status = "blocked"
                r.summary = (
                    f"No feasible connector within climb cap: minimum-climb path gains "
                    f"+{round(best.elevation_gain_m)} m (+{round(best.elevation_gain_m * 3.28084)} ft), "
                    f"exceeding your +{round(rules.max_elevation_gain_m)} m "
                    f"(+{round(rules.max_elevation_gain_m * 3.28084)} ft) limit.")
                r.coordinates = []
    return results


def solve_connector_on_data(
    start: tuple[float, float],
    end: tuple[float, float],
    rules: ConnectorRules,
    *,
    dem_sampler: Callable[[float, float], float | None] | None = None,
    osm_elements: list[dict[str, Any]] | None = None,
    cached_polylines: list[list[tuple[float, float]]] | None = None,
    extra_warnings: list[str] | None = None,
) -> ConnectorResult:
    """Pure deterministic solver: Balanced route start=(lat, lon) to end=(lat, lon)."""
    rules = rules.normalized()
    warnings = list(extra_warnings or [])
    s_lat, s_lon = float(start[0]), float(start[1])
    e_lat, e_lon = float(end[0]), float(end[1])
    direct_m = haversine_m(s_lat, s_lon, e_lat, e_lon)
    cap_m = rules.max_distance_miles * MILES_TO_M
    if direct_m <= 30.0:
        e0_raw = dem_sampler(s_lat, s_lon) if dem_sampler else None
        e1_raw = dem_sampler(e_lat, e_lon) if dem_sampler else e0_raw
        if e0_raw is not None:
            e0 = round(float(e0_raw), 1)
            e1 = round(float(e1_raw), 1) if e1_raw is not None else e0
            coords = [[round(s_lon, 6), round(s_lat, 6), e0]]
            if direct_m >= 1.0 or (s_lat != e_lat or s_lon != e_lon):
                coords.append([round(e_lon, 6), round(e_lat, 6), e1])
            else:
                coords.append(list(coords[0]))
            gain = max(0.0, e1 - e0); loss = max(0.0, e0 - e1)
            grade = round((abs(e1 - e0) / direct_m * 100.0) if direct_m > 1.0 else 0.0, 1)
        else:
            coords = [[round(s_lon, 6), round(s_lat, 6)]]
            if direct_m >= 1.0 or (s_lat != e_lat or s_lon != e_lon):
                coords.append([round(e_lon, 6), round(e_lat, 6)])
            else:
                coords.append(list(coords[0]))
            gain = 0.0; loss = 0.0; grade = 0.0
        return ConnectorResult(
            status="ok", coordinates=coords, distance_km=round(direct_m / 1000.0, 3),
            elevation_gain_m=round(gain, 1), elevation_loss_m=round(loss, 1),
            max_grade_pct=grade,
            on_network_pct=100.0, summary="Direct trailhead junction (< 30 m gap)",
            warnings=warnings)
    if direct_m > cap_m:
        mi = direct_m * M_TO_MILES
        return ConnectorResult(
            status="exceeds_cap",
            summary=(f"Gap is {mi:.1f} mi, exceeding your {rules.max_distance_miles:g} mi "
                     "auto-connector limit (treat as a driving/shuttle transfer or raise the limit in Settings)."),
            warnings=warnings)
    # Balanced only, but via the shared variant machinery on one grid.
    corridor = search_corridor_bounds(start, end, rules)
    assert corridor is not None
    grid = _CorridorGrid(corridor["south"], corridor["north"], corridor["west"],
                         corridor["east"], corridor["cell_m"])
    corridor["rows"], corridor["cols"] = grid.rows, grid.cols
    if dem_sampler is not None:
        idx = 0; last_valid = 0.0; missing = 0
        for r in range(grid.rows):
            lat = grid.south + r * grid.dlat
            for c in range(grid.cols):
                val = dem_sampler(lat, grid.west + c * grid.dlon)
                if val is None or not math.isfinite(val):
                    missing += 1; grid.ele[idx] = last_valid
                else:
                    last_valid = float(val); grid.ele[idx] = last_valid
                idx += 1
        if missing == grid.rows * grid.cols:
            warnings.append("3D DEM tiles unavailable — routed without terrain slope data.")
    else:
        warnings.append("3D DEM tiles unavailable — routed without terrain slope data.")
    _rasterize_vectors(grid, rules, osm_elements, cached_polylines)
    res = _solve_profile(grid, grid.latlon_to_rc(s_lat, s_lon), grid.latlon_to_rc(e_lat, e_lon),
                         (s_lat, s_lon), (e_lat, e_lon), rules, warnings, corridor, "balanced")
    if res.status == "ok" and rules.max_elevation_gain_m is not None \
            and res.elevation_gain_m > rules.max_elevation_gain_m + 1.0:
        # Preserve historical single-route semantics exactly.
        res.status = "blocked"; res.coordinates = []
        res.summary = (
            f"No feasible connector within climb cap: minimum-climb path gains "
            f"+{round(res.elevation_gain_m)} m (+{round(res.elevation_gain_m * 3.28084)} ft), "
            f"exceeding your +{round(rules.max_elevation_gain_m)} m "
            f"(+{round(rules.max_elevation_gain_m * 3.28084)} ft) limit.")
    return res


# ---------------------------------------------------------------------------
# Async Data Loaders (Terrarium Tiles + Overpass Vectors + Cached Trails)
# ---------------------------------------------------------------------------
async def _load_terrarium_mosaic(
    south: float, north: float, west: float, east: float, target_cell_m: float
) -> TerrariumMosaic | None:
    from app.tile_cache import tile_cache

    settings = load_settings()
    cap_bytes = int(settings.tile_cache_max_mb) * 1024 * 1024

    if target_cell_m <= 20.0:
        z = 14
    elif target_cell_m <= 38.0:
        z = 13
    else:
        z = 12

    while z >= 10:
        tx0, ty0 = latlon_to_tile_float(north, west, z)
        tx1, ty1 = latlon_to_tile_float(south, east, z)
        x_min, x_max = int(math.floor(min(tx0, tx1))), int(math.floor(max(tx0, tx1)))
        y_min, y_max = int(math.floor(min(ty0, ty1))), int(math.floor(max(ty0, ty1)))
        count = (x_max - x_min + 1) * (y_max - y_min + 1)
        if count <= 24 or z == 10:
            break
        z -= 1

    n = 1 << z
    coords_to_fetch = [
        (tx % n, max(0, min(n - 1, ty)))
        for ty in range(y_min, y_max + 1)
        for tx in range(x_min, x_max + 1)
    ]
    unique_coords = sorted(set(coords_to_fetch))

    async def _one(tx: int, ty: int) -> tuple[tuple[int, int], tuple[int, int, array] | None]:
        status, body, *_rest = await tile_cache.get_tile(
            "terrarium",
            z,
            tx,
            ty,
            enabled=bool(settings.tile_cache_enabled),
            cap_bytes=cap_bytes,
        )
        if status != 200 or not body:
            return (tx, ty), None
        try:
            decoded = await asyncio.to_thread(decode_terrarium_png, body)
            return (tx, ty), decoded
        except Exception:
            return (tx, ty), None

    results = await asyncio.gather(*(_one(tx, ty) for tx, ty in unique_coords))
    tiles = {coord: dec for coord, dec in results if dec is not None}
    if not tiles:
        return None
    return TerrariumMosaic(z, tiles)


async def fetch_corridor_osm_elements(
    south: float, north: float, west: float, east: float
) -> list[dict[str, Any]]:
    from app.http_client import _post_overpass

    bb = f"{south:.5f},{west:.5f},{north:.5f},{east:.5f}"
    query = (
        f"[out:json][timeout:25];\n"
        f"(\n"
        f'  way["highway"]({bb});\n'
        f'  way["railway"~"^(rail|light_rail|subway|narrow_gauge)$"]({bb});\n'
        f'  way["waterway"~"^(river|canal|stream|riverbank)$"]({bb});\n'
        f'  way["natural"~"^(water|cliff|scrub|scree|wetland)$"]({bb});\n'
        f'  way["landuse"~"^(reservoir|basin)$"]({bb});\n'
        f'  way["barrier"~"^(wall|fence|city_wall|retaining_wall)$"]({bb});\n'
        f'  way["access"~"^(private|no)$"]["landuse"]({bb});\n'
        f'  way["access"~"^(private|no)$"]["leisure"]({bb});\n'
        f'  way["access"~"^(private|no)$"]["natural"]({bb});\n'
        f'  node["ford"]({bb});\n'
        f'  node["highway"="crossing"]({bb});\n'
        f'  node["barrier"~"^(gate|stile|kissing_gate|lift_gate|cattle_grid)$"]({bb});\n'
        f");\n"
        f"out body;\n"
        f">;\n"
        f"out skel qt;"
    )
    return await _post_overpass(query, timeout=30.0)


def _collect_cached_corridor_polylines(
    south: float,
    north: float,
    west: float,
    east: float,
    *,
    include_unnamed: bool = True,
) -> list[dict[str, Any]]:
    from app.database import list_trails_in_bbox, query_discovered_in_bbox

    polylines: list[dict[str, Any]] = []
    lib_rows = list(list_trails_in_bbox(south, north, west, east))
    disc_rows = list(
        query_discovered_in_bbox(south, north, west, east, include_unnamed=include_unnamed)
    )

    def _emit_rows(rows: list[dict[str, Any]], kind: str) -> None:
        for row in rows:
            # Skip previously generated connector GPXs so they don't impersonate real trails.
            if kind == "library" and str(row.get("source") or "").lower() == "connector":
                continue
            raw_geo = row.get("geojson")
            if not raw_geo:
                continue
            try:
                geom = json.loads(raw_geo) if isinstance(raw_geo, str) else raw_geo
            except (TypeError, ValueError):
                continue
            if not isinstance(geom, dict):
                continue
            gtype = geom.get("type")
            coords = geom.get("coordinates") or []
            lines = [coords] if gtype == "LineString" else (coords if gtype == "MultiLineString" else [])
            for line in lines:
                pts = [
                    (float(pt[1]), float(pt[0]))
                    for pt in line
                    if isinstance(pt, (list, tuple)) and len(pt) >= 2
                ]
                if len(pts) >= 2:
                    polylines.append(
                        {
                            "name": str(row.get("name") or ""),
                            "kind": kind,
                            "is_unnamed": str(row.get("source") or "").lower() == "osm_unnamed",
                            "trail_id": int(row["id"]) if kind == "library" and row.get("id") is not None else None,
                            "cache_key": str(row["cache_key"]) if kind == "explore" and row.get("cache_key") else None,
                            "points": pts,
                        }
                    )

    # Register library trails first so they have highest priority when matching OSM ways by name.
    _emit_rows(lib_rows, "library")
    _emit_rows(disc_rows, "explore")
    return polylines


async def compute_connector(
    start: tuple[float, float],
    end: tuple[float, float],
    rules: ConnectorRules,
) -> ConnectorResult:
    """Async entry point: fetch corridor 3D DEM + OSM vectors, then run A* in worker pool."""
    from app.threading_pool import get_worker_pool

    rules = rules.normalized()
    s_lat, s_lon = float(start[0]), float(start[1])
    e_lat, e_lon = float(end[0]), float(end[1])
    direct_m = haversine_m(s_lat, s_lon, e_lat, e_lon)
    if direct_m > rules.max_distance_miles * MILES_TO_M or direct_m <= 30.0:
        return solve_connector_on_data(start, end, rules)

    corridor = search_corridor_bounds(start, end, rules)
    assert corridor is not None  # direct/cap cases returned above
    south, north = corridor["south"], corridor["north"]
    west, east = corridor["west"], corridor["east"]
    cell_m = corridor["cell_m"]

    warnings: list[str] = []

    async def _safe_osm() -> list[dict[str, Any]]:
        try:
            return await fetch_corridor_osm_elements(south, north, west, east)
        except Exception:
            warnings.append("Live OSM road/barrier lookup timed out — routed with 3D DEM & cached trails.")
            return []

    mosaic, osm_elements, cached_polys = await asyncio.gather(
        _load_terrarium_mosaic(south, north, west, east, cell_m),
        _safe_osm(),
        asyncio.to_thread(
            _collect_cached_corridor_polylines,
            south,
            north,
            west,
            east,
            include_unnamed=rules.include_unnamed_trails,
        ),
    )

    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        get_worker_pool(),
        lambda: solve_connector_on_data(
            start, end, rules,
            dem_sampler=mosaic.sample if mosaic else None,
            osm_elements=osm_elements, cached_polylines=cached_polys,
            extra_warnings=warnings,
        ),
    )


async def compute_connector_variants(
    start: tuple[float, float], end: tuple[float, float], rules: ConnectorRules,
) -> list[ConnectorResult]:
    """Fetch corridor DEM+OSM ONCE, solve all profile variants on it."""
    from app.threading_pool import get_worker_pool
    rules = rules.normalized()
    s_lat, s_lon = float(start[0]), float(start[1])
    e_lat, e_lon = float(end[0]), float(end[1])
    direct_m = haversine_m(s_lat, s_lon, e_lat, e_lon)
    if direct_m > rules.max_distance_miles * MILES_TO_M or direct_m <= 30.0:
        return solve_connector_variants_on_data(start, end, rules)
    corridor = search_corridor_bounds(start, end, rules)
    assert corridor is not None
    south, north = corridor["south"], corridor["north"]
    west, east = corridor["west"], corridor["east"]
    warnings: list[str] = []
    async def _safe_osm() -> list[dict[str, Any]]:
        try:
            return await fetch_corridor_osm_elements(south, north, west, east)
        except Exception:
            warnings.append("Live OSM road/barrier lookup timed out — routed with 3D DEM & cached trails.")
            return []
    mosaic, osm_elements, cached_polys = await asyncio.gather(
        _load_terrarium_mosaic(south, north, west, east, corridor["cell_m"]),
        _safe_osm(),
        asyncio.to_thread(
            _collect_cached_corridor_polylines,
            south,
            north,
            west,
            east,
            include_unnamed=rules.include_unnamed_trails,
        ),
    )
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        get_worker_pool(),
        lambda: solve_connector_variants_on_data(
            start, end, rules,
            dem_sampler=mosaic.sample if mosaic else None,
            osm_elements=osm_elements, cached_polylines=cached_polys,
            extra_warnings=warnings,
        ),
    )


# ---------------------------------------------------------------------------
# Optimal Trail Direction / Reversal Suggestion Analyzer (User-Confirmed)
# ---------------------------------------------------------------------------
def suggest_trail_reversals(
    chain: list[dict[str, Any]],
    *,
    min_saving_m: float = 250.0,
    min_saving_ratio: float = 0.25,
) -> list[dict[str, Any]]:
    """Suggest non-loop trail direction flips that materially shrink inter-trail gaps.

    ``chain`` items: ``{id, name, raw_start: (lat, lon), raw_end: (lat, lon), reversed: bool, is_loop: bool}``.
    Never mutates any trail; returns proposals for explicit user acknowledgement.
    """
    n = len(chain)
    if n < 2:
        return []

    def _endpoints(idx: int, rev: bool) -> tuple[tuple[float, float], tuple[float, float]]:
        item = chain[idx]
        s = (float(item["raw_start"][0]), float(item["raw_start"][1]))
        e = (float(item["raw_end"][0]), float(item["raw_end"][1]))
        return (e, s) if rev else (s, e)

    def _gap(end_a: tuple[float, float], start_b: tuple[float, float]) -> float:
        return haversine_m(end_a[0], end_a[1], start_b[0], start_b[1])

    # O(N) 2-state dynamic programming across the ordered chain
    cur_flags = [bool(item.get("reversed")) for item in chain]
    can_flip = [
        not bool(item.get("is_loop"))
        and _gap(
            (float(item["raw_start"][0]), float(item["raw_start"][1])),
            (float(item["raw_end"][0]), float(item["raw_end"][1])),
        )
        > 80.0
        for item in chain
    ]

    INF = 1e30
    # Tiny bias (1.0 m) toward keeping current direction when distances tie
    dp = [[INF, INF] for _ in range(n)]
    back = [[-1, -1] for _ in range(n)]
    for rev in (0, 1):
        if bool(rev) != cur_flags[0] and not can_flip[0]:
            continue
        dp[0][rev] = 0.0 if bool(rev) == cur_flags[0] else 1.0

    for i in range(1, n):
        for rev in (0, 1):
            if bool(rev) != cur_flags[i] and not can_flip[i]:
                continue
            s_i, _e_i = _endpoints(i, bool(rev))
            bias = 0.0 if bool(rev) == cur_flags[i] else 1.0
            for prev_rev in (0, 1):
                if dp[i - 1][prev_rev] >= INF * 0.5:
                    continue
                _s_p, e_p = _endpoints(i - 1, bool(prev_rev))
                cand = dp[i - 1][prev_rev] + _gap(e_p, s_i) + bias
                if cand < dp[i][rev]:
                    dp[i][rev] = cand
                    back[i][rev] = prev_rev

    best_last = 0 if dp[n - 1][0] <= dp[n - 1][1] else 1
    opt_flags = [False] * n
    state = best_last
    for i in range(n - 1, -1, -1):
        opt_flags[i] = bool(state)
        state = back[i][state]

    # Evaluate each proposed flip's local + joint gap reduction
    proposals: list[dict[str, Any]] = []
    for i in range(n):
        if opt_flags[i] == cur_flags[i]:
            continue
        # Compare adjacent gaps using optimal neighbor orientations: current flag vs flipped flag at i
        s_cur, e_cur = _endpoints(i, cur_flags[i])
        s_new, e_new = _endpoints(i, opt_flags[i])
        before_m = 0.0
        after_m = 0.0
        if i > 0:
            _, prev_end = _endpoints(i - 1, opt_flags[i - 1])
            before_m += _gap(prev_end, s_cur)
            after_m += _gap(prev_end, s_new)
        if i + 1 < n:
            next_start, _ = _endpoints(i + 1, opt_flags[i + 1])
            before_m += _gap(e_cur, next_start)
            after_m += _gap(e_new, next_start)

        saved_m = before_m - after_m
        if saved_m < min_saving_m or (before_m > 0 and saved_m / before_m < min_saving_ratio):
            continue

        proposals.append(
            {
                "trail_id": chain[i]["id"],
                "position": i,
                "name": chain[i]["name"],
                "current_reversed": cur_flags[i],
                "proposed_reversed": opt_flags[i],
                "before_gap_km": round(before_m / 1000.0, 2),
                "after_gap_km": round(after_m / 1000.0, 2),
                "saved_km": round(saved_m / 1000.0, 2),
                "reason": (
                    f"Reversing '{chain[i]['name']}' reduces adjacent connector gap(s) "
                    f"from {before_m * M_TO_MILES:.2f} mi to {after_m * M_TO_MILES:.2f} mi."
                ),
            }
        )
    return proposals
