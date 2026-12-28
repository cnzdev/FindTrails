"""One-tap share link + QR via a free no-account file host (issue #5).

Upload happens ONLY on explicit user action (the consent dialog in
the UI, ``confirm: true`` on the API). The file goes to a third-party
host; anyone with the link can download it until it expires. That is
disclosed before upload, never silent.

Hosts are abstracted so the provider can be swapped when one dies or
changes terms (the 0x0.st lesson):
- Primary: Litterbox (catbox.moe's temporary host) — no account,
  caller-chosen expiry 1/12/24/72 hours, direct file URL.
- Fallback: Gofile guest upload — no account, download page,
  ~10 days of inactivity before deletion.

Returned URLs are validated against an allowlist of hostnames before
they are shown/QR-encoded, so a compromised or spoofed response
cannot turn the QR code into an arbitrary link. QR codes are
generated locally with segno (pure Python, BSD-3-Clause); no
third-party QR service ever sees the link.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import tempfile
import threading
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

import httpx

from app.share import ShareError, sanitize_share_filename

MAX_LINK_UPLOAD_BYTES = 25 * 1024 * 1024
UPLOAD_TIMEOUT_S = 60.0
EXPIRY_CHOICES_H = (1, 12, 24, 72)
DEFAULT_EXPIRY_H = 72

LITTERBOX_API = "https://litterbox.catbox.moe/resources/internals/api.php"
GOFILE_SERVERS_API = "https://api.gofile.io/servers"

_ALLOWED_LINK_HOSTS = {
    "litter.catbox.moe",
    "files.catbox.moe",
    "gofile.io",
    "www.gofile.io",
}

USER_AGENT = "FindTrails share-link (desktop app; user-initiated upload)"


def validate_link_url(url: str) -> str:
    """Return url if https + allowlisted host, else raise ShareError."""
    parsed = urlparse(str(url or "").strip())
    if parsed.scheme != "https" or parsed.hostname not in _ALLOWED_LINK_HOSTS:
        raise ShareError("Upload host returned an unexpected link — not sharing it.")
    return parsed.geturl()


def bundle_for_link(
    manifest: dict[str, Any], paths: list[Path]
) -> tuple[str, bytes]:
    """One uploadable file: the single staged file, or a .zip of many.

    A trip stages one GPX per trail; a friend needs one link, so
    multi-file shares are zipped (stored, GPX compresses poorly
    enough that level choice is not worth CPU here — use deflate
    level 1 like bulk export).
    """
    if len(paths) == 1:
        data = paths[0].read_bytes()
        name = manifest["files"][0]["name"]
    else:
        title = sanitize_share_filename(
            f"{manifest.get('title') or 'findtrails-trip'}.zip"
        )
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
            for entry, path in zip(manifest["files"], paths):
                zf.write(path, arcname=entry["name"])
        data = buf.getvalue()
        name = title
    if len(data) > MAX_LINK_UPLOAD_BYTES:
        raise ShareError(
            f"Too large for a share link "
            f"({MAX_LINK_UPLOAD_BYTES // (1024 * 1024)} MB max) — "
            "use Copy file or Download instead."
        )
    return name, data


def _client() -> httpx.Client:
    return httpx.Client(
        timeout=UPLOAD_TIMEOUT_S,
        headers={"User-Agent": USER_AGENT},
        follow_redirects=False,
    )


def upload_litterbox(
    name: str, data: bytes, expiry_h: int,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    if expiry_h not in EXPIRY_CHOICES_H:
        raise ShareError("Expiry must be 1, 12, 24, or 72 hours.")
    own = client is None
    client = client or _client()
    try:
        resp = client.post(
            LITTERBOX_API,
            data={"reqtype": "fileupload", "time": f"{expiry_h}h"},
            files={"fileToUpload": (name, data)},
        )
    except httpx.HTTPError as exc:
        raise ShareError(f"Litterbox upload failed: {exc}") from exc
    finally:
        if own:
            client.close()
    if resp.status_code != 200:
        raise ShareError(f"Litterbox upload failed (HTTP {resp.status_code}).")
    url = validate_link_url(resp.text.strip().splitlines()[0] if resp.text.strip() else "")
    return {
        "url": url,
        "host": "Litterbox",
        "expiry_hours": expiry_h,
        "expiry_label": f"Expires in {expiry_h} hour" + ("s" if expiry_h != 1 else ""),
    }


def upload_gofile(
    name: str, data: bytes, expiry_h: int = DEFAULT_EXPIRY_H,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    own = client is None
    client = client or _client()
    try:
        servers = client.get(GOFILE_SERVERS_API)
        servers.raise_for_status()
        server = servers.json()["data"]["servers"][0]["name"]
        if not str(server).replace("-", "").isalnum():
            raise ShareError("Gofile returned an unexpected server name.")
        resp = client.post(
            f"https://{server}.gofile.io/contents/uploadfile",
            files={"file": (name, data)},
        )
        resp.raise_for_status()
        page = resp.json()["data"]["downloadPage"]
    except ShareError:
        raise
    except Exception as exc:
        raise ShareError(f"Gofile upload failed: {exc}") from exc
    finally:
        if own:
            client.close()
    return {
        "url": validate_link_url(page),
        "host": "Gofile",
        "expiry_hours": None,
        "expiry_label": "Expires after ~10 days without a download",
    }


HOSTS: list[Callable[..., dict[str, Any]]] = [upload_litterbox, upload_gofile]


def create_share_link(
    manifest: dict[str, Any], paths: list[Path],
    expiry_h: int = DEFAULT_EXPIRY_H,
    hosts: list[Callable[..., dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Upload the staged share; primary host, then fallback.

    Returns link info + locally generated QR (SVG data URI).
    """
    name, data = bundle_for_link(manifest, paths)
    errors: list[str] = []
    for host_fn in (hosts if hosts is not None else HOSTS):
        try:
            result = host_fn(name, data, expiry_h)
            break
        except ShareError as exc:
            errors.append(str(exc))
    else:
        raise ShareError(
            "Could not create a share link (" + "; ".join(errors) + "). "
            "Use Copy file or Download instead."
        )
    result["filename"] = name
    result["size"] = len(data)
    result["qr_svg_data_uri"] = qr_svg_data_uri(result["url"])
    return result


def qr_svg_data_uri(url: str) -> str:
    """Local QR code as an SVG data URI (segno, error level M)."""
    import segno

    buf = io.BytesIO()
    segno.make(url, error="m").save(
        buf, kind="svg", scale=6, border=2, dark="#0f172a", light="#ffffff"
    )
    return "data:image/svg+xml;base64," + base64.b64encode(buf.getvalue()).decode()


# ------------------------------------------------------- re-share registry
# Every successful upload is remembered locally (URL, host, expiry, and a
# content fingerprint of exactly what was uploaded). Re-opening "Share link"
# for the SAME content offers the still-live link instead of uploading the
# GPS data to a third party again; if the subject (trip/trail) changed since,
# the old link is flagged as pointing to an OLDER version. Nothing here talks
# to the network except the optional liveness probe below.

LINKS_FILE: Path | None = None  # tests may override; default lives beside shares/
REUSE_MIN_REMAINING_S = 15 * 60  # never offer a link about to die
GOFILE_ASSUMED_TTL_S = 9 * 24 * 3600  # Gofile: ~10 days w/o download; be conservative
MAX_LINK_RECORDS = 300
LIVENESS_TIMEOUT_S = 4.0
_REG_LOCK = threading.Lock()


def _links_file() -> Path:
    if LINKS_FILE is not None:
        return LINKS_FILE
    from app import share as _share

    return Path(_share.SHARES_DIR).parent / "share_links.json"


def staged_content_hash(manifest: dict[str, Any], paths: list[Path]) -> str:
    """Deterministic fingerprint of a staged share's files (names + bytes).

    Hashes the staged files rather than the upload bundle, because a .zip
    bundle embeds timestamps and would never match across re-shares.
    """
    h = hashlib.sha256()
    for entry, path in zip(manifest.get("files") or [], paths):
        h.update(str(entry.get("name") or "").encode("utf-8"))
        h.update(b"\0")
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def _load_records() -> list[dict[str, Any]]:
    try:
        data = json.loads(_links_file().read_text(encoding="utf-8"))
    except Exception:
        return []
    recs = data.get("links") if isinstance(data, dict) else None
    return [r for r in (recs or []) if isinstance(r, dict) and r.get("id") and r.get("url")]


def _save_records(records: list[dict[str, Any]]) -> None:
    path = _links_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix="share_links.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump({"version": 1, "links": records[-MAX_LINK_RECORDS:]}, fh)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _alive(rec: dict[str, Any], now: float, margin_s: float = 0.0) -> bool:
    exp = rec.get("expires_at")
    return isinstance(exp, (int, float)) and exp - now > margin_s


def _remaining_label(rec: dict[str, Any], now: float) -> str:
    secs = max(0, int((rec.get("expires_at") or now) - now))
    if rec.get("host") == "Gofile":
        days = max(1, round(secs / 86400))
        return f"Live for roughly {days} more day{'s' if days != 1 else ''} (Gofile deletes after ~10 days without a download)"
    hours, rem = divmod(secs, 3600)
    mins = rem // 60
    if hours >= 24:
        d, h = divmod(hours, 24)
        return f"Expires in {d} d {h} h"
    if hours:
        return f"Expires in {hours} h {mins} m"
    return f"Expires in {max(1, mins)} min"


def _public(rec: dict[str, Any], now: float, with_qr: bool = False) -> dict[str, Any]:
    out = {
        "id": rec["id"],
        "url": rec["url"],
        "host": rec.get("host"),
        "filename": rec.get("filename"),
        "title": rec.get("title"),
        "subject": rec.get("subject"),
        "created_at": rec.get("created_at"),
        "expires_at": rec.get("expires_at"),
        "remaining_s": max(0, int((rec.get("expires_at") or now) - now)),
        "expiry_label": _remaining_label(rec, now),
    }
    if with_qr:
        out["qr_svg_data_uri"] = qr_svg_data_uri(rec["url"])
    return out


def record_share_link(
    manifest: dict[str, Any], paths: list[Path], result: dict[str, Any],
    now: float | None = None,
) -> dict[str, Any]:
    """Remember a successful upload so later shares can reuse it."""
    now = time.time() if now is None else now
    hours = result.get("expiry_hours")
    expires_at = now + (int(hours) * 3600 if hours else GOFILE_ASSUMED_TTL_S)
    rec = {
        "id": uuid.uuid4().hex[:16],
        "url": validate_link_url(result["url"]),
        "host": result.get("host"),
        "filename": result.get("filename"),
        "size": result.get("size"),
        "title": manifest.get("title") or "",
        "subject": manifest.get("subject"),
        "content_hash": staged_content_hash(manifest, paths),
        "created_at": now,
        "expires_at": expires_at,
    }
    with _REG_LOCK:
        records = [r for r in _load_records() if _alive(r, now)]
        records.append(rec)
        _save_records(records)
    return rec


def find_reusable_links(
    manifest: dict[str, Any], paths: list[Path], now: float | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Live links for this exact content ("exact") and for an older version
    of the same subject ("older"). Exact matches need >= 15 min left."""
    now = time.time() if now is None else now
    content_hash = staged_content_hash(manifest, paths)
    subject = manifest.get("subject")
    exact: list[dict[str, Any]] = []
    older: list[dict[str, Any]] = []
    with _REG_LOCK:
        records = _load_records()
    for rec in records:
        if rec.get("content_hash") == content_hash:
            if _alive(rec, now, REUSE_MIN_REMAINING_S):
                exact.append(rec)
        elif subject and rec.get("subject") == subject and _alive(rec, now):
            older.append(rec)
    exact.sort(key=lambda r: r.get("expires_at") or 0, reverse=True)
    older.sort(key=lambda r: r.get("created_at") or 0, reverse=True)
    return {"exact": exact, "older": older}


def public_reusable_links(
    manifest: dict[str, Any], paths: list[Path], now: float | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Public-safe view (with local SVG QR data URIs) of live exact & older links."""
    ts = time.time() if now is None else now
    found = find_reusable_links(manifest, paths, now=ts)
    return {
        "exact": [_public(r, ts, with_qr=True) for r in found["exact"]],
        "older": [_public(r, ts, with_qr=True) for r in found["older"]],
    }


def create_or_reuse_share_link(
    manifest: dict[str, Any],
    paths: list[Path],
    expiry_h: int = DEFAULT_EXPIRY_H,
    *,
    force_new: bool = False,
    hosts: list[Callable[..., dict[str, Any]]] | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    """Reuse an unexpired exact-match upload unless ``force_new`` is set;
    otherwise upload to a host and record the new link in the local registry."""
    ts = time.time() if now is None else now
    if not force_new:
        exact = find_reusable_links(manifest, paths, now=ts)["exact"]
        if exact:
            pub = _public(exact[0], ts, with_qr=True)
            pub["reused"] = True
            return pub
    created = create_share_link(manifest, paths, expiry_h=expiry_h, hosts=hosts)
    rec = record_share_link(manifest, paths, created, now=ts)
    pub = _public(rec, ts, with_qr=True)
    pub.update(
        {
            "size": created.get("size"),
            "expiry_hours": created.get("expiry_hours"),
            "reused": False,
        }
    )
    return pub


def verify_or_forget_link(
    link_id: str, now: float | None = None, client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Check clock expiry + remote HEAD liveness; forget & report if dead."""
    ts = time.time() if now is None else now
    with _REG_LOCK:
        rec = next((r for r in _load_records() if r.get("id") == link_id), None)
    if rec is None:
        return {"alive": False, "reason": "not_found"}
    if not _alive(rec, ts):
        forget_link(link_id)
        return {"alive": False, "reason": "expired"}
    remote = probe_link_alive(rec, client=client)
    if remote is False:
        forget_link(link_id)
        return {"alive": False, "reason": "remote_gone"}
    return {
        "alive": True,
        "probed": remote is True,
        "link": _public(rec, ts, with_qr=True),
    }


def list_active_links(subject_prefix: str = "", now: float | None = None) -> list[dict[str, Any]]:
    now = time.time() if now is None else now
    with _REG_LOCK:
        records = _load_records()
    return [
        _public(r, now)
        for r in records
        if _alive(r, now) and str(r.get("subject") or "").startswith(subject_prefix)
    ]


def forget_link(link_id: str) -> bool:
    """Drop a link from the LOCAL list (the host keeps the file until expiry)."""
    with _REG_LOCK:
        records = _load_records()
        kept = [r for r in records if r.get("id") != link_id]
        if len(kept) == len(records):
            return False
        _save_records(kept)
    return True


def probe_link_alive(rec: dict[str, Any], client: httpx.Client | None = None) -> bool | None:
    """True/False if the host clearly says so, None when unknown.

    Only Litterbox serves the file directly (a HEAD is cheap and exact);
    Gofile serves an app page, so its liveness can't be probed cheaply.
    """
    if rec.get("host") != "Litterbox":
        return None
    url = validate_link_url(rec.get("url") or "")
    own = client is None
    client = client or httpx.Client(
        timeout=LIVENESS_TIMEOUT_S, headers={"User-Agent": USER_AGENT}, follow_redirects=False
    )
    try:
        resp = client.head(url)
    except httpx.HTTPError:
        return None
    finally:
        if own:
            client.close()
    if resp.status_code in (404, 410):
        return False
    if 200 <= resp.status_code < 300:
        return True
    return None
