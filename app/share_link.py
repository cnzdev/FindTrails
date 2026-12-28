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
import io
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
