"""Automatic RTSP discovery for local NVR/camera devices."""

from __future__ import annotations

import re
from getpass import getpass
from pathlib import Path
from urllib.parse import quote

from src.live_camera import test_video_source
from src.rtsp_probe import candidate_paths


RTSP_PORTS = ["554", "8554", "10554"]
CHANNELS = [str(channel) for channel in range(1, 33)]


def build_url(host: str, port: str, username: str, password: str, path: str) -> str:
    """Build RTSP URL with safe credentials."""
    safe_username = quote(username, safe="")
    safe_password = quote(password, safe="")
    return f"rtsp://{safe_username}:{safe_password}@{host}:{port}/{path.lstrip('/')}"


def build_candidates(host: str, username: str, password: str) -> list[str]:
    """Build many likely RTSP URLs."""
    urls: list[str] = []
    seen: set[str] = set()

    for port in RTSP_PORTS:
        for channel in CHANNELS:
            for path in candidate_paths(channel):
                url = build_url(host, port, username, password, path)
                if url not in seen:
                    seen.add(url)
                    urls.append(url)

    return urls


def save_live_source(url: str, config_path: str = "config.py") -> None:
    """Write discovered RTSP URL into config.py."""
    path = Path(config_path)
    text = path.read_text(encoding="utf-8")
    new_text = re.sub(
        r'^LIVE_SOURCE\s*=\s*.*$',
        f'LIVE_SOURCE = "{url}"',
        text,
        flags=re.MULTILINE,
    )
    if new_text == text:
        new_text += f'\nLIVE_SOURCE = "{url}"\n'
    path.write_text(new_text, encoding="utf-8")


def main() -> None:
    """Try common RTSP URLs until one returns frames."""
    print("Automatic RTSP discovery")
    host = input("Camera/NVR IP [192.168.2.51]: ").strip() or "192.168.2.51"
    username = input("Username [Khelan]: ").strip() or "Khelan"
    show_password = (input("Show password while typing? [y]: ").strip().lower() or "y") == "y"
    password = input("Password: ") if show_password else getpass("Password: ")

    if not password:
        raise ValueError("password is required")

    urls = build_candidates(host, username, password)
    print(f"Trying {len(urls)} RTSP candidates. This may take several minutes.")

    for index, url in enumerate(urls, start=1):
        print(f"[{index}/{len(urls)}] {url}")
        if test_video_source(url, timeout_seconds=3.0):
            print("\nFOUND WORKING RTSP URL:")
            print(url)
            save_live_source(url)
            print("\nSaved to config.py as LIVE_SOURCE.")
            print("Run: python -m src.live_camera")
            return

    print("\nNo working RTSP URL found.")
    print("Most likely causes:")
    print("1. RTSP disabled")
    print("2. User has no remote live-view permission")
    print("3. Stream codec is H.265/HEVC instead of H.264")
    print("4. Device uses a vendor-specific RTSP path not in common patterns")
    print("5. Device/NVR blocks RTSP for this user")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Error: {exc}")
        raise SystemExit(1) from exc
