"""Probe common RTSP URL patterns for an NVR/camera."""

from __future__ import annotations

from getpass import getpass
from urllib.parse import quote

from src.live_camera import test_video_source


def build_url(host: str, port: str, username: str, password: str, path: str) -> str:
    """Build RTSP URL with safe credential encoding."""
    safe_username = quote(username, safe="")
    safe_password = quote(password, safe="")
    return f"rtsp://{safe_username}:{safe_password}@{host}:{port}/{path.lstrip('/')}"


def candidate_paths(channel: str) -> list[str]:
    """Return common RTSP paths for one channel."""
    channel_int = int(channel)
    channel_no_zero = str(channel_int)
    channel_2 = f"{channel_int:02d}"

    return [
        f"Streaming/Channels/{channel_int}01",
        f"Streaming/Channels/{channel_int}02",
        f"Streaming/Channels/{channel_2}01",
        f"Streaming/Channels/{channel_2}02",
        f"ch{channel_no_zero}/main/av_stream",
        f"ch{channel_no_zero}/sub/av_stream",
        f"ch{channel_2}/main/av_stream",
        f"ch{channel_2}/sub/av_stream",
        f"cam/realmonitor?channel={channel_int}&subtype=0",
        f"cam/realmonitor?channel={channel_int}&subtype=1",
        f"h264Preview_{channel_2}_main",
        f"h264Preview_{channel_2}_sub",
        f"live/ch{channel_2}_0",
        f"live/ch{channel_2}_1",
        f"channel{channel_int}",
        f"stream{channel_int}",
        "stream1",
        "live",
    ]


def main() -> None:
    """Prompt for RTSP details and probe likely URL paths."""
    print("RTSP probe")
    host = input("Camera/NVR IP: ").strip()
    port = input("RTSP port [554]: ").strip() or "554"
    username = input("Username: ").strip()
    show_password = (input("Show password while typing? [y]: ").strip().lower() or "y") == "y"
    if show_password:
        password = input("Password: ")
    else:
        password = getpass("Password: ")
    channel = input("Channel number [1]: ").strip() or "1"

    if not host or not username or not password:
        raise ValueError("IP, username, and password are required")

    print("\nTrying common paths. This can take a few minutes.\n")
    for path in candidate_paths(channel):
        url = build_url(host, port, username, password, path)
        print(f"Trying: {url}")
        if test_video_source(url, timeout_seconds=5.0):
            print("\nFOUND WORKING RTSP URL:")
            print(url)
            print("\nUse this in config.py as LIVE_SOURCE.")
            return

    print("\nNo working URL found.")
    print("Concrete next checks:")
    print("1. Login to NVR web page and confirm channel is Online.")
    print("2. Confirm user has Live View / Remote Preview permission.")
    print("3. Confirm RTSP is enabled on port 554.")
    print("4. Set stream codec to H.264, not H.265/HEVC.")
    print("5. Get RTSP path from NVR web UI or vendor manual.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Error: {exc}")
        raise SystemExit(1) from exc
