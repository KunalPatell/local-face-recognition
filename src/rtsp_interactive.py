"""Interactive RTSP launcher that safely builds URLs from user input."""

from __future__ import annotations

from getpass import getpass
from urllib.parse import quote

from src.live_camera import run_live, test_video_source


COMMON_PATHS = {
    "1": ("Hikvision channel main", "Streaming/Channels/{channel}01"),
    "2": ("Hikvision channel sub", "Streaming/Channels/{channel}02"),
    "3": ("Old NVR sub", "ch{channel}/sub/av_stream"),
    "4": ("Old NVR main", "ch{channel}/main/av_stream"),
    "5": ("Dahua/CP Plus main", "cam/realmonitor?channel={channel}&subtype=0"),
    "6": ("Dahua/CP Plus sub", "cam/realmonitor?channel={channel}&subtype=1"),
}


def _ask_path(channel: str) -> str:
    print("\nChoose RTSP path:")
    for key, (label, template) in COMMON_PATHS.items():
        print(f"{key}. {label}: /{template.format(channel=channel)}")
    print("7. Custom path")

    choice = input("Choice [3]: ").strip() or "3"
    if choice == "7":
        path = input("Custom path, without starting slash: ").strip().lstrip("/")
        if not path:
            raise ValueError("custom path cannot be empty")
        return path

    if choice not in COMMON_PATHS:
        raise ValueError(f"unknown choice: {choice}")

    return COMMON_PATHS[choice][1].format(channel=channel)


def build_rtsp_url(
    host: str,
    username: str,
    password: str,
    path: str,
    port: str = "554",
) -> str:
    """Build an RTSP URL with special characters safely encoded."""
    safe_username = quote(username, safe="")
    safe_password = quote(password, safe="")
    safe_path = path.lstrip("/")
    return f"rtsp://{safe_username}:{safe_password}@{host}:{port}/{safe_path}"


def main() -> None:
    """Prompt for RTSP details, test connection, then run recognition."""
    print("Interactive RTSP live recognition")
    host = input("Camera/NVR IP [192.168.2.51]: ").strip() or "192.168.2.51"
    port = input("RTSP port [554]: ").strip() or "554"
    username = input("Username: ").strip()
    show_password = (input("Show password while typing? [y]: ").strip().lower() or "y") == "y"
    if show_password:
        password = input("Password: ")
    else:
        password = getpass("Password: ")
    channel = input("Channel number [14]: ").strip() or "14"

    if not username:
        raise ValueError("username cannot be empty")
    if not password:
        raise ValueError("password cannot be empty")

    path = _ask_path(channel)
    url = build_rtsp_url(host, username, password, path, port)

    print("\nTesting RTSP source...")
    print(f"URL: {url}")
    if not test_video_source(url, timeout_seconds=10.0):
        print("Could not read frames. Try another path/channel or check RTSP/live-view permission.")
        return

    print("RTSP works. Starting live recognition. Press q to quit.")
    run_live(url)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Error: {exc}")
        raise SystemExit(1) from exc
