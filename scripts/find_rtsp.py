"""Probe an IP camera for its RTSP stream URI via ONVIF."""

from __future__ import annotations

import sys
from urllib.parse import quote

from onvif import ONVIFCamera

IP = "192.168.2.51"
USER = "Khelan"
PASS = "abcd1234"

ONVIF_PORTS = (80, 8000, 8899, 2020, 8080, 8899)


def inject_credentials(uri: str, user: str, password: str) -> str:
    """Insert URL-encoded credentials into an RTSP URI if not already present."""
    if "@" in uri.split("://", 1)[-1]:
        return uri
    scheme, rest = uri.split("://", 1)
    return f"{scheme}://{quote(user, safe='')}:{quote(password, safe='')}@{rest}"


def probe() -> None:
    last_error: Exception | None = None
    for port in ONVIF_PORTS:
        try:
            print(f"trying ONVIF on {IP}:{port} ...")
            cam = ONVIFCamera(IP, port, USER, PASS)
            media = cam.create_media_service()
            profiles = media.GetProfiles()
            print(f"connected. {len(profiles)} profile(s) found")
            for profile in profiles:
                req = media.create_type("GetStreamUri")
                req.ProfileToken = profile.token
                req.StreamSetup = {
                    "Stream": "RTP-Unicast",
                    "Transport": {"Protocol": "RTSP"},
                }
                uri = media.GetStreamUri(req).Uri
                full = inject_credentials(uri, USER, PASS)
                print(f"  profile={profile.Name} token={profile.token}")
                print(f"  RTSP : {uri}")
                print(f"  AUTH : {full}")
            return
        except Exception as exc:
            last_error = exc
            print(f"  fail: {exc}")
    print("ONVIF probe failed on all ports.")
    if last_error is not None:
        print(f"last error: {last_error}")
    sys.exit(1)


if __name__ == "__main__":
    probe()
