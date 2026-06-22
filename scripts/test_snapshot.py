"""Test Hikvision ISAPI snapshot endpoint with Digest auth."""

from __future__ import annotations

import sys
import time

import requests
from requests.auth import HTTPDigestAuth, HTTPBasicAuth

IP = "192.168.2.51"
USER = "Khelan"
PASS = "abcd1234"

ENDPOINTS = (
    "/ISAPI/Streaming/channels/101/picture",
    "/ISAPI/Streaming/channels/102/picture",
    "/ISAPI/Streaming/channels/1/picture",
    "/Streaming/channels/101/picture",
    "/cgi-bin/snapshot.cgi",
)


def test(endpoint: str) -> bool:
    url = f"http://{IP}{endpoint}"
    for auth_name, auth in (("digest", HTTPDigestAuth(USER, PASS)),
                            ("basic", HTTPBasicAuth(USER, PASS))):
        try:
            t0 = time.time()
            r = requests.get(url, auth=auth, timeout=10, stream=False)
            dt = time.time() - t0
            ctype = r.headers.get("Content-Type", "")
            print(f"  [{auth_name}] {r.status_code} {ctype} len={len(r.content)} {dt:.2f}s")
            if r.status_code == 200 and ("image" in ctype.lower() or len(r.content) > 2000):
                with open("snapshot_test.jpg", "wb") as f:
                    f.write(r.content)
                print(f"  saved snapshot_test.jpg ({len(r.content)} bytes)")
                return True
        except Exception as exc:
            print(f"  [{auth_name}] error: {exc}")
    return False


def main() -> None:
    for ep in ENDPOINTS:
        print(f"trying http://{IP}{ep}")
        if test(ep):
            print(f"\nWORKING ENDPOINT: http://{IP}{ep}")
            sys.exit(0)
    print("\nno working snapshot endpoint")
    sys.exit(1)


if __name__ == "__main__":
    main()
