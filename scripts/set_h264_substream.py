"""Switch Hikvision sub-stream (channel 102) videoCodecType from H.265 to H.264."""

from __future__ import annotations

import re
import sys

import requests
from requests.auth import HTTPDigestAuth

IP = "192.168.2.51"
USER = "Khelan"
PASS = "abcd1234"
CHANNEL = "102"

BASE = f"http://{IP}/ISAPI/Streaming/channels/{CHANNEL}"


def main() -> None:
    auth = HTTPDigestAuth(USER, PASS)

    print(f"GET  {BASE}")
    r = requests.get(BASE, auth=auth, timeout=10)
    if r.status_code != 200:
        print(f"GET failed: {r.status_code}")
        sys.exit(1)
    xml = r.text
    m = re.search(r"<videoCodecType>([^<]+)</videoCodecType>", xml)
    if not m:
        print("videoCodecType tag not found in XML")
        sys.exit(1)
    current = m.group(1)
    print(f"current codec: {current}")

    if current == "H.264":
        print("already H.264, nothing to change")
        sys.exit(0)

    new_xml = xml.replace(
        f"<videoCodecType>{current}</videoCodecType>",
        "<videoCodecType>H.264</videoCodecType>",
    )

    print(f"PUT  {BASE}")
    r = requests.put(
        BASE,
        data=new_xml.encode("utf-8"),
        headers={"Content-Type": "application/xml"},
        auth=auth,
        timeout=15,
    )
    print(f"status: {r.status_code}")
    print(r.text[:500])

    print("\nverifying ...")
    r = requests.get(BASE, auth=auth, timeout=10)
    m2 = re.search(r"<videoCodecType>([^<]+)</videoCodecType>", r.text)
    print(f"now codec: {m2.group(1) if m2 else '?'}")


if __name__ == "__main__":
    main()
