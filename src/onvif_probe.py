"""Get RTSP stream URIs from an ONVIF-compatible NVR/camera."""

from __future__ import annotations

import base64
import hashlib
import os
from datetime import datetime, timezone
from getpass import getpass
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit, urlunsplit
from urllib.request import Request, urlopen
from xml.etree import ElementTree as ET


SOAP_NS = "http://www.w3.org/2003/05/soap-envelope"
WSSE_NS = (
    "http://docs.oasis-open.org/wss/2004/01/"
    "oasis-200401-wss-wssecurity-secext-1.0.xsd"
)
WSU_NS = (
    "http://docs.oasis-open.org/wss/2004/01/"
    "oasis-200401-wss-wssecurity-utility-1.0.xsd"
)
TT_NS = "http://www.onvif.org/ver10/schema"
TDS_NS = "http://www.onvif.org/ver10/device/wsdl"
TRT_NS = "http://www.onvif.org/ver10/media/wsdl"


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _find_text(root: ET.Element, name: str) -> str | None:
    for element in root.iter():
        if _local_name(element.tag) == name and element.text:
            return element.text.strip()
    return None


def _find_all(root: ET.Element, name: str) -> list[ET.Element]:
    return [element for element in root.iter() if _local_name(element.tag) == name]


def _wsse_header(username: str, password: str) -> str:
    nonce = os.urandom(16)
    created = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    digest = base64.b64encode(
        hashlib.sha1(nonce + created.encode("utf-8") + password.encode("utf-8")).digest()
    ).decode("ascii")
    nonce_b64 = base64.b64encode(nonce).decode("ascii")

    return f"""
    <s:Header>
      <wsse:Security s:mustUnderstand="1">
        <wsse:UsernameToken>
          <wsse:Username>{username}</wsse:Username>
          <wsse:Password Type="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-username-token-profile-1.0#PasswordDigest">{digest}</wsse:Password>
          <wsse:Nonce EncodingType="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-soap-message-security-1.0#Base64Binary">{nonce_b64}</wsse:Nonce>
          <wsu:Created>{created}</wsu:Created>
        </wsse:UsernameToken>
      </wsse:Security>
    </s:Header>
"""


def _soap(body: str, username: str, password: str) -> bytes:
    envelope = f"""<?xml version="1.0" encoding="utf-8"?>
<s:Envelope xmlns:s="{SOAP_NS}" xmlns:wsse="{WSSE_NS}" xmlns:wsu="{WSU_NS}" xmlns:tt="{TT_NS}" xmlns:tds="{TDS_NS}" xmlns:trt="{TRT_NS}">
{_wsse_header(username, password)}
  <s:Body>
{body}
  </s:Body>
</s:Envelope>
"""
    return envelope.encode("utf-8")


def _post_soap(url: str, body: str, username: str, password: str) -> ET.Element:
    request = Request(
        url,
        data=_soap(body, username, password),
        headers={"Content-Type": "application/soap+xml; charset=utf-8"},
        method="POST",
    )
    with urlopen(request, timeout=15) as response:
        payload = response.read()
    root = ET.fromstring(payload)
    fault = _find_text(root, "Text") or _find_text(root, "Reason")
    if fault:
        raise RuntimeError(f"ONVIF fault: {fault}")
    return root


def _credential_url(rtsp_url: str, username: str, password: str) -> str:
    parts = urlsplit(rtsp_url)
    safe_username = quote(username, safe="")
    safe_password = quote(password, safe="")
    netloc = parts.hostname or ""
    if parts.port:
        netloc = f"{netloc}:{parts.port}"
    netloc = f"{safe_username}:{safe_password}@{netloc}"
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


def get_media_xaddr(device_service_url: str, username: str, password: str) -> str:
    body = """
    <tds:GetCapabilities>
      <tds:Category>Media</tds:Category>
    </tds:GetCapabilities>
"""
    root = _post_soap(device_service_url, body, username, password)
    media = None
    for element in root.iter():
        if _local_name(element.tag) == "Media":
            media = element
            break
    if media is None:
        raise RuntimeError("ONVIF Media capability not found")

    xaddr = _find_text(media, "XAddr")
    if not xaddr:
        raise RuntimeError("ONVIF Media XAddr not found")
    return xaddr


def get_profiles(media_xaddr: str, username: str, password: str) -> list[tuple[str, str]]:
    body = """
    <trt:GetProfiles />
"""
    root = _post_soap(media_xaddr, body, username, password)
    profiles: list[tuple[str, str]] = []
    for profile in _find_all(root, "Profiles"):
        token = profile.attrib.get("token")
        name = _find_text(profile, "Name") or token or "unknown"
        if token:
            profiles.append((token, name))
    return profiles


def get_stream_uri(
    media_xaddr: str,
    username: str,
    password: str,
    profile_token: str,
) -> str:
    body = f"""
    <trt:GetStreamUri>
      <trt:StreamSetup>
        <tt:Stream>RTP-Unicast</tt:Stream>
        <tt:Transport>
          <tt:Protocol>RTSP</tt:Protocol>
        </tt:Transport>
      </trt:StreamSetup>
      <trt:ProfileToken>{profile_token}</trt:ProfileToken>
    </trt:GetStreamUri>
"""
    root = _post_soap(media_xaddr, body, username, password)
    uri = _find_text(root, "Uri")
    if not uri:
        raise RuntimeError(f"RTSP URI not found for profile {profile_token}")
    return uri


def main() -> None:
    print("ONVIF RTSP URI probe")
    host = input("Camera/NVR IP [192.168.2.51]: ").strip() or "192.168.2.51"
    http_port = input("HTTP port [80]: ").strip() or "80"
    username = input("Username: ").strip()
    show_password = (input("Show password while typing? [y]: ").strip().lower() or "y") == "y"
    password = input("Password: ") if show_password else getpass("Password: ")

    if not username or not password:
        raise ValueError("username and password are required")

    device_service_url = f"http://{host}:{http_port}/onvif/device_service"
    print(f"\nQuerying: {device_service_url}")

    media_xaddr = get_media_xaddr(device_service_url, username, password)
    print(f"Media service: {media_xaddr}")

    profiles = get_profiles(media_xaddr, username, password)
    if not profiles:
        raise RuntimeError("No ONVIF media profiles found")

    print("\nStream URIs:")
    for token, name in profiles:
        uri = get_stream_uri(media_xaddr, username, password, token)
        print(f"\nProfile: {name}")
        print(f"Raw: {uri}")
        if uri.lower().startswith("rtsp://"):
            print(f"With login: {_credential_url(uri, username, password)}")


if __name__ == "__main__":
    try:
        main()
    except (HTTPError, URLError) as exc:
        print(f"Connection error: {exc}")
        print("Enable ONVIF in NVR web UI or check HTTP port.")
        raise SystemExit(1) from exc
    except Exception as exc:
        print(f"Error: {exc}")
        raise SystemExit(1) from exc
