import urllib.request
import json
import os

def fetch_dir(path=""):
    url = f"https://api.github.com/repos/ChallengersRing/SeatSight/contents/{path}"
    headers = {"User-Agent": "Mozilla/5.0"}
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req) as response:
            items = json.loads(response.read().decode())
            for item in items:
                if item["type"] == "dir":
                    fetch_dir(item["path"])
                elif item["type"] == "file" and item["name"].endswith(".py") or item["name"] == "README.md":
                    download_file(item["path"], item["download_url"])
    except Exception as e:
        print(f"Error fetching dir {path}: {e}")

def download_file(path, download_url):
    dest = os.path.join("scratch", "seatsight", path)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print(f"Downloading {path}...")
    try:
        urllib.request.urlretrieve(download_url, dest)
    except Exception as e:
        print(f"Failed: {e}")

fetch_dir()
