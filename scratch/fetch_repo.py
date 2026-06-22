import urllib.request
import os

repo_url = "https://raw.githubusercontent.com/RexxarCHL/library-seat-detection/master/"
files = ["seat.py", "seat_detection.py", "seat_utils.py", "background_subtractor.py", "object_detector.py"]

os.makedirs("scratch", exist_ok=True)

for file in files:
    url = repo_url + file
    dest = os.path.join("scratch", file)
    print(f"Downloading {url} to {dest}...")
    try:
        urllib.request.urlretrieve(url, dest)
        print("Success.")
    except Exception as e:
        print(f"Failed: {e}")
