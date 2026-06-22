# Local Offline Face Recognition System

Local Python face-recognition system using InsightFace embeddings, OpenCV video processing, NumPy cosine similarity, and a pickle database.

This project runs locally. It does not use cloud APIs, external recognition services, telemetry, AWS Rekognition, Google Vision, or Azure Face API.

## What It Does

- Builds a local face database from reference images.
- Generates InsightFace face embeddings locally.
- Saves the face database to `data/face_db.pkl`.
- Recognizes faces with a clean `process_frame()` function.
- Tests recognition on an MP4 video.
- Draws bounding boxes and names on output video.
- Speeds up video by running recognition every N frames.
- Uses OpenCV tracking for skipped frames.
- Runs live webcam or RTSP recognition with threaded capture.
- Optionally serves a Flask MJPEG browser preview.
- Logs known-person sightings to `data/log.csv`.

## Project Structure

```txt
local-face-recognition/
  README.md
  requirements.txt
  .gitignore
  config.py

  reference_images/
    Person_1/
      image1.jpg
      image2.jpg
    Person_2/
      image1.jpg

  data/
    face_db.pkl

  input/
    test_video.mp4

  output/
    output_annotated.mp4

  scripts/
    build_face_db.py
    inspect_face_db.py

  src/
    __init__.py
    face_model.py
    database.py
    recognizer.py
    drawing.py
    tracker.py
    video_mp4.py
    live_camera.py
    flask_stream.py
```

## Setup

Python 3.10+ is recommended.

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

Linux/Mac:

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

GPU users can replace `onnxruntime` with `onnxruntime-gpu`.

## Add Reference Images

Create one folder per person. The folder name becomes the label.

```txt
reference_images/
  Khelan/
    1.jpg
    2.jpg
  Alice/
    1.jpg
```

Supported image extensions:

```txt
.jpg, .jpeg, .png, .webp
```

Use clear face images. If an image has multiple faces, the largest face is used.

## Build Face Database

```bash
python scripts/build_face_db.py
```

Expected output:

```txt
Loaded person: Khelan, images used: 3
Loaded person: John, images used: 1
Saved database to data/face_db.pkl
Total identities: 2
```

## Inspect Face Database

```bash
python scripts/inspect_face_db.py
```

Example:

```txt
Face DB path: data/face_db.pkl
Total identities: 2
Embedding shape: (2, 512)
Names:
- Khelan
- John
```

## Run MP4 Recognition

Put your video here:

```txt
input/test_video.mp4
```

Run:

```bash
python -m src.video_mp4
```

Output:

```txt
output/output_annotated.mp4
```

## Run Live Webcam

```bash
python -m src.live_camera
```

Press `q` to quit.

Live mode uses threaded capture plus a separate recognition worker. The display always shows the newest camera frame and draws the latest recognition results, so slow face inference does not freeze the preview.

Known recognized people are logged here:

```txt
data/log.csv
```

CSV format:

```txt
time,name
2026-05-25T16:40:12,Khelan
```

Each name is logged at most once per `LOG_COOLDOWN_SECONDS`.

## Run RTSP

Edit `config.py`:

```python
LIVE_SOURCE = "rtsp://username:password@camera-ip:554/stream"
```

Then run:

```bash
python -m src.live_camera
```

Or use interactive RTSP launcher. It asks for IP, username, password, channel, and path, then encodes special password characters automatically:

```bash
python -m src.rtsp_interactive
```

If you do not know the exact RTSP path, run the probe:

```bash
python -m src.rtsp_probe
```

It tries common Hikvision, Dahua/CP Plus, Reolink, and generic RTSP paths and prints the first working URL.

For fully automatic discovery across channels 1-32 and common RTSP ports:

```bash
python -m src.rtsp_auto_discover
```

If it finds a working stream, it saves it to `config.py` as `LIVE_SOURCE`.

If guessing paths fails, ask the device through ONVIF:

```bash
python -m src.onvif_probe
```

Enable ONVIF in the NVR/camera web UI first if the probe cannot connect.

## Run Flask Browser Stream

```bash
python -m src.flask_stream
```

Open:

```txt
http://localhost:5000
```

Stream endpoint:

```txt
http://localhost:5000/video_feed
```

## Tuning

Recognition threshold:

```txt
If false positives happen, increase RECOGNITION_THRESHOLD from 0.50 to 0.55 or 0.60.
If known people are shown as Unknown, decrease RECOGNITION_THRESHOLD from 0.50 to 0.45.
```

Frame skip:

```txt
If video is slow, increase PROCESS_EVERY_N_FRAMES from 10 to 12 or 15.
If tracking is unstable, decrease PROCESS_EVERY_N_FRAMES from 10 to 5.
```

Tracker type:

```txt
KCF = faster.
CSRT = more accurate but slower.
```

Resolution:

```txt
Use LIVE_FRAME_WIDTH = 480 for good CPU speed.
Use 360 if CPU is weak.
Use 720 if accuracy is more important.
```

Model speed:

```txt
buffalo_s = faster and lighter.
buffalo_l = heavier and usually more accurate.
If MODEL_NAME changes, rebuild data/face_db.pkl.
```

## CPU And GPU

CPU mode is default in `config.py`:

```python
CTX_ID = -1
```

GPU mode:

```python
CTX_ID = 0
```

For GPU, install a compatible CUDA stack and replace `onnxruntime` with `onnxruntime-gpu`.

## Config

Main settings live in `config.py`:

```python
MODEL_NAME = "buffalo_s"
DET_SIZE = (320, 320)
CTX_ID = -1
REFERENCE_DIR = "reference_images"
FACE_DB_PATH = "data/face_db.pkl"
RECOGNITION_THRESHOLD = 0.50
PROCESS_EVERY_N_FRAMES = 10
INPUT_VIDEO_PATH = "input/test_video.mp4"
OUTPUT_VIDEO_PATH = "output/output_annotated.mp4"
LIVE_SOURCE = 0
LIVE_FRAME_WIDTH = 480
TRACKER_TYPE = "KCF"
LOG_CSV_PATH = "data/log.csv"
LOG_COOLDOWN_SECONDS = 30
RTSP_TRANSPORT = "tcp"
```

## Common Errors

`ModuleNotFoundError: cv2`

Install dependencies:

```bash
pip install -r requirements.txt
```

`TrackerKCF_create not found`

Make sure `opencv-contrib-python` is installed. If KCF is unavailable, try:

```python
TRACKER_TYPE = "CSRT"
```

`No faces found in reference image`

Use a clearer image with one visible face, good light, and minimal blur.

`face_db.pkl not found`

Build the database first:

```bash
python scripts/build_face_db.py
```

Webcam not opening

Check camera permissions, close other apps using the camera, or change:

```python
LIVE_SOURCE = 1
```

RTSP lag

Use wired network if possible, lower camera resolution, or increase frame skip:

```python
PROCESS_EVERY_N_FRAMES = 7
```

HEVC/H.265 RTSP decode errors

If you see errors such as `PPS id out of range`, `VPS does not exist`, or `SPS does not exist`, the stream is usually H.265/HEVC or packet loss over RTSP. Use TCP transport and switch the camera/NVR stream encoding to H.264 if possible.

Output video not playable

Try another player such as VLC. If needed, change codec in `src/video_mp4.py`.

InsightFace model download issue

First run may download InsightFace model files. After model files are cached locally, recognition runs offline.

## Privacy And Safety

Face recognition involves sensitive biometric data. Keep embeddings local. Do not upload images anywhere. Do not commit private face images to GitHub.

Do not use this system for security-critical authentication without liveness detection, anti-spoofing, consent handling, and privacy review.
