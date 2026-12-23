# DriveIQ Camera AI prototype

This is a starter integration for an existing DriveIQ web app.

## Architecture

USB webcam or built-in camera -> browser camera permission -> JPEG frame -> FastAPI service -> YOLO object detector -> JSON detections and annotated image -> DriveIQ frontend.

The sample does not automatically save learner data to your existing database. After the AI endpoint returns JSON, connect the `driveiq-ai-result` event or the returned response to your existing authenticated backend/database write operation.

## Hardware

- Laptop or desktop computer capable of running Python and the AI model.
- Built-in camera or USB UVC webcam (720p is sufficient for a first test; 1080p is preferable).
- Stable camera mount/tripod. For vehicle tests, use a secure, non-obstructive mount and install it while parked.
- Reliable power and internet/local network as required.

The USB webcam connects directly to the laptop by USB. No GPIO wiring is required.

## Setup

1. Install Python 3.10 or 3.11.
2. Open a terminal in this folder.
3. Create a virtual environment:

   Windows:
   `py -m venv .venv`
   `.venv\\Scripts\\activate`

   macOS/Linux:
   `python3 -m venv .venv`
   `source .venv/bin/activate`

4. Install packages:

   `pip install -r requirements.txt`

5. Start the API:

   `uvicorn main:app --reload --host 127.0.0.1 --port 8000`

6. Open `camera-widget.html` through a local development server or your HTTPS DriveIQ site. For example, use VS Code Live Server or serve it from your existing frontend.
7. Allow camera access, select Start camera, then Analyze frame.

The first run downloads the YOLO model weights and may take a few minutes.

## Connect to your existing DriveIQ app

- Put the camera widget into an instructor-only "Camera AI" or "Session Analysis" screen.
- Pass the authenticated learner ID and active assessment ID instead of the demo IDs.
- Change `API_BASE` in `camera-widget.html` to the deployed AI API address.
- After a successful response, send the `detections`, `observations`, timestamp, learner ID and assessment ID to your existing authenticated backend.
- Store the result under that assessment. Enforce school-level access on the server/database; do not trust IDs supplied by the browser alone.

The demo CORS origins are local development origins. Add your exact deployed DriveIQ HTTPS origin to `DRIVEIQ_WEB_ORIGINS` when deploying.

## Important limitations and safety

- The included pretrained model is a general object detector. It can detect only classes it was trained to recognize. It does not detect lane discipline, safe stopping, correct turning, clutch use, steering quality, or whether a learner obeyed a traffic light.
- A detected stop sign or traffic light means only that the object appeared in the frame. It does not prove the driver saw or obeyed it.
- For lane/traffic-sign/parking behaviour, collect and label suitable data, train or select a task-specific model, and validate it before making claims.
- Keep the instructor as the final reviewer. Do not use this prototype to make licensing, pass/fail, or safety decisions.
- Obtain informed consent before recording. Minimize video retention, restrict access, encrypt transport/storage, and provide deletion controls.
- Do not mount a camera where it blocks the driver's view or distracts the driver. Install and adjust it while the vehicle is parked.
- This sample is for local prototyping. Before public deployment, add authentication between services, HTTPS, rate limits, file scanning/limits, monitoring, and production CORS settings.
- Review Ultralytics licensing before commercial use. The package/model licensing may impose obligations; check the current official licensing terms.

## API

`GET /health`

`POST /api/vision/analyze-frame`

Multipart form fields:
- `file`: JPEG, PNG or WebP image
- `learner_id`: learner identifier
- `assessment_id`: assessment identifier

The response contains detections, observations, an annotated image data URL, and a review disclaimer.
