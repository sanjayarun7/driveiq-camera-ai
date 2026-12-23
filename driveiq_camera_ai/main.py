import os
from datetime import datetime, timezone

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO

MODEL_NAME = os.getenv("DRIVEIQ_YOLO_MODEL", "yolo26n.pt")
MAX_IMAGE_BYTES = 8 * 1024 * 1024

origins = [
    item.strip()
    for item in os.getenv(
        "DRIVEIQ_WEB_ORIGINS",
        "http://localhost:3000,http://localhost:5173,http://127.0.0.1:5500"
    ).split(",")
    if item.strip()
]

app = FastAPI(title="DriveIQ Camera AI Service", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

model = YOLO(MODEL_NAME)


@app.get("/health")
def health():
    return {"status": "ok", "service": "DriveIQ Camera AI", "model": MODEL_NAME}


@app.post("/api/vision/analyze-frame")
def analyze_frame(
    file: UploadFile = File(...),
    learner_id: str = Form(...),
    assessment_id: str = Form(...)
):
    if file.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(status_code=415, detail="Upload a JPEG, PNG or WebP image.")

    image_bytes = file.file.read(MAX_IMAGE_BYTES + 1)
    if not image_bytes:
        raise HTTPException(status_code=400, detail="The uploaded image is empty.")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image must be 8 MB or smaller.")

    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
    frame = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Could not read the uploaded image.")

    result = model.predict(frame, imgsz=640, conf=0.35, verbose=False)[0]

    detections = []
    observations = []

    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls[0].item())
            confidence = float(box.conf[0].item())
            class_name = result.names[class_id]
            x1, y1, x2, y2 = [round(float(v), 1) for v in box.xyxy[0].tolist()]

            detections.append({
                "class_name": class_name,
                "confidence": round(confidence, 3),
                "bounding_box": [x1, y1, x2, y2]
            })

            if class_name == "stop sign":
                observations.append({
                    "type": "stop_sign_visible",
                    "message": "A stop sign was detected in this frame. Instructor review is required."
                })
            elif class_name == "traffic light":
                observations.append({
                    "type": "traffic_light_visible",
                    "message": "A traffic light was detected in this frame. Instructor review is required."
                })

    annotated = result.plot()
    success, encoded = cv2.imencode(".jpg", annotated)
    if not success:
        raise HTTPException(status_code=500, detail="Could not encode the annotated frame.")

    import base64
    annotated_image = "data:image/jpeg;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")

    return {
        "learner_id": learner_id,
        "assessment_id": assessment_id,
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "model": MODEL_NAME,
        "detections": detections,
        "observations": observations,
        "annotated_image": annotated_image,
        "review_required": True,
        "disclaimer": "Object detection is an aid for instructor review, not proof of a driving error or a driving-safety decision."
    }
