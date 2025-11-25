import io
import os
import json
import base64
from typing import List, Dict

from PIL import Image
from ultralytics import YOLO


# ---- EDIT to your label list & order (must match training order) ----
LABELS: List[str] = [
    "Corvus_corone",
    "Pica_pica",
    "Parus_major",
    "Cyanistes_caeruleus",
]

CONFIDENCE_THRESHOLD = float(os.environ.get("CONFIDENCE_THRESHOLD", "0.2"))
MODEL_PATH = os.environ.get("MODEL_PATH", "/opt/nuclio/model/best.pt")


def _b64_to_pil(b64: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")


def init_context(context):
    """
    Called once on cold start. Load model here and attach to context.user_data.
    """
    context.logger.info("Init Bird YOLO11 context... 0%")
    model_path = MODEL_PATH
    context.logger.info(f"Loading YOLO model from: {model_path}")

    # Load Ultralytics YOLO (supports yolov8/11 .pt)
    model = YOLO(model_path)
    context.user_data.model = model

    # Keep labels in context
    context.user_data.labels = LABELS
    context.logger.info("Init Bird YOLO11 context...100%")


def handler(context, event):
    """
    Nuclio entrypoint. Input JSON:
      {"image": "<base64>", "threshold": 0.25}
    Output: list[ { "confidence": "0.83", "label": "...", "points": [x1,y1,x2,y2], "type": "rectangle" } ]
    """
    try:
        # 1) Health/diagnostic hits (no body). Reply OK so logs stay clean.
        if getattr(event, "method", "").upper() in ("GET", "HEAD"):
            return context.Response(body="ok", content_type="text/plain", status_code=200)

        raw = event.body
        if not raw:
            return context.Response(
                body=json.dumps({"error": "empty request body"}),
                content_type="application/json",
                status_code=400,
            )

        # 2) Parse JSON safely
        if isinstance(raw, (bytes, bytearray)):
            raw = raw.decode("utf-8", errors="ignore")
        data = json.loads(raw) if isinstance(raw, str) else raw
        if not isinstance(data, dict):
            return context.Response(
                body=json.dumps({"error": "request must be a JSON object"}),
                content_type="application/json",
                status_code=400,
            )

        # 3) Validate payload
        b64img = data.get("image")
        if not b64img:
            return context.Response(
                body=json.dumps({"error": "missing 'image'"}),
                content_type="application/json",
                status_code=400,
            )

        threshold = float(data.get("threshold", CONFIDENCE_THRESHOLD))

        # 4) Inference
        pil_img = _b64_to_pil(b64img)
        results = context.user_data.model.predict(pil_img, verbose=False, conf=threshold)

        shapes: List[Dict] = []
        if results:
            r = results[0]
            if getattr(r, "boxes", None) is not None:
                for box in r.boxes:
                    xyxy = box.xyxy[0].tolist()
                    cls_id = int(box.cls.item()) if box.cls is not None else 0
                    conf = float(box.conf.item()) if box.conf is not None else 0.0
                    labels = context.user_data.labels
                    label = labels[cls_id] if 0 <= cls_id < len(labels) else f"class_{cls_id}"
                    shapes.append({
                        "confidence": f"{conf}",
                        "label": label,
                        "points": [float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])],
                        "type": "rectangle",
                    })

        return context.Response(
            body=json.dumps(shapes),
            content_type="application/json",
            status_code=200,
        )

    except Exception as e:
        # Log full stack; return 500 with a short message so CVAT can continue
        context.logger.exception("Inference failure")
        return context.Response(
            body=json.dumps({"error": str(e)}),
            content_type="application/json",
            status_code=500,
        )

