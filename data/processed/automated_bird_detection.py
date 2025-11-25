# infer_videos_mode_species.py
from ultralytics import YOLO
import cv2, csv, pathlib
from collections import Counter

DAY_OF_DETECTION = "2025_03_21"  # Change this to the date of the footage you want to analyze
MODEL = "training_yolo/runs/detect/train5_nano_normal_dataset/weights/best.pt" # Change to model you want to use
INPUT_DIR = pathlib.Path(f"data/raw_recordings/wildlife_footage_{DAY_OF_DETECTION}")
CSV_PATH = pathlib.Path(f"data/raw_recordings/auto_detections_nano_normalDS{DAY_OF_DETECTION}.csv")

model = YOLO(MODEL)

with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["video", "bird_detected", "frames_with_bird", "total_frames", "percent_frames_with_bird"])

    for mp4 in sorted(INPUT_DIR.glob("*.mp4")):
        cap = cv2.VideoCapture(str(mp4))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        total = 0
        bird_frames = 0
        detections = []

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            total += 1

            res = model.predict(frame, verbose=False, conf=0.4)[0]
            names = model.model.names

            # count only detections above 0.6 confidence
            for c, s in zip(res.boxes.cls, res.boxes.conf):
                if float(s) >= 0.6:
                    detections.append(names[int(c)])

            if len(res.boxes) > 0:
                bird_frames += 1

        cap.release()

        percent = (bird_frames / total * 100) if total else 0

        if detections:
            mode_species = Counter(detections).most_common(1)[0][0]
        else:
            mode_species = "None"

        w.writerow([mp4.name, mode_species, bird_frames, total, round(percent, 2)])

print("Done. CSV saved to:", CSV_PATH)
