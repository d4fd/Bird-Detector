# Repository Guidelines

## Project Structure & Module Organization
- `data/raw_recordings/`: incoming MP4 batches grouped by day; never overwrite footage in place.
- `data/processed/`: derived CSVs, R scripts, plots, and helpers such as `automated_bird_detection.py`; mirror this layout for new assets.
- `data/test_data/`: trimmed clips for regression checks—keep them lightweight.
- `archive/`: legacy capture scripts and experiments; treat it as read-only reference.
- `training_yolo/`: annotation exports, dataset split utilities, and YOLO weights under `runs/`.
- Root artifacts (`requirements.txt`, `yolo11s.pt`, project PDFs) describe the active toolchain and should be updated together.

## Build, Test, and Development Commands
- `python -m venv .venv && source .venv/bin/activate` – create an isolated environment.
- `python -m pip install -r requirements.txt` – install CV, plotting, and Ultralytics dependencies.
- `python data/Wildlife_camV9.py` – start the webcam recorder; outputs live videos plus `activity_log.csv`.
- `python data/processed/automated_bird_detection.py` – run YOLO inference on the day configured at the top of the file and emit a CSV.
- `python training_yolo/split_data.py` – rebuild `birds/data/images|labels/{train,val}` from `Annotated_Data_v2` before training.
- `yolo detect train data=training_yolo/birds/data.yaml model=training_yolo/yolo11s.pt imgsz=640` – baseline Ultralytics CLI invocation for detectors.

## Coding Style & Naming Conventions
Target Python 3.11+, use 4-space indentation, and prefer type hints on public functions. Keep filesystem paths as `pathlib.Path`, collect configuration constants (e.g., `DAY_OF_DETECTION`) near the top of each script, and document any hardware assumptions inline. Name scripts in `snake_case.py`, keep runtime classes in PascalCase (`WildlifeCamera`), and summarize non-obvious heuristics with one-line comments.

## Testing Guidelines
No automated suite exists yet, so rely on `data/test_data/` clips for reproducible manual runs and append outcomes to `data/processed/test_results.txt`. When adding unit-testable logic, create `tests/test_<module>.py` with `pytest` and feed synthetic frames or CSV rows through fixtures. Always share expected metrics (kept clips, detection counts, or plots) in your PR description so reviewers can validate behavior without reprocessing footage.

## Commit & Pull Request Guidelines
History is currently terse (`commit`), so move toward imperative `area: summary` messages, e.g., `camera: raise motion threshold`. Each PR should explain the scenario, enumerate directories touched, link issues, and attach evidence (console excerpts, CSV diffs, screenshots). Call out regenerated assets or models and mention any manual steps reviewers must run (such as `pytest -q` or reprocessing a folder) before approving.
