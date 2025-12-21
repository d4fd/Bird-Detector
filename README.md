# Bird-Detector
#### Video Demo:  [Bird Detector](https://youtu.be/4KO2vlWFX84)
#### Description:

This repository documents a behavioral biology pipeline for **automated bird behavior quantification using computer vision**.

It records birds via a motion-triggered camera (`Wildlife_camV9.py`), illustrates how to annotate events in BORIS, processes and augments data, and optionally trains a **YOLO-based deep learning model** to classify bird species.

The project integrates **Python (video capture, automation)** and **R (statistical analysis, plotting)**, producing quantitative results on behavioral latency (time from landing to first peck).

The intended use would be to follow along with ones own biological question. Reuse or adapt the scripts provided to your own project. Use this setup to answer your own questions, or just have fun playing with it.

A provided example for using this program to answer a biological question can be seen under *“short paper - The Role of Body Size in Skittishness Among Songbirds.pdf“*  this README also details how the data for this specific topic was processed etc. Just make sure to adapt everything to your specific usecase.

Disclaimer: AI was used in the making of this project

- `data/raw_recordings`: unprocessed camera footage and automated detection results
- `data/processed`: cleaned datasets, BORIS exports
- `training_yolo`: YOLO training setup, training data, models

```bash
#Filestructure
.
├── data
│   ├── processed
│   #└── raw_recordings
│       #├── wildlife_footage_2025_03_18
│       #├── wildlife_footage_2025_03_20
│       #└── wildlife_footage_2025_03_21
│   
└── training_yolo
    ├── #Annotated_Data_v2
    │   #└── obj_Train_data
    ├── for_auto_annotation
    └── runs
        └── detect
            ├── train
            │   └── weights
            └── tracking_examples
                ├── C.c._correctly_identified
                ├── predict
                ├── predict2
                └── predict3
             
```

```bash
#Clone the repository
git clone https://github.com/d4fd/Bird-Detector.git
cd <repo>
```

in general the scripts are positioned inside the folder they are mainly active in, follow the steps in this README to either follow along with your own observatory setup or try it out with the provided data.

1. Setup
    - activate venv in main folder, **use WSL or Linux** (not PowerShell)
        
        ```bash
        # Create a virtual environment
        python3 -m venv .venv
        
        # Activate it
        source .venv/bin/activate
        
        # Install dependencies
        pip install -r requirements.txt
        #this might take some time
        ```
        
    - setting up Camera with Wildlife_camV9.py:
        
        This is a motion-triggered video recorder with auto-cleanup and a CSV log.
        
        inside data>”Wildlife_camV9.py” change these values according to your setup: 
        
        ```python
            #inside Wildlife_camV9.py adjust these parameters:
            wildlife_cam = WildlifeCamera(
                camera_index=1,                 # Camera index (usually 0 for built-in webcam, 1 or higher for connected cameras--> make sure camera app on pc is not running) 
                detection_threshold=4000,       # Motion sensitivity (higher = less sensitive)
                stop_recording_after_seconds=10, # Stop recording after this many seconds without motion
                data_folder=f"wildlife_footage{datetime.datetime.now().strftime("_%Y_%m_%d")}", # Folder to save recordings
                min_activity_threshold=5        # Minimum peräcentage of activity to keep recording
        ```
        
        - choose camera_index=1 if you have a camera connected to your laptop, or try out which index works.
        - finetune detection_threshold, min_activity_threshold and stop_recording_after_seconds so that capture mainly subjects of interest (birds instead of moving shadows etc.)
        
        **Core flow**
        
        - Opens a webcam. Learns a background for ~3 s (30 frames).
        - Uses MOG2 background subtraction → thresholds → contours.
        - If any contour area > `detection_threshold`, motion = true.
        - On first motion, starts an `.mp4` writer (`mp4v`, camera FPS, native resolution).
        - Keeps writing raw frames while motion continues.
        - If no motion for `stop_recording_after_seconds`, stops.
        - Computes activity = motion_frames / total_frames × 100.
        - If activity < `min_activity_threshold`, deletes the file. Else keeps it.
        - Logs every clip to `activity_log.csv` with timestamp, filename, duration, activity %, kept flag.
        
        **Display**
        
        - Shows a live window with a side-by-side view: original camera frame | motion mask.
        - Press `q` in that window to exit. If recording when quitting, it finalizes and logs the partial clip and keeps it.
        
        **Storage and paths**
        
        - Base directory: the script’s folder if `__file__` exists, else current working directory.
        - `data_folder` is made absolute relative to that base. Folder is created if missing.
        
        **Parameters to tune**
        
        - `camera_index`: which camera to open.
        - `detection_threshold`: higher = less sensitive (requires larger moving region).
        - `stop_recording_after_seconds`: inactivity timeout to stop a clip.
        - `min_activity_threshold`: minimum motion % to keep a clip.
        - `data_folder`: where clips and the CSV go.
        
        **CSV schema**
        
        - Columns: `timestamp, filename, duration_seconds, activity_percentage, kept`.
        
        **Implementation details**
        
        - Background subtractor: `cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=False)`.
        - Contour rectangles and on-frame text are present but commented out.
        - Writes unannotated frames to disk.
2. Record Wildlife Footage
    - let Wildlife_camV9.py run, ideal recording time: 06:00 until 18:00
        
        ```bash
        #from within the data folder run
        python ./Wildlife_camV9.py
        ```
        
        inside: data/raw_recordings/wildlife_footage_year_month_day it should automatically store:
        
        - activity_log.csv
            
            one row per observation
            
            ```
            timestamp,filename,duration_seconds,activity_percentage,kept
            2025-03-18 06:18:20,wildlife_20250318_061809.mp4,10.21,0.78,False
            ```
            
        - wildlife_”year””month””day”_”hour””minute””second”.mp4
            
            it stores one video for each observation
            
        
3. Annotate and Analyze Data
    - annotation in BORIS
        
        Boris is a seperate Program that I used for annotation. This annotation is **seperate to the annotation happening for training a ML-model** (for that go to “3. Train Object-Detection Model”) This annotation is purely for answering behavioural biology questions (such as in “short paper - The Role of Body Size in Skittishness Among Songbirds.pdf”). It allows to further sort out blank videos and to annotate the 1stlanding_to_1stpeck timeframe for later analysis.
        
        Version: **BORIS** v. 9.2.1 - 2025-03-17
        
        1. turn every .mp4 (with a bird in it) into an Observation
        2. measure 1stlanding_to_1stpeck as measure of interest. Measure from the best estimate of the time of landing until the first peck attempt.
        3. check Observation from media file(s)
        4. choose the corresponding media file
        5. “Use media file name as observation id”
            
            this way they are of the format: wildlife_”year””month””day”_”hour””minute””second”
            
        6. image display duration (s) = 1
        - repeat for all observations
        1. export as .csv into the data/processed folder
    - Process .csv from BORIS with “CSV_fromBORISto_CSVwithCorrectDate.py”
        
        Because in the .csv that we got back from BORIS there is no Date, so we run it through this short program to add a column called “Observation date”
        
        ```bash
        python3 CSV_fromBORISto_CSVwithCorrectDate.py <path_to_boris_data.csv>
        ```
        
        Extracts the Date and Time from the files name, formats it correctly and adds „Observation date“ column to the .csv-file
        
    - (Optional: use automated_bird_detection.py to automatically estimate bird the birdspecies)
        
        If following along with your own setup this program can only be implemented if step 3. “training a YOLO-model” has already been completed, since it uses the yolo model trained on your own data to help detect birds.
        
        ```
        #returns .csv of this format
        video,bird_detected,frames_with_bird,total_frames,percent_frames_with_bird
        wildlife_20250321_072515.mp4,None,0,578,0.0
        wildlife_20250321_072648.mp4,Corvus_corone,284,845,33.61
        wildlife_20250321_072741.mp4,Corvus_corone,252,944,26.69
        ```
        
        - goes through all the videos of the specified day (DAY_OF_DETECTION),
        - runs the specified YOLO model on each video, and writes into a CSV file wheter or not a bird was detected and its predicted species
        - cannot consider edgecases such as multiple species of bird per video, since it only returns the species that was observed the most in the video
        
        ```python
        #inside automated_bird_detection.py:
        DAY_OF_DETECTION = "year_month_day" # Change this to the date of the footage you want to analyze
        MODEL = "training_yolo/runs/detect/train3_weighted/weights/best.pt" # Change if you want to use a different model
        INPUT_DIR = pathlib.Path(f"data/raw_recordings/wildlife_footage_{DAY_OF_DETECTION}")
        CSV_PATH = pathlib.Path(f"data/raw_recordings/detections_summary_{DAY_OF_DETECTION}.csv")
        
        ```
        
    - Do Plots and Tests
        
        run the following .R scripts in R (a seperate programming language, available f.e. in vscode)
        
        you might need to adjust the filepaths inside the R scripts according to your naming:
        
        ```r
        # path to file from projects root-directory
        png(file = "data/processed/<name_of_plot.png>")
        # Load data
        # path to the .csv (the one with the "Observation date" column
        df <- read_csv("data/processed/<csv_file.csv>")
        ```
        
        - Plot_Families.R
            
            This R script produces **Figure 3** of the paper.
            
            It reads the manually processed dataset`csv`, which contains “time from landing until first peck” for each observation coded in BORIS from the videos recorded by `Wildlife_camV9.py`.
            
            Steps:
            
            1. Loads the CSV file and rename `Duration (s)` → `Duration`.
            2. Assigns each observation to one of two taxonomic families:
                - `Corvidae (Rabenvögel)` = *Corvus corone*, *Pica pica* (large birds)
                - `Paridae (Meisen)` = *Parus major*, *Cyanistes caeruleus* (small birds)
            3. Generate a boxplot comparing these groups’ mean “time until peck” values.
            4. Save the plot as `time_until_peck_by_family.png`.
        - Plot_Species_from_csv.R
            
            This Script produces **Figure 2** in the report.
            
            Context:
            
            After the videos from `Wildlife_camV9.py` were annotated in BORIS and exported as `.csv`, this script visualizes the parameter *time_until_1st_peck* of each bird species.
            
            Function:
            
            1. Opens a PNG output file called `data/processed/time_until_peck_by_species.png`.
            2. Reads the processed CSV containing each observation’s **time from landing until first peck (Duration [s])** and **species (Subject)**.
            3. Orders the species from largest to smallest:
                
                *Corvus corone*, *Pica pica*, *Parus major*, *Cyanistes caeruleus*.
                
            4. Draws a boxplot comparing these species’ durations—showing how long each typically hesitates before feeding.
            5. Saves the finished plot to the specified PNG file.
            
            In the project, this figure provides the **species-level view** that supports grouped comparison between Corvidae and Paridae.
            
        - Tests_on_Family.R
            
            This Script performs statistical tests that directly tests the study’s central hypothesis — whether smaller songbirds (Paridae) are more skittish than larger ones (Corvidae).
            
            Context in the project:
            
            After recording bird visits with `Wildlife_camV9.py` and manually annotating each event in BORIS and processing that dataset the resulting dataset contains for every observation the **time from landing until first peck**, representing the bird’s hesitation before feeding.
            
            This R program:
            
            1. Reads that processed dataset.
            2. Groups all observations into two taxonomic families:
                - **Corvidae (Rabenvögel):** large birds (*Corvus corone*, *Pica pica*)
                - **Paridae (Meisen):** small birds (*Parus major*, *Cyanistes caeruleus*)
            3. Runs two independent tests comparing the two families’ “time until first peck”:
                - **Welch t-test:** checks for a difference in mean duration (assumes roughly normal data).
                - **Wilcoxon rank-sum test:** non-parametric alternative checking for a difference in median rank (more robust to skew).
            4. Outputs both results plus summary statistics (mean, median, quartiles, standard deviation) for each group.
            
            Interpretation:
            
            Both tests show a **significant difference (p < 0.001)**. Corvidae have a much longer average hesitation time (~3.44 s) than Paridae (~1.47 s).
            
            In the context of your hypothesis — “smaller birds are more skittish and peck sooner” — these results statistically support it: **smaller Paridae are indeed faster to peck than larger Corvidae.**
            
        
4. Train Object Detection Model
    
    training a YOLO-model to recognize observed species:
    
    **If just viewing the project you do not need to follow these steps! These are just here if you are following along, doing the whole project yourself with your own data and you want to train your own AI-model (on your own data) for image recognition. If you just want to try out the model i trained on my own data, proceed to the “run_model.py” section. otherwise continue here…**
    
    - Do Data-Annotation in cvat via Docker
        
        To train an ai model to recognize birdspecies for us we need to provide it with annotated training data. In our case we annotate the data with [cvat](https://www.cvat.ai/) - a Video and Image annotation platform
        
        Rule set that keeps detection training clean and consistent:
        
        - **Keep** examples if the bird is at least ~16×16 px and ≥0.2% of image area, and the box reasonably encloses the visible part. Truncation at borders is fine if enough features remain.
        - **Drop** from training if:
            - Only tiny fragments are visible (feet only, tail only) with area <0.1–0.2% of image or width/height <10–16 px.
            - Severe motion blur removes species cues.
            - 70% of the bird is occluded or outside the frame.
            - Labels are ambiguous or inaccurate.
        - **Validation** should reflect reality. Include some moderate blur and moderate truncation, but still exclude impossible cases
        
        ---
        
        ### 🧭 Step-by-step cvat annotation (on Windows 11 with WSL)
        
        1. **Download if not installed already and Open Docker Desktop** and make sure it’s running (the whale icon in the system tray must be lit).
        2. **Open Ubuntu (WSL)** — *not PowerShell* — and start CVAT:
            
            ```bash
            cd ~/cvat
            docker compose up -d
            
            ```
            
            > -d means “run in background”.
            > 
            > 
            > If you installed CVAT in a different folder, navigate there first 
            > 
        3. **Wait ~30 seconds**, then open your browser and go to:
            
            👉 [**http://localhost:8080**](http://localhost:8080/)
            
        4. **Log in** or Register for cvat.
            
            You’ll be able to return here later and continue annotation at any time.
            
        
        ---
        
        ### 🧹 To stop CVAT later
        
        When you’re done annotating:
        
        ```bash
        cd ~/cvat
        docker compose down
        
        ```
        
        ---
        
    - Export annotated data from cvat
        
        If you think you have annotated enough data go to 
        
        - Project>Export Dataset: Format YOLO 1.1, Save Images, Default Settings
        - export into training_yolo/
    - Training the model
        
        all these steps will be done from the training_yolo directory
        
        ```bash
        cd training_yolo
        ```
        
        The data will be split 80/20 into a Train/Test split
        
        ```bash
        #we want to make have the following structure
        training_yolo/
        	birds/data/
        	  images/train/
        	  images/val/
        	  labels/train/
        	  labels/val/
        	Annotated_Data_v2/#this is the data we exported from cvat
        ```
        
        To achieve this run the following bash from the training_yolo directory. Again, make sure the venv is activated. Also make sure the name of the cvat-data-folder (here “Annotated_Data_v2”) inside this script matches the one in your environment.
        
        ```bash
        mkdir -p birds/data/images/train birds/data/images/val
        mkdir -p birds/data/labels/train birds/data/labels/val
        
        python3 - <<'PY'
        import os, random, shutil
        from pathlib import Path
        
        SRC = Path("Annotated_Data_v2")      # your export root
        DST = Path("birds/data")             # destination
        
        IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
        pairs = []
        label_index = {}
        
        # Index label files
        for p in SRC.rglob("*.txt"):
            label_index[p.stem] = p
        
        # Match images with labels
        for img in SRC.rglob("*"):
            if img.suffix.lower() in IMG_EXTS:
                lbl = label_index.get(img.stem)
                if lbl and lbl.is_file():
                    pairs.append((img, lbl))
        
        if not pairs:
            raise SystemExit("❌ No (image,label) pairs found.")
        
        random.shuffle(pairs)
        split = int(0.8 * len(pairs))
        train_pairs, val_pairs = pairs[:split], pairs[split:]
        
        def copy_pair(pair, split_name):
            img, lbl = pair
            shutil.copy2(img, DST / "images" / split_name / img.name)
            shutil.copy2(lbl, DST / "labels" / split_name / f"{img.stem}.txt")
        
        for pair in train_pairs:
            copy_pair(pair, "train")
        for pair in val_pairs:
            copy_pair(pair, "val")
        
        print(f"✓ Found {len(pairs)} pairs → {len(train_pairs)} train / {len(val_pairs)} val")
        print(f"Data structured under: {DST.resolve()}")
        PY
        
        ```
        
        create a .yaml file - this tells the model how to train and where the data is:
        
        ```bash
        nano birds/data.yaml
        ```
        
        insert this into the .yaml: (adjust the path)
        
        ```bash
        # Where your adjusted dataset lives
        path: birds/data   # path to data folder
        
        # Folders (inside 'path') for training and validation images
        train: images/train
        val:   images/val
        
        # weights (optional)
        weights: [0.25, 0.25, 0.25, 0.25]  # make inversely proportional to sample counts
        
        # Number of classes
        nc: 4
        # Class names in EXACT order of their numeric IDs (0..3) in your .txt labels
        names:
          0: Corvus_corone
          1: Pica_pica
          2: Parus_major
          3: Cyanistes_caeruleus
        
        ```
        
        → i trained a weighted, unweighted model and trained it on different versions of the dataset for comparison purposes → so far the best trained model is the one in the “train”-folder
        
        train the model:
        
        ```bash
        #adjust parameters according to hardware
        yolo train model=yolo11s.pt data=birds/data.yaml epochs=60 imgsz=640 batch=16 workers=2 device=0
        ```
        
    - Evaluating the model
        - Running the model on some test data
            - make sure .venv is activated and your current working directory is the train_yolo directory
            - You can either run the models yourself using the bash command below, or simply view the **results** i pre-ran for you under…
                - **`training_yolo/runs/detect/tracking_examples`** – model trained with class weights inversely proportional to their frequency (illustrates how class imbalance affects performance).
                - **`training_yolo/runs/unweighted`** – model trained without weighting.
                
                ```bash
                # videos to try running the model on: wildlife_20250321_072811.mp4, wildlife_20250321_092718.mp4, wildlife_20250321_091901.mp4
                # Run a model where the data HAS NOT been ballanced on a single MP4 (writes an annotated video):
                yolo predict model="runs/detect/train/weights/best.pt" \
                     source="../data/raw_recordings/wildlife_footage_2025_03_21/<video_name.mp4>" save=True project="runs/detect/unweighted"
                # Run a model where the data HAS been ballanced (weighted):    
                yolo predict model="runs/detect/train3_weighted/weights/best.pt" \
                  source="../data/raw_recordings/wildlife_footage_2025_03_21/<video_name.mp4>" \
                  save=True \
                  project="runs/detect/weighted"
                ```
                
                Evaluation of the models:
                
                - when comparing e.g. “wildlife_20250321_092718.avi” the unweighted model does not recognize the correct class and falsely labels Pica pica as Corvus corone. The weighted version however correctly identifies Pica pica.
                - As you can see in “wildlife_20250321_091901.avi” the unweighted model has problems identifying the second Pica pica as such and mislabeles it as Corvus corone. The weighted model on the other hand does label it correctly though be it a bit less stable.
                - Weighted is not always better than unweighted: This is something you can observe when comparing weighted vs unweighted versions of  “wildlife_20250321_072811.avi”, the model jumps from Corvus corone (correct) to Parus major(false) way more often in the weighted version and is way more stable in the unweighted version. That is because the weights added in the weighted version where in favor of Parus major.  This is the case because there was way more Corvus corone data gathered and when adding weights to counteract this imballance you artificially give rare species more weight. This means the model gets better at identifying rare species (Parus major) but gets a bit less stable at identifying common species (Corvus corone).
                - Overall the detection model can be quite flimsy in its bounding boxes and also change between labels pretty fast, especially when the bird is in mid-flight or not fully in view. → a possible solution for this instability would be to identify individual occurences of a bird (if there are multiple individuals in one video) and classify its whole occurence with the **mode** of its predicted classification. So that in the end you would get a clearcut prediction with only one identified species.
        - Look at Evaluation metrics of the models
            
            navigate to **`training_yolo/runs/detect/train3_weighted` - for the weighted version**
            
            to **`training_yolo/runs/detect/train` - for the unweighted version**
            
    - Use the Trained Model for Auto-Annotation
        
        To enable auto-annotation, the YOLO model is exposed as a Nuclio function (see CVAT docs on automatic annotation https://docs.cvat.ai/docs/manual/advanced/automatic-annotation/).
        
        **Model preparation**
        
        Export `best.pt`, create:
        
        ```
        cvat/serverless/openvino/omz/public/bird_yolo11/model/
        
        ```
        
        Place `best.pt` there.
        
        **Nuclio function**
        
        In `cvat/serverless/openvino/omz/public/bird_yolo11/nuclio/` define:
        
        - `function.yaml` — runtime `python:3.10`, base image `python:3.10-slim`, dependencies (PyTorch, Ultralytics, Pillow, OpenCV, NumPy), a volume mount for `/opt/nuclio/model/`, and label metadata (`Corvus_corone`, `Pica_pica`, `Parus_major`, `Cyanistes_caeruleus`).
        - `main.py` — loads the YOLO model and implements `handler(context, event)` that accepts a base64-encoded image and returns detections in CVAT’s JSON format:
            
            ```json
            [
              {
                "confidence": "0.92",
                "label": "Parus_major",
                "points": [x1, y1, x2, y2],
                "type": "rectangle"
              }
            ]
            
            ```
            
        
        **Deploy**
        
        From the CVAT root:
        
        ```bash
        nuctl deploy --project-name cvat \
          --path serverless/openvino/omz/public/bird_yolo11/nuclio \
          --platform local
        
        ```
        
        Nuclio builds the image, loads the model, and exposes a local HTTP endpoint.
        
        **Register in CVAT**
        
        In the CVAT UI: **Models → + → Nuclio**.
        
        - Name: Bird YOLO11 (Ultralytics)
        - Function URL: `http://localhost:<port>`
        - Type: Detector
        
        **Run auto-annotation**
        
        For any task: **Actions → Auto Annotation → Bird YOLO11 (Ultralytics)**. CVAT will send frames to the function and create annotations automatically. Iterating between annotation and training improves model quality over time.
        
        ---
