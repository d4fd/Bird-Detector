import cv2
import time
import os
import csv
import datetime
import numpy as np
from pathlib import Path

class WildlifeCamera:
    def __init__(self, camera_index=0, detection_threshold=1500, 
                 stop_recording_after_seconds=3, data_folder="wildlife_recordings", 
                 min_activity_threshold=5, base_dir=None):
                # 1) Determine a stable base directory
        #    - normal script run: use this file's folder
        #    - notebooks/REPL (no __file__): fall back to CWD
        if base_dir is None:
            try:
                base_dir = Path(__file__).resolve().parent
            except NameError:
                base_dir = Path.cwd()

        # Make data_folder absolute (relative to base_dir if needed)
        data_folder = Path(data_folder)
        if not data_folder.is_absolute():
            data_folder = base_dir / data_folder

        """
        
        Initialize wildlife camera
        
        Args:
            camera_index: Index of the webcam to use
            detection_threshold: Threshold for motion detection sensitivity (higher = less sensitive)
            stop_recording_after_seconds: Stop recording after this many seconds without motion
            data_folder: Where to store recordings
            min_activity_threshold: Minimum percentage of frames that must contain motion to keep the video
        """
        self.camera_index = camera_index
        self.detection_threshold = detection_threshold
        self.stop_recording_after_seconds = stop_recording_after_seconds
        self.data_folder = data_folder
        self.min_activity_threshold = min_activity_threshold
        
        # Create background subtractor
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=False)
        
        # Create data folder if it doesn't exist
        Path(self.data_folder).mkdir(parents=True,exist_ok=True)
        
        # Set up CSV logging
        self.log_path = os.path.join(self.data_folder, "activity_log.csv")
        self.setup_csv_log()
        
    def setup_csv_log(self):
        """Set up CSV logging file with headers if it doesn't exist"""
        csv_exists = os.path.exists(self.log_path)
        
        with open(self.log_path, 'a', newline='') as csvfile:
            fieldnames = ['timestamp', 'filename', 'duration_seconds', 'activity_percentage', 'kept']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            
            if not csv_exists:
                writer.writeheader()
                print(f"Created activity log at {self.log_path}")
        
    def log_activity(self, filename, duration, activity_percentage, kept):
        """Log activity data to CSV file"""
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        with open(self.log_path, 'a', newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=['timestamp', 'filename', 'duration_seconds', 'activity_percentage', 'kept'])
            writer.writerow({
                'timestamp': timestamp,
                'filename': os.path.basename(filename),
                'duration_seconds': round(duration, 2),
                'activity_percentage': round(activity_percentage, 2),
                'kept': kept
            })
        
    def start(self):
        """Start the wildlife camera"""
        print("Starting wildlife camera. Press 'q' to quit while on the cv-window(the one with the camera).")
        
        # Initialize camera
        camera = cv2.VideoCapture(self.camera_index)
        if not camera.isOpened():
            print("Error: Could not open camera.")
            return
            
        # Get camera properties
        frame_width = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(camera.get(cv2.CAP_PROP_FPS))
        
        recording = False
        video_writer = None
        motion_frames = 0
        total_frames = 0
        record_start_time = 0
        last_motion_time = 0
        video_path = ""
        
        # Allow background subtractor to learn the background
        print("Learning background... Please wait.")
        for _ in range(30):
            ret, frame = camera.read()
            if not ret:
                print("Error: Could not read from camera.")
                camera.release()
                return
            # Apply background subtraction to learn the initial state
            self.bg_subtractor.apply(frame)
            time.sleep(0.1)
        
        print("Background learned. Wildlife camera active.")
        print(f"Activity log will be saved to: {self.log_path}")
        
        while True:
            # Read new frame
            ret, frame = camera.read()
            if not ret:
                print("Error: Could not read frame.")
                break

            
            # Apply background subtraction
            fg_mask = self.bg_subtractor.apply(frame)
            
            # Process the foreground mask
            thresh = cv2.threshold(fg_mask, 25, 255, cv2.THRESH_BINARY)[1]
            thresh = cv2.dilate(thresh, None, iterations=2)
            
            # Find contours in the thresholded image
            contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Store original frame for recording (without any processing)
            original_frame = frame.copy()
            
            # Analyze motion
            motion_detected = False
            for contour in contours:
                if cv2.contourArea(contour) > self.detection_threshold:
                    motion_detected = True
                    # Draw rectangle around the motion area
                    ##(x, y, w, h) = cv2.boundingRect(contour)
                    ##cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Update last motion time
            if motion_detected:
                last_motion_time = time.time()
               

                    
            # Display info on frame
           ## status_text = "Motion: " + ("Detected" if motion_detected else "None")
           ## cv2.putText(frame, status_text, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            
            # Add recording indicator if active
            if recording:
                elapsed = time.time() - record_start_time
               ## cv2.putText(frame, f"RECORDING: {elapsed:.1f}s", (10, 50), 
                          ##  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            
            
            # Create a split view showing both original and processed frames
            fg_mask_colored = cv2.cvtColor(fg_mask, cv2.COLOR_GRAY2BGR)
            display_frame = np.hstack((frame, fg_mask_colored))
            cv2.imshow("Wildlife Camera (Camera | Motion Mask)", display_frame)
                
            # Start recording if motion detected and not already recording
            if motion_detected and not recording:
                # Start new recording
                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                video_path = os.path.join(self.data_folder, f"wildlife_{timestamp}.mp4")
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                video_writer = cv2.VideoWriter(video_path, fourcc, fps, (frame_width, frame_height))
                recording = True
                record_start_time = time.time()
                motion_frames = 0
                total_frames = 0
                print(f"Motion detected! Recording to {video_path}")
            
            # Continue recording as long as motion is detected
            if recording:
                # Write ORIGINAL frame to video (without any annotations)
                video_writer.write(frame) #change original_frame to frame here if you want to store the processed version
                total_frames += 1
                
                if motion_detected:
                    motion_frames += 1
                
                # Check if we should stop recording due to lack of motion
                seconds_since_motion = time.time() - last_motion_time
                if seconds_since_motion >= self.stop_recording_after_seconds:
                    # Close the current recording
                    video_writer.release()
                    
                    # Calculate metrics
                    recording_duration = time.time() - record_start_time
                    activity_percentage = (motion_frames / total_frames) * 100 if total_frames > 0 else 0
                    
                    # Determine whether to keep or delete the video
                    keep_video = activity_percentage >= self.min_activity_threshold #TRUE or FALSE
                    
                    # Log to CSV before possible deletion
                    self.log_activity(
                        filename=video_path,
                        duration=recording_duration,
                        activity_percentage=activity_percentage,
                        kept=keep_video
                    )
                    
                    # Delete video if activity is below threshold
                    if not keep_video:
                        print(f"Low activity ({activity_percentage:.1f}%) - deleting {os.path.basename(video_path)}")
                        try:
                            os.remove(video_path)
                        except Exception as e:
                            print(f"Error deleting file: {e}")
                    else:
                        print(f"Saved recording ({recording_duration:.1f}s) with {activity_percentage:.1f}% activity")
                    
                    recording = False
                    video_writer = None
            
            # Check for quit - using waitKey
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("Quit key pressed - stopping camera")
                break
        
        # Clean up
        if recording and video_writer is not None:
            # Calculate final metrics for in-progress recording
            recording_duration = time.time() - record_start_time
            activity_percentage = (motion_frames / total_frames) * 100 if total_frames > 0 else 0
            
            # Close video writer
            video_writer.release()
            
            # Log the interrupted recording
            self.log_activity(
                filename=video_path,
                duration=recording_duration,
                activity_percentage=activity_percentage,
                kept=True  # Always keep videos interrupted by quit
            )
            
            print(f"Saved in-progress recording: {os.path.basename(video_path)}")
            
        camera.release()
        cv2.destroyAllWindows()
        print("Wildlife camera stopped.")
        print(f"Activity log saved to: {self.log_path}")

if __name__ == "__main__":
    # Create and start the wildlife camera
    wildlife_cam = WildlifeCamera(
        camera_index=0,                 # Camera index (usually 0 for built-in webcam, 1 or higher for connected cameras--> make sure camera app on pc is not running) 
        detection_threshold=4000,       # Motion sensitivity (higher = less sensitive)
        stop_recording_after_seconds=10, # Stop recording after this many seconds without motion
        data_folder=f"raw_recordings/wildlife_footage{datetime.datetime.now().strftime("_%Y_%m_%d")}", # Folder to save recordings
        min_activity_threshold=5        # Minimum peräcentage of activity to keep recording
    )
    wildlife_cam.start()
    
    #Overall make sure the detection_threshold is calibrated according to purpose
    
    """good values tweaked for the Nitro 5 inbuilt webcam, camera_index = 0 are:
        camera_index=0,                 # Camera index (usually 0 for built-in webcam, 1 or higher for connected cameras--> make sure camera app on pc is not running) 
        detection_threshold=1500,       # Motion sensitivity (higher = less sensitive)
        stop_recording_after_seconds=3, # Stop recording after this many seconds without motion
        data_folder="wildlife_footage", # Folder to save recordings
        min_activity_threshold=5
        """
    """good values tweaked for Smartphone One Plus 9 Frontcamera camera_index = 1 evtl. 2 connect via Smartphone-link, System->bluetooth->Geräte verwalten->activate camera, open camera app on computer and then run Wildlife_cam
        camera_index=1,                 # Camera index (usually 0 for built-in webcam, 1 or higher for connected cameras--> make sure camera app on pc is not running) 
        detection_threshold=10000,       # Motion sensitivity (higher = less sensitive)
        stop_recording_after_seconds=3, # Stop recording after this many seconds without motion
        data_folder="wildlife_footage", # Folder to save recordings
        min_activity_threshold=5        # Minimum percentage of activity to keep recording"""
        
    """good values tweaked for Smartphone I Phone XR Frontcamera camera_index = 1, connected via Elgato Camera Hub(seperate software)and EpocCam Pro App, if the birds will be within 50 cm:
        camera_index=1,                 # Camera index (usually 0 for built-in webcam, 1 or higher for connected cameras--> make sure camera app on pc is not running) 
        detection_threshold=4000,       # Motion sensitivity (higher = less sensitive)
        stop_recording_after_seconds=10, # To hopefully keep one Birdvisit within one Videofile
        data_folder="wildlife_footage",
        min_activity_threshold=5
        """
