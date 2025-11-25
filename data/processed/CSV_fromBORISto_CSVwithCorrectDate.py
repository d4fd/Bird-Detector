import pandas as pd
import re
from datetime import datetime
import sys

def process_csv(file_path):
    # Read the CSV file
    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        print(f"Error reading CSV file: {e}")
        return False
    
    # Check if required columns exist
    if "Observation id" not in df.columns:
        print("Error: 'Observation id' column not found in the CSV file.")
        return False
    
    if "Observation date" not in df.columns:
        print("Error: 'Observation date' column not found in the CSV file.")
        return False
    
    # Extract timestamp from 'Observation id' column
    def extract_timestamp(observation_id):
        # Match the pattern wildlife_YYYYMMDD_HHMMSS.mp4
        match = re.search(r'wildlife_(\d{8})_(\d{6})\.mp4', observation_id)
        if match:
            date_part = match.group(1)  # YYYYMMDD
            time_part = match.group(2)  # HHMMSS
            
            # Format as YYYY-MM-DD HH:MM:SS
            formatted_date = f"{date_part[:4]}-{date_part[4:6]}-{date_part[6:8]} {time_part[:2]}:{time_part[2:4]}:{time_part[4:6]}"
            
            # Validate the date format
            try:
                datetime.strptime(formatted_date, "%Y-%m-%d %H:%M:%S")
                return formatted_date
            except ValueError:
                print(f"Warning: Invalid date format in observation ID: {observation_id}")
                return None
        else:
            print(f"Warning: Could not extract timestamp from observation ID: {observation_id}")
            return None
    
    # Apply the extraction to each row
    df["Observation date"] = df["Observation id"].apply(extract_timestamp)
    
    # Save the updated dataframe back to the original file
    try:
        df.to_csv(file_path, index=False)
        print(f"Successfully updated {len(df)} observations in {file_path}")
        return True
    except Exception as e:
        print(f"Error writing to CSV file: {e}")
        return False

if __name__ == "__main__":
    if len(sys.argv) > 1:
        file_path = sys.argv[1]
    else:
        file_path = input("Please enter the path to the CSV file: ")
    
    process_csv(file_path)