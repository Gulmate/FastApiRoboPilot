import csv
from pathlib import Path

def recordreader(filepath: str):
    records = []
    with open(filepath, newline='') as csvfile:
        for row in csv.reader(csvfile, delimiter='\n', quotechar='|'):
            records.extend(row)
    return records

def recordwriter(time, positions):
    my_file = Path("./saves/recording_0.csv")
    if not my_file.is_file():
        with open('./saves/recording_0.csv', 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow("t,Left Shoulder Pitch,Left Shoulder Roll,Left Shoulder Yaw,Left Elbow,Left Wrist Roll,Left Wrist Pitch,Left Wrist Yaw,Right Shoulder Pitch,Right Shoulder Roll,Right Shoulder Yaw,Right Elbow,Right Wrist Roll,Right Wrist Pitch,Right Wrist Yaw".split(','))
    with open('./saves/recording_0.csv', 'a', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow([time] + positions)
        
def poseReader(filepath: str):
    records = []
    with open(filepath, newline='') as csvfile:
        for row in csv.reader(csvfile, delimiter='\n', quotechar='|'):
            records.extend(row)
    return records
