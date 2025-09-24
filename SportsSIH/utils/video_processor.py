import cv2
import numpy as np

def process_video_stream(video_path):
    """
    Reads a video file and yields each frame.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file at {video_path}")
        return
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        yield frame
    
    cap.release()
    cv2.destroyAllWindows()