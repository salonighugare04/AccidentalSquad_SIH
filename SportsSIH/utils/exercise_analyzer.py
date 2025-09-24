import torch
import cv2
import json
import numpy as np
import os
from utils.pytorch_trainer import ExerciseModel
from utils.video_processor import process_video_stream

class ExerciseAnalyzer:
    def __init__(self, model_path):
        self.model = ExerciseModel()
        self.model.load_state_dict(torch.load(model_path, weights_only=True))
        self.model.eval()

    def preprocess_frame(self, frame):
        """
        Prepares a video frame for the model.
        """
        frame = cv2.resize(frame, (32, 32))  # Match model input size
        frame = frame.transpose((2, 0, 1))  # Change from HxWxC to CxHxW
        frame = frame / 255.0  # Normalize pixel values
        return torch.from_numpy(frame).float()

    def analyze_frame(self, frame):
        """
        Analyzes a single video frame using the trained model.
        """
        frame_tensor = self.preprocess_frame(frame)
        
        with torch.no_grad():
            output = self.model(frame_tensor.unsqueeze(0))
        
        score = output.item()
        return {"score": score}

def analyze_video_and_generate_report(video_path, model_path, report_path):
    """
    Analyzes the video frame by frame and generates a comprehensive report.
    """
    analyzer = ExerciseAnalyzer(model_path)
    analysis_results = []
    
    # Analyze video frame by frame
    print("Analyzing video frames...")
    for frame in process_video_stream(video_path):
        analysis = analyzer.analyze_frame(frame)
        analysis_results.append(analysis)
    
    # Generate the final report
    final_report = {
        "video_path": video_path,
        "total_frames_analyzed": len(analysis_results),
        "performance_metrics": {},
        "analysis_results": analysis_results
    }
    
    # ⚠️ ADD YOUR ADVANCED METRICS HERE
    # This is where you would calculate things like average score,
    # peak performance, or other relevant statistics from `analysis_results`.
    # For example:
    if analysis_results:
        scores = [result["score"] for result in analysis_results]
        final_report["performance_metrics"]["average_score"] = np.mean(scores)
        final_report["performance_metrics"]["max_score"] = np.max(scores)

    # Save the report as a JSON file
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, 'w') as f:
        json.dump(final_report, f, indent=4)
    
    print(f"Analysis complete. Report saved to {report_path}")