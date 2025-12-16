import cv2
import numpy as np
from PIL import Image
from .detector import DeepfakeDetector

MAX_FRAMES_TO_PROCESS = 30
FRAME_INTERVAL_SEC = 0.5

def process_video(video_path: str, detector: DeepfakeDetector) -> dict:
    """
    Process video frames and return aggregated deepfake detection results.
    """
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0
    
    # Calculate frame stride
    # We want either every 0.5s or enough stride to fit in MAX_FRAMES
    # approach: aim for every 0.5s, but if that results in > MAX_FRAMES, increase stride
    
    frames_needed = int(duration / FRAME_INTERVAL_SEC)
    if frames_needed < 1: 
        frames_needed = 1
        
    step = int(fps * FRAME_INTERVAL_SEC)
    if step < 1: step = 1

    # If simple step logic would exceed max frames, adjust step
    if (total_frames / step) > MAX_FRAMES_TO_PROCESS:
        step = int(total_frames / MAX_FRAMES_TO_PROCESS)
        if step < 1: step = 1

    processed_frames = 0
    fake_probs = []
    real_probs = []
    
    current_frame = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        if current_frame % step == 0:
            # Convert BGR (OpenCV) to RGB (PIL)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb_frame)
            
            result = detector.predict_image(pil_image)
            
            # Extract probabilities
            # Assuming labels might be "Fake" and "Real"
            probs = result['all_probs']
            
            # Robustly find 'Fake' probability
            p_fake = 0.0
            p_real = 0.0
            
            for label, prob in probs.items():
                if "fake" in label.lower():
                    p_fake = prob
                elif "real" in label.lower():
                    p_real = prob
            
            fake_probs.append(p_fake)
            real_probs.append(p_real)
            processed_frames += 1
            
            if processed_frames >= MAX_FRAMES_TO_PROCESS:
                break
        
        current_frame += 1
        
    cap.release()
    
    if processed_frames == 0:
        return {"error": "No frames could be extracted"}

    avg_fake = np.mean(fake_probs)
    avg_real = np.mean(real_probs)
    
    # Apply Strict Threshold to reduce False Positives
    FAKE_THRESHOLD = 0.75
    SUSPICIOUS_THRESHOLD_LOW = 0.40
    
    if avg_fake > FAKE_THRESHOLD:
        final_label = "Deepfake"
        confidence = avg_fake
    elif avg_fake > SUSPICIOUS_THRESHOLD_LOW:
        final_label = "AI Generated"
        confidence = avg_fake
    else:
        final_label = "Realism"
        confidence = avg_real
        
    # Construct all_probs for frontend compatibility
    all_probs = {
        "Realism": float(avg_real),
        "Deepfake": float(avg_fake)
    }
    
    return {
        "label": final_label,
        "confidence": float(confidence),
        "frames_analyzed": processed_frames,
        "avg_fake_prob": float(avg_fake),
        "avg_real_prob": float(avg_real),
        "all_probs": all_probs
    }
