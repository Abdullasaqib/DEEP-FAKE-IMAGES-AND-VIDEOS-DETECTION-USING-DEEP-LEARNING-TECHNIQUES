import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
import torch.nn.functional as F
from facenet_pytorch import MTCNN
import numpy as np

class DeepfakeDetector:
    def __init__(self):
        # Switching to a more robust model tested for better accuracy and fewer false positives
        # Alternative: "dima806/deepfake_vs_real_image_detection" (Old, high false positives)
        self.model_name = "prithivMLmods/Deep-Fake-Detector-v2-Model" 
        self.processor = None
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Initialize MTCNN for face detection
        # keep_all=False means we pick the most prominent face.
        # select_largest=True ensures we likely get the main subject.
        self.mtcnn = MTCNN(keep_all=False, select_largest=True, device=self.device)

    def load_model(self):
        """Loads the model and processor into memory."""
        print(f"Loading model {self.model_name} on {self.device}...")
        try:
            self.processor = AutoImageProcessor.from_pretrained(self.model_name)
            self.model = AutoModelForImageClassification.from_pretrained(self.model_name)
            self.model.to(self.device)
            self.model.eval()
            print("Model loaded successfully.")
            print(f"Labels: {self.model.config.id2label}")
        except Exception as e:
            print(f"FAILED to load model: {e}")
            raise e

    def predict_image(self, image: Image.Image):
        """
        Runs inference on a single PIL Image.
        Returns a dict with label and confidence.
        Includes a threshold check to reduce false positives.
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        # Ensure RGB
        if image.mode != "RGB":
            image = image.convert("RGB")

        # --- FACE CROPPING LOGIC ---
        try:
            # MTCNN expects PIL image
            # Detect and get the cropped face
            # save_path=None because we don't want to save to disk here
            img_cropped = self.mtcnn(image)
             
            if img_cropped is not None:
                # MTCNN returns a tensor (C, H, W) normalized to [-1, 1] if post_process=True (default).
                # However, AutoImageProcessor expects standard image input (PIL or numpy).
                # We need to convert the tensor back to PIL or feed it if the processor accepts it.
                # Actually, MTCNN(return_prob=False) returns a tensor.
                # To get a PIL image, we can just use the coordinates, OR we can normalize the tensor back.
                
                # Simpler approach: Use MTCNN to detect boxes, then crop using PIL to avoid tensor conversion issues
                # with the Hugging Face processor.
                boxes, _ = self.mtcnn.detect(image)
                
                if boxes is not None:
                    # Pick the largest face (already sorted by MTCNN if select_largest=True but let's be safe)
                    # boxes is a list of [x1, y1, x2, y2]
                    box = boxes[0]
                    x1, y1, x2, y2 = [int(b) for b in box]
                    
                    # Add a small margin?
                    # The model might need some context, but usually tight crops are okay for these models.
                    # Let's crop with a safe margin if possible.
                    width, height = image.size
                    margin = 20
                    x1 = max(0, x1 - margin)
                    y1 = max(0, y1 - margin)
                    x2 = min(width, x2 + margin)
                    y2 = min(height, y2 + margin)
                    
                    image = image.crop((x1, y1, x2, y2))
                    print("Face detected and cropped.")
                else:
                    print("No face detected by MTCNN. Using full image.")
            else:
                 print("No face detected (img_cropped is None). Using full image.")

        except Exception as e:
            print(f"MTCNN Error (falling back to full image): {e}")

        # --- END FACE CROPPING LOGIC ---

        # --- TTA (Test Time Augmentation) ---
        # We run inference twice: once on original, once on flipped.
        # This improves robustness.
        
        # 1. Original
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = F.softmax(outputs.logits, dim=-1)
        
        # 2. Flipped
        img_flipped = image.transpose(Image.FLIP_LEFT_RIGHT)
        inputs_flipped = self.processor(images=img_flipped, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs_flipped = self.model(**inputs_flipped)
            probs_flipped = F.softmax(outputs_flipped.logits, dim=-1)
            
        # Average probabilities
        avg_probs = (probs + probs_flipped) / 2.0
        
        # Get result from averaged probs
        predicted_idx = avg_probs.argmax(-1).item()
        confidence = avg_probs[0][predicted_idx].item()
        label = self.model.config.id2label[predicted_idx]
        
        all_probs = {self.model.config.id2label[i]: avg_probs[0][i].item() for i in range(len(avg_probs[0]))}

        # --- RECTIFICATION & SUSPICIOUS LOGIC ---
        # Categories:
        # > 75% Fake -> Fake
        # 40% - 75% Fake -> Suspicious
        # < 40% Fake -> Real
        
        FAKE_THRESHOLD = 0.75
        SUSPICIOUS_THRESHOLD_LOW = 0.40
        
        # Determine "Fake" probability
        fake_prob = 0.0
        for lbl, score in all_probs.items():
            if "fake" in lbl.lower():
                fake_prob = score
                break
                
        # Main Logic
        if fake_prob > FAKE_THRESHOLD:
            label = "Deepfake"
            confidence = fake_prob
        elif fake_prob > SUSPICIOUS_THRESHOLD_LOW:
            label = "AI Generated"
            confidence = fake_prob # Return the fake prob so user sees "AI Generated (57%)"
            # We enforce the label string here.
        else:
             label = "Realism"
             # If model thought it was fake but low conf, or real with high conf
             # We want to show Real confidence.
             # If fake_prob is 0.3, Real prob is ~0.7
             real_prob = 1.0 - fake_prob
             confidence = real_prob
        
        # Identify which label string corresponds to "Fake" and "Real"
        # Note: Model labels might vary (e.g. "Fake", "fake", "deepfake")
        # We normalize to check.
        
        #     is_predicted_fake = "fake" in label_lower
        # 
        #     if is_predicted_fake and confidence < FAKE_THRESHOLD:
        #         # Logic now handled above with explicit ranges
        #         pass

        return {
            "label": label,
            "confidence": confidence,
            "all_probs": all_probs
        }
