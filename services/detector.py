import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
import torch.nn.functional as F

class DeepfakeDetector:
    def __init__(self):
        # Switching to a more robust model
        self.model_name = "dima806/deepfake_vs_real_image_detection"
        self.processor = None
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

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
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        # Ensure RGB
        if image.mode != "RGB":
            image = image.convert("RGB")

        # Preprocess
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)

        # Inference
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probs = F.softmax(logits, dim=-1)
        
        # Get result
        predicted_idx = logits.argmax(-1).item()
        confidence = probs[0][predicted_idx].item()
        label = self.model.config.id2label[predicted_idx]

        # Return standardized structure
        # We also return 'all_probs' mapping for the video aggregator
        return {
            "label": label,
            "confidence": confidence,
            "all_probs": {self.model.config.id2label[i]: probs[0][i].item() for i in range(len(probs[0]))}
        }
