# Deepfake Detection System

A web-based application for detecting deepfake images and videos using advanced deep learning models. Built for CSE Final Year Project.

## Features

- **Image Detection**: Analyzes uploaded images (JPG, PNG) using a pre-trained Transformer model.
- **Video Detection**: Extracts frames from videos (MP4, AVI), analyzes them individually, and aggregates the results to determine if a video is Real or Fake.
- **Modern UI**: Clean, responsive web interface.
- **FastAPI Backend**: High-performance Python backend.

## Tech Stack

- **Backend**: Python, FastAPI
- **Model**: Hugging Face Transformers (`dima806/deepfake_vs_real_image_detection`), PyTorch
- **Image Processing**: OpenCV, Pillow
- **Frontend**: HTML5, CSS3, JavaScript (Vanilla)

## Setup Instructions

### Prerequisites

- Python 3.8+
- Git

### Installation

1. Clone the repository:
   ```bash
   git clone <repository_url>
   cd deepfake-app
   ```

2. Create a virtual environment:
   ```bash
   python -m venv venv
   # Windows
   block_venv\Scripts\activate
   # Mac/Linux
   source venv/bin/activate
   ,/venv/scripts/activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Running the Application

1. Start the server:
   ```bash
   python app.py
   # OR
   uvicorn app:app --reload
   ```
   
   *Note: On first run, the system will download the model (approx. 500MB). This may take a few minutes.*

2. Open your browser and navigate to:
   ```
   http://localhost:8000
   ```

## Architecture & Code Breakdown

### Backend Structure

#### `app.py`
The entry point of the application.
- **`lifespan(app)`**: Manages startup tasks like loading the heavy AI model once and creating upload directories.
- **`home(request)`**: Serving the frontend HTML interface.
- **`predict(file)`**: The main API endpoint. It determines if the file is an image or video and routes it to the appropriate service logic.

#### `services/detector.py`
Handles all interaction with the Hugging Face AI model.
- **`DeepfakeDetector` Class**: Wrapper for the model to keep state.
- **`img_process` / `model`**: Uses `AutoImageProcessor` and `SiglipForImageClassification`.
- **`predict_image(image)`**: Takes a raw image, runs it through the model, and returns the confidence score (Softmax probability).

#### `services/video.py`
Video specific logic to handle the temporal dimension.
- **`process_video(path, detector)`**: 
  1. Opens video using `cv2.VideoCapture`.
  2. Iterates through frames, extracting one every ~0.5 seconds (smart stride calculation).
  3. Sends each frame to `detector.predict_image()`.
  4. Aggregates results by calculating the mean `Fake` probability across all frames.

#### `services/utils.py`
Helper functions for safety and file management.
- **`validate_file_type(filename)`**: strict extension checking used by the API.
- **`cleanup_file(path)`**: Ensures no user data remains on the server after processing.

### Frontend Structure

#### `static/app.js`
- **`handleFiles()`**: Provides instant client-side preview for images/videos.
- **`form.onsubmit`**: Sends `FormData` asynchronously (AJAX) to `/predict` so the page doesn't reload.
- **`displayResults(data)`**: Dynamically updates the result card, progress bars, and stats based on the JSON response.

## How It Works

1. **User Upload**: User uploads a file via the web interface.
2. **Preprocessing**: 
   - Images are resized and normalized.
   - Videos are split into frames (approx. every 0.5s).
3. **Inference**: Each image/frame is passed through the `prithivMLmods/deepfake-detector-model-v1` model (a SigLIP-based classifier).
4. **Aggregation (Video only)**: The model probabilities for "Fake" vs "Real" are averaged across all extracted frames to produce a final verdict.
5. **Result**: The system returns the classification ("Real" or "Fake") and the confidence score.

## Testing

To verify the installation without running the UI:

```bash
# Create a test script
python -c "from services.detector import DeepfakeDetector; d = DeepfakeDetector(); d.load_model(); print('Model loaded successfully!')"
```

## Limitations

- The current model is optimized for specific types of deepfakes and may not catch all variations.
- Video processing is limited to ~30 frames for performance reasons.
- Requires internet connection on first run to download model weights.

## License

MIT License
