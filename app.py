import shutil
import os
import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse, JSONResponse
from PIL import Image
import io

from services.detector import DeepfakeDetector
from services.utils import validate_file_type, cleanup_file, setup_upload_dir, UPLOAD_DIR
from services.video import process_video

# Global Detector Instance
detector = DeepfakeDetector()

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    setup_upload_dir()
    try:
        detector.load_model()
    except Exception as e:
        print(f"CRITICAL ERROR: Failed to load model. {e}")
        # We don't exit here, but the app won't work for inference.
    
    try:
        yield
    except asyncio.CancelledError:
        pass  # Handle graceful shutdown
    finally:
        # Cleanup (if needed)
        pass

app = FastAPI(lifespan=lifespan)

# Mount statics
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    is_valid, file_type = validate_file_type(file.filename)
    
    if not is_valid:
        raise HTTPException(status_code=400, detail="Unsupported file type. Please upload an image (jpg, png) or video (mp4, avi).")

    temp_path = os.path.join(UPLOAD_DIR, file.filename)
    
    try:
        # Save file temporarily
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        if file_type == 'image':
            # Process Image
            try:
                img = Image.open(temp_path).convert("RGB")
                result = detector.predict_image(img)
                result['type'] = 'image'
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")
                
        elif file_type == 'video':
            # Process Video
            try:
                result = process_video(temp_path, detector)
                result['type'] = 'video'
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Error processing video: {str(e)}")
        
        return JSONResponse(content=result)
        
    finally:
        # Cleanup
        cleanup_file(temp_path)

if __name__ == "__main__":
    import uvicorn
    print("Starting server... Access the app at http://127.0.0.1:8005")
    uvicorn.run(app, host="127.0.0.1", port=8005)
