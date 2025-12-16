import os
import shutil
from typing import Tuple

ALLOWED_IMAGE_EXTENSIONS = {'jpg', 'jpeg', 'png', 'webp'}
ALLOWED_VIDEO_EXTENSIONS = {'mp4', 'mov', 'avi', 'mkv'}
UPLOAD_DIR = "uploads"

def validate_file_type(filename: str) -> Tuple[bool, str]:
    """
    Validates if the file is an allowed image or video.
    Returns (is_valid, file_type) where file_type is 'image', 'video', or None.
    """
    if '.' not in filename:
        return False, None
    
    ext = filename.rsplit('.', 1)[1].lower()
    
    if ext in ALLOWED_IMAGE_EXTENSIONS:
        return True, 'image'
    if ext in ALLOWED_VIDEO_EXTENSIONS:
        return True, 'video'
    
    return False, None

def setup_upload_dir():
    """Ensures the upload directory exists."""
    if not os.path.exists(UPLOAD_DIR):
        os.makedirs(UPLOAD_DIR)

def cleanup_file(filepath: str):
    """Removes a file from the filesystem."""
    try:
        if os.path.exists(filepath):
            os.remove(filepath)
    except Exception as e:
        print(f"Error cleaning up file {filepath}: {e}")
