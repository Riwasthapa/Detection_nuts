import os
import uuid

print("image_utils.py loaded")

def save_upload(file, upload_dir):
    os.makedirs(upload_dir, exist_ok=True)

    filename = f"{uuid.uuid4()}.jpg"
    filepath = os.path.join(upload_dir, filename)

    file.save(filepath)
    return filepath
