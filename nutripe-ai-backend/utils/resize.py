import cv2
import os

def resize_image(
    input_path: str,
    output_path: str,
    max_size: int = 640
):
    """
    Resize image while maintaining aspect ratio.
    Longest side will be = max_size.
    """

    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Image not found: {input_path}")

    img = cv2.imread(input_path)
    if img is None:
        raise ValueError("Failed to read image")

    h, w = img.shape[:2]

    # If image already small, keep it
    if max(h, w) <= max_size:
        cv2.imwrite(output_path, img)
        return output_path

    scale = max_size / max(h, w)
    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    cv2.imwrite(output_path, resized)

    return output_path