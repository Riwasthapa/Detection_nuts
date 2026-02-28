import cv2
import numpy as np

def enhance_image(image):
    """
    Enhance image for detection & cropping consistency.
    """

    if image is None:
        raise ValueError("enhance_image received None")

    # 1. Mild denoising (preserves edges)
    denoised = cv2.GaussianBlur(image, (3, 3), 0)

    # 2. Sharpening
    kernel = np.array([
        [0, -1,  0],
        [-1, 5, -1],
        [0, -1,  0]
    ])
    sharpened = cv2.filter2D(denoised, -1, kernel)

    # 3. CLAHE on luminance
    lab = cv2.cvtColor(sharpened, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )
    cl = clahe.apply(l)

    enhanced = cv2.cvtColor(
        cv2.merge((cl, a, b)),
        cv2.COLOR_LAB2BGR
    )

    return enhanced
