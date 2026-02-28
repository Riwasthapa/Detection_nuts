import cv2
import numpy as np

def detect_nuts(model, image, conf_threshold=0.25):
    """
    Runs YOLO detection and returns full metadata per detection.
    """
    results = model(image)[0]

    detections = []

    if results.boxes is None:
        return detections

    for box in results.boxes:
        conf = float(box.conf[0])
        if conf < conf_threshold:
            continue

        cls_id = int(box.cls[0])
        cls_name = model.names[cls_id]

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        detections.append({
            "bbox_xyxy": [x1, y1, x2, y2],
            "confidence": round(conf, 4),
            "class_id": cls_id,
            "class_name": cls_name
        })

    return detections


def clean_background_from_detections(image, boxes):
    """
    Removes background from detections and returns a transparent image
    with only the cleaned nuts at their original positions.
    
    Also returns a list of the individual cleaned nut images (cropped).

    Args:
        image: Input image (numpy array).
        boxes: List of bounding boxes [x1, y1, x2, y2].

    Returns:
        tuple: (final_composite_image, list_of_cleaned_crops)
    """
    h_img, w_img, _ = image.shape
    final_image = np.zeros((h_img, w_img, 4), dtype=np.uint8)
    cleaned_crops = []

    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = box
        
        # Crop with padding
        pad = 10
        x1_p = max(0, x1 - pad)
        y1_p = max(0, y1 - pad)
        x2_p = min(w_img, x2 + pad)
        y2_p = min(h_img, y2 + pad)
        
        cropped_img = image[y1_p:y2_p, x1_p:x2_p]
        
        if cropped_img.size == 0:
            continue

        # Background Removal using GrabCut
        mask = np.zeros(cropped_img.shape[:2], np.uint8)
        bgdModel = np.zeros((1, 65), np.float64)
        fgdModel = np.zeros((1, 65), np.float64)
        
        h_crop, w_crop = cropped_img.shape[:2]
        rect = (2, 2, w_crop - 4, h_crop - 4)
        
        try:
            cv2.grabCut(cropped_img, mask, rect, bgdModel, fgdModel, 5, cv2.GC_INIT_WITH_RECT)
            mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')
            
            # Create RGBA crop
            b, g, r_ch = cv2.split(cropped_img)
            alpha = mask2 * 255
            cropped_rgba = cv2.merge([b, g, r_ch, alpha])
            
            # Store the individual crop for classification
            cleaned_crops.append(cropped_rgba)
            
            # Place back into the final image
            roi = final_image[y1_p:y2_p, x1_p:x2_p]
            
            _, mask_new = cv2.threshold(alpha, 10, 255, cv2.THRESH_BINARY)
            mask_inv = cv2.bitwise_not(mask_new)

            img1_bg = cv2.bitwise_and(roi, roi, mask=mask_inv)
            img2_fg = cv2.bitwise_and(cropped_rgba, cropped_rgba, mask=mask_new)

            dst = cv2.add(img1_bg, img2_fg)
            final_image[y1_p:y2_p, x1_p:x2_p] = dst
            
        except Exception as e:
            print(f"Error processing nut at {box}: {e}")
            
    return final_image, cleaned_crops
