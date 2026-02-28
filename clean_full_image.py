import os
import cv2
import numpy as np
from ultralytics import YOLO

def clean_full_image():
    # Paths
    model_path = 'runs/detect/nut_detection_data23_v5/weights/best.pt'
    source_dir = 'test1'
    output_dir = 'output/full_cleaned_images'

    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        return
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Load model
    print(f"Loading model: {model_path}")
    model = YOLO(model_path)

    # Use existing list of images from source_dir
    image_files = [f for f in os.listdir(source_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    for img_file in image_files:
        image_path = os.path.join(source_dir, img_file)
        
        # Read image
        print(f"Processing: {image_path}")
        image = cv2.imread(image_path)
        if image is None:
            print(f"Could not read image: {image_path}")
            continue

        h_img, w_img, _ = image.shape
        
        # Create a blank transparent image (BGRA)
        final_image = np.zeros((h_img, w_img, 4), dtype=np.uint8)
        
        # Output path
        base_name = os.path.splitext(img_file)[0]
        output_path = os.path.join(output_dir, f"{base_name}_cleaned.png")

        # Inference
        results = model(image)

        for i, r in enumerate(results):
            boxes = r.boxes.xyxy.cpu().numpy().astype(int)
            
            print(f"Found {len(boxes)} nuts.")
            
            for j, box in enumerate(boxes):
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
                    
                    # Place back into the final image
                    
                    # Extract the region from final_image
                    roi = final_image[y1_p:y2_p, x1_p:x2_p]
                    
                    # Create a mask of the new crop where alpha > 0
                    _, mask_new = cv2.threshold(alpha, 10, 255, cv2.THRESH_BINARY)
                    mask_inv = cv2.bitwise_not(mask_new)

                    # Black-out the area of nut in ROI
                    img1_bg = cv2.bitwise_and(roi, roi, mask=mask_inv)
                    
                    # Take only region of nut from new crop
                    img2_fg = cv2.bitwise_and(cropped_rgba, cropped_rgba, mask=mask_new)

                    # Put nut in ROI and modify the main image
                    dst = cv2.add(img1_bg, img2_fg)
                    final_image[y1_p:y2_p, x1_p:x2_p] = dst
                    
                except Exception as e:
                    print(f"Error processing nut {j} in {img_file}: {e}")

        # Save final image
        cv2.imwrite(output_path, final_image)
        print(f"Saved to {output_path}")

    print(f"Processing complete. All results saved to {output_dir}")

if __name__ == "__main__":
    clean_full_image()
