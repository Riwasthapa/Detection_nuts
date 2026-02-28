import os
import shutil
import random

def prepare_dataset():
    base_dir = '/Users/riwasthapa/Desktop/LABELS'
    images_dir = os.path.join(base_dir, 'images_jpg')
    labels_dir = os.path.join(base_dir, 'labels')
    
    target_base = os.path.join(base_dir, 'datasets/nuts')
    os.makedirs(os.path.join(target_base, 'images/train'), exist_ok=True)
    os.makedirs(os.path.join(target_base, 'images/val'), exist_ok=True)
    os.makedirs(os.path.join(target_base, 'labels/train'), exist_ok=True)
    os.makedirs(os.path.join(target_base, 'labels/val'), exist_ok=True)

    images = [f for f in os.listdir(images_dir) if f.endswith('.jpg')]
    labels = [f for f in os.listdir(labels_dir) if f.endswith('.txt')]

    # Create a mapping from "normalized name" to label filename
    # normalized: Screenshot_2026-01-28_at_1.02.44_PM
    label_map = {}
    for l in labels:
        # Remove prefix (everything before the first hyphen)
        parts = l.split('-', 1)
        if len(parts) > 1:
            core_name = parts[1].rsplit('.', 1)[0]
            label_map[core_name] = l

    matched_pairs = []
    for img in images:
        core_name = img.rsplit('.', 1)[0].replace(' ', '_')
        if core_name in label_map:
            matched_pairs.append((img, label_map[core_name]))
        else:
            print(f"Warning: No label found for {img} (core: {core_name})")

    print(f"Found {len(matched_pairs)} matched pairs.")

    # Shuffle and split
    random.seed(42)
    random.shuffle(matched_pairs)
    
    split_idx = int(len(matched_pairs) * 0.8)
    train_pairs = matched_pairs[:split_idx]
    val_pairs = matched_pairs[split_idx:]

    def copy_pairs(pairs, split):
        for img_name, lbl_name in pairs:
            # Copy image
            src_img = os.path.join(images_dir, img_name)
            # Use original image name without spaces for consistency if preferred, 
            # but YOLO just needs them to match.
            # Let's sanitize names for YOLO safety
            safe_name = img_name.replace(' ', '_').rsplit('.', 1)[0]
            
            dst_img = os.path.join(target_base, f'images/{split}', safe_name + '.jpg')
            dst_lbl = os.path.join(target_base, f'labels/{split}', safe_name + '.txt')
            
            shutil.copy2(src_img, dst_img)
            shutil.copy2(os.path.join(labels_dir, lbl_name), dst_lbl)

    copy_pairs(train_pairs, 'train')
    copy_pairs(val_pairs, 'val')
    
    print(f"Copied {len(train_pairs)} to train and {len(val_pairs)} to val.")

if __name__ == "__main__":
    prepare_dataset()
