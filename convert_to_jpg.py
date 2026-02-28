import os
import argparse
from PIL import Image
from pathlib import Path

def convert_images_to_jpg(input_dir, output_dir, quality=90):
    """
    Converts all supported images in input_dir to JPG format in output_dir.
    Handles transparency by converting to white background.
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    # Create output directory if it doesn't exist
    output_path.mkdir(parents=True, exist_ok=True)
    
    supported_extensions = ('.png', '.webp', '.bmp', '.tiff', '.jpeg', '.jpg')
    
    count = 0
    errors = 0
    
    print(f"Scanning {input_path} for images...")
    
    for file_path in input_path.iterdir():
        if file_path.suffix.lower() in supported_extensions:
            try:
                # Open image
                with Image.open(file_path) as img:
                    # Handle transparency (RGBA/P to RGB)
                    if img.mode in ("RGBA", "P"):
                        img = img.convert("RGBA")
                        background = Image.new("RGB", img.size, (255, 255, 255))
                        background.paste(img, mask=img.split()[3]) # 3 is the alpha channel
                        img = background
                    else:
                        img = img.convert("RGB")
                    
                    # Define output path
                    target_file = output_path / (file_path.stem + ".jpg")
                    
                    # Save as JPG
                    img.save(target_file, "JPEG", quality=quality)
                    count += 1
                    print(f"Converted: {file_path.name} -> {target_file.name}")
            except Exception as e:
                print(f"Error converting {file_path.name}: {e}")
                errors += 1
                
    print(f"\nConversion complete!")
    print(f"Successfully converted: {count}")
    if errors > 0:
        print(f"Failed conversions: {errors}")
    print(f"Output directory: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert images to JPG format.")
    parser.add_argument("--input", "-i", type=str, default="images", help="Input directory containing images (default: images)")
    parser.add_argument("--output", "-o", type=str, default="images_jpg", help="Output directory for JPG files (default: images_jpg)")
    parser.add_argument("--quality", "-q", type=int, default=90, help="JPG quality (1-100, default: 90)")
    
    args = parser.parse_args()
    
    # Convert relative paths to absolute if necessary
    input_dir = os.path.abspath(args.input)
    output_dir = os.path.abspath(args.output)
    
    convert_images_to_jpg(input_dir, output_dir, args.quality)
