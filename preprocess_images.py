#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Image Preprocessing: Resize and crop images to 272×408

This script:
1. Loads all images from input folder
2. Resizes while maintaining aspect ratio
3. Center crops to exactly 272×408
4. Saves to output folder
"""

import os
from PIL import Image
from pathlib import Path
from tqdm import tqdm

# Configuration
INPUT_DIR = "/Users/andreyvlasenko/Documents/TPC/FATGAN/FatGAN/Pics/curlu/"
OUTPUT_DIR = "/Users/andreyvlasenko/Documents/TPC/FATGAN/FatGAN/Pics/curlu_resized/"
TARGET_WIDTH = 272
TARGET_HEIGHT = 408

# Supported image formats
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff', '.webp'}

def resize_and_crop(image, target_width, target_height):
    """
    Resize image to target size with center cropping.
    
    Strategy:
    1. Calculate aspect ratios
    2. Resize so the smaller dimension fits exactly
    3. Center crop the larger dimension
    
    Args:
        image: PIL Image
        target_width: Target width (272)
        target_height: Target height (408)
    
    Returns:
        PIL Image of exact size (target_width, target_height)
    """
    original_width, original_height = image.size
    target_aspect = target_width / target_height
    original_aspect = original_width / original_height
    
    # Resize so that the image covers the target dimensions
    # (one dimension will match exactly, the other will be larger or equal)
    if original_aspect > target_aspect:
        # Image is wider than target - fit height, crop width
        new_height = target_height
        new_width = int(original_width * (target_height / original_height))
    else:
        # Image is taller than target - fit width, crop height
        new_width = target_width
        new_height = int(original_height * (target_width / original_width))
    
    # Resize image
    resized = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
    
    # Calculate crop box for center crop
    left = (new_width - target_width) // 2
    top = (new_height - target_height) // 2
    right = left + target_width
    bottom = top + target_height
    
    # Crop to exact target size
    cropped = resized.crop((left, top, right, bottom))
    
    return cropped


def process_images():
    """Process all images in input directory"""
    
    # Create output directory if it doesn't exist
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Get list of all image files
    input_path = Path(INPUT_DIR)
    image_files = [
        f for f in input_path.iterdir() 
        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
    ]
    
    if not image_files:
        print(f"❌ No images found in {INPUT_DIR}")
        print(f"   Looking for extensions: {IMAGE_EXTENSIONS}")
        return
    
    print("="*70)
    print(f"Image Preprocessing: Resize to {TARGET_WIDTH}×{TARGET_HEIGHT}")
    print("="*70)
    print(f"Input folder:  {INPUT_DIR}")
    print(f"Output folder: {OUTPUT_DIR}")
    print(f"Found {len(image_files)} images")
    print("="*70)
    
    successful = 0
    failed = 0
    skipped = 0
    
    # Process each image
    with tqdm(image_files, desc="Processing images", unit="image") as pbar:
        for img_file in pbar:
            try:
                # Check if output file already exists
                output_file = Path(OUTPUT_DIR) / img_file.name
                if output_file.exists():
                    pbar.set_postfix_str(f"Skipped: {img_file.name}")
                    skipped += 1
                    continue
                
                # Load image
                img = Image.open(img_file)
                
                # Convert to RGB if necessary (handles RGBA, grayscale, etc.)
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                
                # Resize and crop
                processed = resize_and_crop(img, TARGET_WIDTH, TARGET_HEIGHT)
                
                # Verify output size
                assert processed.size == (TARGET_WIDTH, TARGET_HEIGHT), \
                    f"Size mismatch: expected {(TARGET_WIDTH, TARGET_HEIGHT)}, got {processed.size}"
                
                # Save processed image
                processed.save(output_file, 'JPEG', quality=95)
                
                successful += 1
                pbar.set_postfix_str(f"✓ {img_file.name}")
                
            except Exception as e:
                failed += 1
                pbar.set_postfix_str(f"✗ {img_file.name}: {str(e)}")
                print(f"\n❌ Error processing {img_file.name}: {e}")
                continue
    
    # Print summary
    print("\n" + "="*70)
    print("Processing Complete!")
    print("="*70)
    print(f"✅ Successful: {successful}")
    if skipped > 0:
        print(f"⏭️  Skipped (already exist): {skipped}")
    if failed > 0:
        print(f"❌ Failed: {failed}")
    print(f"\nProcessed images saved to: {OUTPUT_DIR}")
    print("="*70)
    
    # Show example of first few output files
    if successful > 0:
        output_files = list(Path(OUTPUT_DIR).iterdir())[:5]
        print("\nFirst processed images:")
        for f in output_files:
            if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS:
                img = Image.open(f)
                print(f"  {f.name}: {img.size} ({img.mode})")


if __name__ == "__main__":
    try:
        process_images()
    except KeyboardInterrupt:
        print("\n\n⚠️  Processing interrupted by user")
    except Exception as e:
        print(f"\n❌ Fatal error: {e}")
        import traceback
        traceback.print_exc()
