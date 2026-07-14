import os
import time
import glob
from image_preprocess import preprocess_pipeline

def find_images(base_dir: str, extensions: list = ['*.jpg', '*.jpeg', '*.png']) -> list:
    """Recursively search for image files in the dataset folder."""
    images = []
    for ext in extensions:
        # Search recursively
        path_pattern = os.path.join(base_dir, '**', ext)
        images.extend(glob.glob(path_pattern, recursive=True))
    return sorted(images)

def main():
    print("=" * 60)
    print("         BHASHINI-OCR Image Preprocessing Runner")
    print("=" * 60)
    
    # 1. Determine directories
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_dir = os.path.join(base_dir, 'datasets')
    output_dir = os.path.join(base_dir, 'outputs', 'preprocessed')
    
    print(f"Base Directory:    {base_dir}")
    print(f"Dataset Directory: {dataset_dir}")
    print(f"Output Directory:  {output_dir}")
    
    if not os.path.exists(dataset_dir):
        print(f"[-] Error: Datasets directory does not exist at {dataset_dir}")
        return
        
    # 2. Find images
    print("\nScanning for images in dataset...")
    image_paths = find_images(dataset_dir)
    num_found = len(image_paths)
    print(f"[+] Found {num_found} images in dataset.")
    
    if num_found == 0:
        print("[-] No images found to process. Please check dataset path.")
        return
        
    # Process a subset or all depending on size
    # Let's process up to 10 images for demonstration/verification
    limit = 10
    images_to_process = image_paths[:limit]
    print(f"[+] Processing first {len(images_to_process)} images...")
    
    # 3. Process images
    os.makedirs(output_dir, exist_ok=True)
    
    skew_angles = []
    stamps_removed_count = 0
    start_time = time.time()
    
    for i, img_path in enumerate(images_to_process, 1):
        rel_path = os.path.relpath(img_path, dataset_dir)
        print(f"\n[{i}/{len(images_to_process)}] Processing: {rel_path}")
        
        # Prepare output path, maintaining some structure or saving flat
        # Let's save flat with index to keep it simple but clear
        filename = os.path.basename(img_path)
        name, ext = os.path.splitext(filename)
        out_filename = f"{i:03d}_{name}_preprocessed{ext}"
        out_path = os.path.join(output_dir, out_filename)
        
        try:
            # Run pipeline
            res = preprocess_pipeline(
                image_path=img_path,
                output_path=out_path,
                enable_stamp_removal=True # Run stamp removal as test
            )
            
            skew_val = res['skew_angle']
            skew_angles.append(skew_val)
            
            stamp_rem = res['stamp_removed']
            if stamp_rem:
                stamps_removed_count += 1
                
            print(f"    -> Skew corrected: {skew_val:.2f}°")
            print(f"    -> Stamp removed:  {stamp_rem}")
            print(f"    -> Saved to:       {out_filename}")
            
        except Exception as e:
            print(f"    [-] Error processing image: {str(e)}")
            
    total_time = time.time() - start_time
    
    # 4. Print Summary
    print("\n" + "=" * 60)
    print("                     Execution Summary")
    print("=" * 60)
    print(f"Total time taken:      {total_time:.2f} seconds")
    print(f"Avg time per image:    {total_time / len(images_to_process):.3f} seconds")
    if skew_angles:
        abs_angles = [abs(a) for a in skew_angles]
        print(f"Max skew corrected:    {max(abs_angles):.2f}°")
        print(f"Avg skew corrected:    {sum(abs_angles) / len(abs_angles):.2f}°")
    print(f"Stamps removed count:  {stamps_removed_count} images")
    print(f"All preprocessed images are saved in: {output_dir}")
    print("=" * 60)

if __name__ == "__main__":
    main()
