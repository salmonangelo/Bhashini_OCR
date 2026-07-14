import os
import sys
import time
import glob
import cv2
from tqdm import tqdm

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from preprocessing.image_preprocess import preprocess_pipeline
from handwriting_ocr.config import (
    DATASET_DIR,
    DATASET_PROCESSED_DIR,
    HINDI_IMG_DIR,
    TAMIL_TRAIN_DIR,
    TAMIL_VAL_DIR,
    TAMIL_TEST_DIR,
)

def get_image_paths(directory):
    """Retrieve all common image formats recursively from a directory."""
    if not os.path.exists(directory):
        return []
    extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.webp']
    paths = []
    for ext in extensions:
        paths.extend(glob.glob(os.path.join(directory, '**', ext), recursive=True))
    return paths

def process_subset(desc, image_paths):
    skipped_count = 0
    processed_count = 0
    active_time = 0.0
    
    for img_path in tqdm(image_paths, desc=desc, unit="it"):
        rel_path = os.path.relpath(img_path, DATASET_DIR)
        out_path = os.path.join(DATASET_PROCESSED_DIR, rel_path)
        
        if os.path.exists(out_path):
            skipped_count += 1
            continue
            
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        
        try:
            start_t = time.time()
            res = preprocess_pipeline(
                image_path=img_path,
                output_path=None
            )
            img = res["preprocessed"]
            if len(img.shape) == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                
            _, ext = os.path.splitext(out_path)
            if ext.lower() not in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']:
                ext = '.jpg'
                out_path += ext
                
            success, encoded_img = cv2.imencode(ext, img)
            if success:
                encoded_img.tofile(out_path)
            else:
                cv2.imwrite(out_path, img)
                
            active_time += (time.time() - start_t)
            processed_count += 1
        except Exception:
            pass
            
    return processed_count, skipped_count, active_time

def main():
    print("============================================================")
    print("         Handwritten OCR Dataset Preprocessing Script")
    print("============================================================")
    
    print("Loading Hindi Dataset...")
    hindi_paths = get_image_paths(HINDI_IMG_DIR)
    print(f"Loaded {len(hindi_paths)} Hindi samples.")
    
    print("Loading Tamil Datasets...")
    tamil_train_paths = get_image_paths(TAMIL_TRAIN_DIR)
    tamil_val_paths = get_image_paths(TAMIL_VAL_DIR)
    tamil_test_paths = get_image_paths(TAMIL_TEST_DIR)
    
    global_start_time = time.time()
    
    h_proc, h_skip, h_time = process_subset("Processing Hindi", hindi_paths)
    tt_proc, tt_skip, tt_time = process_subset("Processing Tamil Train", tamil_train_paths)
    tv_proc, tv_skip, tv_time = process_subset("Processing Tamil Val", tamil_val_paths)
    tts_proc, tts_skip, tts_time = process_subset("Processing Tamil Test", tamil_test_paths)
    
    global_end_time = time.time()
    
    total_images_processed = h_proc + tt_proc + tv_proc + tts_proc
    total_skipped = h_skip + tt_skip + tv_skip + tts_skip
    total_time = global_end_time - global_start_time
    total_active_time = h_time + tt_time + tv_time + tts_time
    
    avg_time = total_active_time / total_images_processed if total_images_processed > 0 else 0
    
    # Get output directory size
    total_size_bytes = 0
    if os.path.exists(DATASET_PROCESSED_DIR):
        for dirpath, _, filenames in os.walk(DATASET_PROCESSED_DIR):
            for f in filenames:
                fp = os.path.join(dirpath, f)
                if not os.path.islink(fp):
                    total_size_bytes += os.path.getsize(fp)
    
    size_mb = total_size_bytes / (1024 * 1024)
    
    print("\n============================================================")
    print("                  Preprocessing Summary")
    print("============================================================")
    print(f"Total images processed       : {total_images_processed}")
    print(f"Skipped existing images      : {total_skipped}")
    print(f"Total time                   : {total_time:.2f} seconds")
    print(f"Total active processing time : {total_active_time:.2f} seconds")
    print(f"Average time per image       : {avg_time:.4f} seconds")
    print(f"Output directory size        : {size_mb:.2f} MB ({total_size_bytes} bytes)")
    print(f"Processed images saved to    : {DATASET_PROCESSED_DIR}")

if __name__ == "__main__":
    main()
