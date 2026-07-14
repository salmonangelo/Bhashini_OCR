import os
import sys
import time
import random
from concurrent.futures import ThreadPoolExecutor
from PIL import Image

# Add root folder to sys.path to run from handwriting_ocr directory
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from handwriting_ocr import config
from handwriting_ocr.utils import (
    seed_everything, 
    setup_logging, 
    load_hindi_dataset, 
    load_tamil_dataset
)
from handwriting_ocr.vocab import Vocabulary
from handwriting_ocr.dataset import HandwrittenDataset
from handwriting_ocr.dataloader import create_dataloaders

def get_image_size(path: str) -> tuple:
    """Read image dimensions without loading full pixels (very fast)."""
    try:
        with Image.open(path) as img:
            return img.size  # (width, height)
    except Exception:
        return None

def main():
    # 1. Initialize Logging and Seeds
    logger = setup_logging()
    logger.info("=" * 60)
    logger.info("      Handwritten OCR Pipeline Verification (Phase 1)")
    logger.info("=" * 60)
    
    seed_everything(config.RANDOM_SEED)
    
    # 2. Load Datasets
    logger.info("Loading Hindi Dataset...")
    hindi_samples = load_hindi_dataset(config.HINDI_IMG_DIR)
    logger.info(f"Loaded {len(hindi_samples)} Hindi samples.")
    
    logger.info("Loading Tamil Dataset (with verification)...")
    tamil_train = load_tamil_dataset(
        config.TAMIL_TRAIN_DIR, config.TAMIL_TRAIN_ANNO,
        split_name="train", report_dir=config.REPORT_DIR, strict=True
    )
    tamil_val = load_tamil_dataset(
        config.TAMIL_VAL_DIR, config.TAMIL_VAL_ANNO,
        split_name="val", report_dir=config.REPORT_DIR, strict=True
    )
    tamil_test = load_tamil_dataset(
        config.TAMIL_TEST_DIR, config.TAMIL_TEST_ANNO,
        split_name="test", report_dir=config.REPORT_DIR, strict=True
    )
    logger.info(
        f"Tamil — Train: {len(tamil_train)}, Val: {len(tamil_val)}, "
        f"Test: {len(tamil_test)} verified samples."
    )
    
    # 3. Dynamic Hindi Splits (80% train, 10% val, 10% test)
    logger.info("Splitting Hindi Dataset...")
    random.shuffle(hindi_samples)
    n_hindi = len(hindi_samples)
    n_train = int(n_hindi * 0.8)
    n_val = int(n_hindi * 0.1)
    
    hindi_train = hindi_samples[:n_train]
    hindi_val = hindi_samples[n_train:n_train + n_val]
    hindi_test = hindi_samples[n_train + n_val:]
    
    # Combine the samples
    train_samples = hindi_train + tamil_train
    val_samples = hindi_val + tamil_val
    test_samples = hindi_test + tamil_test
    
    # 4. Build Unified Vocabulary
    logger.info("Building unified vocabulary from all labels...")
    vocab = Vocabulary()
    
    # Extract labels from all samples
    all_labels = [sample[1] for sample in (train_samples + val_samples + test_samples)]
    vocab.build_vocab(all_labels)
    
    # Save the vocabulary
    vocab.save(config.VOCAB_SAVE_PATH)
    logger.info(f"Vocabulary built and saved to: {config.VOCAB_SAVE_PATH}")
    logger.info(f"Vocabulary Size: {len(vocab)}")
    
    # Calculate Max Label Length
    max_label_len = max(len(vocab.encode(label)) for label in all_labels) if all_labels else 0
    
    # 5. Compute Average Image Dimensions
    logger.info("Estimating average image dimensions...")
    # Gather all image paths
    all_image_paths = [sample[0] for sample in (train_samples + val_samples + test_samples)]
    
    # To run quickly, we randomly sample up to 5000 images to estimate the average size
    sample_size = min(5000, len(all_image_paths))
    sampled_paths = random.sample(all_image_paths, sample_size)
    
    logger.info(f"Calculating average size from a representative sample of {sample_size} images...")
    
    widths = []
    heights = []
    
    # Use thread pool to speed up PIL header reading
    with ThreadPoolExecutor(max_workers=16) as executor:
        sizes = list(executor.map(get_image_size, sampled_paths))
        
    for size in sizes:
        if size is not None:
            widths.append(size[0])
            heights.append(size[1])
            
    avg_width = sum(widths) / len(widths) if widths else 0
    avg_height = sum(heights) / len(heights) if heights else 0
    
    # 6. Instantiate PyTorch Datasets
    logger.info("Instantiating datasets...")
    train_dataset = HandwrittenDataset(train_samples, vocab, height=config.IMAGE_HEIGHT, max_width=config.MAX_IMAGE_WIDTH)
    val_dataset = HandwrittenDataset(val_samples, vocab, height=config.IMAGE_HEIGHT, max_width=config.MAX_IMAGE_WIDTH)
    test_dataset = HandwrittenDataset(test_samples, vocab, height=config.IMAGE_HEIGHT, max_width=config.MAX_IMAGE_WIDTH)
    
    # 7. Instantiate Dataloaders
    logger.info("Creating PyTorch Dataloaders...")
    train_loader, val_loader, test_loader = create_dataloaders(
        train_dataset, 
        val_dataset, 
        test_dataset, 
        batch_size=config.BATCH_SIZE, 
        num_workers=config.NUM_WORKERS
    )
    
    # 8. Test run a batch
    logger.info("Testing data loading batch...")
    try:
        # Load a batch from train_loader
        batch = next(iter(train_loader))
        images, targets, target_lengths, image_widths = batch
        logger.info(f"Successfully loaded a test batch.")
        logger.info(f"  - Batched Images Shape:  {images.shape}")
        logger.info(f"  - Batched Targets Shape: {targets.shape}")
        logger.info(f"  - Target Lengths Shape:  {target_lengths.shape}")
        logger.info(f"  - Image Widths Shape:    {image_widths.shape}")
    except Exception as e:
        logger.error(f"Failed to load test batch: {str(e)}")
        raise e
        
    # 9. Print final statistics
    print("\n" + "=" * 60)
    print("                     Final Statistics")
    print("=" * 60)
    print(f"Number of training samples:    {len(train_samples)}")
    print(f"Number of validation samples:  {len(val_samples)}")
    print(f"Number of testing samples:     {len(test_samples)}")
    print(f"Vocabulary size:               {len(vocab)}")
    print(f"Maximum label length:          {max_label_len}")
    print(f"Average image width:           {avg_width:.2f} pixels (sampled)")
    print(f"Average image height:          {avg_height:.2f} pixels (sampled)")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    main()
