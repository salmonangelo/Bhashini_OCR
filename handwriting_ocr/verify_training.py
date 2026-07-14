import os
import sys
import torch
import torch.nn as nn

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
from handwriting_ocr.dataloader import collate_fn
from handwriting_ocr.model import CRNN
from handwriting_ocr.losses import get_ctc_loss

def main():
    logger = setup_logging()
    logger.info("=" * 60)
    logger.info("      CRNN + CTC TRAINING STEP INTEGRATION VERIFICATION")
    logger.info("=" * 60)
    
    seed_everything(config.RANDOM_SEED)
    
    # 1. Load Vocab
    if not os.path.exists(config.VOCAB_SAVE_PATH):
        logger.error(
            f"Vocabulary file not found at {config.VOCAB_SAVE_PATH}. "
            "Please run verify_ocr_pipeline.py first to build vocab."
        )
        return
        
    vocab = Vocabulary.load(config.VOCAB_SAVE_PATH)
    logger.info(f"Loaded Vocabulary size: {len(vocab)}")
    
    # 2. Load Datasets
    logger.info("Loading Hindi Dataset...")
    hindi_samples = load_hindi_dataset(config.HINDI_IMG_DIR)
    
    logger.info("Loading Tamil Dataset (with verification)...")
    tamil_train = load_tamil_dataset(
        config.TAMIL_TRAIN_DIR, config.TAMIL_TRAIN_ANNO,
        split_name="train", report_dir=config.REPORT_DIR, strict=True,
        verify=True, max_readability_checks=150
    )
    
    all_samples = hindi_samples + tamil_train
    if len(all_samples) == 0:
        logger.error("No dataset samples found. Please check paths in config.py.")
        return
        
    logger.info(f"Combined samples for verification check: {len(all_samples)}")
    
    # 3. Create Dataset and Loader
    dataset = HandwrittenDataset(all_samples, vocab, height=config.IMAGE_HEIGHT, max_width=config.MAX_IMAGE_WIDTH)
    # Fetching a single batch of size 4
    loader = torch.utils.data.DataLoader(
        dataset, 
        batch_size=4, 
        shuffle=True, 
        collate_fn=collate_fn
    )
    
    logger.info("Fetching one training batch from DataLoader...")
    images, targets, target_lengths, image_widths = next(iter(loader))
    
    # 4. Instantiate Model, Optimizer, Loss
    logger.info("Instantiating CRNN model...")
    model = CRNN(
        vocab_size=len(vocab),
        in_channels=config.CNN_IN_CHANNELS,
        hidden_size=config.RNN_HIDDEN_SIZE,
        dropout=config.RNN_DROPOUT
    )
    
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY
    )
    
    loss_fn = get_ctc_loss(blank_index=0)
    
    # 5. Capture weights before optimization step (for verifying update)
    # We will track weights from the final Linear layer (FC)
    weights_before = model.fc.weight.clone().detach()
    
    # 6. Run Forward Pass
    logger.info("Running forward pass...")
    input_lengths = (image_widths // 4) + 1
    log_probs = model(images)
    
    # 7. Compute Loss
    logger.info("Computing CTC Loss...")
    loss = loss_fn(log_probs, targets, input_lengths, target_lengths)
    loss_val = loss.item()
    
    # 8. Backward Pass
    logger.info("Running backward pass...")
    optimizer.zero_grad()
    loss.backward()
    
    # 9. Clip Gradients
    logger.info("Clipping gradients...")
    # Calculate gradient norm before clipping
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.GRAD_CLIP_NORM)
    
    # 10. Optimizer Step (updates weights)
    logger.info("Updating weights (Optimizer Step)...")
    optimizer.step()
    
    # 11. Capture weights after optimization step
    weights_after = model.fc.weight.clone().detach()
    
    # Calculate weight change norm
    weight_diff = torch.norm(weights_after - weights_before).item()
    
    # Print results
    print("\n" + "=" * 60)
    print("                 Training Step Verification")
    print("=" * 60)
    print(f"Computed CTC Loss:       {loss_val:.6f}")
    print(f"Total Gradient Norm:     {grad_norm.item():.6f} (before clipping)")
    print(f"FC Weight Change Norm:   {weight_diff:.6f}")
    
    # Verify if weights actually changed
    print("-" * 60)
    if weight_diff > 0.0:
        print("[SUCCESS] Weights updated successfully! The training iteration is valid.")
    else:
        print("[FAILURE] Weights did not update. Please verify optimizer step.")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    main()
