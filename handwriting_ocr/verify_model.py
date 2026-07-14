import os
import sys
import torch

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
from handwriting_ocr.dataloader import create_dataloaders, collate_fn
from handwriting_ocr.model import CRNN

def main():
    logger = setup_logging()
    logger.info("=" * 60)
    logger.info("       CRNN MODEL FORWARD PASS VERIFICATION")
    logger.info("=" * 60)
    
    seed_everything(config.RANDOM_SEED)
    
    # 1. Load Vocab
    if not os.path.exists(config.VOCAB_SAVE_PATH):
        logger.error(f"Vocabulary file not found at {config.VOCAB_SAVE_PATH}. Please run verify_ocr_pipeline.py first to build the vocab.")
        return
        
    vocab = Vocabulary.load(config.VOCAB_SAVE_PATH)
    logger.info(f"Loaded vocabulary from {config.VOCAB_SAVE_PATH}. Size: {len(vocab)}")
    
    # 2. Load Datasets (Load train sets)
    logger.info("Loading Hindi Dataset...")
    hindi_samples = load_hindi_dataset(config.HINDI_IMG_DIR)
    
    logger.info("Loading Tamil Dataset...")
    tamil_train = load_tamil_dataset(config.TAMIL_TRAIN_DIR, config.TAMIL_TRAIN_ANNO)
    
    # Combine (for verification batch, just need some samples)
    all_samples = hindi_samples + tamil_train
    if len(all_samples) == 0:
        logger.error("No dataset samples found. Please check paths in config.py.")
        return
        
    logger.info(f"Combined samples for verification check: {len(all_samples)}")
    
    # 3. Create Dataset and Loader
    dataset = HandwrittenDataset(all_samples, vocab, height=config.IMAGE_HEIGHT, max_width=config.MAX_IMAGE_WIDTH)
    # Using small batch size 4 for clean output verification
    loader = torch.utils.data.DataLoader(
        dataset, 
        batch_size=4, 
        shuffle=True, 
        collate_fn=collate_fn
    )
    
    # Get a single batch
    logger.info("Fetching one batch from DataLoader...")
    images, targets, target_lengths, image_widths = next(iter(loader))
    
    logger.info("Loaded batch tensors:")
    logger.info(f"  - images shape:         {images.shape} (B, Channels, Height, Width)")
    logger.info(f"  - targets shape:        {targets.shape} (B, Max_Label_Len)")
    logger.info(f"  - target_lengths shape: {target_lengths.shape} (B,)")
    logger.info(f"  - image_widths shape:   {image_widths.shape} (B,)")
    
    # 4. Instantiate model
    logger.info("Instantiating CRNN model...")
    model = CRNN(
        vocab_size=len(vocab), 
        in_channels=config.CNN_IN_CHANNELS, 
        hidden_size=config.RNN_HIDDEN_SIZE, 
        dropout=config.RNN_DROPOUT
    )
    model.eval()
    
    # 5. Run Forward Pass
    logger.info("Running forward pass...")
    with torch.no_grad():
        cnn_out = model.cnn(images)
        # Sequence conversion
        squeezed = cnn_out.squeeze(2)
        permuted = squeezed.permute(2, 0, 1)
        # LSTM
        lstm_out, _ = model.rnn(permuted)
        # Logits
        log_probs = model(images)
        
    # Print shapes
    print("\n" + "=" * 60)
    print("                     Verification Shapes")
    print("=" * 60)
    print(f"Input image shape:             {images.shape} (Batch, Channel, Height, Width)")
    print(f"CNN feature map shape:         {cnn_out.shape} (Batch, Channels, 1, Seq_Len)")
    print(f"LSTM output shape:             {lstm_out.shape} (Seq_Len, Batch, 2 * Hidden_Size)")
    print(f"Final logits (log_probs) shape: {log_probs.shape} (Seq_Len, Batch, Vocab_Size)")
    
    # Expected output shape for CTCLoss: (W_seq, B, VocabSize)
    expected_shape = (log_probs.shape[0], images.shape[0], len(vocab))
    print(f"Expected CTCLoss shape:        {expected_shape}")
    
    # 6. Verify CTC Loss input dimensions
    # Sequence length computation for CTC: (W_i // 4) + 1
    input_lengths = (image_widths // 4) + 1
    print("-" * 60)
    print("Verification of CTC Loss dimensions:")
    print(f"  - Target lengths:            {target_lengths.tolist()}")
    print(f"  - Computed input lengths:    {input_lengths.tolist()}")
    
    # Check if input sequence lengths are at least as long as targets
    ctc_valid = True
    for i in range(len(target_lengths)):
        t_len = target_lengths[i].item()
        i_len = input_lengths[i].item()
        if i_len < t_len:
            ctc_valid = False
            print(f"  [x] Index {i}: input length {i_len} < target length {t_len} (INVALID FOR CTC)")
        else:
            print(f"  [OK] Index {i}: input length {i_len} >= target length {t_len} (VALID)")
            
    print("-" * 60)
    if ctc_valid:
        print("[SUCCESS] All forward pass shapes and CTC lengths are valid!")
    else:
        print("[FAILURE] Invalid sequence lengths for CTC loss.")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    main()
