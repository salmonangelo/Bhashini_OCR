import os
import sys
import argparse
import logging
import random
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
from handwriting_ocr.dataloader import create_dataloaders
from handwriting_ocr.model import CRNN
from handwriting_ocr.losses import get_ctc_loss
from handwriting_ocr.scheduler import get_scheduler
from handwriting_ocr.checkpoint import CheckpointManager
from handwriting_ocr.trainer import Trainer

logger = logging.getLogger("HandwrittenOCR.Train")

def parse_args():
    parser = argparse.ArgumentParser(description="Train CRNN + CTC OCR model on Hindi and Tamil datasets.")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=config.BATCH_SIZE, help="Batch size for training")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint file to resume training from")
    parser.add_argument("--device", type=str, default=config.DEVICE, choices=["cpu", "cuda"], help="Device to train on")
    parser.add_argument("--checkpoint_dir", type=str, default=config.CHECKPOINT_DIR, help="Directory to save model checkpoints")
    parser.add_argument("--log_dir", type=str, default=config.LOG_DIR, help="Directory to save logs (CSV and Tensorboard)")
    return parser.parse_args()

def main():
    args = parse_args()
    
    # 1. Initialize Logging and Seeds
    setup_logging()
    logger.info("=" * 60)
    logger.info("             Handwritten OCR CRNN Training Pipeline")
    logger.info("=" * 60)
    
    seed_everything(config.RANDOM_SEED)
    
    # 2. Check and Load Vocabulary
    if not os.path.exists(config.VOCAB_SAVE_PATH):
        logger.error(
            f"Vocabulary file not found at {config.VOCAB_SAVE_PATH}. "
            "Please run verification (Phase 1/2) first to build vocabulary."
        )
        sys.exit(1)
        
    vocab = Vocabulary.load(config.VOCAB_SAVE_PATH)
    logger.info(f"Loaded Vocabulary size: {len(vocab)}")
    
    # 3. Load Datasets
    logger.info("Loading Hindi Dataset...")
    hindi_samples = load_hindi_dataset(config.HINDI_IMG_DIR)
    logger.info(f"Loaded {len(hindi_samples)} Hindi samples.")
    
    logger.info("Loading Tamil Dataset (with verification)...")
    try:
        tamil_train = load_tamil_dataset(
            config.TAMIL_TRAIN_DIR, config.TAMIL_TRAIN_ANNO,
            split_name="train", report_dir=config.REPORT_DIR, strict=True,
            verify=False
        )
        tamil_val = load_tamil_dataset(
            config.TAMIL_VAL_DIR, config.TAMIL_VAL_ANNO,
            split_name="val", report_dir=config.REPORT_DIR, strict=True,
            verify=False
        )
        tamil_test = load_tamil_dataset(
            config.TAMIL_TEST_DIR, config.TAMIL_TEST_ANNO,
            split_name="test", report_dir=config.REPORT_DIR, strict=True,
            verify=False
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        logger.error(f"Tamil dataset loading failed: {exc}")
        logger.error(
            f"Verification reports saved to: {config.REPORT_DIR}. "
            "Fix the dataset issues and re-run training."
        )
        sys.exit(1)
    logger.info(
        f"Tamil — Train: {len(tamil_train)}, Val: {len(tamil_val)}, "
        f"Test: {len(tamil_test)} verified samples."
    )
    
    # 4. Dynamic Hindi Splits (80% train, 10% val, 10% test)
    logger.info("Splitting Hindi Dataset...")
    random.shuffle(hindi_samples)
    n_hindi = len(hindi_samples)
    n_train = int(n_hindi * 0.8)
    n_val = int(n_hindi * 0.1)
    
    hindi_train = hindi_samples[:n_train]
    hindi_val = hindi_samples[n_train:n_train + n_val]
    hindi_test = hindi_samples[n_train + n_val:]
    
    # Combine lists
    train_samples = hindi_train + tamil_train
    val_samples = hindi_val + tamil_val
    test_samples = hindi_test + tamil_test
    
    logger.info(
        f"Combined dataset split sizes: "
        f"Train: {len(train_samples)}, Val: {len(val_samples)}, Test: {len(test_samples)}"
    )
    
    # 5. Instantiate Datasets and Dataloaders
    logger.info("Initializing PyTorch datasets and loaders...")
    train_dataset = HandwrittenDataset(
        train_samples, vocab, height=config.IMAGE_HEIGHT, max_width=config.MAX_IMAGE_WIDTH, augment=True
    )
    val_dataset = HandwrittenDataset(
        val_samples, vocab, height=config.IMAGE_HEIGHT, max_width=config.MAX_IMAGE_WIDTH, augment=False
    )
    test_dataset = HandwrittenDataset(
        test_samples, vocab, height=config.IMAGE_HEIGHT, max_width=config.MAX_IMAGE_WIDTH, augment=False
    )
    
    train_loader, val_loader, _ = create_dataloaders(
        train_dataset, 
        val_dataset, 
        test_dataset, 
        batch_size=args.batch_size, 
        num_workers=config.NUM_WORKERS
    )
    
    # 6. Initialize CRNN Model
    logger.info("Initializing CRNN Model...")
    model = CRNN(
        vocab_size=len(vocab),
        in_channels=config.CNN_IN_CHANNELS,
        hidden_size=config.RNN_HIDDEN_SIZE,
        dropout=config.RNN_DROPOUT
    )
    
    # 7. Optimizer, Loss, and Scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY
    )
    
    loss_fn = get_ctc_loss(blank_index=0)
    
    scheduler = get_scheduler(
        optimizer, 
        scheduler_type=config.SCHEDULER_TYPE, 
        epochs=args.epochs,
        patience=4
    )
    
    # 8. Checkpoint Manager and GradScaler
    checkpoint_manager = CheckpointManager(checkpoint_dir=args.checkpoint_dir)
    use_amp = (args.device == "cuda" and torch.cuda.is_available())
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    
    # 9. Optional: Resume Training
    start_epoch = 1
    best_cer = float("inf")
    best_wer = float("inf")
    best_epoch = None
    epochs_no_improve = 0
    if args.resume:
        start_epoch, _, best_cer, best_wer, best_epoch, epochs_no_improve = checkpoint_manager.load(
            filepath=args.resume,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=args.device
        )
        # Advance epoch since we load the completed epoch state
        start_epoch += 1
        
    # 10. Instantiate Trainer and Fit
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        vocab=vocab,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        loss_fn=loss_fn,
        device=args.device,
        checkpoint_manager=checkpoint_manager,
        early_stopping_patience=config.EARLY_STOPPING_PATIENCE,
        grad_clip_norm=config.GRAD_CLIP_NORM,
        log_dir=args.log_dir,
        fresh_start=(args.resume is None)  # Archive old CSV when starting fresh
    )

    # --- Pre-Training Summary ---
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A"
    gpu_mem_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3 if torch.cuda.is_available() else 0
    cuda_ver = torch.version.cuda if torch.cuda.is_available() else "N/A"
    print()
    print("=" * 64)
    print("  CRNN OCR Training — System & Dataset Summary")
    print("=" * 64)
    print(f"  PyTorch Version      : {torch.__version__}")
    print(f"  CUDA Version         : {cuda_ver}")
    print(f"  GPU Name             : {gpu_name}")
    print(f"  GPU Total Memory     : {gpu_mem_gb:.2f} GB")
    print(f"  Device               : {args.device.upper()}")
    print(f"  AMP (Mixed Prec.)    : {config.USE_AMP}")
    print("-" * 64)
    print(f"  Training Samples     : {len(train_dataset)}")
    print(f"  Validation Samples   : {len(val_dataset)}")
    print(f"  Test Samples         : {len(test_dataset)}")
    print(f"  Vocabulary Size      : {len(vocab)}")
    print(f"  Trainable Parameters : {total_params:,}")
    print(f"  Batch Size           : {args.batch_size}")
    print(f"  Epochs               : {args.epochs}")
    print(f"  Checkpoint Dir       : {args.checkpoint_dir}")
    print(f"  Log Dir              : {args.log_dir}")
    print("=" * 64)
    print()

    # Start training!
    trainer.fit(
        epochs=args.epochs,
        start_epoch=start_epoch,
        best_cer=best_cer,
        best_wer=best_wer,
        best_epoch=best_epoch,
        epochs_no_improve=epochs_no_improve
    )

if __name__ == "__main__":
    main()
