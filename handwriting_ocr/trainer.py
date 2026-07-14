import os
import time
import csv
import logging
from datetime import datetime
import torch
import torch.nn as nn
from torch.amp import autocast, GradScaler
from torch.utils.tensorboard import SummaryWriter
from torch.optim.lr_scheduler import ReduceLROnPlateau
from typing import Optional, Any

from handwriting_ocr.metrics import ctc_greedy_decode, compute_cer, compute_wer
from handwriting_ocr.checkpoint import CheckpointManager

logger = logging.getLogger("HandwrittenOCR.Trainer")


def _gpu_mem_str(device: str) -> str:
    """Return a compact GPU memory usage string, or empty string if not on CUDA."""
    if device != "cuda" or not torch.cuda.is_available():
        return ""
    allocated = torch.cuda.memory_allocated() / 1024 ** 3
    reserved  = torch.cuda.memory_reserved()   / 1024 ** 3
    return f"GPU: {allocated:.2f}/{reserved:.2f} GB"

class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader,
        vocab: Any,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any],
        scaler: torch.amp.GradScaler,
        loss_fn: nn.Module,
        device: str,
        checkpoint_manager: CheckpointManager,
        early_stopping_patience: int = 10,
        grad_clip_norm: float = 5.0,
        log_dir: str = "outputs/logs",
        fresh_start: bool = True
    ):
        """
        Trainer class to manage training loops, validation, mixed precision, and logging.
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.vocab = vocab
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.loss_fn = loss_fn
        self.device = device
        self.checkpoint_manager = checkpoint_manager
        self.early_stopping_patience = early_stopping_patience
        self.grad_clip_norm = grad_clip_norm
        self.log_dir = log_dir
        
        # Setup AMP (Automatic Mixed Precision)
        self.use_amp = (self.device == "cuda")
        self.scaler = scaler
        
        # Logs directories
        os.makedirs(self.log_dir, exist_ok=True)
        self.csv_log_path = os.path.join(self.log_dir, "training_log.csv")
        self.writer = SummaryWriter(log_dir=self.log_dir)

        # On a fresh (non-resumed) run, archive any existing CSV so new epochs
        # are stored in a clean file — old run history is not lost.
        if fresh_start and os.path.exists(self.csv_log_path):
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            archived = os.path.join(self.log_dir, f"training_log_{ts}.csv")
            os.rename(self.csv_log_path, archived)
            logger.info(f"Previous training log archived to: {archived}")

        # Write CSV header if starting fresh
        if not os.path.exists(self.csv_log_path):
            with open(self.csv_log_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["epoch", "train_loss", "val_loss", "cer", "wer", "lr", "epoch_time_sec", "gpu_alloc_gb"])

    def train_one_epoch(self, epoch: int) -> float:
        """Run one training epoch. Retries on CUDA OOM by halving batch size."""
        self.model.train()
        total_loss = 0.0
        n_batches = len(self.train_loader)

        for batch_idx, batch in enumerate(self.train_loader):
            images, targets, target_lengths, image_widths = batch
            # Move data to target device
            images = images.to(self.device)
            targets = targets.to(self.device)

            # Sequence lengths derived from CNN pooling reduction: (W // 4) + 1
            input_lengths = (image_widths // 4) + 1
            
            # Explicitly move sequence lengths to active device
            target_lengths = target_lengths.to(self.device)
            input_lengths = input_lengths.to(self.device)

            self.optimizer.zero_grad()

            try:
                # Forward pass under mixed precision autocast
                with autocast('cuda', enabled=self.use_amp):
                    log_probs = self.model(images)
                    loss = self.loss_fn(log_probs, targets, input_lengths, target_lengths)

                # Backpropagation under GradScaler
                self.scaler.scale(loss).backward()

                # Unscale gradients before clipping to ensure correct norm calculation
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.grad_clip_norm)

                # Optimizer step & scaler update
                self.scaler.step(self.optimizer)
                self.scaler.update()

                total_loss += loss.item()

            except RuntimeError as oom_err:
                if "out of memory" in str(oom_err).lower() and self.device == "cuda":
                    torch.cuda.empty_cache()
                    # Try to reduce the batch by slicing
                    current_bs = images.shape[0]
                    half_bs = max(current_bs // 2, 1)
                    logger.warning(
                        f"[OOM] Epoch {epoch} | Batch {batch_idx+1}: CUDA out of memory "
                        f"(batch={current_bs}). Retrying with {half_bs} samples..."
                    )
                    try:
                        images   = images[:half_bs]
                        targets  = targets[:half_bs]
                        target_lengths = target_lengths[:half_bs]
                        image_widths   = image_widths[:half_bs]
                        input_lengths  = (image_widths // 4) + 1
                        
                        target_lengths = target_lengths.to(self.device)
                        input_lengths = input_lengths.to(self.device)
                        self.optimizer.zero_grad()
                        with autocast('cuda', enabled=self.use_amp):
                            log_probs = self.model(images)
                            loss = self.loss_fn(log_probs, targets, input_lengths, target_lengths)
                        self.scaler.scale(loss).backward()
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.grad_clip_norm)
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                        total_loss += loss.item()
                        logger.info(f"[OOM-Recovery] Batch {batch_idx+1} completed with half batch size ({half_bs}).")
                    except RuntimeError as oom2:
                        torch.cuda.empty_cache()
                        logger.error(f"[OOM] Second OOM at batch {batch_idx+1} even with half batch. Skipping batch. Error: {oom2}")
                        self.optimizer.zero_grad()
                else:
                    raise

            if (batch_idx + 1) % 100 == 0 or (batch_idx + 1) == n_batches:
                pct = 100.0 * (batch_idx + 1) / n_batches
                logger.info(
                    f"  [Epoch {epoch}] Batch {batch_idx+1}/{n_batches} ({pct:.1f}%) | "
                    f"Loss: {loss.item():.4f}"
                )

        return total_loss / n_batches

    def validate_one_epoch(self) -> tuple:
        """Run one validation epoch and compute CER / WER."""
        self.model.eval()
        total_loss = 0.0
        n_batches = len(self.val_loader)
        
        all_preds = []
        all_targets = []
        
        with torch.no_grad():
            for images, targets, target_lengths, image_widths in self.val_loader:
                images = images.to(self.device)
                targets = targets.to(self.device)
                input_lengths = (image_widths // 4) + 1
                
                target_lengths = target_lengths.to(self.device)
                input_lengths = input_lengths.to(self.device)
                
                with autocast('cuda', enabled=self.use_amp):
                    log_probs = self.model(images)
                    loss = self.loss_fn(log_probs, targets, input_lengths, target_lengths)
                    
                total_loss += loss.item()
                
                # Greedy Decode predicted log probabilities
                preds = ctc_greedy_decode(log_probs, self.vocab)
                all_preds.extend(preds)
                
                # Decode target ground truths (taking original lengths into account)
                for i in range(len(targets)):
                    t_len = target_lengths[i].item()
                    t_indices = targets[i, :t_len].tolist()
                    target_text = self.vocab.decode(t_indices, remove_blank=False)
                    all_targets.append(target_text)
                    
        val_loss = total_loss / n_batches
        cer = compute_cer(all_preds, all_targets)
        wer = compute_wer(all_preds, all_targets)
        
        return val_loss, cer, wer

    def fit(
        self, 
        epochs: int, 
        start_epoch: int = 1, 
        best_cer: float = float("inf"), 
        best_wer: float = float("inf"),
        best_epoch: int = None,
        epochs_no_improve: int = 0
    ):
        """Fit loop for model training."""
        logger.info(f"Starting training on device: {self.device} for {epochs} epochs...")

        total_start_time = time.time()
        best_epoch = best_epoch if best_epoch is not None else start_epoch
        epoch_times = []

        for epoch in range(start_epoch, epochs + 1):
            epoch_start = time.time()

            # 1. Train and Validate
            train_loss = self.train_one_epoch(epoch)
            val_loss, cer, wer = self.validate_one_epoch()

            epoch_time = time.time() - epoch_start
            epoch_times.append(epoch_time)

            # 2. Get current learning rate
            current_lr = self.optimizer.param_groups[0]["lr"]

            # 3. LR Scheduler step
            if self.scheduler:
                if isinstance(self.scheduler, ReduceLROnPlateau):
                    self.scheduler.step(cer)  # Plateau monitors validation metric (CER)
                else:
                    self.scheduler.step()

            # 4. Check if validation CER improved
            is_best = cer < best_cer
            if is_best:
                best_cer = cer
                best_wer = wer
                best_epoch = epoch
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            # 5. Save training state checkpoint
            self.checkpoint_manager.save(
                self.model, self.optimizer, self.scheduler, self.scaler, epoch, cer, best_cer, best_wer, best_epoch, epochs_no_improve, is_best
            )

            # 6. Logging
            elapsed = time.time() - total_start_time
            avg_epoch_time = elapsed / (epoch - start_epoch + 1)
            eta = avg_epoch_time * (epochs - epoch)
            gpu_mem = _gpu_mem_str(self.device)

            logger.info(
                f"Epoch {epoch:03d}/{epochs:03d} | "
                f"Loss(T/V): {train_loss:.4f}/{val_loss:.4f} | "
                f"CER: {cer:.4f} | WER: {wer:.4f} | "
                f"LR: {current_lr:.1e} | {gpu_mem} | "
                f"Time: {epoch_time:.1f}s | "
                f"ETA: {int(eta // 60)}m {int(eta % 60)}s"
            )

            # Log to TensorBoard
            self.writer.add_scalar("Loss/Train", train_loss, epoch)
            self.writer.add_scalar("Loss/Val", val_loss, epoch)
            self.writer.add_scalar("Metric/CER", cer, epoch)
            self.writer.add_scalar("Metric/WER", wer, epoch)
            self.writer.add_scalar("LearningRate", current_lr, epoch)
            if self.device == "cuda" and torch.cuda.is_available():
                self.writer.add_scalar("GPU/MemAllocGB", torch.cuda.memory_allocated() / 1024**3, epoch)

            # Log to CSV file
            gpu_alloc_gb = torch.cuda.memory_allocated() / 1024**3 if self.device == "cuda" else 0.0
            with open(self.csv_log_path, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([epoch, train_loss, val_loss, cer, wer, current_lr, round(epoch_time, 2), round(gpu_alloc_gb, 3)])

            # --- Epoch 1 detailed summary ---
            if epoch == 1:
                best_path = os.path.join(self.checkpoint_manager.checkpoint_dir, "best_model.pth")
                last_path = os.path.join(self.checkpoint_manager.checkpoint_dir, "last_model.pth")
                ckpt_path = best_path if is_best else last_path
                print()
                print("=" * 64)
                print("  Epoch 1 Summary")
                print("=" * 64)
                print(f"  Training Loss      : {train_loss:.6f}")
                print(f"  Validation Loss    : {val_loss:.6f}")
                print(f"  CER                : {cer:.4f}  ({cer*100:.2f}%)")
                print(f"  WER                : {wer:.4f}  ({wer*100:.2f}%)")
                print(f"  Learning Rate      : {current_lr:.2e}")
                print(f"  GPU Memory         : {gpu_mem if gpu_mem else 'N/A (CPU)'}")
                print(f"  Checkpoint saved   : {ckpt_path}")
                print(f"  TensorBoard logs   : {self.log_dir}")
                print(f"  Epoch time         : {epoch_time:.1f}s")
                print("=" * 64)
                print()

            # 7. Check Early Stopping
            if epochs_no_improve >= self.early_stopping_patience:
                logger.info(
                    f"Early stopping triggered at Epoch {epoch} "
                    f"(no CER improvement for {self.early_stopping_patience} epochs)."
                )
                break

        self.writer.close()
        
        # Load best model weights back into self.model at the end of training
        best_path = os.path.join(self.checkpoint_manager.checkpoint_dir, "best_model.pth")
        if os.path.exists(best_path):
            try:
                logger.info(f"Loading best validation checkpoint from {best_path} into model...")
                checkpoint = torch.load(best_path, map_location=self.device)
                self.model.load_state_dict(checkpoint["model_state_dict"])
                logger.info("Successfully loaded best validation model weights.")
            except Exception as e:
                logger.error(f"Failed to load best validation checkpoint: {e}")

        logger.info("Training pipeline completed!")

        # --- Final Training Report ---
        total_time = time.time() - total_start_time
        avg_epoch_t = sum(epoch_times) / len(epoch_times) if epoch_times else 0
        best_path = os.path.join(self.checkpoint_manager.checkpoint_dir, "best_model.pth")
        model_size_mb = os.path.getsize(best_path) / 1024**2 if os.path.exists(best_path) else 0
        h = int(total_time // 3600)
        m = int((total_time % 3600) // 60)
        s = int(total_time % 60)
        print()
        print("=" * 64)
        print("  Final Training Report")
        print("=" * 64)
        print(f"  Best Validation CER  : {best_cer:.4f}  ({best_cer*100:.2f}%)")
        print(f"  Best Validation WER  : {best_wer:.4f}  ({best_wer*100:.2f}%)")
        print(f"  Best Epoch           : {best_epoch}")
        print(f"  Total Training Time  : {h}h {m}m {s}s")
        print(f"  Average Epoch Time   : {avg_epoch_t:.1f}s")
        print(f"  Best Model Path      : {best_path}")
        print(f"  Model File Size      : {model_size_mb:.2f} MB")
        print(f"  TensorBoard Logs     : {self.log_dir}")
        print(f"  CSV Log              : {self.csv_log_path}")
        print("=" * 64)
        print()
