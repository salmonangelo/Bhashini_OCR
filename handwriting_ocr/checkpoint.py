import os
import torch
import logging
from typing import Dict, Any, Tuple, Optional

logger = logging.getLogger("HandwrittenOCR.Checkpoint")

class CheckpointManager:
    def __init__(self, checkpoint_dir: str):
        """
        Manages saving and loading model training checkpoints.
        
        Args:
            checkpoint_dir (str): Directory where checkpoints should be stored.
        """
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(self.checkpoint_dir, exist_ok=True)

    def save(
        self, 
        model: torch.nn.Module, 
        optimizer: torch.optim.Optimizer, 
        scheduler: Optional[Any], 
        scaler: Optional[Any],
        epoch: int, 
        cer: float, 
        best_cer: float,
        best_wer: float,
        best_epoch: int,
        epochs_no_improve: int,
        is_best: bool = False,
        name: str = "last_model.pth"
    ):
        """
        Save a training checkpoint.
        
        Args:
            model (nn.Module): The model to save.
            optimizer (Optimizer): The optimizer state.
            scheduler (Optional): The scheduler state.
            scaler (Optional): The mixed precision GradScaler state.
            epoch (int): The current epoch number.
            cer (float): Current validation Character Error Rate.
            best_cer (float): Best validation Character Error Rate so far.
            best_wer (float): Best validation Word Error Rate so far.
            best_epoch (int): Epoch where best metrics were achieved.
            epochs_no_improve (int): Number of epochs without improvement.
            is_best (bool): If True, also saves this checkpoint as 'best_model.pth'.
            name (str): Filename for the default save path (default: 'last_model.pth').
        """
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
            "scaler_state_dict": scaler.state_dict() if scaler else None,
            "cer": cer,
            "best_cer": best_cer,
            "best_wer": best_wer,
            "best_epoch": best_epoch,
            "epochs_no_improve": epochs_no_improve
        }
        
        # Save last checkpoint
        last_path = os.path.join(self.checkpoint_dir, name)
        try:
            torch.save(checkpoint, last_path)
            logger.info(f"Saved checkpoint to {last_path}")
        except Exception as e:
            logger.error(f"Failed to save checkpoint: {str(e)}")
            
        # Save epoch checkpoint every 5 epochs
        if epoch % 5 == 0:
            epoch_path = os.path.join(self.checkpoint_dir, f"model_epoch_{epoch}.pth")
            try:
                torch.save(checkpoint, epoch_path)
                logger.info(f"Saved periodic checkpoint to {epoch_path}")
            except Exception as e:
                logger.error(f"Failed to save periodic checkpoint: {str(e)}")
                
        # Save best model
        if is_best:
            best_path = os.path.join(self.checkpoint_dir, "best_model.pth")
            try:
                torch.save(checkpoint, best_path)
                logger.info(f"Saved best model checkpoint to {best_path} (New Best CER: {cer:.4f})")
            except Exception as e:
                logger.error(f"Failed to save best model checkpoint: {str(e)}")

    def load(
        self, 
        filepath: str, 
        model: torch.nn.Module, 
        optimizer: Optional[torch.optim.Optimizer] = None, 
        scheduler: Optional[Any] = None,
        scaler: Optional[Any] = None,
        device: str = "cpu"
    ) -> Tuple[int, float, float, float, int, int]:
        """
        Load states from a training checkpoint.
        
        Args:
            filepath (str): Path to checkpoint file.
            model (nn.Module): Model to load state dict into.
            optimizer (Optional[Optimizer]): Optimizer to load state dict into.
            scheduler (Optional): Scheduler to load state dict into.
            scaler (Optional): GradScaler to load state dict into.
            device (str): Device to map tensors to (default: 'cpu').
            
        Returns:
            Tuple[int, float, float, float, int, int]: (loaded_epoch, loaded_cer, loaded_best_cer, loaded_best_wer, loaded_best_epoch, loaded_epochs_no_improve)
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Checkpoint file not found: {filepath}")
            
        logger.info(f"Loading checkpoint from {filepath}...")
        checkpoint = torch.load(filepath, map_location=device)
        
        # Move model to device explicitly before loading states, as requested
        model.to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        logger.info("Successfully loaded model state dict.")
        
        if optimizer and "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            # Ensure every tensor inside optimizer.state is correctly mapped to active device
            for state in optimizer.state.values():
                for k, v in state.items():
                    if isinstance(v, torch.Tensor):
                        state[k] = v.to(device)
            logger.info("Successfully loaded optimizer state dict and moved all state tensors to device.")
            
        if scheduler and "scheduler_state_dict" in checkpoint and checkpoint["scheduler_state_dict"]:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            logger.info("Successfully loaded scheduler state dict.")
            
        if scaler and "scaler_state_dict" in checkpoint and checkpoint["scaler_state_dict"]:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
            logger.info("Successfully loaded GradScaler state dict.")
            
        epoch = checkpoint.get("epoch", 0)
        cer = checkpoint.get("cer", float("inf"))
        best_cer = checkpoint.get("best_cer", cer)
        best_wer = checkpoint.get("best_wer", float("inf"))
        best_epoch = checkpoint.get("best_epoch", epoch)
        epochs_no_improve = checkpoint.get("epochs_no_improve", 0)
        logger.info(
            f"Checkpoint loaded. Resuming from Epoch {epoch} with saved validation CER {cer:.4f} "
            f"(Best CER so far: {best_cer:.4f}, Best WER: {best_wer:.4f}, Best Epoch: {best_epoch}, Epochs no improve: {epochs_no_improve})"
        )
        
        return epoch, cer, best_cer, best_wer, best_epoch, epochs_no_improve
