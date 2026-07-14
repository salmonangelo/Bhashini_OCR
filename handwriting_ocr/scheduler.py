from torch.optim import Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from typing import Union

def get_scheduler(
    optimizer: Optimizer, 
    scheduler_type: str = "cosine", 
    epochs: int = 100,
    **kwargs
) -> Union[CosineAnnealingLR, ReduceLROnPlateau]:
    """
    Get learning rate scheduler for the optimizer.
    
    Args:
        optimizer (Optimizer): The optimizer to attach the scheduler to.
        scheduler_type (str): Type of scheduler ("cosine" or "plateau").
        epochs (int): Number of total epochs (used to set T_max in CosineAnnealingLR).
        **kwargs: Additional hyperparameters for scheduler setup.
        
    Returns:
        Union[CosineAnnealingLR, ReduceLROnPlateau]: The initialized scheduler instance.
    """
    if scheduler_type.lower() == "cosine":
        T_max = kwargs.get("T_max", epochs)
        eta_min = kwargs.get("eta_min", 1e-6)
        return CosineAnnealingLR(optimizer, T_max=T_max, eta_min=eta_min)
        
    elif scheduler_type.lower() == "plateau":
        mode = kwargs.get("mode", "min")
        factor = kwargs.get("factor", 0.5)
        patience = kwargs.get("patience", 5)
        threshold = kwargs.get("threshold", 1e-4)
        min_lr = kwargs.get("min_lr", 1e-6)
        return ReduceLROnPlateau(
            optimizer, 
            mode=mode, 
            factor=factor, 
            patience=patience, 
            threshold=threshold,
            min_lr=min_lr
        )
        
    else:
        raise ValueError(f"Unknown scheduler type: {scheduler_type}. Supported: 'cosine', 'plateau'")
