import torch.nn as nn

def get_ctc_loss(blank_index: int = 0) -> nn.Module:
    """
    Initialize PyTorch's Connectionist Temporal Classification (CTC) loss module.
    
    Args:
        blank_index (int): Index of the CTC blank token (default: 0).
        
    Returns:
        nn.Module: The configured CTCLoss module.
    """
    return nn.CTCLoss(
        blank=blank_index,
        reduction="mean",
        zero_infinity=True  # Inf loss is set to zero to avoid crashing training on alignment errors
    )
