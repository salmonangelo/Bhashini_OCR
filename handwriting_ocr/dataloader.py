import torch
from torch.utils.data import DataLoader
from typing import List, Tuple

def collate_fn(batch: List[Tuple[torch.Tensor, torch.Tensor, int, int]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Custom collate function for handwritten OCR batches.
    Pads variable image widths and variable label lengths dynamically.
    
    Args:
        batch: List of tuples returned by HandwrittenDataset:
               (image_tensor, encoded_label_tensor, label_length, image_width)
               
    Returns:
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            - batched_images: shape (N, 1, height, max_width_in_batch) padded with 1.0 (white background)
            - targets: shape (N, max_label_length_in_batch) padded with 0 (index of blank token)
            - target_lengths: shape (N,)
            - image_widths: shape (N,)
    """
    images, labels, label_lengths, image_widths = zip(*batch)
    
    batch_size = len(batch)
    
    # 1. Pad images to the maximum width in this batch
    max_w = max(image_widths)
    # Derive height dynamically from the actual image tensors (shape: 1 x H x W)
    # so this works regardless of config.IMAGE_HEIGHT (32, 48, 64, etc.)
    height = images[0].shape[1]
    batched_images = torch.ones((batch_size, 1, height, max_w), dtype=torch.float32)
    
    for i, img in enumerate(images):
        w = img.shape[2]
        batched_images[i, :, :, :w] = img
        
    # 2. Pad labels to the maximum label length in this batch
    max_label_len = max(label_lengths)
    # Padding with index 0 (blank/CTC blank token)
    batched_labels = torch.zeros((batch_size, max_label_len), dtype=torch.long)
    
    for i, label in enumerate(labels):
        batched_labels[i, :len(label)] = label
        
    # 3. Convert lengths and widths to tensors
    target_lengths = torch.tensor(label_lengths, dtype=torch.long)
    image_widths_tensor = torch.tensor(image_widths, dtype=torch.long)
    
    return batched_images, batched_labels, target_lengths, image_widths_tensor

def create_dataloaders(
    train_dataset,
    val_dataset,
    test_dataset,
    batch_size: int = 32,
    num_workers: int = 0
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create PyTorch DataLoaders for train, validation, and test datasets.
    
    Args:
        train_dataset: Dataset instance for training.
        val_dataset: Dataset instance for validation.
        test_dataset: Dataset instance for testing.
        batch_size (int): Size of batches.
        num_workers (int): Number of workers for loading data.
        
    Returns:
        Tuple[DataLoader, DataLoader, DataLoader]: (train_loader, val_loader, test_loader)
    """
    pin_memory = torch.cuda.is_available()
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=pin_memory
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=pin_memory
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=pin_memory
    )
    
    return train_loader, val_loader, test_loader
