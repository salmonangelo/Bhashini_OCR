import os
import sys
import cv2
import torch
from torch.utils.data import Dataset
from typing import List, Tuple

# Add parent directory to path to import from preprocessing
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from preprocessing.image_preprocess import preprocess_pipeline
from handwriting_ocr.vocab import Vocabulary
from handwriting_ocr import config
import numpy as np

class HandwrittenDataset(Dataset):
    def __init__(
        self, 
        samples: List[Tuple[str, str]], 
        vocab: Vocabulary, 
        height: int = 32, 
        max_width: int = 512,
        augment: bool = False
    ):
        """
        PyTorch Dataset for handwritten word OCR.
        
        Args:
            samples (List[Tuple[str, str]]): List of (image_absolute_path, label_text) tuples.
            vocab (Vocabulary): Vocabulary instance for character encoding.
            height (int): Target height for images (default: 32).
            max_width (int): Maximum width allowed for images (default: 512).
        """
        self.samples = samples
        self.vocab = vocab
        self.height = height
        self.max_width = max_width
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
        """
        Get a dataset sample.
        
        Returns:
            Tuple[torch.Tensor, torch.Tensor, int, int]:
                - image tensor: shape (1, height, width) normalized to [0, 1]
                - encoded label tensor: shape (label_length,)
                - label length (int)
                - image width (int)
        """
        img_path, label = self.samples[idx]
        
        # 1 & 2. Load or Preprocess image
        img = None
        
        if getattr(config, "USE_PREPROCESSED_DATA", False):
            # Calculate the expected preprocessed path
            rel_path = os.path.relpath(img_path, config.DATASET_DIR)
            processed_path = os.path.join(config.DATASET_PROCESSED_DIR, rel_path)
            
            if os.path.exists(processed_path):
                if processed_path.isascii():
                    # Fast path: direct OpenCV read if path contains no Unicode characters
                    img = cv2.imread(processed_path, cv2.IMREAD_GRAYSCALE)
                else:
                    # Fallback: Load via numpy to support unicode paths on Windows
                    image_data = np.fromfile(processed_path, dtype=np.uint8)
                    img = cv2.imdecode(image_data, cv2.IMREAD_GRAYSCALE)
            else:
                # Fallback: preprocess, save, and use
                res = preprocess_pipeline(
                    image_path=img_path,
                    output_path=None
                )
                img = res["preprocessed"]
                if len(img.shape) == 3:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                
                # Save it for next time
                os.makedirs(os.path.dirname(processed_path), exist_ok=True)
                _, ext = os.path.splitext(processed_path)
                if ext.lower() not in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']:
                    ext = '.jpg'
                    processed_path += ext
                success, encoded_img = cv2.imencode(ext, img)
                if success:
                    encoded_img.tofile(processed_path)
                else:
                    cv2.imwrite(processed_path, img)
        else:
            # Original behavior
            res = preprocess_pipeline(
                image_path=img_path,
                output_path=None  # Do not save to disk
            )
            img = res["preprocessed"]  # BGR image from the pipeline
            
            if len(img.shape) == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
        # Apply augmentations if training and augment is enabled
        if self.augment:
            from handwriting_ocr.augmentations import apply_augmentations
            img = apply_augmentations(img)
            
        # 3. Resize image to fixed height (32 pixels), maintaining aspect ratio
        h, w = img.shape[:2]
        r = self.height / float(h)
        new_w = int(w * r)
        
        # Cap the width at max_width instead of stretching
        if new_w > self.max_width:
            new_w = self.max_width
            img_resized = cv2.resize(img, (self.max_width, self.height), interpolation=cv2.INTER_AREA)
        else:
            # Prevent 0 width for very tiny images
            new_w = max(1, new_w)
            img_resized = cv2.resize(img, (new_w, self.height), interpolation=cv2.INTER_AREA)
            
        # 4. Normalize pixel values and convert to tensor
        img_tensor = torch.from_numpy(img_resized).float() / 255.0
        img_tensor = img_tensor.unsqueeze(0)  # Shape: (1, height, width)
        
        # 5. Encode text using vocabulary
        encoded_label = self.vocab.encode(label)
        label_len = len(encoded_label)
        encoded_tensor = torch.tensor(encoded_label, dtype=torch.long)
        
        return img_tensor, encoded_tensor, label_len, new_w
