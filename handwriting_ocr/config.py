import os
import torch

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "datasets")
DATASET_PROCESSED_DIR = os.path.join(BASE_DIR, "datasets_processed")

# Data Loading Configuration
USE_PREPROCESSED_DATA = True
# Image Directories
HINDI_IMG_DIR = os.path.join(
    DATASET_DIR, 
    "Hindi", 
    "1_New_Annoatation_Google", 
    "1_New_Annoatation_Google", 
    "01_hindi_word_images"
)
TAMIL_TRAIN_DIR = os.path.join(DATASET_DIR, "Tamil", "train", "train")
TAMIL_VAL_DIR = os.path.join(DATASET_DIR, "Tamil", "val", "val")
TAMIL_TEST_DIR = os.path.join(DATASET_DIR, "Tamil", "test", "test")

# Annotation File Paths
# (Tamil annotation files will be generated automatically if they don't exist)
TAMIL_TRAIN_ANNO = os.path.join(DATASET_DIR, "Tamil", "train_annotations.txt")
TAMIL_VAL_ANNO = os.path.join(DATASET_DIR, "Tamil", "val_annotations.txt")
TAMIL_TEST_ANNO = os.path.join(DATASET_DIR, "Tamil", "test_annotations.txt")

# Hyperparameters
BATCH_SIZE = 32
IMAGE_HEIGHT = 48  # Increased from 32: Indic script diacritics (matras, vowel marks)
                   # extend vertically above/below the base character. At 32px they
                   # get clipped or squished, causing wrong character predictions.
                   # 48 preserves modifiers without the memory cost of 64.
MAX_IMAGE_WIDTH = 512
NUM_WORKERS = 0  # 0 is safest for Windows multi-processing compatibility
RANDOM_SEED = 42

# Device Configuration
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# GPU / cuDNN Configuration
# Applied automatically when CUDA is available.
if torch.cuda.is_available():
    torch.backends.cudnn.enabled   = True   # Enable cuDNN acceleration
    torch.backends.cudnn.benchmark = True   # Auto-tune fastest conv algorithm per input shape
    USE_AMP = True                          # Mixed Precision (torch.cuda.amp)
else:
    torch.backends.cudnn.enabled   = False
    torch.backends.cudnn.benchmark = False
    USE_AMP = False                         # AMP disabled on CPU

# Vocabulary Configuration
VOCAB_SAVE_PATH = os.path.join(BASE_DIR, "handwriting_ocr", "vocab.json")

# Phase 2: CRNN Model Configuration
CNN_IN_CHANNELS = 1     # Input channels (1 for grayscale)
RNN_HIDDEN_SIZE = 256   # Hidden size of LSTM layers
RNN_DROPOUT = 0.3       # Increased to 0.3 for regularization

# Phase 3: Training Configuration
EPOCHS = 50
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.02     # Increased from 1e-5 to 0.02 for regularization (AdamW weight decay)
SCHEDULER_TYPE = "plateau"  # Changed from "cosine" to "plateau" for aggressive decay on plateau
EARLY_STOPPING_PATIENCE = 8  # Reduced from 10 to 8 epochs
GRAD_CLIP_NORM = 5.0

# Outputs
CHECKPOINT_DIR = os.path.join(BASE_DIR, "outputs", "checkpoints")
LOG_DIR = os.path.join(BASE_DIR, "outputs", "logs")
REPORT_DIR = os.path.join(BASE_DIR, "outputs", "reports")
