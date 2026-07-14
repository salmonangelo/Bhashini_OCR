import cv2
import numpy as np
import random

def random_rotation(img: np.ndarray, max_angle: float = 8.0) -> np.ndarray:
    """Rotate the image by a random angle between -max_angle and +max_angle."""
    angle = random.uniform(-max_angle, max_angle)
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    # Use 255 (white) as padding value for handwritten text on white backgrounds
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)

def random_shear(img: np.ndarray, max_shear: float = 0.1) -> np.ndarray:
    """Apply a random shear transformation to mimic slanted handwriting."""
    shear_x = random.uniform(-max_shear, max_shear)
    shear_y = random.uniform(-max_shear, max_shear)
    h, w = img.shape[:2]
    
    # Define affine transformation matrix
    M = np.array([
        [1.0, shear_x, 0.0],
        [shear_y, 1.0, 0.0]
    ], dtype=np.float32)
    
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)

def random_stroke_width(img: np.ndarray) -> np.ndarray:
    """Randomly dilate or erode the text to vary the stroke width (simulates different pens)."""
    val = random.random()
    if val < 0.15:
        # Thicken the text: since text is dark on white background, erode the image to thicken the dark areas
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        return cv2.erode(img, kernel, iterations=1)
    elif val < 0.30:
        # Thicken the text further
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        return cv2.erode(img, kernel, iterations=1)
    elif val < 0.45:
        # Thin the text: dilate the image to expand white areas (thinning dark text)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        return cv2.dilate(img, kernel, iterations=1)
    return img

def random_brightness_contrast(img: np.ndarray, alpha_range=(0.7, 1.3), beta_range=(-30, 30)) -> np.ndarray:
    """Adjust brightness and contrast of the image."""
    alpha = random.uniform(*alpha_range)
    beta = random.uniform(*beta_range)
    # Apply transform: new_img = alpha * img + beta
    adjusted = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
    return adjusted

def random_blur(img: np.ndarray, max_kernel_size: int = 3) -> np.ndarray:
    """Apply Gaussian blur to simulate slight focus blur or ink bleeding."""
    if random.random() < 0.3:
        ksize = random.choice([3, 5])
        if ksize <= max_kernel_size:
            return cv2.GaussianBlur(img, (ksize, ksize), 0)
    return img

def apply_augmentations(img: np.ndarray) -> np.ndarray:
    """Apply the complete pipeline of random augmentations."""
    img = img.copy()
    
    # 1. Stroke width variations
    img = random_stroke_width(img)
    
    # 2. Geometric distortions (rotation & shear)
    if random.random() < 0.6:
        img = random_rotation(img, max_angle=8.0)
    if random.random() < 0.5:
        img = random_shear(img, max_shear=0.08)
        
    # 3. Brightness and contrast adjustments
    if random.random() < 0.6:
        img = random_brightness_contrast(img)
        
    # 4. Blur / Noise
    img = random_blur(img)
    
    return img
