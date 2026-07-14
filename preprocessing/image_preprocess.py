import os
import cv2
import numpy as np

def load_image(image_path: str) -> np.ndarray:
    """
    Load an image from a file path. Supports non-ASCII characters in paths on Windows.
    
    Args:
        image_path: Path to the image file.
        
    Returns:
        np.ndarray: The loaded BGR image.
        
    Raises:
        FileNotFoundError: If the image path does not exist.
        ValueError: If the image cannot be decoded.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found at: {image_path}")
    
    # Read using numpy to support unicode paths on Windows
    try:
        image_data = np.fromfile(image_path, dtype=np.uint8)
        image = cv2.imdecode(image_data, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Failed to decode image from path: {image_path}")
        return image
    except Exception as e:
        if isinstance(e, (FileNotFoundError, ValueError)):
            raise e
        raise ValueError(f"Error loading image from {image_path}: {str(e)}")

def resize_image(image: np.ndarray, width: int = None, height: int = None) -> np.ndarray:
    """
    Resize the image while optionally preserving the aspect ratio.
    
    Args:
        image: Input image (BGR or Grayscale).
        width: Target width. If None, calculated from height to keep aspect ratio.
        height: Target height. If None, calculated from width to keep aspect ratio.
        
    Returns:
        np.ndarray: The resized image.
    """
    if width is None and height is None:
        return image
    
    h, w = image.shape[:2]
    
    if width is None:
        # Calculate width based on height aspect ratio
        r = height / float(h)
        dim = (int(w * r), height)
    elif height is None:
        # Calculate height based on width aspect ratio
        r = width / float(w)
        dim = (width, int(h * r))
    else:
        # Resize to absolute values
        dim = (width, height)
        
    return cv2.resize(image, dim, interpolation=cv2.INTER_AREA)

def apply_clahe(image: np.ndarray, clip_limit: float = 2.0, tile_grid_size: tuple = (8, 8)) -> np.ndarray:
    """
    Apply Contrast Limited Adaptive Histogram Equalization (CLAHE) to the image.
    If the image is color (3 channels), converts to LAB space and applies CLAHE to L channel.
    
    Args:
        image: Input image (BGR or Grayscale).
        clip_limit: Threshold for contrast limiting.
        tile_grid_size: Size of grid for histogram equalization.
        
    Returns:
        np.ndarray: The contrast-enhanced image.
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    
    if len(image.shape) == 2:
        return clahe.apply(image)
    elif len(image.shape) == 3 and image.shape[2] == 1:
        return clahe.apply(image)
    elif len(image.shape) == 3 and image.shape[2] == 3:
        # BGR color image: convert to LAB space
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l_enhanced = clahe.apply(l)
        lab_enhanced = cv2.merge((l_enhanced, a, b))
        return cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)
    else:
        return image

def apply_bilateral_filter(image: np.ndarray, d: int = 9, sigma_color: float = 75, sigma_space: float = 75) -> np.ndarray:
    """
    Apply bilateral filtering to reduce noise while keeping edges sharp.
    
    Args:
        image: Input image.
        d: Diameter of each pixel neighborhood.
        sigma_color: Filter sigma in the color space.
        sigma_space: Filter sigma in the coordinate space.
        
    Returns:
        np.ndarray: The filtered image.
    """
    return cv2.bilateralFilter(image, d, sigma_color, sigma_space)

def deskew_image(image: np.ndarray) -> tuple:
    """
    Detect skew angle and correct it by rotating the image.
    Uses the minimum area rectangle of non-background pixels.
    
    Args:
        image: Input image (BGR or Grayscale).
        
    Returns:
        (np.ndarray, float): A tuple containing:
            - The deskewed image.
            - The skew angle in degrees (negative = counter-clockwise, positive = clockwise).
    """
    # 1. Convert to grayscale if BGR
    if len(image.shape) == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
        
    # 2. Binarize the image
    # We assume text is darker than the background. So we use binary inversion.
    # Check if image is dark or light overall to decide inversion.
    mean_val = np.mean(gray)
    if mean_val > 127:
        # Light background, dark text: binarize and invert
        thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    else:
        # Dark background, light text: binarize normally
        thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        
    # 3. Find all foreground points
    pts = cv2.findNonZero(thresh)
    if pts is None:
        # No text/foreground found, return original image
        return image, 0.0
        
    # 4. Get the minimum area bounding box
    rect = cv2.minAreaRect(pts)
    (cx, cy), (w, h), angle = rect
    
    # 5. Correct the angle format
    # Identify the long side angle
    if w < h:
        long_side_angle = angle + 90.0
    else:
        long_side_angle = angle
        
    # Normalize long_side_angle to [-90, 90] range
    long_side_angle = (long_side_angle + 180) % 180 - 180
    if long_side_angle < -90.0:
        long_side_angle += 180.0
    elif long_side_angle > 90.0:
        long_side_angle -= 180.0
        
    # Only correct small skew angles (typical for document lines).
    # Large angles indicate false detections (e.g. short vertical words).
    max_skew_allowed = 20.0
    if abs(long_side_angle) <= max_skew_allowed:
        angle = long_side_angle
    else:
        angle = 0.0
        
    # If the skew is extremely small or zero, skip rotation
    if abs(angle) < 0.1:
        return image, 0.0
        
    # 6. Rotate the image around the center
    h_orig, w_orig = image.shape[:2]
    center = (w_orig // 2, h_orig // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    
    # Determine appropriate background border color
    if len(image.shape) == 3:
        border_color = (255, 255, 255) if mean_val > 127 else (0, 0, 0)
    else:
        border_color = 255 if mean_val > 127 else 0
        
    rotated = cv2.warpAffine(
        image, M, (w_orig, h_orig),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_color
    )
    
    return rotated, angle

def remove_stamps(image: np.ndarray) -> np.ndarray:
    """
    Remove colored stamps (red, blue, purple ink) from the document image.
    Uses HSV thresholding and inpainting.
    If image is grayscale, stamp removal is not performed (returns original).
    
    Args:
        image: Input BGR image.
        
    Returns:
        np.ndarray: The image with stamps removed.
    """
    if len(image.shape) != 3 or image.shape[2] != 3:
        # Grayscale images don't have color info for stamp detection
        return image
        
    # Convert to HSV color space
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # Define ranges for typical stamp colors (red, blue, purple)
    # Using a higher saturation threshold (120+) and value threshold (120+) to avoid false positives
    # Red has two regions in HSV
    lower_red1 = np.array([0, 120, 120])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 120, 120])
    upper_red2 = np.array([180, 255, 255])
    
    # Blue
    lower_blue = np.array([95, 120, 120])
    upper_blue = np.array([135, 255, 255])
    
    # Purple/Magenta/Violet
    lower_purple = np.array([135, 120, 120])
    upper_purple = np.array([170, 255, 255])
    
    # Create masks
    mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)
    mask_purple = cv2.inRange(hsv, lower_purple, upper_purple)
    
    # Combine masks
    stamp_mask = mask_red1 | mask_red2 | mask_blue | mask_purple
    
    # Check if we have enough stamp pixels to avoid false positives
    h_img, w_img = image.shape[:2]
    total_pixels = h_img * w_img
    stamp_pixels = cv2.countNonZero(stamp_mask)
    
    # Require at least 500 pixels and 0.5% of image size to be detected as a stamp
    if stamp_pixels < 500 or (stamp_pixels / total_pixels) < 0.005:
        return image
        
    # Dilate mask slightly to cover edges/anti-aliasing of stamps
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    stamp_mask = cv2.dilate(stamp_mask, kernel, iterations=1)
    
    # Perform inpainting to remove the stamp and fill with neighboring content
    inpainted = cv2.inpaint(image, stamp_mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
    return inpainted

def preprocess_pipeline(
    image_path: str,
    output_path: str = None,
    target_width: int = None,
    target_height: int = None,
    clip_limit: float = 2.0,
    tile_grid_size: tuple = (8, 8),
    filter_d: int = 9,
    filter_sigma_color: float = 75,
    filter_sigma_space: float = 75,
    enable_stamp_removal: bool = False
) -> dict:
    """
    Run the complete preprocessing pipeline on an image.
    
    Args:
        image_path: Path to input image.
        output_path: Path to save the preprocessed image (optional).
        target_width: Target width for resizing (optional).
        target_height: Target height for resizing (optional).
        clip_limit: CLAHE clip limit.
        tile_grid_size: CLAHE tile grid size.
        filter_d: Bilateral filter pixel neighborhood diameter.
        filter_sigma_color: Bilateral filter sigma in color space.
        filter_sigma_space: Bilateral filter sigma in coordinate space.
        enable_stamp_removal: Whether to run stamp removal.
        
    Returns:
        dict: A dictionary containing:
            - 'original': Original loaded image.
            - 'preprocessed': Final preprocessed image.
            - 'skew_angle': Detected skew angle.
            - 'stamp_removed': Boolean indicating if stamp removal was run.
    """
    # 1. Load image
    original = load_image(image_path)
    current = original.copy()
    
    # 2. Resize (if requested)
    if target_width is not None or target_height is not None:
        current = resize_image(current, width=target_width, height=target_height)
        
    # 3. Optional stamp removal (run on color image if enabled)
    stamp_removed = False
    if enable_stamp_removal:
        current_no_stamp = remove_stamps(current)
        # Check if stamp removal modified the image
        if not np.array_equal(current, current_no_stamp):
            stamp_removed = True
            current = current_no_stamp
            
    # 4. Contrast enhancement (CLAHE)
    current = apply_clahe(current, clip_limit=clip_limit, tile_grid_size=tile_grid_size)
    
    # 5. Denoising (Bilateral filtering)
    current = apply_bilateral_filter(
        current, d=filter_d, sigma_color=filter_sigma_color, sigma_space=filter_sigma_space
    )
    
    # 6. Deskew correction
    current, skew_angle = deskew_image(current)
    
    # 7. Save output (if requested)
    if output_path is not None:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        # Save using numpy/imencode to support unicode output paths
        _, ext = os.path.splitext(output_path)
        success, encoded_img = cv2.imencode(ext, current)
        if success:
            encoded_img.tofile(output_path)
        else:
            cv2.imwrite(output_path, current)
            
    return {
        'original': original,
        'preprocessed': current,
        'skew_angle': skew_angle,
        'stamp_removed': stamp_removed
    }
