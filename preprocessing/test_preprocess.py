import unittest
import numpy as np
import cv2
import os
import tempfile
from image_preprocess import (
    load_image,
    resize_image,
    apply_clahe,
    apply_bilateral_filter,
    deskew_image,
    remove_stamps,
    preprocess_pipeline
)

class TestImagePreprocess(unittest.TestCase):
    def setUp(self):
        # Create a synthetic image for testing:
        # A white rectangle (text representation) on a black background
        self.test_img = np.zeros((200, 400, 3), dtype=np.uint8)
        # Background light gray, foreground dark text-like bars
        self.test_img_light = np.ones((200, 400, 3), dtype=np.uint8) * 240
        # Draw some dark bars (text lines)
        cv2.rectangle(self.test_img_light, (50, 40), (350, 70), (20, 20, 20), -1)
        cv2.rectangle(self.test_img_light, (50, 100), (300, 130), (20, 20, 20), -1)
        
        # Temp file to test loading/saving
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_path = os.path.join(self.temp_dir.name, "test_sample.jpg")
        cv2.imwrite(self.temp_path, self.test_img_light)
        
    def tearDown(self):
        self.temp_dir.cleanup()
        
    def test_load_image(self):
        # Test loading valid image
        img = load_image(self.temp_path)
        self.assertIsNotNone(img)
        self.assertEqual(img.shape, (200, 400, 3))
        
        # Test non-existent path raises FileNotFoundError
        with self.assertRaises(FileNotFoundError):
            load_image("non_existent_file.jpg")
            
    def test_resize_image(self):
        # Test resize width only
        resized = resize_image(self.test_img_light, width=200)
        self.assertEqual(resized.shape[1], 200)
        self.assertEqual(resized.shape[0], 100) # Aspect ratio maintained (400x200 -> 200x100)
        
        # Test resize height only
        resized = resize_image(self.test_img_light, height=50)
        self.assertEqual(resized.shape[0], 50)
        self.assertEqual(resized.shape[1], 100) # Aspect ratio maintained
        
        # Test resize width and height
        resized = resize_image(self.test_img_light, width=150, height=80)
        self.assertEqual(resized.shape[0], 80)
        self.assertEqual(resized.shape[1], 150)

    def test_apply_clahe(self):
        # Grayscale
        gray = cv2.cvtColor(self.test_img_light, cv2.COLOR_BGR2GRAY)
        clahe_gray = apply_clahe(gray)
        self.assertEqual(clahe_gray.shape, gray.shape)
        
        # Color BGR
        clahe_color = apply_clahe(self.test_img_light)
        self.assertEqual(clahe_color.shape, self.test_img_light.shape)
        # Ensure it enhanced contrast (i.e. not completely identical)
        self.assertFalse(np.array_equal(clahe_color, self.test_img_light))

    def test_apply_bilateral_filter(self):
        filtered = apply_bilateral_filter(self.test_img_light, d=5, sigma_color=50, sigma_space=50)
        self.assertEqual(filtered.shape, self.test_img_light.shape)

    def test_deskew_image(self):
        # Create a skewed version of the test image (e.g., rotated by 10 degrees)
        h, w = self.test_img_light.shape[:2]
        center = (w // 2, h // 2)
        angle_skew = 10.0
        M = cv2.getRotationMatrix2D(center, angle_skew, 1.0)
        skewed = cv2.warpAffine(self.test_img_light, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(240, 240, 240))
        
        # Apply deskewing
        deskewed, detected_angle = deskew_image(skewed)
        
        # Detected angle should be roughly -10 degrees (since rotation was positive 10)
        # or we rotate by negative angle to fix. Let's verify skew correction detects the skew.
        print(f"\n[Test] Injected skew: {angle_skew}°, Detected skew angle: {detected_angle:.2f}°")
        self.assertNotEqual(detected_angle, 0.0)
        self.assertTrue(abs(detected_angle + angle_skew) < 2.0) # Corrected angle should be within range of correction

    def test_remove_stamps(self):
        # Create an image with a bright red circle (representing a stamp)
        stamp_img = self.test_img_light.copy()
        cv2.circle(stamp_img, (200, 80), 25, (0, 0, 255), -1) # BGR Red circle
        
        # Run stamp removal
        no_stamp = remove_stamps(stamp_img)
        
        # The red stamp should be removed/inpainted.
        # Check if the pixel value near the circle center is no longer pure red
        center_color_before = stamp_img[80, 200]
        center_color_after = no_stamp[80, 200]
        
        self.assertEqual(list(center_color_before), [0, 0, 255])
        self.assertNotEqual(list(center_color_after), [0, 0, 255])
        # It should be close to background color (e.g. gray/white)
        self.assertTrue(center_color_after[0] >= 100) # has some blue component now
        self.assertTrue(center_color_after[1] >= 100) # has some green component now

    def test_preprocess_pipeline(self):
        # Test full pipeline end-to-end
        out_path = os.path.join(self.temp_dir.name, "output_preprocessed.jpg")
        res = preprocess_pipeline(
            image_path=self.temp_path,
            output_path=out_path,
            target_width=300,
            enable_stamp_removal=True
        )
        
        self.assertIn('original', res)
        self.assertIn('preprocessed', res)
        self.assertIn('skew_angle', res)
        self.assertIn('stamp_removed', res)
        
        self.assertEqual(res['preprocessed'].shape[1], 300)
        self.assertTrue(os.path.exists(out_path))

if __name__ == '__main__':
    unittest.main()
