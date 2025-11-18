import cv2
import numpy as np

class ThresholdClassifier:
    def __init__(self, fill_threshold=0.35, blur_kernel_size=5, adaptive_block_size=11):
        """
        Initialize classifier with parameters
        """
        self.fill_threshold = fill_threshold
        self.blur_kernel_size = blur_kernel_size
        self.adaptive_block_size = adaptive_block_size
        self.constant_c = 2
    
    def is_filled(self, bubble_patch):
        """
        Determine if a bubble is filled using adaptive thresholding
        Returns: (is_filled, confidence_ratio)
        """
        if bubble_patch is None:
            return False, 0.0
        
        # Convert to grayscale if needed
        if len(bubble_patch.shape) == 3:
            gray = cv2.cvtColor(bubble_patch, cv2.COLOR_BGR2GRAY)
        else:
            gray = bubble_patch.copy()
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (self.blur_kernel_size, self.blur_kernel_size), 0)
        
        # Apply adaptive threshold - better for varying lighting
        thresh = cv2.adaptiveThreshold(
            blurred, 
            255, 
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY_INV, 
            self.adaptive_block_size, 
            self.constant_c
        )
        
        # Create circular mask to focus on bubble area only
        mask = self._create_circular_mask(thresh.shape)
        
        # Apply mask to thresholded image
        masked_thresh = cv2.bitwise_and(thresh, thresh, mask=mask)
        
        # Calculate fill ratio
        total_pixels = cv2.countNonZero(mask)
        if total_pixels == 0:
            return False, 0.0
            
        filled_pixels = cv2.countNonZero(masked_thresh)
        fill_ratio = filled_pixels / total_pixels
        
        # Determine if filled based on threshold
        is_filled = fill_ratio > self.fill_threshold
        
        return is_filled, fill_ratio
    
    def _create_circular_mask(self, shape):
        """Create a circular mask for bubble isolation"""
        height, width = shape
        center = (width // 2, height // 2)
        radius = min(width, height) // 2 - 2
        
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.circle(mask, center, radius, 255, -1)
        return mask
    
    def classify_all_bubbles(self, bubbles_dict):
        """
        Classify all extracted bubbles
        Returns: Dictionary with question -> option -> (is_filled, confidence)
        """
        results = {}
        
        for question, options in bubbles_dict.items():
            results[question] = {}
            
            for option, bubble_patch in options.items():
                is_filled, confidence = self.is_filled(bubble_patch)
                results[question][option] = {
                    "filled": is_filled,
                    "confidence": confidence
                }
        
        return results