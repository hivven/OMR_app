import cv2
import numpy as np
import json
import os

class BubbleExtractor:
    def __init__(self, template_path="../template.json", bubble_radius=40):
        """Initialize with template configuration"""
        try:
            with open(template_path, 'r') as f:
                self.template = json.load(f)
        except FileNotFoundError:
            # Try absolute path
            template_path = os.path.join(os.path.dirname(__file__), template_path)
            with open(template_path, 'r') as f:
                self.template = json.load(f)
        
        self.bubble_coords = self.template["bubble_coordinates"]
        self.bubble_radius = self.template.get("bubble_radius", bubble_radius)
        self.patch_size = self.bubble_radius * 2
    
    def extract_all_bubbles(self, warped_image, debug_mode=False):
        """
        Extract bubble regions for all questions
        Returns: Dict with question -> option -> bubble patch
        """
        bubbles = {}
        
        for question, options in self.bubble_coords.items():
            bubbles[question] = {}
            
            for option, coords in options.items():
                x, y = coords
                patch = self._extract_single_bubble(warped_image, x, y)
                
                if patch is not None:
                    bubbles[question][option] = patch
        
        return bubbles
    
    def _extract_single_bubble(self, image, center_x, center_y):
        """
        Extract a single bubble region around the given coordinates
        """
        height, width = image.shape[:2]
        
        # Calculate bounding box
        x1 = max(0, center_x - self.bubble_radius)
        y1 = max(0, center_y - self.bubble_radius)
        x2 = min(width, center_x + self.bubble_radius)
        y2 = min(height, center_y + self.bubble_radius)
        
        # Check if the region is within image bounds
        if x1 >= x2 or y1 >= y2:
            return None
        
        # Extract the region
        bubble_patch = image[y1:y2, x1:x2]
        
        # Resize to consistent size if needed (due to edge cases)
        if bubble_patch.shape[0] != self.patch_size or bubble_patch.shape[1] != self.patch_size:
            bubble_patch = cv2.resize(bubble_patch, (self.patch_size, self.patch_size))
        
        return bubble_patch
    
    def create_bubble_overlay(self, warped_image, output_path):
        """
        Create a debug image showing all bubble locations
        """
        if len(warped_image.shape) == 2:
            overlay = cv2.cvtColor(warped_image, cv2.COLOR_GRAY2BGR)
        else:
            overlay = warped_image.copy()
        
        for question, options in self.bubble_coords.items():
            for option, coords in options.items():
                x, y = coords
                
                # Draw circle around bubble location
                cv2.circle(overlay, (x, y), self.bubble_radius, (0, 255, 0), 2)
                
                # Draw cross at center
                cv2.drawMarker(overlay, (x, y), (255, 0, 0), cv2.MARKER_CROSS, 20, 2)
        
        cv2.imwrite(output_path, overlay)
        return overlay