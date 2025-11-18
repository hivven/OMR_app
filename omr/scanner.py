import cv2
import numpy as np
import json

class SheetScanner:
    def __init__(self, template_path="../template.json"):
        """Initialize with template configuration"""
        try:
            with open(template_path, 'r') as f:
                self.template = json.load(f)
        except FileNotFoundError:
            # Try absolute path
            import os
            template_path = os.path.join(os.path.dirname(__file__), template_path)
            with open(template_path, 'r') as f:
                self.template = json.load(f)
        
        self.target_width = self.template["template_info"]["width"]
        self.target_height = self.template["template_info"]["height"]
        self.corner_markers = self.template["corner_markers"]
    
    def detect_sheet(self, image):
        """
        Detect OMR sheet and return warped image
        Returns: warped_image, success_flag
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Edge detection
        edged = cv2.Canny(blurred, 50, 150)
        
        # Find contours
        contours, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return None, False
        
        # Sort by area (largest first)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]
        
        # Find rectangular contour
        sheet_contour = None
        for contour in contours:
            peri = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
            
            # If we found a quadrilateral
            if len(approx) == 4:
                sheet_contour = approx
                break
        
        if sheet_contour is None:
            return None, False
        
        # Order points: TL, TR, BR, BL
        ordered_corners = self._order_points(sheet_contour.reshape(4, 2))
        
        # Apply perspective transform
        warped = self._four_point_transform(gray, ordered_corners)
        
        return warped, True
    
    def _order_points(self, pts):
        """Order points: top-left, top-right, bottom-right, bottom-left"""
        rect = np.zeros((4, 2), dtype="float32")
        
        # Top-left point will have smallest sum
        # Bottom-right will have largest sum
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]  # TL
        rect[2] = pts[np.argmax(s)]  # BR
        
        # Top-right point will have smallest difference  
        # Bottom-left will have largest difference
        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]  # TR
        rect[3] = pts[np.argmax(diff)]  # BL
        
        return rect
    
    def _four_point_transform(self, image, pts):
        """Apply perspective transform to get top-down view"""
        # Obtain consistent order of points and unpack
        tl, tr, br, bl = pts
        
        # Compute width of new image
        widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
        widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
        maxWidth = max(int(widthA), int(widthB))
        
        # Compute height of new image
        heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
        heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
        maxHeight = max(int(heightA), int(heightB))
        
        # Destination points
        dst = np.array([
            [0, 0],
            [maxWidth - 1, 0],
            [maxWidth - 1, maxHeight - 1],
            [0, maxHeight - 1]], dtype="float32")
        
        # Compute perspective transform matrix and apply it
        M = cv2.getPerspectiveTransform(pts, dst)
        warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))
        
        # Resize to template dimensions
        warped = cv2.resize(warped, (self.target_width, self.target_height))
        
        return warped