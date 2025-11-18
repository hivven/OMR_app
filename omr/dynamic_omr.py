import cv2
import numpy as np
import json
import os
from typing import List, Tuple, Dict, Any
from dataclasses import dataclass

@dataclass
class Bubble:
    x: int
    y: int
    radius: int
    question_num: int = 0
    option: str = ''
    is_filled: bool = False
    confidence: float = 0.0

class DynamicOMRProcessor:
    def __init__(self, 
                 min_bubble_radius=15,
                 max_bubble_radius=50,
                 filled_threshold=0.35,
                 options_per_question=4,
                 row_tolerance=20):
        """
        Initialize dynamic OMR processor
        
        Args:
            min_bubble_radius: Minimum bubble radius to detect
            max_bubble_radius: Maximum bubble radius to detect  
            filled_threshold: Threshold for bubble fill detection (0-1)
            options_per_question: Number of options per question (A,B,C,D = 4)
            row_tolerance: Y-coordinate tolerance for grouping bubbles in same row
        """
        self.min_bubble_radius = min_bubble_radius
        self.max_bubble_radius = max_bubble_radius
        self.filled_threshold = filled_threshold
        self.options_per_question = options_per_question
        self.row_tolerance = row_tolerance
        
        # Will be detected automatically
        self.bubbles: List[Bubble] = []
        self.questions: Dict[int, List[Bubble]] = {}
    
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for bubble detection
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Apply adaptive thresholding to highlight bubbles
        thresh = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY_INV, 11, 2
        )
        
        return thresh
    
    def detect_bubbles(self, thresh_image: np.ndarray) -> List[Bubble]:
        """
        Detect all bubble-like shapes in the image
        """
        bubbles = []
        
        # Find contours in the thresholded image
        contours, _ = cv2.findContours(
            thresh_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        for contour in contours:
            # Filter by area to remove noise
            area = cv2.contourArea(contour)
            if area < 100:  # Minimum area threshold
                continue
            
            # Get minimum enclosing circle
            (x, y), radius = cv2.minEnclosingCircle(contour)
            x, y, radius = int(x), int(y), int(radius)
            
            # Filter by radius
            if self.min_bubble_radius <= radius <= self.max_bubble_radius:
                # Check circularity
                perimeter = cv2.arcLength(contour, True)
                if perimeter > 0:
                    circularity = 4 * np.pi * area / (perimeter * perimeter)
                    if circularity > 0.6:  # Reasonably circular
                        bubbles.append(Bubble(x=x, y=y, radius=radius))
        
        print(f"Detected {len(bubbles)} potential bubbles")
        return bubbles
    
    def sort_bubbles_reading_order(self, bubbles: List[Bubble]) -> List[Bubble]:
        """
        Sort bubbles in reading order (top-to-bottom, left-to-right)
        """
        # First, group by rows based on y-coordinate
        rows = []
        current_row = []
        
        # Sort by y-coordinate first
        bubbles_sorted_y = sorted(bubbles, key=lambda b: b.y)
        
        for bubble in bubbles_sorted_y:
            if not current_row:
                current_row.append(bubble)
            else:
                # Check if this bubble is in the same row (within tolerance)
                last_bubble = current_row[-1]
                if abs(bubble.y - last_bubble.y) <= self.row_tolerance:
                    current_row.append(bubble)
                else:
                    # New row
                    rows.append(current_row)
                    current_row = [bubble]
        
        if current_row:
            rows.append(current_row)
        
        # Sort each row by x-coordinate and flatten
        reading_order_bubbles = []
        for row in rows:
            row_sorted = sorted(row, key=lambda b: b.x)
            reading_order_bubbles.extend(row_sorted)
        
        print(f"Organized into {len(rows)} rows")
        return reading_order_bubbles
    
    def assign_questions_and_options(self, bubbles: List[Bubble]) -> Dict[int, List[Bubble]]:
        """
        Assign question numbers and option letters to bubbles
        """
        questions = {}
        option_letters = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
        
        total_bubbles = len(bubbles)
        total_questions = total_bubbles // self.options_per_question
        
        print(f"Detected {total_questions} questions with {self.options_per_question} options each")
        
        for i, bubble in enumerate(bubbles):
            question_num = (i // self.options_per_question) + 1
            option_idx = i % self.options_per_question
            option = option_letters[option_idx]
            
            bubble.question_num = question_num
            bubble.option = option
            
            if question_num not in questions:
                questions[question_num] = []
            questions[question_num].append(bubble)
        
        return questions
    
    def detect_filled_bubbles(self, original_image: np.ndarray, thresh_image: np.ndarray) -> None:
        """
        Detect which bubbles are filled using pixel intensity analysis
        """
        gray = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY) if len(original_image.shape) == 3 else original_image
        
        for bubble in self.bubbles:
            # Create circular mask for this bubble
            mask = np.zeros(gray.shape[:2], dtype=np.uint8)
            cv2.circle(mask, (bubble.x, bubble.y), int(bubble.radius * 0.8), 255, -1)
            
            # Calculate mean intensity in the bubble region
            mean_val = cv2.mean(thresh_image, mask=mask)[0]
            
            # Normalize to 0-1 range (higher = more filled in binary inverted image)
            fill_ratio = mean_val / 255.0
            
            bubble.confidence = fill_ratio
            bubble.is_filled = fill_ratio > self.filled_threshold
            
            # Debug print for first few bubbles
            if bubble.question_num <= 2:
                print(f"Q{bubble.question_num}{bubble.option}: fill_ratio={fill_ratio:.3f}, filled={bubble.is_filled}")
    
    def auto_detect_options_per_question(self, bubbles: List[Bubble]) -> int:
        """
        Automatically detect number of options per question by analyzing bubble distribution
        """
        if len(bubbles) < 4:
            return 4  # Default fallback
        
        # Group bubbles by rows
        rows = []
        current_row = []
        
        bubbles_sorted_y = sorted(bubbles, key=lambda b: b.y)
        
        for bubble in bubbles_sorted_y:
            if not current_row:
                current_row.append(bubble)
            else:
                if abs(bubble.y - current_row[-1].y) <= self.row_tolerance:
                    current_row.append(bubble)
                else:
                    rows.append(current_row)
                    current_row = [bubble]
        
        if current_row:
            rows.append(current_row)
        
        # Count bubbles in each row
        row_lengths = [len(row) for row in rows]
        
        if row_lengths:
            # Use the most common row length
            options_per_question = max(set(row_lengths), key=row_lengths.count)
            print(f"Auto-detected {options_per_question} options per question")
            return options_per_question
        else:
            return 4  # Default fallback
    
    def correct_perspective(self, image: np.ndarray) -> np.ndarray:
        """
        Automatically correct sheet perspective using contour detection
        """
        # Convert to grayscale and threshold
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image.copy()
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return image
        
        # Find the largest contour (assumed to be the sheet)
        largest_contour = max(contours, key=cv2.contourArea)
        
        # Approximate the contour to a polygon
        epsilon = 0.02 * cv2.arcLength(largest_contour, True)
        approx = cv2.approxPolyDP(largest_contour, epsilon, True)
        
        # If we found a quadrilateral, apply perspective transform
        if len(approx) == 4:
            # Order points: top-left, top-right, bottom-right, bottom-left
            pts = approx.reshape(4, 2)
            rect = np.zeros((4, 2), dtype="float32")
            
            s = pts.sum(axis=1)
            rect[0] = pts[np.argmin(s)]  # top-left
            rect[2] = pts[np.argmax(s)]  # bottom-right
            
            diff = np.diff(pts, axis=1)
            rect[1] = pts[np.argmin(diff)]  # top-right
            rect[3] = pts[np.argmax(diff)]  # bottom-left
            
            # Apply perspective transform
            width = 1000
            height = 1400
            dst = np.array([
                [0, 0],
                [width - 1, 0],
                [width - 1, height - 1],
                [0, height - 1]
            ], dtype="float32")
            
            M = cv2.getPerspectiveTransform(rect, dst)
            warped = cv2.warpPerspective(image, M, (width, height))
            
            print("Applied perspective correction")
            return warped
        
        return image
    
    def process_image(self, image_path: str, answer_key: Dict[str, str] = None) -> Dict[str, Any]:
        """
        Complete dynamic OMR processing pipeline
        """
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        print(f"Processing image: {image.shape}")
        
        # Step 1: Correct perspective if needed
        corrected_image = self.correct_perspective(image)
        
        # Step 2: Preprocess image
        thresh_image = self.preprocess_image(corrected_image)
        
        # Step 3: Detect all bubbles
        self.bubbles = self.detect_bubbles(thresh_image)
        
        if not self.bubbles:
            raise ValueError("No bubbles detected in the image")
        
        # Step 4: Sort bubbles in reading order
        self.bubbles = self.sort_bubbles_reading_order(self.bubbles)
        
        # Step 5: Auto-detect options per question
        self.options_per_question = self.auto_detect_options_per_question(self.bubbles)
        
        # Step 6: Assign questions and options
        self.questions = self.assign_questions_and_options(self.bubbles)
        
        # Step 7: Detect filled bubbles
        self.detect_filled_bubbles(corrected_image, thresh_image)
        
        # Step 8: Generate results
        results = self.generate_results(answer_key)
        
        return results
    
    def generate_results(self, answer_key: Dict[str, str] = None) -> Dict[str, Any]:
        """
        Generate scoring results
        """
        results = {
            "summary": {
                "total_questions": len(self.questions),
                "options_per_question": self.options_per_question,
                "total_bubbles_detected": len(self.bubbles),
                "score": 0,
                "correct_answers": 0,
                "incorrect_answers": 0,
                "multiple_answers": 0,
                "no_answers": 0
            },
            "detailed_results": {},
            "bubble_info": {}
        }
        
        # Process each question
        for question_num, bubbles in self.questions.items():
            question_key = f"Q{question_num}"
            
            # Find filled bubbles for this question
            filled_bubbles = [b for b in bubbles if b.is_filled]
            filled_options = [b.option for b in filled_bubbles]
            confidences = {b.option: b.confidence for b in bubbles}
            
            # Determine student's answer
            if len(filled_bubbles) == 0:
                student_answer = None
                handling_method = "none"
            elif len(filled_bubbles) == 1:
                student_answer = filled_bubbles[0].option
                handling_method = "single"
            else:
                # Multiple answers - pick highest confidence
                highest_conf_bubble = max(filled_bubbles, key=lambda b: b.confidence)
                student_answer = highest_conf_bubble.option
                handling_method = "multiple"
            
            # Check if correct (if answer key provided)
            is_correct = None
            if answer_key and question_key in answer_key:
                correct_answer = answer_key[question_key]
                is_correct = (student_answer == correct_answer)
                
                if is_correct and student_answer is not None:
                    results["summary"]["score"] += 1
                    results["summary"]["correct_answers"] += 1
                elif student_answer is not None:
                    results["summary"]["incorrect_answers"] += 1
            
            # Track special cases
            if handling_method == "multiple":
                results["summary"]["multiple_answers"] += 1
            elif handling_method == "none":
                results["summary"]["no_answers"] += 1
            
            # Store detailed results
            results["detailed_results"][question_key] = {
                "student_answer": student_answer,
                "filled_options": filled_options,
                "confidences": confidences,
                "handling_method": handling_method
            }
            
            if answer_key and question_key in answer_key:
                results["detailed_results"][question_key]["correct_answer"] = answer_key[question_key]
                results["detailed_results"][question_key]["is_correct"] = is_correct
            
            # Store bubble coordinates for visualization
            results["bubble_info"][question_key] = {
                option: {
                    "x": bubble.x,
                    "y": bubble.y, 
                    "radius": bubble.radius,
                    "filled": bubble.is_filled,
                    "confidence": bubble.confidence
                }
                for bubble in bubbles
                for option in [bubble.option]
            }
        
        # Calculate percentage
        if results["summary"]["total_questions"] > 0:
            results["summary"]["percentage"] = (
                results["summary"]["score"] / results["summary"]["total_questions"]
            ) * 100
        else:
            results["summary"]["percentage"] = 0
        
        return results
    
    def create_debug_overlay(self, image: np.ndarray, output_path: str) -> None:
        """
        Create debug visualization with detected bubbles and their status
        """
        if len(image.shape) == 2:
            overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        else:
            overlay = image.copy()
        
        for bubble in self.bubbles:
            # Choose color based on fill status
            if bubble.is_filled:
                color = (0, 0, 255)  # Red for filled
            else:
                color = (0, 255, 0)  # Green for empty
            
            # Draw bubble circle
            cv2.circle(overlay, (bubble.x, bubble.y), bubble.radius, color, 2)
            
            # Draw center point
            cv2.circle(overlay, (bubble.x, bubble.y), 2, (255, 0, 0), -1)
            
            # Label with question and option
            label = f"Q{bubble.question_num}{bubble.option}"
            cv2.putText(overlay, label, (bubble.x - 15, bubble.y - bubble.radius - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            
            # Add confidence for filled bubbles
            if bubble.is_filled:
                conf_text = f"{bubble.confidence:.2f}"
                cv2.putText(overlay, conf_text, (bubble.x - 10, bubble.y + bubble.radius + 15),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        
        cv2.imwrite(output_path, overlay)
        print(f"Debug overlay saved: {output_path}")

# Example usage
if __name__ == "__main__":
    # Test the dynamic OMR processor
    processor = DynamicOMRProcessor()
    
    # Process an image
    results = processor.process_image("test_sheet.jpg")
    
    print(f"Detected {results['summary']['total_questions']} questions")
    print(f"Options per question: {results['summary']['options_per_question']}")
    
    # Create debug visualization
    test_image = cv2.imread("test_sheet.jpg")
    processor.create_debug_overlay(test_image, "debug_dynamic_overlay.jpg")