import cv2
import json
import os
from datetime import datetime
from typing import Dict, Optional

from .scanner import SheetScanner
from .extract_bubbles import BubbleExtractor
from .threshold_classifier import ThresholdClassifier
from .score import OMRScorer

class OMRProcessor:
    def __init__(self, template_path="../template.json", use_default_answer_key=True):
        """Initialize the complete OMR pipeline"""
        self.scanner = SheetScanner(template_path)
        self.extractor = BubbleExtractor(template_path)
        self.classifier = ThresholdClassifier()
        
        # Initialize scorer with or without default answer key
        if use_default_answer_key:
            self.scorer = OMRScorer("../answer_key.json")
        else:
            self.scorer = None
        
        # Create results directory
        self.results_dir = "results"
        os.makedirs(self.results_dir, exist_ok=True)
    
    def process_image(self, image_path, answer_key=None, debug_mode=False, output_all_debug=False):
        """
        Complete OMR processing pipeline for a single image
        
        Args:
            image_path: Path to the input image
            answer_key: Optional answer key dictionary to use instead of default
            debug_mode: Enable debug output
            output_all_debug: Output all debug images
        """
        # Generate timestamp for this run
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        
        # Step 1: Load and scan image
        image = cv2.imread(image_path)
        if image is None:
            return None
        
        warped, success = self.scanner.detect_sheet(image)
        
        if not success:
            return None
        
        # Save warped image
        warped_path = os.path.join(self.results_dir, f"{base_name}_warped.jpg")
        cv2.imwrite(warped_path, warped)
        
        # Step 2: Extract bubbles
        bubbles = self.extractor.extract_all_bubbles(warped, debug_mode=output_all_debug)
        
        # Create bubble overlay
        overlay_path = os.path.join(self.results_dir, f"{base_name}_overlay.jpg")
        self.extractor.create_bubble_overlay(warped, overlay_path)
        
        # Step 3: Classify bubbles
        classified_results = self.classifier.classify_all_bubbles(bubbles)
        
        # Step 4: Score results - use provided answer key or default
        if answer_key is not None:
            # Use the provided answer key for this request
            temp_scorer = OMRScorer(answer_key_dict=answer_key)
            scoring_results = temp_scorer.calculate_score(classified_results)
            answer_key_source = "provided"
        elif self.scorer is not None:
            # Use the default answer key
            scoring_results = self.scorer.calculate_score(classified_results)
            answer_key_source = "default"
        else:
            raise ValueError("No answer key provided and no default answer key available")
        
        # Generate output files
        json_path = os.path.join(self.results_dir, f"{base_name}_results.json")
        self._save_json_results(json_path, scoring_results)
        
        # Prepare return results
        final_results = {
            "image_path": image_path,
            "timestamp": timestamp,
            "warped_image_path": warped_path,
            "overlay_path": overlay_path,
            "results_path": json_path,
            "scoring": scoring_results,
            "answer_key_source": answer_key_source
        }
        
        return final_results
    
    def _save_json_results(self, filepath, results):
        """Save results to JSON file"""
        report = {
            "summary": results["summary"],
            "detailed_breakdown": results["detailed_results"]
        }
        
        with open(filepath, 'w') as f:
            json.dump(report, f, indent=2)
        
        return report