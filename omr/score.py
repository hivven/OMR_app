import json
import os
from typing import Dict, Any

class OMRScorer:
    def __init__(self, answer_key_path=None, answer_key_dict=None):
        """Initialize with answer key from file or dictionary"""
        if answer_key_dict is not None:
            self.answer_key = answer_key_dict
        elif answer_key_path is not None:
            try:
                with open(answer_key_path, 'r') as f:
                    self.answer_key = json.load(f)
            except FileNotFoundError:
                # Try absolute path
                answer_key_path = os.path.join(os.path.dirname(__file__), answer_key_path)
                with open(answer_key_path, 'r') as f:
                    self.answer_key = json.load(f)
        else:
            raise ValueError("Either answer_key_path or answer_key_dict must be provided")
    
    def calculate_score(self, classified_results, multiple_answers="highest_confidence"):
        """
        Calculate score based on classified results
        """
        results = {
            "summary": {
                "score": 0,
                "total_questions": 0,
                "correct_answers": 0,
                "incorrect_answers": 0,
                "multiple_answers": 0,
                "no_answers": 0,
            },
            "detailed_results": {}
        }
        
        for question, correct_answer in self.answer_key.items():
            if question not in classified_results:
                continue
                
            results["summary"]["total_questions"] += 1
            bubble_data = classified_results[question]
            
            # Find filled bubbles for this question
            filled_options = []
            for option, data in bubble_data.items():
                if data["filled"]:
                    filled_options.append((option, data["confidence"]))
            
            # Determine student's answer
            student_answer, handling_method = self._determine_student_answer(
                filled_options, multiple_answers
            )
            
            # Check if correct
            is_correct = (student_answer == correct_answer)
            
            # Update results
            if is_correct and student_answer is not None:
                results["summary"]["score"] += 1
                results["summary"]["correct_answers"] += 1
            else:
                results["summary"]["incorrect_answers"] += 1
            
            # Track special cases
            if handling_method == "multiple":
                results["summary"]["multiple_answers"] += 1
            elif handling_method == "none":
                results["summary"]["no_answers"] += 1
            
            # Store detailed result
            results["detailed_results"][question] = {
                "correct_answer": correct_answer,
                "student_answer": student_answer,
                "is_correct": is_correct,
                "filled_options": [opt for opt, _ in filled_options],
                "confidences": {opt: conf for opt, conf in filled_options},
                "handling_method": handling_method
            }
        
        # Calculate percentage
        if results["summary"]["total_questions"] > 0:
            results["summary"]["percentage"] = (results["summary"]["score"] / results["summary"]["total_questions"]) * 100
        else:
            results["summary"]["percentage"] = 0
        
        return results
    
    def _determine_student_answer(self, filled_options, multiple_answers_method):
        """
        Determine student's answer from filled bubbles
        """
        if len(filled_options) == 0:
            return None, "none"
            
        elif len(filled_options) == 1:
            return filled_options[0][0], "single"
            
        else:
            # Multiple answers filled
            if multiple_answers_method == "highest_confidence":
                highest_conf_option = max(filled_options, key=lambda x: x[1])[0]
                return highest_conf_option, "multiple_highest"
            else:
                return None, "multiple"