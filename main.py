from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks, Query, Form
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import os
import uuid
import json
import shutil
import logging
from datetime import datetime
from typing import List, Optional, Dict, Any
import cv2
import numpy as np
import tempfile
from contextlib import asynccontextmanager

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("omr_api.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("omr_api")

# Create necessary directories at module level
os.makedirs("static", exist_ok=True)
logger.info("Created static directory")

# Global variables
omr_processor = None
temp_dir = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    global omr_processor, temp_dir
    
    logger.info("Starting OMR API Server...")
    
    # Create temporary directory
    temp_dir = tempfile.mkdtemp(prefix="omr_temp_")
    logger.info(f"Created temporary directory: {temp_dir}")
    
    # Initialize OMR processor (without answer key - will be provided per request)
    try:
        from omr.run_omr import OMRProcessor
        omr_processor = OMRProcessor(use_default_answer_key=False)
        logger.info("OMR Processor initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize OMR processor: {str(e)}")
        raise
    
    yield
    
    # Shutdown
    logger.info("Shutting down OMR API Server...")
    try:
        if temp_dir and os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)
            logger.info("Cleaned up temporary directory")
    except Exception as e:
        logger.warning(f"Failed to clean up temp directory: {str(e)}")

app = FastAPI(
    title="OMR Processing API",
    description="Dynamic OMR answer sheet processing with configurable answer keys",
    version="5.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files (directory already exists)
app.mount("/static", StaticFiles(directory="static"), name="static")

class OMRResponse:
    def __init__(self):
        self.processing_times = {}
    
    def create_response(self, results, processing_id, debug_mode=False):
        """Create standardized API response"""
        if not results:
            return {
                "success": False,
                "error": "Processing failed - unable to detect OMR sheet",
                "processing_id": processing_id,
                "timestamp": datetime.now().isoformat()
            }
        
        response = {
            "success": True,
            "processing_id": processing_id,
            "timestamp": datetime.now().isoformat(),
            "results": {
                "summary": results["scoring"]["summary"],
                "detailed": results["scoring"]["detailed_results"]
            },
            "processing_time": self.processing_times.get(processing_id, "Unknown"),
            "answer_key_used": results.get("answer_key_source", "provided")
        }
        
        # Include debug files if debug mode enabled
        if debug_mode:
            response["debug_files"] = {
                "warped_image": f"/static/{os.path.basename(results['warped_image_path'])}",
                "overlay_image": f"/static/{os.path.basename(results['overlay_path'])}",
                "json_results": f"/static/{os.path.basename(results['results_path'])}"
            }
        
        return response

omr_response = OMRResponse()

def bytes_to_opencv(image_bytes: bytes) -> np.ndarray:
    """Convert bytes to OpenCV image format"""
    try:
        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            raise ValueError("Failed to decode image")
        
        logger.debug(f"Converted image: {image.shape} - {image.dtype}")
        return image
        
    except Exception as e:
        logger.error(f"Image conversion error: {str(e)}")
        raise HTTPException(400, f"Invalid image format: {str(e)}")

def save_image_to_temp(image: np.ndarray, processing_id: str) -> str:
    """Save OpenCV image to temporary file"""
    try:
        file_path = os.path.join(temp_dir, f"{processing_id}_input.jpg")
        success = cv2.imwrite(file_path, image)
        
        if not success:
            raise ValueError("Failed to save temporary image file")
        
        logger.debug(f"Saved temporary image: {file_path}")
        return file_path
        
    except Exception as e:
        logger.error(f"Temp file save error: {str(e)}")
        raise HTTPException(500, f"Failed to process image: {str(e)}")

def validate_answer_key(answer_key: Dict[str, Any]) -> bool:
    """
    Validate the structure of the answer key
    Expected format: {"Q1": "A", "Q2": "B", ...}
    """
    if not isinstance(answer_key, dict):
        return False
    
    if len(answer_key) == 0:
        return False
    
    # Check if keys are strings and values are single characters (A, B, C, D, etc.)
    for question, answer in answer_key.items():
        if not isinstance(question, str) or not question.startswith(('Q', 'q')):
            return False
        if not isinstance(answer, str) or len(answer) != 1 or answer.upper() not in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ':
            return False
    
    return True

async def parse_answer_key_file(answer_key_file: UploadFile) -> Dict[str, str]:
    """Parse answer key from uploaded JSON file"""
    try:
        logger.info(f"📁 Processing answer key file: {answer_key_file.filename}")
        logger.info(f"📁 Content type: {answer_key_file.content_type}")
        
        # Read the file content
        content = await answer_key_file.read()
        
        # Check if file is empty
        if len(content) == 0:
            raise ValueError("Answer key file is empty")
        
        logger.info(f"📁 Read {len(content)} bytes from file")
        
        # Save for debugging (optional)
        temp_json_path = os.path.join(temp_dir, f"temp_answer_key_{uuid.uuid4().hex}.json")
        with open(temp_json_path, 'wb') as f:
            f.write(content)
        logger.info(f"📁 Saved temporary copy for debugging: {temp_json_path}")
        
        # Try to decode as JSON
        try:
            answer_key = json.loads(content.decode('utf-8'))
            logger.info(f"✅ Successfully parsed UTF-8 JSON with {len(answer_key)} questions")
        except UnicodeDecodeError:
            # Try other encodings
            try:
                answer_key = json.loads(content.decode('latin-1'))
                logger.info(f"✅ Successfully parsed Latin-1 JSON with {len(answer_key)} questions")
            except Exception as e:
                raise ValueError(f"File encoding not supported: {str(e)}")
        except json.JSONDecodeError as e:
            # Log the first 200 chars of content for debugging
            sample_content = content[:200].decode('utf-8', errors='ignore')
            logger.error(f"❌ JSON decode error: {str(e)}")
            logger.error(f"❌ File content sample: {sample_content}")
            raise ValueError(f"Invalid JSON format: {str(e)}")
        
        # Validate the answer key structure
        if not validate_answer_key(answer_key):
            raise ValueError("Invalid answer key format. Expected: {'Q1': 'A', 'Q2': 'B', ...}")
        
        logger.info(f"✅ Answer key validated: {len(answer_key)} questions")
        
        # Clean up temp file
        try:
            if os.path.exists(temp_json_path):
                os.remove(temp_json_path)
                logger.debug("✅ Cleaned up temporary answer key file")
        except Exception as e:
            logger.warning(f"⚠️ Failed to clean up temp file: {str(e)}")
        
        return answer_key
        
    except Exception as e:
        logger.error(f"❌ Error parsing answer key file: {str(e)}")
        raise ValueError(f"Error reading answer key file: {str(e)}")

async def parse_answer_key_json(answer_key_str: str) -> Dict[str, str]:
    """Parse answer key from JSON string"""
    try:
        if not answer_key_str or answer_key_str.strip() == "":
            return None
            
        logger.info("🔄 Parsing answer key from JSON string")
        
        # Parse JSON string
        answer_key = json.loads(answer_key_str)
        
        # Validate the answer key structure
        if not validate_answer_key(answer_key):
            raise ValueError("Invalid answer key format. Expected: {'Q1': 'A', 'Q2': 'B', ...}")
        
        logger.info(f"✅ Successfully parsed answer key JSON with {len(answer_key)} questions")
        return answer_key
        
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON format: {str(e)}")
    except Exception as e:
        raise ValueError(f"Error parsing answer key JSON: {str(e)}")

async def cleanup_files(file_paths: List[str], delay: int = 300):
    """Background task to clean up temporary files after delay"""
    import asyncio
    await asyncio.sleep(delay)
    
    cleaned_count = 0
    for file_path in file_paths:
        try:
            if os.path.exists(file_path):
                os.remove(file_path)
                cleaned_count += 1
                logger.debug(f"Cleaned up: {file_path}")
        except Exception as e:
            logger.warning(f"Failed to delete {file_path}: {str(e)}")
    
    logger.info(f"Cleanup completed: {cleaned_count} files removed")

@app.get("/")
async def root():
    """API root endpoint"""
    return {
        "message": "OMR Processing API",
        "version": "5.0.0",
        "status": "operational",
        "features": [
            "Template-based OMR processing",
            "Dynamic template-free processing",
            "Multiple answer key input methods",
            "Real-time scoring",
            "Debug image generation"
        ],
        "endpoints": {
            "health": "/health",
            "process": "/process (POST) - Template-based",
            "process-dynamic": "/process-dynamic (POST) - Template-free",
            "results": "/results/{processing_id}",
            "template_info": "/template-info"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    health_status = {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "service": "OMR Processing API",
        "version": "5.0.0",
        "components": {
            "omr_processor": "operational" if omr_processor else "failed",
            "temp_storage": "operational" if temp_dir else "failed",
            "static_files": "operational" if os.path.exists("static") else "failed"
        }
    }
    
    logger.info("Health check performed")
    return health_status

@app.post("/process")
async def process_omr_sheet(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="OMR sheet image file (required)"),
    answer_key_file: Optional[UploadFile] = File(None, description="Upload answer key JSON file (optional)"),
    answer_key: Optional[str] = Form(None, description="Or paste answer key JSON as string: {'Q1': 'A', 'Q2': 'B', ...}"),
    debug: bool = Form(False, description="Enable debug mode with additional output"),
    enable_overlay: bool = Form(True, description="Generate bubble overlay image")
):
    """
    Process OMR answer sheet with multiple answer key input options
    
    - **file***: OMR sheet image file (required)
    - **answer_key_file**: Upload JSON file with answer key (optional)
    - **answer_key**: Paste JSON directly as string (optional)
    - **debug**: Enable debug mode with additional output
    - **enable_overlay**: Generate bubble detection overlay
    
    *Note: At least one answer key source (file or JSON) is required*
    """
    processing_id = str(uuid.uuid4())[:8]
    temp_files_to_cleanup = []
    
    try:
        logger.info(f"🚀 Processing started - ID: {processing_id}, File: {file.filename}")
        
        # Validate file type
        if not file.content_type.startswith('image/'):
            logger.warning(f"❌ Invalid file type: {file.content_type} for {file.filename}")
            raise HTTPException(400, "File must be an image (JPEG, PNG, etc.)")
        
        # Parse answer key from file or JSON string
        final_answer_key = None
        answer_key_source = "none"
        
        # DEBUG: Log what we received
        logger.info(f"📋 Answer key file provided: {answer_key_file is not None}")
        if answer_key_file:
            logger.info(f"📋 Answer key filename: {answer_key_file.filename}")
            logger.info(f"📋 Answer key content type: {answer_key_file.content_type}")
        
        # Check if answer key file was provided
        if answer_key_file and answer_key_file.filename and answer_key_file.filename != "":
            logger.info(f"🔄 Attempting to parse answer key from file: {answer_key_file.filename}")
            try:
                final_answer_key = await parse_answer_key_file(answer_key_file)
                answer_key_source = "file"
                logger.info(f"✅ Successfully loaded answer key from file: {len(final_answer_key)} questions")
            except Exception as e:
                logger.error(f"❌ Failed to parse answer key file: {str(e)}")
                raise HTTPException(422, f"Invalid answer key file: {str(e)}")
        
        # If no file or file failed, try JSON string
        elif answer_key and answer_key.strip():
            logger.info("🔄 Attempting to parse answer key from JSON string")
            try:
                final_answer_key = await parse_answer_key_json(answer_key)
                answer_key_source = "json"
                logger.info(f"✅ Successfully loaded answer key from JSON: {len(final_answer_key)} questions")
            except Exception as e:
                logger.error(f"❌ Failed to parse answer key JSON: {str(e)}")
                raise HTTPException(422, f"Invalid answer key JSON: {str(e)}")
        
        # If neither provided, use default
        else:
            logger.info("ℹ️ No answer key provided, using default from template")
            try:
                with open("answer_key.json", "r") as f:
                    final_answer_key = json.load(f)
                answer_key_source = "default"
                logger.info(f"✅ Using default answer key: {len(final_answer_key)} questions")
            except Exception as e:
                logger.error(f"❌ No answer key provided and default not available: {str(e)}")
                raise HTTPException(422, "No answer key provided and default answer key not available. Please provide either answer_key_file or answer_key.")
        
        # Read and process image
        image_bytes = await file.read()
        if len(image_bytes) == 0:
            raise HTTPException(400, "Uploaded file is empty")
        
        logger.debug(f"📸 Read {len(image_bytes)} bytes from uploaded file")
        
        # Convert bytes to OpenCV format
        cv_image = bytes_to_opencv(image_bytes)
        
        # Save to temporary file for processing
        temp_input_path = save_image_to_temp(cv_image, processing_id)
        temp_files_to_cleanup.append(temp_input_path)
        
        # Process with OMR pipeline
        logger.info(f"🔄 Starting OMR processing for {processing_id}")
        start_processing = datetime.now()
        
        results = omr_processor.process_image(
            temp_input_path, 
            answer_key=final_answer_key,
            debug_mode=debug
        )
        
        processing_time = (datetime.now() - start_processing).total_seconds()
        
        if not results:
            logger.warning(f"❌ OMR processing failed for {processing_id} - sheet detection failed")
            raise HTTPException(422, "Failed to detect OMR sheet in image. Please ensure the entire sheet is visible and well-lit.")
        
        # Copy result files to static directory for serving
        static_files = []
        if debug or enable_overlay:
            file_keys = ['warped_image_path', 'overlay_path', 'results_path'] if debug else ['overlay_path']
            for file_key in file_keys:
                if file_key in results and os.path.exists(results[file_key]):
                    src = results[file_key]
                    dst = os.path.join("static", f"{processing_id}_{os.path.basename(src)}")
                    shutil.copy2(src, dst)
                    static_files.append(dst)
                    temp_files_to_cleanup.append(src)
        
        # Create API response
        response = {
            "success": True,
            "processing_id": processing_id,
            "timestamp": datetime.now().isoformat(),
            "processing_type": "template",
            "answer_key_source": answer_key_source,
            "results": {
                "summary": results["scoring"]["summary"],
                "detailed": results["scoring"]["detailed_results"]
            },
            "metrics": {
                "file_size_bytes": len(image_bytes),
                "image_dimensions": f"{cv_image.shape[1]}x{cv_image.shape[0]}",
                "processing_time_seconds": round(processing_time, 3),
                "questions_processed": results["scoring"]["summary"]["total_questions"]
            },
            "answer_key_info": {
                "source": answer_key_source,
                "questions_count": len(final_answer_key),
                "questions_range": {
                    "first": list(final_answer_key.keys())[0] if final_answer_key else "N/A",
                    "last": list(final_answer_key.keys())[-1] if final_answer_key else "N/A"
                }
            }
        }
        
        # Add debug files if enabled
        if debug:
            debug_files = {}
            if os.path.exists(f"static/{processing_id}_warped.jpg"):
                debug_files["warped_image"] = f"/static/{processing_id}_warped.jpg"
            if os.path.exists(f"static/{processing_id}_overlay.jpg"):
                debug_files["overlay_image"] = f"/static/{processing_id}_overlay.jpg"
            if debug_files:
                response["debug_files"] = debug_files
        
        logger.info(f"✅ Processing successful - Score: {response['results']['summary']['score']}/{response['results']['summary']['total_questions']}")
        
        # Schedule cleanup
        background_tasks.add_task(cleanup_files, temp_files_to_cleanup + static_files, 600)
        
        return JSONResponse(content=response)
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Unexpected error processing {processing_id}: {str(e)}", exc_info=True)
        raise HTTPException(500, f"Internal server error: {str(e)}")

@app.post("/process-dynamic")
async def process_dynamic_omr_sheet(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="OMR sheet image file"),
    answer_key_file: Optional[UploadFile] = File(None, description="Upload answer key JSON file"),
    answer_key: Optional[str] = Form(None, description="Paste answer key JSON as string: {'Q1': 'A', 'Q2': 'B', ...}"),
    debug: Optional[bool] = Form(False, description="Enable debug mode with additional output"),
    options_per_question: Optional[int] = Form(4, description="Number of options per question (2-6)")
):
    """
    Process OMR sheet dynamically without template
    """
    processing_id = str(uuid.uuid4())[:8]
    temp_files_to_cleanup = []
    
    try:
        logger.info(f"🚀 Dynamic processing started - ID: {processing_id}, File: {file.filename}, Options: {options_per_question}")
        
        # Validate file type
        if not file.content_type.startswith('image/'):
            logger.warning(f"❌ Invalid file type: {file.content_type} for {file.filename}")
            raise HTTPException(400, "File must be an image (JPEG, PNG, etc.)")
        
        # Validate options per question
        if not 2 <= options_per_question <= 6:
            raise HTTPException(422, "Options per question must be between 2 and 6")
        
        # Parse answer key from file or JSON string
        final_answer_key = None
        answer_key_source = "none"
        
        if answer_key_file and answer_key_file.filename and answer_key_file.filename != "":
            logger.info(f"🔄 Attempting to parse answer key from file: {answer_key_file.filename}")
            try:
                final_answer_key = await parse_answer_key_file(answer_key_file)
                answer_key_source = "file"
                logger.info(f"✅ Successfully loaded answer key from file: {len(final_answer_key)} questions")
            except Exception as e:
                logger.error(f"❌ Failed to parse answer key file: {str(e)}")
                raise HTTPException(422, f"Invalid answer key file: {str(e)}")
        elif answer_key and answer_key.strip():
            logger.info("🔄 Attempting to parse answer key from JSON string")
            try:
                final_answer_key = await parse_answer_key_json(answer_key)
                answer_key_source = "json"
                logger.info(f"✅ Successfully loaded answer key from JSON: {len(final_answer_key)} questions")
            except Exception as e:
                logger.error(f"❌ Failed to parse answer key JSON: {str(e)}")
                raise HTTPException(422, f"Invalid answer key JSON: {str(e)}")
        else:
            raise HTTPException(422, "No answer key provided. Please provide either answer_key_file or answer_key")
        
        # Read file contents
        image_bytes = await file.read()
        if len(image_bytes) == 0:
            raise HTTPException(400, "Uploaded file is empty")
        
        logger.debug(f"📸 Read {len(image_bytes)} bytes from uploaded file")
        
        # Convert bytes to OpenCV format
        cv_image = bytes_to_opencv(image_bytes)
        
        # Save to temporary file for processing
        temp_input_path = save_image_to_temp(cv_image, processing_id)
        temp_files_to_cleanup.append(temp_input_path)
        
        # Process with dynamic OMR pipeline
        logger.info(f"🔄 Starting dynamic OMR processing for {processing_id}")
        start_processing = datetime.now()
        
        from omr.dynamic_omr import DynamicOMRProcessor
        processor = DynamicOMRProcessor(options_per_question=options_per_question)
        results = processor.process_image(temp_input_path, answer_key=final_answer_key)
        processing_time = (datetime.now() - start_processing).total_seconds()
        
        # Create debug overlay if requested
        static_files = []
        if debug:
            overlay_path = os.path.join("static", f"{processing_id}_dynamic_overlay.jpg")
            processor.create_debug_overlay(cv_image, overlay_path)
            static_files.append(overlay_path)
        
        # Create API response
        response = {
            "success": True,
            "processing_id": processing_id,
            "timestamp": datetime.now().isoformat(),
            "processing_type": "dynamic",
            "processing_time": f"{processing_time:.2f}s",
            "answer_key_used": answer_key_source,
            "detected_layout": {
                "total_questions": results["summary"]["total_questions"],
                "options_per_question": results["summary"]["options_per_question"],
                "bubbles_detected": results["summary"]["total_bubbles_detected"]
            },
            "results": {
                "summary": results["summary"],
                "detailed": results["detailed_results"]
            },
            "metrics": {
                "file_size_bytes": len(image_bytes),
                "image_dimensions": f"{cv_image.shape[1]}x{cv_image.shape[0]}",
                "processing_time_seconds": round(processing_time, 3)
            },
            "answer_key_info": {
                "source": answer_key_source,
                "questions_count": len(final_answer_key),
                "questions_range": {
                    "first": list(final_answer_key.keys())[0],
                    "last": list(final_answer_key.keys())[-1]
                }
            }
        }
        
        # Add debug files if enabled
        if debug:
            response["debug_files"] = {
                "overlay_image": f"/static/{processing_id}_dynamic_overlay.jpg",
                "bubble_coordinates": results.get("bubble_info", {})
            }
        
        logger.info(f"✅ Dynamic processing successful for {processing_id} - Detected {results['summary']['total_questions']} questions")
        
        # Schedule cleanup of all temporary files
        all_temp_files = temp_files_to_cleanup + static_files
        background_tasks.add_task(cleanup_files, all_temp_files, delay=600)
        
        return JSONResponse(content=response)
    
    except Exception as e:
        logger.error(f"❌ Dynamic processing error for {processing_id}: {str(e)}", exc_info=True)
        raise HTTPException(500, f"Dynamic processing failed: {str(e)}")

@app.get("/results/{processing_id}")
async def get_processing_results(
    processing_id: str,
    include_debug: bool = Query(False, description="Include debug images in response")
):
    """Retrieve processing results by processing ID"""
    try:
        logger.info(f"📊 Retrieving results for: {processing_id}")
        
        # Check if JSON result file exists (try both template and dynamic patterns)
        json_patterns = [
            os.path.join("static", f"{processing_id}_*_results.json"),  # Template-based
            os.path.join("static", f"{processing_id}_results.json")     # Dynamic
        ]
        
        import glob
        json_files = []
        for pattern in json_patterns:
            json_files.extend(glob.glob(pattern))
        
        if not json_files:
            raise HTTPException(404, "Results not found or expired")
        
        json_path = json_files[0]
        
        if include_debug:
            # Return full result data with file URLs
            warped_pattern = os.path.join("static", f"{processing_id}_*_warped.jpg")
            overlay_pattern = os.path.join("static", f"{processing_id}_*_overlay.jpg")
            dynamic_overlay_pattern = os.path.join("static", f"{processing_id}_dynamic_overlay.jpg")
            
            warped_files = glob.glob(warped_pattern)
            overlay_files = glob.glob(overlay_pattern)
            dynamic_overlay_files = glob.glob(dynamic_overlay_pattern)
            
            with open(json_path, 'r') as f:
                result_data = json.load(f)
            
            response = {
                "processing_id": processing_id,
                "timestamp": datetime.now().isoformat(),
                "results": result_data,
                "debug_files": {
                    "json_results": f"/static/{os.path.basename(json_path)}",
                    "warped_image": f"/static/{os.path.basename(warped_files[0])}" if warped_files else None,
                    "overlay_image": f"/static/{os.path.basename(overlay_files[0])}" if overlay_files else None,
                    "dynamic_overlay": f"/static/{os.path.basename(dynamic_overlay_files[0])}" if dynamic_overlay_files else None
                }
            }
            
            return response
        else:
            # Return just the JSON file
            return FileResponse(
                json_path, 
                media_type='application/json',
                filename=f"omr_results_{processing_id}.json"
            )
            
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Error retrieving results for {processing_id}: {str(e)}")
        raise HTTPException(500, f"Error retrieving results: {str(e)}")

@app.get("/template-info")
async def get_template_info():
    """Get information about the current OMR template configuration"""
    try:
        with open("template.json", "r") as f:
            template = json.load(f)
        
        bubble_coords = template.get("bubble_coordinates", {})
        
        response = {
            "template_info": template.get("template_info", {}),
            "statistics": {
                "total_questions": len(bubble_coords),
                "options_per_question": len(list(bubble_coords.values())[0]) if bubble_coords else 0,
                "bubble_radius": template.get("bubble_radius", 0),
                "template_dimensions": f"{template['template_info']['width']}x{template['template_info']['height']}"
            },
            "question_range": {
                "first": list(bubble_coords.keys())[0] if bubble_coords else "None",
                "last": list(bubble_coords.keys())[-1] if bubble_coords else "None"
            },
            "supported_options": list(list(bubble_coords.values())[0].keys()) if bubble_coords else []
        }
        
        logger.debug("✅ Template info retrieved successfully")
        return response
        
    except Exception as e:
        logger.error(f"❌ Failed to load template info: {str(e)}")
        raise HTTPException(500, f"Failed to load template information: {str(e)}")

@app.get("/logs")
async def get_recent_logs(lines: int = Query(50, ge=1, le=1000)):
    """Get recent application logs (for debugging)"""
    try:
        if not os.path.exists("omr_api.log"):
            return {"logs": ["No log file found"]}
        
        with open("omr_api.log", "r") as f:
            all_lines = f.readlines()
        
        recent_lines = all_lines[-lines:] if len(all_lines) > lines else all_lines
        return {"logs": recent_lines}
        
    except Exception as e:
        logger.error(f"❌ Error reading logs: {str(e)}")
        raise HTTPException(500, f"Error reading logs: {str(e)}")

# Error handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    logger.warning(f"⚠️ HTTPException {exc.status_code}: {exc.detail} - Path: {request.url.path}")
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "success": False,
            "error": exc.detail,
            "status_code": exc.status_code,
            "timestamp": datetime.now().isoformat()
        }
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    logger.error(f"❌ Unhandled exception: {str(exc)} - Path: {request.url.path}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": "Internal server error",
            "timestamp": datetime.now().isoformat()
        }
    )

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
        access_log=True
    )