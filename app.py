from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import os
import tempfile
from typing import Optional, List
import json
import logging
import sys
import socket
from pathlib import Path
from datetime import datetime
import asyncio
import uuid
from resume_parser import ResumeParser
from model_processor import ModelProcessor

# Configure comprehensive logging
log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
date_format = '%Y-%m-%d %H:%M:%S'
logging.basicConfig(
    level=logging.INFO,
    format=log_format,
    datefmt=date_format,
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('app.log', encoding='utf-8')
    ]
)

logger = logging.getLogger(__name__)
app = FastAPI(title="Resume to JSON Converter", version="2.0.0")

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize components
logger.info("Initializing application components...")
resume_parser = ResumeParser()

# Initialize model processor with error handling
try:
    model_processor = ModelProcessor()
    if model_processor.backend == 'ollama':
        logger.info("✓ Using Ollama backend for resume processing")
    elif model_processor.backend == 'huggingface':
        logger.warning("⚠ Using HuggingFace backend (Ollama not available)")
        logger.info("ℹ To use Ollama: 1) Install Ollama from https://ollama.com")
        logger.info("ℹ                 2) Run 'ollama serve' in terminal")
        logger.info("ℹ                 3) Run 'ollama pull gemma3:4b' to download model")
    logger.info("Application components initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize model processor: {str(e)}", exc_info=True)
    logger.error("The application will start but resume processing will not work until the model is loaded.")
    model_processor = None

@app.on_event("startup")
async def startup_event():
    """Log application startup."""
    logger.info("FastAPI application started")
    if model_processor is not None:
        is_loaded = model_processor.is_model_loaded()
        logger.info(f"Model loaded: {is_loaded}")
        if is_loaded:
            backend_info = model_processor.get_backend_info()
            logger.info(f"Backend: {backend_info.get('backend', 'unknown').upper()}")
            logger.info(f"Model: {backend_info.get('model', 'unknown')}")
    else:
        logger.warning("Model processor is not initialized - resume processing will not work")

@app.on_event("shutdown")
async def shutdown_event():
    """Log application shutdown."""
    logger.info("FastAPI application shutting down")

# File size limit: 10MB
MAX_FILE_SIZE = 10 * 1024 * 1024

# Allowed file extensions
ALLOWED_EXTENSIONS = {".pdf", ".docx"}

def validate_file(file: UploadFile) -> None:
    """Validate uploaded file format and size."""
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in ALLOWED_EXTENSIONS:
        logger.warning(f"Invalid file format attempted: {file_ext}")
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file format. Allowed formats: PDF, DOCX"
        )

async def process_single_resume(file: UploadFile, resume_id: str = None) -> dict:
    """
    Process a single resume and return structured data.

    Args:
        file: Uploaded resume file
        resume_id: Optional unique identifier for the resume

    Returns:
        Dictionary with resume_id and json_data or error
    """
    start_time = datetime.now()
    temp_file_path = None

    # Generate resume_id if not provided
    if resume_id is None:
        resume_id = str(uuid.uuid4())

    logger.info(f"[{resume_id}] Processing file: {file.filename}")

    try:
        # Validate file format first
        validate_file(file)

        # Read file content
        file_content = await file.read()
        file_size = len(file_content)
        logger.info(f"[{resume_id}] File size: {file_size / 1024:.2f} KB")

        # Check file size
        if file_size > MAX_FILE_SIZE:
            logger.warning(f"[{resume_id}] File size {file_size} exceeds limit {MAX_FILE_SIZE}")
            return {
                "resume_id": resume_id,
                "filename": file.filename,
                "error": f"File size exceeds maximum limit of {MAX_FILE_SIZE / (1024*1024):.1f}MB"
            }

        # Create temporary file
        file_ext = Path(file.filename).suffix.lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as temp_file:
            temp_file.write(file_content)
            temp_file_path = temp_file.name

        try:
            # Extract text from resume
            logger.info(f"[{resume_id}] Extracting text from {file.filename}")
            text_extraction_start = datetime.now()
            loop = asyncio.get_event_loop()
            resume_text = await loop.run_in_executor(
                None,
                resume_parser.extract_text,
                temp_file_path,
                file_ext
            )
            text_extraction_time = (datetime.now() - text_extraction_start).total_seconds()
            logger.info(f"[{resume_id}] ⏱ Text extraction: {text_extraction_time:.3f} seconds")

            if not resume_text or not resume_text.strip():
                logger.error(f"[{resume_id}] Failed to extract text from {file.filename}")
                return {
                    "resume_id": resume_id,
                    "filename": file.filename,
                    "error": "Could not extract text from the resume. Please ensure the file is a valid PDF or DOCX document."
                }

            text_length = len(resume_text.strip())
            logger.info(f"[{resume_id}] Extracted {text_length} characters from resume")

            if text_length < 50:
                logger.warning(f"[{resume_id}] Insufficient text extracted: {text_length} characters")
                return {
                    "resume_id": resume_id,
                    "filename": file.filename,
                    "error": "Could not extract sufficient text from the resume."
                }

            # Process with AI model
            if model_processor is None:
                logger.error(f"[{resume_id}] Model processor is not initialized")
                return {
                    "resume_id": resume_id,
                    "filename": file.filename,
                    "error": "Model processor is not available. Please check server logs."
                }

            logger.info(f"[{resume_id}] Processing resume with AI model...")
            ai_processing_start = datetime.now()
            json_output = await model_processor.process_resume(resume_text)
            ai_processing_time = (datetime.now() - ai_processing_start).total_seconds()
            logger.info(f"[{resume_id}] ⏱ AI processing: {ai_processing_time:.3f} seconds")

            # Validate JSON structure
            if not json_output or (isinstance(json_output, dict) and len(json_output) == 0):
                logger.error(f"[{resume_id}] Model processing returned empty result")
                logger.error(f"[{resume_id}] Resume text preview: {resume_text[:500]}")
                return {
                    "resume_id": resume_id,
                    "filename": file.filename,
                    "error": "Failed to extract structured data from resume. The model returned an empty response."
                }

            # Ensure json_output is a dictionary
            if isinstance(json_output, str):
                try:
                    json_output = json.loads(json_output)
                except json.JSONDecodeError as e:
                    logger.error(f"[{resume_id}] Failed to parse JSON output: {e}")
                    return {
                        "resume_id": resume_id,
                        "filename": file.filename,
                        "error": "Failed to parse model output as JSON"
                    }

            processing_time = (datetime.now() - start_time).total_seconds()
            logger.info(f"[{resume_id}] Successfully processed resume in {processing_time:.2f} seconds")

            # Return success result
            return {
                "resume_id": resume_id,
                "filename": file.filename,
                "json_data": json_output,
                "processing_time": processing_time
            }

        finally:
            # Clean up temporary file
            if temp_file_path and os.path.exists(temp_file_path):
                try:
                    os.unlink(temp_file_path)
                    logger.debug(f"[{resume_id}] Cleaned up temporary file: {temp_file_path}")
                except Exception as e:
                    logger.warning(f"[{resume_id}] Failed to delete temporary file {temp_file_path}: {e}")

    except Exception as e:
        processing_time = (datetime.now() - start_time).total_seconds()
        logger.error(
            f"[{resume_id}] Error processing resume '{file.filename}' after {processing_time:.2f}s: {str(e)}",
            exc_info=True
        )

        # Clean up temp file if it exists
        if temp_file_path and os.path.exists(temp_file_path):
            try:
                os.unlink(temp_file_path)
            except Exception:
                pass

        return {
            "resume_id": resume_id,
            "filename": file.filename,
            "error": f"An error occurred while processing the resume: {str(e)}"
        }

@app.get("/")
async def root():
    """Health check endpoint."""
    return {"message": "Resume to JSON Converter API is running", "version": "2.0.0"}

@app.post("/upload-resume")
async def upload_resume(file: UploadFile = File(...)):
    """
    Upload and process a single resume file (PDF or DOCX) to extract structured JSON data.
    """
    result = await process_single_resume(file)

    # Check if there was an error
    if "error" in result:
        raise HTTPException(
            status_code=500,
            detail=result["error"]
        )

    # Return the structured JSON (backward compatible)
    return JSONResponse(content=result.get("json_data", {}))

@app.post("/upload-resumes-batch")
async def upload_resumes_batch(files: List[UploadFile] = File(...)):
    """
    Upload and process multiple resume files in parallel.

    Returns:
        List of results, each containing resume_id, filename, and either json_data or error
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")

    if len(files) > 20:
        raise HTTPException(status_code=400, detail="Maximum 20 files allowed per batch")

    logger.info(f"Processing batch of {len(files)} resumes")

    # Generate unique IDs for each resume
    resume_ids = [str(uuid.uuid4()) for _ in files]

    # Process all resumes in parallel
    tasks = [
        process_single_resume(file, resume_id)
        for file, resume_id in zip(files, resume_ids)
    ]

    results = await asyncio.gather(*tasks, return_exceptions=True)

    # Convert exceptions to error messages
    processed_results = []
    for i, result in enumerate(results):
        if isinstance(result, Exception):
            logger.error(f"Exception processing resume {resume_ids[i]}: {str(result)}")
            processed_results.append({
                "resume_id": resume_ids[i],
                "filename": files[i].filename,
                "error": f"Exception occurred: {str(result)}"
            })
        else:
            processed_results.append(result)

    # Separate successful and failed results
    successful = [r for r in processed_results if "json_data" in r]
    failed = [r for r in processed_results if "error" in r]

    logger.info(f"Batch processing complete: {len(successful)} successful, {len(failed)} failed")

    return JSONResponse(content={
        "total": len(files),
        "successful": len(successful),
        "failed": len(failed),
        "results": processed_results
    })

@app.get("/health")
async def health_check():
    """Health check endpoint for monitoring with backend information."""
    if model_processor is None:
        return JSONResponse(
            status_code=503,
            content={"status": "unhealthy", "model_loaded": False, "message": "Model processor not initialized", "version": "2.0.0"}
        )
    
    is_loaded = model_processor.is_model_loaded()
    backend_info = model_processor.get_backend_info() if is_loaded else {}
    
    response = {
        "status": "healthy" if is_loaded else "degraded",
        "model_loaded": is_loaded,
        "backend": backend_info.get("backend", "unknown"),
        "model": backend_info.get("model", "unknown"),
        "device": backend_info.get("device", "unknown"),
        "version": "2.0.0"
    }
    
    if backend_info.get("backend") == "huggingface":
        response["message"] = "Using HuggingFace backend. To use Ollama, ensure Ollama service is running."
    elif backend_info.get("backend") == "ollama":
        response["message"] = "Using Ollama backend (primary)."
    
    return response

if __name__ == "__main__":
    import uvicorn

    host = "0.0.0.0"
    default_port = 8005

    logger.info("=" * 60)
    logger.info("Starting Resume to JSON Converter API v2.0.0")
    logger.info("=" * 60)

    try:
        logger.info(f"Starting server on {host}:{default_port}")
        logger.info(f"API Documentation available at: http://localhost:{default_port}/docs")
        logger.info("Press CTRL+C to stop the server")
        logger.info("=" * 60)

        uvicorn.run(
            app,
            host=host,
            port=default_port,
            log_level="info",
            access_log=True,
            workers=1
        )
    except KeyboardInterrupt:
        logger.info("\n" + "=" * 60)
        logger.info("Server stopped by user")
        logger.info("=" * 60)
    except Exception as e:
        logger.error(f"Unexpected error starting server: {e}", exc_info=True)
        sys.exit(1)