# Resume to JSON Converter

An AI-powered application that converts resumes (PDF or DOCX) into structured JSON format using Ollama (Gemma3:4b) or HuggingFace models.

## Features

- 📄 Supports PDF and DOCX resume formats
- 🤖 Uses Ollama (Gemma3:4b) as primary backend with HuggingFace fallback
- 🎯 Structured JSON output following a predefined schema
- 🚀 FastAPI backend with async processing
- 💻 Modern, user-friendly web interface
- ✅ File validation and error handling
- 🔒 GPU support for faster processing (HuggingFace backend)

## Requirements

- Python 3.8+
- CUDA-capable GPU (recommended) or CPU
- 8GB+ RAM (16GB+ recommended for GPU)

## Installation

1. **Clone or navigate to the project directory**

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Set up Ollama (Recommended - Primary Backend):**
   - Download and install Ollama from https://ollama.com
   - On Windows: Ollama should start automatically after installation
   - Verify installation: `ollama --version`
   - Pull the required model: `ollama pull gemma3:4b`
   - Verify model is available: `ollama list`
   
   **Note:** If Ollama is not available, the application will automatically fall back to HuggingFace models.

4. **For GPU support with HuggingFace (optional but recommended):**
   - Install CUDA toolkit if not already installed
   - PyTorch will automatically detect and use GPU if available

## Usage

1. **Start the FastAPI server:**
```bash
python app.py
```

   Or using uvicorn directly:
```bash
uvicorn app:app --reload --host 0.0.0.0 --port 8005
```

2. **Open the web interface:**
   - Open `index.html` in your web browser
   - Or serve it using a local web server:
   ```bash
   # Using Python
   python -m http.server 8080
   ```
   Then navigate to `http://localhost:8080`

3. **Upload and process:**
   - Click the upload area or drag and drop a resume file
   - Supported formats: PDF, DOCX
   - Maximum file size: 10MB
   - Click "Process Resume" to extract structured data

## API Endpoints

### POST `/upload-resume`
Upload and process a resume file.

**Request:**
- Method: POST
- Content-Type: multipart/form-data
- Body: File (PDF or DOCX)

**Response:**
- Content-Type: application/json
- Body: Structured JSON following the schema

### GET `/health`
Health check endpoint.

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true
}
```

## JSON Schema

The output follows this structure:

```json
{
  "name": "",
  "contact": {
    "email": "",
    "phone": "",
    "address": "",
    "github": "",
    "linkedin": "",
    "kaggle": ""
  },
  "summary": "",
  "education": [
    {
      "degree": "",
      "institution": "",
      "dates": "",
      "location": ""
    }
  ],
  "experience": [
    {
      "title": "",
      "company": "",
      "dates": "",
      "location": "",
      "responsibilities": [""]
    }
  ],
  "skills": {
    "technical": [""],
    "tools": [""],
    "soft": [""]
  },
  "languages": [
    {
      "name": "",
      "proficiency": ""
    }
  ],
  "certifications": [
    {
      "name": "",
      "date": "",
      "credential_id": ""
    }
  ],
  "projects": [
    {
      "name": "",
      "description": "",
      "demo_app_link": "",
      "publication_link": ""
    }
  ]
}
```

## Configuration

### Model Selection
You can change the models in `model_processor.py`:
```python
# Primary: Ollama model, Fallback: HuggingFace model
model_processor = ModelProcessor(
    ollama_model="gemma3:4b",  # Ollama model name
    hf_model="google/gemma-3-1b-it"  # HuggingFace fallback
)
```

### Backend Priority
The application automatically tries Ollama first, then falls back to HuggingFace if Ollama is unavailable. The active backend is logged on startup.

### File Size Limit
Modify `MAX_FILE_SIZE` in `app.py` (default: 10MB)

## Error Handling

The application handles various error scenarios:
- Invalid file formats
- File size exceeding limits
- Text extraction failures
- Model processing errors
- Network issues

All errors are returned with descriptive messages to help users understand and resolve issues.

## Performance Notes

- First request may take longer as the model loads
- GPU acceleration significantly improves processing speed
- Processing time depends on resume length and complexity
- Typical processing time: 5-30 seconds

## Troubleshooting

### Ollama Connection Issues
- **Ollama not connecting:** 
  - Make sure Ollama is installed from https://ollama.com
  - On Windows: Check if Ollama service is running (should start automatically)
  - Try running `ollama serve` in a terminal
  - Verify Ollama is accessible: `ollama list`
  - Check if the model is downloaded: `ollama pull gemma3:4b`

- **Model not found:**
  - Pull the required model: `ollama pull gemma3:4b`
  - Check available models: `ollama list`
  - The application will try to match model variants automatically

### Model Loading Issues (HuggingFace Fallback)
- Ensure you have sufficient RAM/VRAM
- Check internet connection for model download
- Verify CUDA installation for GPU support
- Note: HuggingFace models require authentication for gated repositories

### File Upload Issues
- Verify file format (PDF or DOCX only)
- Check file size (must be under 10MB)
- Ensure file is not corrupted

### CORS Issues
- If accessing from a different origin, update CORS settings in `app.py`

## License

This project is provided as-is for educational and development purposes.

