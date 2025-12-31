"""
Model Processor Module - Auto Fallback Version
Primary: Ollama (gemma3:4b)
Fallback: HuggingFace Transformers (google/gemma-2-2b-it)
"""

import os
import logging
import json
import torch
from typing import Dict, Optional, Any
import re
import time

# CRITICAL: Fix OLLAMA_HOST before any Ollama imports
# If OLLAMA_HOST is set to 0.0.0.0 (bind address), convert to 127.0.0.1 (connect address)
_ollama_host = os.getenv('OLLAMA_HOST', '')
if _ollama_host == '0.0.0.0' or _ollama_host == '0.0.0.0:11434' or ('0.0.0.0' in _ollama_host and ':' in _ollama_host):
    os.environ['OLLAMA_HOST'] = '127.0.0.1:11434'
elif not _ollama_host or _ollama_host.strip() == '':
    # Set default if not set
    os.environ['OLLAMA_HOST'] = '127.0.0.1:11434'

logger = logging.getLogger(__name__)

class ModelProcessor:
    """Processor with automatic Ollama -> HuggingFace fallback."""

    def __init__(self, ollama_model: str = "gemma3:1b", hf_model: str = "google/gemma-3-1b-it"):
        """
        Initialize with automatic fallback.

        Args:
            ollama_model: Ollama model to try first (default: gemma3:4b)
            hf_model: HuggingFace model to fall back to
        """
        self.ollama_model_name = ollama_model
        self.hf_model_name = hf_model
        self.backend = None  # Will be 'ollama' or 'huggingface'

        # Ollama-specific
        self.ollama_client = None

        # HuggingFace-specific
        self.tokenizer = None
        self.model = None
        self.device = None

        # Try Ollama first, then HuggingFace
        self._initialize_with_fallback()

    def _initialize_with_fallback(self):
        """Try Ollama first, fall back to HuggingFace if it fails."""
        logger.info("=" * 70)
        logger.info("MODEL INITIALIZATION - AUTO FALLBACK")
        logger.info("=" * 70)

        # Step 1: Try Ollama
        logger.info(f"[PRIMARY] Attempting to load Ollama model: {self.ollama_model_name}")
        if self._try_initialize_ollama():
            self.backend = 'ollama'
            logger.info(f"✓ SUCCESS: Using Ollama backend with model '{self.ollama_model_name}'")
            logger.info("=" * 70)
            return

        # Step 2: Fall back to HuggingFace
        logger.warning("✗ Ollama initialization failed, falling back to HuggingFace...")
        logger.info(f"[FALLBACK] Attempting to load HuggingFace model: {self.hf_model_name}")
        if self._try_initialize_huggingface():
            self.backend = 'huggingface'
            logger.info(f"✓ SUCCESS: Using HuggingFace backend with model '{self.hf_model_name}'")
            logger.info("=" * 70)
            return

        # Step 3: Both failed
        logger.error("=" * 70)
        logger.error("✗ CRITICAL: Both Ollama and HuggingFace initialization failed!")
        logger.error("=" * 70)
        raise RuntimeError("Failed to initialize any model backend. Check logs for details.")

    def _try_initialize_ollama(self) -> bool:
        """
        Try to initialize Ollama with retry logic. Returns True if successful.
        """
        import time
        import os
        
        # CRITICAL: Set OLLAMA_HOST BEFORE importing ollama
        # The client may read the environment variable at import time
        ollama_host_env = os.getenv('OLLAMA_HOST', '')
        if ollama_host_env == '0.0.0.0' or ollama_host_env == '0.0.0.0:11434' or '0.0.0.0' in ollama_host_env:
            # Convert bind address to connect address
            os.environ['OLLAMA_HOST'] = '127.0.0.1:11434'
            logger.info(f"  ℹ Fixed OLLAMA_HOST: {ollama_host_env} -> 127.0.0.1:11434 (before import)")
        elif not ollama_host_env:
            # Set default if not set
            os.environ['OLLAMA_HOST'] = '127.0.0.1:11434'
            logger.info("  ℹ Set OLLAMA_HOST to default: 127.0.0.1:11434 (before import)")
        
        try:
            # Check if ollama package is installed
            try:
                import ollama
                import requests
                
                logger.info("  ✓ Ollama package found")
                
                # Get the OLLAMA_HOST we set before import
                connect_host = os.getenv('OLLAMA_HOST', '127.0.0.1:11434')
                logger.info(f"  ℹ Using OLLAMA_HOST: {connect_host}")
                
                # Test if Ollama service is reachable
                test_hosts = ['http://127.0.0.1:11434', 'http://localhost:11434']
                
                ollama_reachable = False
                working_host = None
                for test_host in test_hosts:
                    try:
                        test_url = f"{test_host}/api/tags"
                        response = requests.get(test_url, timeout=3)
                        if response.status_code == 200:
                            logger.info(f"  ✓ Ollama service is reachable at {test_host}")
                            ollama_reachable = True
                            working_host = test_host.replace('http://', '').replace('https://', '')
                            break
                    except requests.exceptions.RequestException as req_e:
                        logger.debug(f"  ✗ Could not reach {test_host}: {str(req_e)}")
                        continue
                
                if not ollama_reachable:
                    logger.warning("  ⚠ Could not reach Ollama service at any of the tested hosts")
                    logger.info("  ℹ Will attempt connection anyway (Ollama client may handle this)")
                else:
                    # Update OLLAMA_HOST to the working host if different
                    if working_host != connect_host:
                        os.environ['OLLAMA_HOST'] = working_host
                        connect_host = working_host
                        logger.info(f"  ℹ Updated OLLAMA_HOST to: {connect_host}")
                
                # Final verification - ensure no 0.0.0.0
                final_host = os.getenv('OLLAMA_HOST', '')
                if '0.0.0.0' in final_host:
                    logger.error("  ✗ CRITICAL: OLLAMA_HOST still contains 0.0.0.0!")
                    os.environ['OLLAMA_HOST'] = '127.0.0.1:11434'
                    final_host = '127.0.0.1:11434'
                    logger.info(f"  ✓ Forced OLLAMA_HOST to: {final_host}")
                
                logger.info(f"  ✓ Final OLLAMA_HOST: {final_host}")
                
                # Initialize Ollama client - use module-level functions (works with ollama 0.1.7)
                self.ollama_client = ollama
                logger.info("  ✓ Ollama client initialized")
                    
            except ImportError:
                logger.warning("  ✗ Ollama package not installed (pip install ollama)")
                return False

            # Try connecting with retries
            max_retries = 3
            retry_delay = 2  # seconds
            
            for attempt in range(1, max_retries + 1):
                try:
                    logger.info(f"  Attempting to connect to Ollama service (attempt {attempt}/{max_retries})...")
                    
                    # Test connection by listing models
                    response = self.ollama_client.list()
                    
                    # Handle different response formats
                    available_models = []
                    if isinstance(response, dict):
                        # Dictionary format: {"models": [{"name": "...", ...}, ...]}
                        models_list = response.get('models', [])
                        available_models = [m.get('name', m.get('model', '')) for m in models_list if m]
                    elif hasattr(response, 'models'):
                        # Object with models attribute
                        models_list = response.models
                        available_models = [getattr(m, 'name', getattr(m, 'model', '')) for m in models_list if m]
                    elif isinstance(response, list):
                        # Direct list of models
                        available_models = [m.get('name', m.get('model', '')) if isinstance(m, dict) else getattr(m, 'name', getattr(m, 'model', '')) for m in response if m]
                    else:
                        # Try to extract models from any other format
                        logger.warning(f"  ⚠ Unexpected response format: {type(response)}")
                        logger.debug(f"  Response content: {response}")
                        available_models = []
                    
                    logger.info(f"  ✓ Ollama service is running")
                    logger.info(f"  ✓ Available models: {available_models}")

                    # Check if our model is available (try exact match and partial match)
                    model_found = False
                    actual_model_name = self.ollama_model_name
                    
                    if self.ollama_model_name in available_models:
                        model_found = True
                    else:
                        # Try to find a model that starts with our model name
                        for model in available_models:
                            model_base = self.ollama_model_name.split(':')[0]
                            if model.startswith(model_base) or model_base in model:
                                actual_model_name = model
                                model_found = True
                                logger.info(f"  ℹ Using model variant: {actual_model_name}")
                                break

                    if model_found:
                        self.ollama_model_name = actual_model_name
                        logger.info(f"  ✓ Model '{self.ollama_model_name}' is available")

                        # Test the model with a simple prompt
                        logger.info("  Testing model with sample prompt...")
                        try:
                            test_response = self.ollama_client.generate(
                                model=self.ollama_model_name,
                                prompt="Say 'test'",
                                options={"num_predict": 10},
                                stream=False
                            )
                            
                            # Handle different response formats
                            if isinstance(test_response, dict):
                                response_text = test_response.get("response", "")
                            else:
                                response_text = getattr(test_response, "response", "")

                            if response_text:
                                logger.info(f"  ✓ Model test successful")
                                return True
                            else:
                                logger.warning("  ✗ Model test failed - no response generated")
                                return False
                        except Exception as test_e:
                            logger.warning(f"  ✗ Model test error: {str(test_e)}")
                            return False
                    else:
                        logger.warning(f"  ✗ Model '{self.ollama_model_name}' not found")
                        logger.info(f"  ℹ To install: ollama pull {self.ollama_model_name}")
                        if available_models:
                            logger.info(f"  ℹ Available models: {', '.join(available_models[:5])}")
                        else:
                            logger.info("  ℹ No models found. Pull a model first: ollama pull gemma3:4b")
                        return False

                except Exception as e:
                    error_msg = str(e)
                    error_type = type(e).__name__
                    
                    # Log detailed error information
                    if attempt < max_retries:
                        logger.warning(f"  ✗ Connection attempt {attempt} failed ({error_type}): {error_msg}")
                        logger.info(f"  ℹ Retrying in {retry_delay} seconds...")
                        time.sleep(retry_delay)
                        retry_delay *= 2  # Exponential backoff
                    else:
                        logger.warning(f"  ✗ Ollama service error after {max_retries} attempts ({error_type}): {error_msg}")
                        logger.info("  ℹ Troubleshooting steps:")
                        logger.info("     1. Make sure Ollama is installed from https://ollama.com")
                        logger.info("     2. Make sure Ollama service is running:")
                        logger.info("        - Windows: Ollama should start automatically after installation")
                        logger.info("        - Or run: ollama serve (in a separate terminal)")
                        logger.info("     3. Test Ollama manually: ollama list")
                        logger.info("     4. Check if Ollama is accessible: curl http://localhost:11434/api/tags")
                        logger.info(f"     5. Error type: {error_type}")
                        if "Connection" in error_type or "connect" in error_msg.lower():
                            logger.info("     6. This appears to be a connection issue - verify Ollama service is running")
                        return False

        except Exception as e:
            logger.warning(f"  ✗ Ollama initialization error: {str(e)}")
            return False

    def _try_initialize_huggingface(self) -> bool:
        """
        Try to initialize HuggingFace. Returns True if successful.
        """
        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM

            # Determine device
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            logger.info(f"  ✓ Using device: {self.device}")

            # List of models to try in order
            fallback_models = [
                self.hf_model_name,
                "google/gemma-2-2b-it",
                "microsoft/phi-2",
            ]

            for model_name in fallback_models:
                try:
                    logger.info(f"  Loading model: {model_name}")

                    # Load tokenizer
                    self.tokenizer = AutoTokenizer.from_pretrained(
                        model_name,
                        trust_remote_code=True
                    )

                    if self.tokenizer.pad_token is None:
                        self.tokenizer.pad_token = self.tokenizer.eos_token

                    logger.info(f"  ✓ Tokenizer loaded")

                    # Load model
                    model_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
                    self.model = AutoModelForCausalLM.from_pretrained(
                        model_name,
                        torch_dtype=model_dtype,
                        trust_remote_code=True,
                        low_cpu_mem_usage=True
                    )

                    self.model = self.model.to(self.device)
                    self.model.eval()
                    self.hf_model_name = model_name

                    logger.info(f"  ✓ Model loaded successfully")
                    return True

                except Exception as e:
                    logger.warning(f"  ✗ Failed to load '{model_name}': {str(e)}")
                    continue

            logger.error("  ✗ All HuggingFace models failed to load")
            return False

        except Exception as e:
            logger.error(f"  ✗ HuggingFace initialization error: {str(e)}")
            return False

    def is_model_loaded(self) -> bool:
        """Check if any model backend is loaded."""
        if self.backend == 'ollama':
            return self.ollama_client is not None
        elif self.backend == 'huggingface':
            return self.model is not None and self.tokenizer is not None
        return False

    def get_backend_info(self) -> Dict[str, Any]:
        """Get information about the active backend."""
        return {
            "backend": self.backend,
            "model": self.ollama_model_name if self.backend == 'ollama' else self.hf_model_name,
            "device": str(self.device) if self.backend == 'huggingface' else "ollama",
            "status": "loaded" if self.is_model_loaded() else "not_loaded"
        }

    async def process_resume(self, resume_text: str) -> Optional[Dict[str, Any]]:
        """
        Process resume text and extract structured JSON data.

        Args:
            resume_text: Raw text extracted from resume

        Returns:
            Structured JSON dictionary following the specified schema
        """
        if not self.is_model_loaded():
            raise RuntimeError("No model backend is loaded")

        process_start_time = time.time()
        
        try:
            logger.info(f"Processing resume using {self.backend.upper()} backend...")
            logger.info(f"Resume text length: {len(resume_text)} characters")

            # Create prompt
            prompt_start = time.time()
            prompt = self._create_prompt(resume_text)
            prompt_time = time.time() - prompt_start
            logger.info(f"⏱ Prompt creation: {prompt_time:.3f} seconds")

            # Generate response based on backend
            logger.info("Generating AI response...")
            generation_start = time.time()
            if self.backend == 'ollama':
                response = self._generate_response_ollama(prompt)
            else:
                response = self._generate_response_huggingface(prompt)
            generation_time = time.time() - generation_start
            logger.info(f"⏱ AI response generation: {generation_time:.3f} seconds")
            logger.info(f"✓ Model generated {len(response)} characters")
            logger.debug(f"Response preview: {response[:500]}")

            # Detect suspiciously short responses
            if len(response) < 100:
                logger.error(f"⚠ Response is suspiciously short ({len(response)} chars)!")
                logger.error(f"Full response: '{response}'")

            # Extract JSON with fallback strategies
            extraction_start = time.time()
            json_data = self._extract_json_with_fallback(response)
            extraction_time = time.time() - extraction_start
            logger.info(f"⏱ JSON extraction: {extraction_time:.3f} seconds")

            if json_data is None or len(json_data) == 0:
                logger.error("✗ All JSON extraction methods failed")
                logger.error(f"Resume text sample: {resume_text[:300]}")
                return self._get_default_structure()

            # Validate and structure
            validation_start = time.time()
            structured_data = self._validate_and_structure(json_data)
            validation_time = time.time() - validation_start
            logger.info(f"⏱ Data validation & structuring: {validation_time:.3f} seconds")

            # Check if effectively empty
            if self._is_empty_structure(structured_data):
                logger.error("✗ Structured data is effectively empty")
                logger.error("Model is not generating useful data")
                return self._get_default_structure()

            # Log success summary with timing
            total_time = time.time() - process_start_time
            logger.info(f"⏱ Total processing time: {total_time:.3f} seconds")
            self._log_extraction_summary(structured_data)

            return structured_data

        except Exception as e:
            total_time = time.time() - process_start_time
            logger.error(f"✗ Error processing resume after {total_time:.3f} seconds: {str(e)}", exc_info=True)
            return self._get_default_structure()

    def _is_empty_structure(self, data: Dict[str, Any]) -> bool:
        """Check if structured data is effectively empty."""
        if not data:
            return True

        name_empty = not data.get("name", "").strip()
        email_empty = not data.get("contact", {}).get("email", "").strip()
        summary_empty = not data.get("summary", "").strip()
        education_empty = len(data.get("education", [])) == 0
        experience_empty = len(data.get("experience", [])) == 0

        return name_empty and email_empty and summary_empty and education_empty and experience_empty

    def _create_prompt(self, resume_text: str) -> str:
        """Create optimized prompt for resume extraction."""
        max_text_length = 8000
        resume_text_clean = resume_text[:max_text_length] if len(resume_text) > max_text_length else resume_text

        prompt = f"""Extract information from this resume and return ONLY valid JSON.

CRITICAL REQUIREMENTS:
- Extract ALL education entries present in the resume - if there are 3 degrees, return 3 entries
- Extract ALL experience entries present in the resume - if there are 5 jobs, return 5 entries
- For each experience entry, extract ALL responsibilities/bullet points listed
- Do not skip or limit any entries - extract everything that exists in the resume

RESUME TEXT:
{resume_text_clean}

Return a JSON object with this EXACT structure (no markdown, no explanations, no code blocks):
{{
  "name": "Full Name",
  "contact": {{
    "email": "email@example.com",
    "phone": "+1234567890",
    "address": "City, Country",
    "github": "https://github.com/username",
    "linkedin": "https://linkedin.com/in/username",
    "kaggle": "https://kaggle.com/username"
  }},
  "summary": "Professional summary",
  "education": [
    {{
      "degree": "Degree Name",
      "institution": "University Name",
      "dates": "2020-2024",
      "location": "City, Country"
    }}
  ],
  "experience": [
    {{
      "title": "Job Title",
      "company": "Company Name",
      "dates": "2020-Present",
      "location": "City, Country",
      "responsibilities": ["Task 1", "Task 2", "Task 3"]
    }}
  ],
  "skills": {{
    "technical": ["Python", "SQL", "Machine Learning"],
    "tools": ["Git", "Docker", "AWS"],
    "soft": ["Leadership", "Communication"]
  }},
  "languages": [
    {{
      "name": "English",
      "proficiency": "Native"
    }}
  ],
  "certifications": [
    {{
      "name": "Certification Name",
      "date": "2024",
      "credential_id": "ABC123"
    }}
  ],
  "projects": [
    {{
      "name": "Project Name",
      "description": "Project description",
      "demo_app_link": "https://demo.com",
      "publication_link": "https://publication.com"
    }}
  ]
}}

CRITICAL: Extract ALL information. Start response with {{ and end with }}. No markdown code blocks."""

        return prompt

    def _generate_response_ollama(self, prompt: str) -> str:
        """Generate response using Ollama."""
        try:
            logger.info(f"Calling Ollama model: {self.ollama_model_name}")

            # Use generate with stream=False for complete response
            response = self.ollama_client.generate(
                model=self.ollama_model_name,
                prompt=prompt,
                options={
                    "temperature": 0.1,
                    "top_p": 0.9,
                    "top_k": 40,
                    "num_predict": 4096,
                },
                stream=False
            )

            # Handle different response formats
            if isinstance(response, dict):
                generated_text = response.get("response", "")
            else:
                generated_text = getattr(response, "response", "")
            
            if not generated_text:
                logger.warning("Ollama returned empty response")
                generated_text = ""

            logger.info(f"Ollama generated {len(generated_text)} characters")
            
            if len(generated_text) < 50:
                logger.warning(f"⚠ Ollama response is very short: '{generated_text[:200]}'")

            return generated_text.strip()

        except Exception as e:
            logger.error(f"Error in Ollama generation: {str(e)}", exc_info=True)
            raise

    def _generate_response_huggingface(self, prompt: str, max_new_tokens: int = 4096) -> str:
        """Generate response using HuggingFace model."""
        try:
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=6144
            ).to(self.device)

            logger.info(f"Input tokens: {inputs['input_ids'].shape[1]}")

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    min_new_tokens=200,
                    temperature=0.2,
                    do_sample=True,
                    top_p=0.9,
                    top_k=40,
                    repetition_penalty=1.15,
                    pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    use_cache=True,
                )

            input_length = inputs['input_ids'].shape[1]
            generated_tokens = outputs[0][input_length:]
            response = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
            response = response.strip()

            # Clean response markers
            for marker in ['<|im_end|>', '<|end|>', '<|endoftext|>', '```json', '```']:
                if marker in response:
                    response = response.split(marker)[0].strip()

            logger.info(f"HuggingFace generated {len(response)} characters")

            return response

        except Exception as e:
            logger.error(f"Error in HuggingFace generation: {str(e)}", exc_info=True)
            raise

    def _extract_json_with_fallback(self, text: str) -> Optional[Dict[str, Any]]:
        """Extract JSON using multiple fallback strategies."""
        strategies = [
            ("Brace Matching", self._extract_json_brace_matching),
            ("Multi-Start Search", self._extract_json_multi_start),
            ("Regex Patterns", self._extract_json_regex),
        ]

        for strategy_name, strategy_func in strategies:
            try:
                logger.info(f"Trying extraction strategy: {strategy_name}")
                result = strategy_func(text)
                if result and len(result) > 0:
                    logger.info(f"✓ {strategy_name} succeeded!")
                    return result
            except Exception as e:
                logger.debug(f"✗ {strategy_name} failed: {e}")
                continue

        logger.error("✗ All extraction strategies failed")
        return None

    def _extract_json_brace_matching(self, text: str) -> Optional[Dict[str, Any]]:
        """Strategy 1: Standard brace matching."""
        # Remove markdown
        text = re.sub(r'```json\s*', '', text)
        text = re.sub(r'```\s*', '', text)
        text = text.strip()

        start_idx = text.find('{')
        if start_idx == -1:
            return None

        # Find matching closing brace
        brace_count = 0
        end_idx = -1
        for i in range(start_idx, len(text)):
            if text[i] == '{':
                brace_count += 1
            elif text[i] == '}':
                brace_count -= 1
                if brace_count == 0:
                    end_idx = i
                    break

        json_str = text[start_idx:end_idx + 1] if end_idx != -1 else text[start_idx:]
        json_str = self._clean_json_string(json_str)

        return json.loads(json_str)

    def _extract_json_multi_start(self, text: str) -> Optional[Dict[str, Any]]:
        """Strategy 2: Try multiple starting positions."""
        start_indices = [i for i, char in enumerate(text) if char == '{']

        for start_idx in start_indices:
            brace_count = 0
            for i in range(start_idx, len(text)):
                if text[i] == '{':
                    brace_count += 1
                elif text[i] == '}':
                    brace_count -= 1
                    if brace_count == 0:
                        json_str = text[start_idx:i + 1]
                        json_str = self._clean_json_string(json_str)
                        try:
                            return json.loads(json_str)
                        except:
                            break
        return None

    def _extract_json_regex(self, text: str) -> Optional[Dict[str, Any]]:
        """Strategy 3: Regex-based field extraction."""
        result = {}

        # Extract name
        name_match = re.search(r'"name"\s*:\s*"([^"]+)"', text, re.IGNORECASE)
        if name_match:
            result["name"] = name_match.group(1).strip()

        # Extract email
        email_match = re.search(r'([a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,})', text)
        if email_match:
            result.setdefault("contact", {})["email"] = email_match.group(1)

        # Extract phone
        phone_match = re.search(r'["+]?[0-9]{10,15}', text)
        if phone_match:
            result.setdefault("contact", {})["phone"] = phone_match.group(0)

        return result if len(result) > 0 else None

    def _clean_json_string(self, json_str: str) -> str:
        """Clean JSON string."""
        # Remove control characters
        cleaned = ''.join(char for char in json_str if ord(char) >= 32 or char in '\n\r\t')

        # Fix trailing commas
        cleaned = re.sub(r',(\s*[}\]])', r'\1', cleaned)
        cleaned = re.sub(r',+', ',', cleaned)

        return cleaned

    def _get_default_structure(self) -> Dict[str, Any]:
        """Return default empty structure."""
        return {
            "name": "",
            "contact": {"email": "", "phone": "", "address": "", "github": "", "linkedin": "", "kaggle": ""},
            "summary": "",
            "education": [],
            "experience": [],
            "skills": {"technical": [], "tools": [], "soft": []},
            "languages": [],
            "certifications": [],
            "projects": []
        }

    def _validate_and_structure(self, data: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Validate and structure the extracted data."""
        if not data:
            return self._get_default_structure()

        result = self._get_default_structure()

        # Name
        if "name" in data and data["name"]:
            result["name"] = str(data["name"]).strip()

        # Contact
        if "contact" in data and isinstance(data["contact"], dict):
            for key in result["contact"].keys():
                if key in data["contact"] and data["contact"][key]:
                    val = str(data["contact"][key]).strip()
                    if val and val.lower() not in ["null", "none", "n/a", ""]:
                        # Fix URLs
                        if key in ["github", "linkedin", "kaggle"] and val and not val.startswith("http"):
                            if key == "github":
                                val = f"https://github.com/{val.lstrip('/')}"
                            elif key == "linkedin":
                                val = f"https://linkedin.com/in/{val.lstrip('/')}"
                            elif key == "kaggle":
                                val = f"https://kaggle.com/{val.lstrip('/')}"
                        result["contact"][key] = val

        # Summary
        if "summary" in data and data["summary"]:
            result["summary"] = str(data["summary"]).strip()

        # Education - Extract ALL entries present in resume
        if "education" in data and isinstance(data["education"], list):
            for edu in data["education"]:
                if isinstance(edu, dict) and (edu.get("institution") or edu.get("degree")):
                    result["education"].append({
                        "degree": str(edu.get("degree", "")).strip(),
                        "institution": str(edu.get("institution", "")).strip(),
                        "dates": str(edu.get("dates", "")).strip(),
                        "location": str(edu.get("location", "")).strip()
                    })
            logger.info(f"  Extracted {len(result['education'])} education entries from {len(data['education'])} found in resume")

        # Experience - Extract ALL entries present in resume
        if "experience" in data and isinstance(data["experience"], list):
            for exp in data["experience"]:
                if isinstance(exp, dict) and (exp.get("title") or exp.get("company")):
                    responsibilities = []
                    if "responsibilities" in exp and isinstance(exp["responsibilities"], list):
                        # Extract ALL responsibilities, no limit
                        responsibilities = [str(r).strip() for r in exp["responsibilities"] if r and str(r).strip()]

                    result["experience"].append({
                        "title": str(exp.get("title", "")).strip(),
                        "company": str(exp.get("company", "")).strip(),
                        "dates": str(exp.get("dates", "")).strip(),
                        "location": str(exp.get("location", "")).strip(),
                        "responsibilities": responsibilities
                    })
            logger.info(f"  Extracted {len(result['experience'])} experience entries from {len(data['experience'])} found in resume")

        # Skills
        if "skills" in data and isinstance(data["skills"], dict):
            for skill_type in ["technical", "tools", "soft"]:
                if skill_type in data["skills"] and isinstance(data["skills"][skill_type], list):
                    result["skills"][skill_type] = [str(s).strip() for s in data["skills"][skill_type] if s]

        # Languages
        if "languages" in data and isinstance(data["languages"], list):
            for lang in data["languages"]:
                if isinstance(lang, dict) and lang.get("name"):
                    result["languages"].append({
                        "name": str(lang.get("name", "")).strip(),
                        "proficiency": str(lang.get("proficiency", "")).strip()
                    })

        # Certifications
        if "certifications" in data and isinstance(data["certifications"], list):
            for cert in data["certifications"]:
                if isinstance(cert, dict) and cert.get("name"):
                    result["certifications"].append({
                        "name": str(cert.get("name", "")).strip(),
                        "date": str(cert.get("date", "")).strip(),
                        "credential_id": str(cert.get("credential_id", "")).strip()
                    })

        # Projects
        if "projects" in data and isinstance(data["projects"], list):
            for proj in data["projects"]:
                if isinstance(proj, dict) and proj.get("name"):
                    result["projects"].append({
                        "name": str(proj.get("name", "")).strip(),
                        "description": str(proj.get("description", "")).strip(),
                        "demo_app_link": str(proj.get("demo_app_link", "")).strip(),
                        "publication_link": str(proj.get("publication_link", "")).strip()
                    })

        return result

    def _log_extraction_summary(self, data: Dict[str, Any]):
        """Log extraction summary."""
        logger.info("=" * 70)
        logger.info("EXTRACTION SUMMARY:")
        logger.info(f"  Backend: {self.backend.upper()}")
        logger.info(f"  Model: {self.ollama_model_name if self.backend == 'ollama' else self.hf_model_name}")
        logger.info(f"  Name: {data.get('name', 'MISSING')}")
        logger.info(f"  Email: {data.get('contact', {}).get('email', 'MISSING')}")
        logger.info(f"  Education: {len(data.get('education', []))} entries")
        logger.info(f"  Experience: {len(data.get('experience', []))} entries")
        logger.info(f"  Skills (Technical): {len(data.get('skills', {}).get('technical', []))}")
        logger.info(f"  Certifications: {len(data.get('certifications', []))}")
        logger.info(f"  Projects: {len(data.get('projects', []))}")
        logger.info("=" * 70)