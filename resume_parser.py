"""
Resume Parser Module
Handles extraction of text from PDF and DOCX files.
"""
import logging
from pathlib import Path
from typing import Optional
from io import BytesIO

logger = logging.getLogger(__name__)


class ResumeParser:
    """Parser for extracting text from resume files (PDF and DOCX)."""
    
    def __init__(self):
        """Initialize the parser with required libraries."""
        self._pdf_reader_class = None
        self._pdf_parser_available = False
        self._docx_parser = None
        self._docx_parser_available = False
        self._initialize_parsers()
    
    def _initialize_parsers(self):
        """Lazy initialization of PDF and DOCX parsers."""
        try:
            # Try pypdf first (newer library), fallback to PyPDF2
            try:
                from pypdf import PdfReader
                self._pdf_reader_class = PdfReader
                self._pdf_parser_available = True
            except ImportError:
                try:
                    from PyPDF2 import PdfReader
                    self._pdf_reader_class = PdfReader
                    self._pdf_parser_available = True
                except ImportError:
                    self._pdf_parser_available = False
                    logger.warning("PyPDF2/pypdf not available. PDF parsing will not work.")
        except Exception as e:
            logger.warning(f"Error initializing PDF parser: {e}")
            self._pdf_parser_available = False
        
        try:
            from docx import Document
            self._docx_parser = Document
            self._docx_parser_available = True
        except ImportError:
            logger.warning("python-docx not available. DOCX parsing will not work.")
            self._docx_parser_available = False
    
    def extract_text(self, file_path: str, file_ext: str) -> Optional[str]:
        """
        Extract text from a resume file.
        
        Args:
            file_path: Path to the resume file
            file_ext: File extension (.pdf or .docx)
        
        Returns:
            Extracted text as string, or None if extraction fails
        """
        try:
            if file_ext == ".pdf":
                return self._extract_from_pdf(file_path)
            elif file_ext == ".docx":
                return self._extract_from_docx(file_path)
            else:
                logger.error(f"Unsupported file extension: {file_ext}")
                return None
        except Exception as e:
            logger.error(f"Error extracting text from {file_path}: {str(e)}", exc_info=True)
            return None
    
    def _extract_from_pdf(self, file_path: str) -> Optional[str]:
        """Extract text from PDF file using improved extraction logic."""
        if not self._pdf_parser_available:
            raise ImportError("PyPDF2/pypdf is required for PDF parsing")
        
        try:
            # Read file as bytes
            with open(file_path, 'rb') as file:
                file_content = file.read()
            
            # Use BytesIO for better compatibility
            reader = self._pdf_reader_class(BytesIO(file_content))
            text = ""
            
            # Extract text from each page using enumerate pattern
            for page_num, page in enumerate(reader.pages):
                extracted_text = page.extract_text()
                if extracted_text:
                    text += extracted_text + "\n"
            
            result = text.strip()
            logger.info(f"Successfully extracted {len(result)} characters from PDF")
            return result if result else None
            
        except Exception as e:
            logger.error(f"Error extracting PDF: {str(e)}", exc_info=True)
            raise
    
    def _extract_from_docx(self, file_path: str) -> Optional[str]:
        """Extract text from DOCX file using improved extraction logic."""
        if not self._docx_parser_available:
            raise ImportError("python-docx is required for DOCX parsing")
        
        try:
            # Read file as bytes for consistency
            with open(file_path, 'rb') as file:
                file_content = file.read()
            
            # Use BytesIO for better compatibility
            doc = self._docx_parser(BytesIO(file_content))
            text_content = []
            
            # Extract text from paragraphs
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    text_content.append(paragraph.text)
            
            # Extract text from tables
            for table in doc.tables:
                for row in table.rows:
                    row_text = []
                    for cell in row.cells:
                        if cell.text.strip():
                            row_text.append(cell.text.strip())
                    if row_text:
                        text_content.append(" | ".join(row_text))
            
            result = "\n".join(text_content) if text_content else None
            if result:
                logger.info(f"Successfully extracted {len(result)} characters from DOCX")
            return result
            
        except Exception as e:
            logger.error(f"Error extracting DOCX: {str(e)}", exc_info=True)
            raise

