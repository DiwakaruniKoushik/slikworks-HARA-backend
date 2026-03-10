# app/services/hara_image_processor.py

import base64
import io
import re
from typing import List

import cv2
import numpy as np
from fastapi import HTTPException, status
from PIL import Image

from app.models.hara_data import OperatingScenarioCreate

_VALID_EXPOSURE = {"E0", "E1", "E2", "E3", "E4"}

_HEADER_KEYWORDS = ["id", "type", "scenario", "exposure", "rationale", "image"]

class HaraImageProcessor:
    """
    Extracts Operating Scenarios from an image using OCR.

    Expected table columns (in order):
        OS ID | Type | Scenario | Exposure | Exposure Rationale

    Exposure must be E0–E4. Rows with invalid exposure are skipped with a warning.
    Preprocessing pipeline is identical to HAZOP ImageProcessor.
    """
    
    def __init__(self):
        from app.config import settings
        import pytesseract
        path = settings.get_tesseract_path()
        if path:
            pytesseract.pytesseract.tesseract_cmd = path


    async def process_image(
        self,
        image_base64: str,
        media_type: str,
        hara_study_id: str,
    ) -> List[OperatingScenarioCreate]:
        """
        Full pipeline: decode → preprocess → OCR → parse → return validated models.
        """
        
        try:
            import pytesseract
            image_bytes = base64.b64decode(image_base64)
            image = Image.open(io.BytesIO(image_bytes))
            preprocessed = self._preprocess_image(image)
            text = pytesseract.image_to_string(preprocessed)
            return self._parse_ocr_text(text)
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"OCR processing failed: {e}",
        )
            
    # =========================================================================
    # PREPROCESSING 
    # =========================================================================                    

    def _preprocess_image(self, image: Image.Image) -> np.ndarray:
        img = np.array(image)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if np.ndim == 3 else img
        
        h, w = gray.shape
        if h < 600:
            scale = 600 / h
            gray = cv2.resize(gray, (int(w * scale), 600), interpolation=cv2.INTER_CUBIC)
            
        denoised = cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)
        binary   = cv2.adaptiveThreshold(denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
        binary   = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((1, 1), np.uint8))
        
        if np.mean(binary) > 127:
            binary = cv2.bitwise_not(binary)
            
        return binary
    
    # =========================================================================
    # LINE SPLITTING 
    # =========================================================================
    
    @staticmethod
    def _split_line(line: str) -> List[str]:
        if "|" in line:
            return [p.strip() for p in line.split("|") if p.strip()]
        if "\t" in line:
            return [p.strip() for p in line.split("\t") if p.strip()]
        parts = [p.strip() for p in re.split(r"\s{2,}", line) if p.strip()]
        return parts if len(parts) >= 2 else [p.strip() for p in line.split() if p.strip()]
    
    # =========================================================================
    # PARSING
    # =========================================================================
    
    def _parse_ocr_text(self, text: str) -> List[OperatingScenarioCreate]:
        lines = [l.strip() for l in text.split("\n") if l.strip()]
        if not lines:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No text could be extracted from the image"
            )
            
            # Skip header row - find first line that looks like a header
        data_start = 0
        for i, line in enumerate(lines):
            lower = line.lower()
            if any(kw in lower for kw in _HEADER_KEYWORDS):
                data_start = i + 1
                break
            
        items: List[OperatingScenarioCreate] = []   
        skipped: List[str] = []
        
        for line in lines[data_start:]:
            parts = self._split_line(line)
            
            # Need atleast: id, type, scenario, exposure, rationale optional
            if len(parts) < 4:
                continue
            
            os_id       = parts[0].strip().upper()
            os_type     = parts[1].strip()
            scenario    = parts[2].strip()
            exposure    = parts[3].strip().upper()
            rationale   = parts[4].strip() if len(parts) > 4 else "Extracted from image"
            
            if not os_id or not os_type or not scenario:
                continue
            
            # Validate exposure
            if exposure not in _VALID_EXPOSURE:
                skipped.append(f"{os_id} (invalid exposure: {exposure})")
                continue    
            
            items.append(
                OperatingScenarioCreate(
                    operatingScenarioId=os_id,
                    type=os_type,
                    scenario=scenario,
                    exposure=exposure,
                    exposureRationale=rationale,
                    image=None,
                )
            )
            
        if not items:
            detail = "No valid operating scenario rows found in image"
            if skipped:
                detail+= f" Skipped rows: {', '.join(skipped)}"
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=detail)
        
        # Check for duplicate IDs within the extracted batch
        ids = [item.operating_scenario_id for item in items]
        duplicates = {v for v in ids if ids.count(v) > 1}
        if duplicates:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Duplicate operating scenario IDs found: {', '.join(duplicates)}"
            )
            
        return items