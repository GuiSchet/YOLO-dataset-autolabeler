"""
Qwen-VL Detector for fabric defect detection.

This module integrates with Alibaba Cloud's DashScope API using OpenAI-compatible
interface to detect defects in textile fabric images.
"""

import json
import time
import base64
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
from openai import OpenAI

from config import (
    BASE_URL,
    DASHSCOPE_API_KEY,
    QWEN_MODEL,
    MAX_RETRIES,
    REQUEST_TIMEOUT,
    EXPONENTIAL_BACKOFF_BASE,
    load_prompt_config
)

# Setup logging
logger = logging.getLogger(__name__)


class QwenDetector:
    """
    Detector for fabric defects using Qwen-VL vision-language model.

    This class handles:
    - Connection to DashScope API
    - Image encoding and transmission
    - Response parsing and validation
    - Error handling and retries
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        prompt_template: Optional[str] = None
    ):
        """
        Initialize Qwen-VL detector.

        Args:
            api_key: DashScope API key (defaults to config)
            model: Model name (defaults to config)
            base_url: API base URL (defaults to config)
            prompt_template: Custom prompt template (defaults to config)
        """
        self.api_key = api_key or DASHSCOPE_API_KEY
        self.model = model or QWEN_MODEL
        self.base_url = base_url or BASE_URL

        # Validate API key
        if not self.api_key or self.api_key.startswith("sk-xxx"):
            raise ValueError(
                "Invalid API key. Please configure DASHSCOPE_API_KEY in .env file.\n"
                "Get your API key from: https://www.alibabacloud.com/help/en/model-studio"
            )

        # Initialize OpenAI client with DashScope configuration
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url
        )

        # Load prompt configuration
        try:
            prompts = load_prompt_config()
            self.default_prompt = prompt_template or prompts.get("detection_prompt", "")
            self.system_message = prompts.get("system_message", "")
        except Exception as e:
            logger.warning(f"Could not load prompt config: {e}. Using fallback prompt.")
            self.default_prompt = self._get_fallback_prompt()
            self.system_message = "You are an expert in textile quality control."

        logger.info(f"QwenDetector initialized with model: {self.model}")

    def detect_defects(
        self,
        image_path: str,
        prompt: Optional[str] = None,
        max_retries: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Detect defects in fabric image.

        Args:
            image_path: Path to image file
            prompt: Optional custom prompt (uses default if None)
            max_retries: Maximum number of retry attempts (defaults to config)

        Returns:
            Dictionary with detection results:
            {
                "defects": [
                    {
                        "class": "mancha",
                        "bbox": [x_min, y_min, x_max, y_max],  # Range [0, 1000]
                        "confidence": 0.95
                    },
                    ...
                ],
                "raw_response": "...",
                "processing_time": 1.23,
                "model": "qwen3-vl-plus",
                "image_path": "path/to/image.jpg"
            }

        Raises:
            FileNotFoundError: If image file doesn't exist
            Exception: If API call fails after all retries
        """
        start_time = time.time()

        # Validate image path
        image_file = Path(image_path)
        if not image_file.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        # Use default prompt if none provided
        prompt_text = prompt or self.default_prompt

        # Encode image to base64
        image_url = self._encode_image_to_data_url(image_path)

        # Prepare messages for API
        messages = self._prepare_messages(image_url, prompt_text)

        # Make API call with retries
        retries = max_retries if max_retries is not None else MAX_RETRIES
        response_text = None
        last_error = None

        for attempt in range(retries + 1):
            try:
                logger.debug(f"API call attempt {attempt + 1}/{retries + 1} for {image_file.name}")
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    timeout=REQUEST_TIMEOUT
                )

                # Extract response text
                response_text = response.choices[0].message.content
                logger.debug(f"Received response: {response_text[:200]}...")
                break

            except Exception as e:
                last_error = e
                logger.warning(f"API call failed (attempt {attempt + 1}/{retries + 1}): {str(e)}")

                if attempt < retries:
                    # Exponential backoff
                    delay = EXPONENTIAL_BACKOFF_BASE ** attempt
                    logger.info(f"Retrying in {delay} seconds...")
                    time.sleep(delay)
                else:
                    logger.error(f"All retry attempts failed for {image_file.name}")
                    raise Exception(f"API call failed after {retries + 1} attempts: {last_error}")

        # Parse response
        defects = self._parse_response(response_text)

        # Calculate processing time
        processing_time = time.time() - start_time

        # Build result dictionary
        result = {
            "defects": defects,
            "raw_response": response_text,
            "processing_time": processing_time,
            "model": self.model,
            "image_path": str(image_path)
        }

        logger.info(f"Detected {len(defects)} defects in {image_file.name} ({processing_time:.2f}s)")

        return result

    def _encode_image_to_data_url(self, image_path: str) -> str:
        """
        Encode image to base64 data URL.

        Args:
            image_path: Path to image file

        Returns:
            Data URL string (data:image/jpeg;base64,...)
        """
        with open(image_path, "rb") as image_file:
            image_data = image_file.read()
            base64_image = base64.b64encode(image_data).decode('utf-8')

        # Determine MIME type from extension
        extension = Path(image_path).suffix.lower()
        mime_types = {
            '.jpg': 'image/jpeg',
            '.jpeg': 'image/jpeg',
            '.png': 'image/png',
            '.bmp': 'image/bmp'
        }
        mime_type = mime_types.get(extension, 'image/jpeg')

        return f"data:{mime_type};base64,{base64_image}"

    def _prepare_messages(self, image_url: str, prompt_text: str) -> List[Dict]:
        """
        Prepare messages for OpenAI-compatible API.

        Args:
            image_url: Base64-encoded image data URL
            prompt_text: Detection prompt

        Returns:
            List of message dictionaries
        """
        messages = []

        # Add system message if available
        if self.system_message:
            messages.append({
                "role": "system",
                "content": self.system_message
            })

        # Add user message with image and prompt
        messages.append({
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": image_url}
                },
                {
                    "type": "text",
                    "text": prompt_text
                }
            ]
        })

        return messages

    def _parse_response(self, response_text: str) -> List[Dict]:
        """
        Parse Qwen-VL response and extract defect information.

        Args:
            response_text: Raw response from API

        Returns:
            List of defect dictionaries

        The response should be JSON format like:
        {
            "defects": [
                {
                    "class": "mancha",
                    "bbox_2d": [x_min, y_min, x_max, y_max],
                    "confidence": 0.95
                }
            ]
        }
        """
        if not response_text:
            logger.warning("Empty response from API")
            return []

        try:
            # Try to extract JSON from response
            # Sometimes the model might add explanatory text before/after JSON
            json_start = response_text.find('{')
            json_end = response_text.rfind('}') + 1

            if json_start == -1 or json_end == 0:
                logger.warning(f"No JSON found in response: {response_text[:200]}")
                return []

            json_str = response_text[json_start:json_end]
            data = json.loads(json_str)

            # Extract defects list
            defects = data.get("defects", [])

            if not isinstance(defects, list):
                logger.warning(f"Invalid defects format: expected list, got {type(defects)}")
                return []

            # Validate and normalize each defect
            validated_defects = []
            for defect in defects:
                try:
                    validated = self._validate_defect(defect)
                    if validated:
                        validated_defects.append(validated)
                except Exception as e:
                    logger.warning(f"Invalid defect entry: {defect}. Error: {e}")
                    continue

            return validated_defects

        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON from response: {e}")
            logger.debug(f"Response text: {response_text}")
            return []

    def _validate_defect(self, defect: Dict) -> Optional[Dict]:
        """
        Validate and normalize a single defect entry.

        Args:
            defect: Raw defect dictionary from API response

        Returns:
            Validated and normalized defect dictionary, or None if invalid
        """
        # Required fields
        if "class" not in defect:
            logger.warning("Defect missing 'class' field")
            return None

        # Handle both bbox_2d and bbox fields
        bbox = defect.get("bbox_2d") or defect.get("bbox")
        if not bbox:
            logger.warning("Defect missing 'bbox_2d' or 'bbox' field")
            return None

        # Validate bbox format
        if not isinstance(bbox, list) or len(bbox) != 4:
            logger.warning(f"Invalid bbox format: {bbox}")
            return None

        # Validate bbox values are numbers
        try:
            bbox = [float(x) for x in bbox]
        except (ValueError, TypeError):
            logger.warning(f"Invalid bbox values: {bbox}")
            return None

        # Validate bbox range [0, 1000]
        if not all(0 <= x <= 1000 for x in bbox):
            logger.warning(f"Bbox coordinates out of range [0, 1000]: {bbox}")
            return None

        # Validate min < max
        if bbox[0] >= bbox[2] or bbox[1] >= bbox[3]:
            logger.warning(f"Invalid bbox: min >= max: {bbox}")
            return None

        # Get confidence (default to 0.8 if not provided)
        confidence = defect.get("confidence", 0.8)
        try:
            confidence = float(confidence)
            confidence = max(0.0, min(1.0, confidence))  # Clip to [0, 1]
        except (ValueError, TypeError):
            logger.warning(f"Invalid confidence value: {confidence}, using 0.8")
            confidence = 0.8

        # Return normalized defect
        return {
            "class": defect["class"].strip().lower(),
            "bbox": bbox,
            "confidence": confidence
        }

    def _get_fallback_prompt(self) -> str:
        """Get fallback prompt if config file is not available."""
        return """Analiza esta imagen de tela textil y detecta TODOS los defectos visibles.

IMPORTANTE: Puede haber MÚLTIPLES defectos. Detecta TODOS.

TIPOS DE DEFECTOS:

1. "mancha" - Defecto de COLORACIÓN:
   - Área con color DIFERENTE (oscura, clara, o distinto tono)
   - Forma: circular, ovalada, compacta
   - El tejido mantiene su textura
   - Incluye manchas pequeñas, medianas y grandes

2. "hilo_cortado" - Defecto ESTRUCTURAL:
   - Hilos rotos, cortados o ausentes
   - Interrupción en el patrón del tejido
   - Líneas, rasgaduras, agujeros
   - Textura dañada físicamente

3. "imperfeccion" - Otros defectos:
   - Nudos, bultos, irregularidades

CRITERIO:
- Color diferente → "mancha"
- Tejido roto → "hilo_cortado"
- Detecta TODOS los defectos (múltiples si existen)
- Incluye defectos pequeños y moderados

Responde en formato JSON:
{
  "defects": [
    {
      "class": "mancha",
      "bbox_2d": [x_min, y_min, x_max, y_max],
      "confidence": 0.85
    },
    {
      "class": "hilo_cortado",
      "bbox_2d": [x_min, y_min, x_max, y_max],
      "confidence": 0.75
    }
  ]
}

Coordenadas en rango [0, 1000]. Si NO hay defectos: {"defects": []}"""


# Convenience function for standalone use
def detect_defects_in_image(
    image_path: str,
    api_key: Optional[str] = None,
    model: Optional[str] = None
) -> Dict[str, Any]:
    """
    Convenience function to detect defects in a single image.

    Args:
        image_path: Path to image file
        api_key: Optional API key (uses config if None)
        model: Optional model name (uses config if None)

    Returns:
        Detection result dictionary
    """
    detector = QwenDetector(api_key=api_key, model=model)
    return detector.detect_defects(image_path)


if __name__ == "__main__":
    # Test the detector
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    if len(sys.argv) < 2:
        print("Usage: python qwen_detector.py <image_path>")
        print("Example: python qwen_detector.py ../images_raw/test_image.jpg")
        sys.exit(1)

    image_path = sys.argv[1]

    print("Testing Qwen-VL Detector...")
    print("=" * 60)

    try:
        result = detect_defects_in_image(image_path)

        print(f"Image: {result['image_path']}")
        print(f"Model: {result['model']}")
        print(f"Processing time: {result['processing_time']:.2f}s")
        print(f"Defects detected: {len(result['defects'])}")
        print()

        for idx, defect in enumerate(result['defects'], 1):
            print(f"Defect {idx}:")
            print(f"  Class: {defect['class']}")
            print(f"  Bbox: {defect['bbox']}")
            print(f"  Confidence: {defect['confidence']:.2f}")
            print()

        print("=" * 60)
        print("✓ Detection completed successfully!")

    except Exception as e:
        print(f"✗ Detection failed: {e}")
        sys.exit(1)
