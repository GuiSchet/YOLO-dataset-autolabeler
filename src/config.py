"""
Centralized configuration for Qwen-VL Dataset Labeler.

This module provides configuration constants, class mappings, and utility functions
for loading environment variables and configuration files.
"""

import os
import yaml
from pathlib import Path
from typing import Dict, Any
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ========================================
# PROJECT PATHS
# ========================================
PROJECT_ROOT = Path(__file__).parent.parent.absolute()
INPUT_DIR = PROJECT_ROOT / "images_raw"
OUTPUT_DIR = PROJECT_ROOT / "dataset_labeled"
REVIEW_DIR = PROJECT_ROOT / "dataset_review"
LOG_DIR = PROJECT_ROOT / "logs"
CONFIG_DIR = PROJECT_ROOT / "config"

# ========================================
# API CONFIGURATION
# ========================================
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "")
DASHSCOPE_REGION = os.getenv("DASHSCOPE_REGION", "singapore")
QWEN_MODEL = os.getenv("QWEN_MODEL", "qwen3-vl-plus")

# API endpoints based on region
API_ENDPOINTS = {
    "singapore": "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
    "beijing": "https://dashscope.aliyuncs.com/compatible-mode/v1"
}

# Get the appropriate base URL for the selected region
BASE_URL = API_ENDPOINTS.get(DASHSCOPE_REGION, API_ENDPOINTS["singapore"])

# API request settings
MAX_RETRIES = 3
RATE_LIMIT_DELAY = 1.0  # seconds between API calls
REQUEST_TIMEOUT = 30.0  # seconds
EXPONENTIAL_BACKOFF_BASE = 2  # base for exponential backoff (1s, 2s, 4s, 8s)

# ========================================
# DATASET CONFIGURATION
# ========================================
CONFIDENCE_THRESHOLD = 0.5  # Minimum confidence to include detection (lowered for better recall)
TRAIN_VAL_SPLIT = 0.8  # 80% train, 20% validation
MIN_BOX_SIZE = 0.001  # Minimum normalized box area (filters tiny boxes)
MAX_BOX_SIZE = 0.9  # Maximum normalized box area (filters full-image boxes)

# Image processing
SUPPORTED_IMAGE_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.bmp']

# ========================================
# DEFECT CLASS MAPPING
# ========================================
DEFECT_CLASSES = {
    "mancha": 0,
    "hilo_cortado": 1,
    "imperfeccion": 2
}

# Reverse mapping (ID to name)
CLASS_ID_TO_NAME = {v: k for k, v in DEFECT_CLASSES.items()}

# Number of classes
NUM_CLASSES = len(DEFECT_CLASSES)

# ========================================
# LOGGING CONFIGURATION
# ========================================
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")  # DEBUG, INFO, WARNING, ERROR
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# ========================================
# QWEN-VL SPECIFIC SETTINGS
# ========================================
# Qwen-VL bbox coordinate range
QWEN_COORD_RANGE = 1000  # Coordinates are in range [0, 1000]

# YOLO coordinate range (normalized)
YOLO_COORD_RANGE = 1.0  # Coordinates are in range [0, 1]

# ========================================
# HELPER FUNCTIONS
# ========================================

def load_prompt_config() -> Dict[str, str]:
    """
    Load prompt templates from config/prompts.yaml.

    Returns:
        Dictionary with prompt templates
    """
    prompts_file = CONFIG_DIR / "prompts.yaml"
    if not prompts_file.exists():
        raise FileNotFoundError(f"Prompts configuration not found: {prompts_file}")

    with open(prompts_file, 'r', encoding='utf-8') as f:
        prompts = yaml.safe_load(f)

    return prompts


def load_visualization_config() -> Dict[str, Any]:
    """
    Load visualization settings from config/visualization.yaml.

    Returns:
        Dictionary with visualization configuration
    """
    viz_file = CONFIG_DIR / "visualization.yaml"
    if not viz_file.exists():
        raise FileNotFoundError(f"Visualization configuration not found: {viz_file}")

    with open(viz_file, 'r', encoding='utf-8') as f:
        viz_config = yaml.safe_load(f)

    return viz_config


def validate_config() -> bool:
    """
    Validate that all required configuration is present.

    Returns:
        True if configuration is valid, False otherwise
    """
    errors = []

    # Check API key
    if not DASHSCOPE_API_KEY or DASHSCOPE_API_KEY.startswith("sk-xxx"):
        errors.append("DASHSCOPE_API_KEY not configured in .env file")

    # Check region
    if DASHSCOPE_REGION not in API_ENDPOINTS:
        errors.append(f"Invalid DASHSCOPE_REGION: {DASHSCOPE_REGION}. Must be 'singapore' or 'beijing'")

    # Check directories exist
    if not INPUT_DIR.exists():
        errors.append(f"Input directory not found: {INPUT_DIR}")

    # Check config files exist
    if not (CONFIG_DIR / "prompts.yaml").exists():
        errors.append(f"Prompts configuration not found: {CONFIG_DIR / 'prompts.yaml'}")

    if not (CONFIG_DIR / "visualization.yaml").exists():
        errors.append(f"Visualization configuration not found: {CONFIG_DIR / 'visualization.yaml'}")

    if errors:
        print("Configuration validation errors:")
        for error in errors:
            print(f"  - {error}")
        return False

    return True


def setup_directories() -> None:
    """
    Create necessary directories if they don't exist.
    """
    directories = [
        OUTPUT_DIR / "images" / "train",
        OUTPUT_DIR / "images" / "val",
        OUTPUT_DIR / "labels" / "train",
        OUTPUT_DIR / "labels" / "val",
        REVIEW_DIR / "annotated_images",
        LOG_DIR
    ]

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


def get_dataset_yaml_path() -> Path:
    """
    Get the path to the dataset.yaml file.

    Returns:
        Path to dataset.yaml
    """
    return OUTPUT_DIR / "dataset.yaml"


def get_annotations_log_path() -> Path:
    """
    Get the path to the annotations_log.json file.

    Returns:
        Path to annotations_log.json
    """
    return OUTPUT_DIR / "annotations_log.json"


# ========================================
# CONFIGURATION SUMMARY
# ========================================

def print_config_summary() -> None:
    """
    Print a summary of the current configuration.
    """
    print("=" * 60)
    print("Qwen-VL Dataset Labeler - Configuration Summary")
    print("=" * 60)
    print(f"Project Root:     {PROJECT_ROOT}")
    print(f"Input Directory:  {INPUT_DIR}")
    print(f"Output Directory: {OUTPUT_DIR}")
    print(f"Review Directory: {REVIEW_DIR}")
    print(f"Log Directory:    {LOG_DIR}")
    print("-" * 60)
    print(f"Model:            {QWEN_MODEL}")
    print(f"Region:           {DASHSCOPE_REGION}")
    print(f"Base URL:         {BASE_URL}")
    print(f"API Key:          {'✓ Configured' if DASHSCOPE_API_KEY and not DASHSCOPE_API_KEY.startswith('sk-xxx') else '✗ Not configured'}")
    print("-" * 60)
    print(f"Confidence Threshold:  {CONFIDENCE_THRESHOLD}")
    print(f"Train/Val Split:       {TRAIN_VAL_SPLIT:.1%}")
    print(f"Number of Classes:     {NUM_CLASSES}")
    print(f"Classes:               {', '.join(DEFECT_CLASSES.keys())}")
    print("=" * 60)


if __name__ == "__main__":
    # Test configuration
    print_config_summary()
    print()

    if validate_config():
        print("✓ Configuration is valid!")
        setup_directories()
        print("✓ Directories created/verified!")
    else:
        print("✗ Configuration validation failed!")
