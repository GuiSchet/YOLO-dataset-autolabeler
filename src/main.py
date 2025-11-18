"""
Main pipeline for Qwen-VL Dataset Labeler.

This script orchestrates the entire process:
1. Load images from input directory
2. Detect defects using Qwen-VL API
3. Convert coordinates to YOLO format
4. Build YOLO dataset structure
5. Generate reports and statistics
"""

import sys
import time
import logging
import argparse
from pathlib import Path
from typing import List, Optional
from datetime import datetime

from tqdm import tqdm

# Import our modules
import config
from config import (
    INPUT_DIR,
    OUTPUT_DIR,
    LOG_DIR,
    CONFIDENCE_THRESHOLD,
    RATE_LIMIT_DELAY,
    SUPPORTED_IMAGE_EXTENSIONS,
    MIN_BOX_SIZE,
    MAX_BOX_SIZE
)
from qwen_detector import QwenDetector
from dataset_builder import DatasetBuilder
from coordinate_utils import CoordinateConverter


def setup_logging(verbose: bool = False) -> None:
    """
    Setup logging configuration.

    Args:
        verbose: If True, set log level to DEBUG
    """
    # Create logs directory
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    # Generate log filename with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = LOG_DIR / f"labeling_{timestamp}.log"

    # Configure logging
    log_level = logging.DEBUG if verbose else logging.INFO

    logging.basicConfig(
        level=log_level,
        format=config.LOG_FORMAT,
        datefmt=config.LOG_DATE_FORMAT,
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )

    logger = logging.getLogger(__name__)
    logger.info(f"Logging initialized: {log_file}")


def scan_input_directory(input_dir: Path) -> List[Path]:
    """
    Scan input directory for supported image files.

    Args:
        input_dir: Path to input directory

    Returns:
        List of image file paths
    """
    logger = logging.getLogger(__name__)

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    # Find all image files
    image_files = []
    for ext in SUPPORTED_IMAGE_EXTENSIONS:
        image_files.extend(input_dir.glob(f"*{ext}"))
        image_files.extend(input_dir.glob(f"*{ext.upper()}"))

    # Sort for consistent processing order
    image_files = sorted(set(image_files))

    logger.info(f"Found {len(image_files)} images in {input_dir}")

    if len(image_files) == 0:
        logger.warning(f"No images found with extensions: {SUPPORTED_IMAGE_EXTENSIONS}")

    return image_files


def process_images(
    image_files: List[Path],
    detector: QwenDetector,
    builder: DatasetBuilder,
    confidence_threshold: float,
    rate_limit_delay: float,
    dry_run: bool = False
) -> tuple:
    """
    Process all images through detection and dataset building pipeline.

    Args:
        image_files: List of image paths to process
        detector: QwenDetector instance
        builder: DatasetBuilder instance
        confidence_threshold: Minimum confidence to keep detections
        rate_limit_delay: Delay between API calls (seconds)
        dry_run: If True, don't actually add images to dataset

    Returns:
        Tuple of (successful_count, skipped_count, error_count)
    """
    logger = logging.getLogger(__name__)

    successful = 0
    skipped = 0
    errors = 0

    # Process each image with progress bar
    for image_path in tqdm(image_files, desc="Processing images", unit="img"):
        try:
            # Detect defects
            logger.debug(f"Processing: {image_path.name}")
            result = detector.detect_defects(str(image_path))

            # Filter by confidence threshold
            defects = [
                d for d in result["defects"]
                if d["confidence"] >= confidence_threshold
            ]

            if len(defects) == 0:
                logger.debug(f"No defects above threshold in {image_path.name}")
                skipped += 1
                continue

            # Convert coordinates from Qwen format to YOLO format
            annotations = []
            for defect in defects:
                try:
                    # Convert bbox from Qwen [0,1000] to YOLO [0,1]
                    bbox_yolo = CoordinateConverter.qwen_to_yolo(defect["bbox"])

                    # Filter by box size
                    area = CoordinateConverter.calculate_box_area(bbox_yolo)
                    if area < MIN_BOX_SIZE or area > MAX_BOX_SIZE:
                        logger.debug(f"Skipping box with area {area:.4f} (out of range)")
                        continue

                    # Create annotation entry
                    annotations.append({
                        "class": defect["class"],
                        "bbox": bbox_yolo,
                        "confidence": defect["confidence"]
                    })

                except Exception as e:
                    logger.warning(f"Failed to convert defect bbox {defect['bbox']}: {e}")
                    continue

            # Check if we have any valid annotations after filtering
            if len(annotations) == 0:
                logger.debug(f"No valid annotations after filtering for {image_path.name}")
                skipped += 1
                continue

            # Add to dataset (unless dry run)
            if not dry_run:
                builder.add_image(str(image_path), annotations)

            successful += 1
            logger.info(f"✓ Processed {image_path.name}: {len(annotations)} defects")

            # Rate limiting
            time.sleep(rate_limit_delay)

        except KeyboardInterrupt:
            logger.warning("Processing interrupted by user")
            break

        except Exception as e:
            logger.error(f"Error processing {image_path.name}: {e}", exc_info=True)
            errors += 1
            continue

    return successful, skipped, errors


def main():
    """Main execution function."""
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description="Qwen-VL Dataset Labeler - Automatic fabric defect detection and dataset generation"
    )
    parser.add_argument(
        '--input', '-i',
        type=str,
        default=str(INPUT_DIR),
        help=f"Input directory with images (default: {INPUT_DIR})"
    )
    parser.add_argument(
        '--output', '-o',
        type=str,
        default=str(OUTPUT_DIR),
        help=f"Output directory for dataset (default: {OUTPUT_DIR})"
    )
    parser.add_argument(
        '--confidence', '-c',
        type=float,
        default=CONFIDENCE_THRESHOLD,
        help=f"Minimum confidence threshold (default: {CONFIDENCE_THRESHOLD})"
    )
    parser.add_argument(
        '--delay', '-d',
        type=float,
        default=RATE_LIMIT_DELAY,
        help=f"Delay between API calls in seconds (default: {RATE_LIMIT_DELAY})"
    )
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help="Enable verbose logging (DEBUG level)"
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help="Run detection without creating dataset (for testing)"
    )
    parser.add_argument(
        '--limit',
        type=int,
        default=None,
        help="Limit number of images to process (for testing)"
    )

    args = parser.parse_args()

    # Setup logging
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)

    # Print banner
    print("=" * 70)
    print("  QWEN-VL DATASET LABELER")
    print("  Automatic Fabric Defect Detection")
    print("=" * 70)
    print()

    # Validate configuration
    logger.info("Validating configuration...")
    if not config.validate_config():
        logger.error("Configuration validation failed!")
        logger.error("Please check your .env file and config files.")
        return 1

    # Print configuration summary
    config.print_config_summary()
    print()

    # Setup directories
    config.setup_directories()

    # Initialize components
    try:
        logger.info("Initializing Qwen-VL detector...")
        detector = QwenDetector()

        logger.info("Initializing dataset builder...")
        builder = DatasetBuilder(output_dir=Path(args.output))
        builder.setup_structure()

    except Exception as e:
        logger.error(f"Failed to initialize components: {e}")
        return 1

    # Scan input directory
    try:
        input_path = Path(args.input)
        image_files = scan_input_directory(input_path)

        if len(image_files) == 0:
            logger.error("No images found to process!")
            return 1

        # Apply limit if specified
        if args.limit:
            image_files = image_files[:args.limit]
            logger.info(f"Limited to first {args.limit} images")

    except Exception as e:
        logger.error(f"Failed to scan input directory: {e}")
        return 1

    # Process images
    print()
    print(f"Processing {len(image_files)} images...")
    print(f"Confidence threshold: {args.confidence}")
    print(f"Rate limit delay: {args.delay}s")
    if args.dry_run:
        print("DRY RUN MODE - No dataset will be created")
    print()

    start_time = time.time()

    try:
        successful, skipped, errors = process_images(
            image_files,
            detector,
            builder,
            args.confidence,
            args.delay,
            args.dry_run
        )

    except Exception as e:
        logger.error(f"Fatal error during processing: {e}", exc_info=True)
        return 1

    processing_time = time.time() - start_time

    # Finalize dataset (unless dry run)
    if not args.dry_run and successful > 0:
        logger.info("Generating dataset.yaml...")
        builder.generate_yaml()

        logger.info("Saving annotations log...")
        builder.save_log()

    # Print summary
    print()
    print("=" * 70)
    print("  PROCESSING SUMMARY")
    print("=" * 70)
    print(f"Total images scanned:       {len(image_files)}")
    print(f"Successfully processed:     {successful}")
    print(f"Skipped (no defects):       {skipped}")
    print(f"Errors:                     {errors}")
    print(f"Processing time:            {processing_time:.1f}s")
    print(f"Avg time per image:         {processing_time/len(image_files):.2f}s")
    print()

    if not args.dry_run and successful > 0:
        builder.print_summary()

        print()
        print("Dataset created successfully!")
        print(f"Output directory: {args.output}")
        print()
        print("Next steps:")
        print(f"  1. Review dataset:  python src/review_dataset.py")
        print(f"  2. Train YOLO:      yolo detect train data={args.output}/dataset.yaml model=yolo11n.pt epochs=100")
    elif args.dry_run:
        print("DRY RUN completed - no dataset was created")
    else:
        print("No dataset created (no images with defects found)")

    print("=" * 70)

    return 0


if __name__ == "__main__":
    sys.exit(main())
