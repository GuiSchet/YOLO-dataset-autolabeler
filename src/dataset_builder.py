"""
YOLO Dataset Builder for fabric defect detection.

This module handles the creation of YOLO-format datasets from Qwen-VL detection results.
"""

import json
import shutil
import random
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime
from collections import defaultdict

import yaml

from config import (
    OUTPUT_DIR,
    PROJECT_ROOT,
    DEFECT_CLASSES,
    CLASS_ID_TO_NAME,
    NUM_CLASSES,
    TRAIN_VAL_SPLIT,
    QWEN_MODEL,
    CONFIDENCE_THRESHOLD
)
from coordinate_utils import CoordinateConverter

# Setup logging
logger = logging.getLogger(__name__)


class DatasetBuilder:
    """
    Builder for YOLO detection datasets.

    Creates the proper directory structure, handles train/val splitting,
    generates annotation files, and maintains processing logs.
    """

    def __init__(
        self,
        output_dir: Optional[Path] = None,
        class_mapping: Optional[Dict[str, int]] = None,
        train_split: float = TRAIN_VAL_SPLIT
    ):
        """
        Initialize dataset builder.

        Args:
            output_dir: Path to dataset output directory (defaults to config)
            class_mapping: Dictionary mapping class names to IDs (defaults to config)
            train_split: Fraction for training set (0.8 = 80% train, 20% val)
        """
        self.output_dir = Path(output_dir) if output_dir else OUTPUT_DIR
        self.class_mapping = class_mapping or DEFECT_CLASSES
        self.train_split = train_split

        # Reverse mapping
        self.id_to_class = {v: k for k, v in self.class_mapping.items()}

        # Statistics tracking
        self.processed_images = []
        self.errors = []
        self.class_distribution = defaultdict(int)
        self.train_images = []
        self.val_images = []

        logger.info(f"DatasetBuilder initialized: {self.output_dir}")
        logger.info(f"Train/Val split: {train_split:.1%}")

    def setup_structure(self) -> None:
        """
        Create YOLO folder structure.

        Creates:
        - dataset_labeled/
          ├── images/
          │   ├── train/
          │   └── val/
          └── labels/
              ├── train/
              └── val/
        """
        directories = [
            self.output_dir / "images" / "train",
            self.output_dir / "images" / "val",
            self.output_dir / "labels" / "train",
            self.output_dir / "labels" / "val"
        ]

        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
            logger.debug(f"Created directory: {directory}")

        logger.info("✓ Dataset structure created")

    def add_image(
        self,
        image_path: str,
        annotations: List[Dict],
        split: Optional[str] = None
    ) -> None:
        """
        Add image and annotations to dataset.

        Args:
            image_path: Path to original image
            annotations: List of defect dictionaries with:
                - class: Class name (e.g., "mancha")
                - bbox: YOLO format bbox [x_center, y_center, width, height]
                - confidence: Detection confidence
            split: 'train' or 'val' (auto-assigned if None)

        Raises:
            FileNotFoundError: If image file doesn't exist
            ValueError: If annotations are invalid
        """
        image_file = Path(image_path)
        if not image_file.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        # Validate annotations
        if not annotations:
            logger.warning(f"No annotations for {image_file.name}, skipping")
            return

        # Determine split (train/val)
        if split is None:
            split = self._assign_split()

        # Prepare paths
        image_dest = self.output_dir / "images" / split / image_file.name
        label_dest = self.output_dir / "labels" / split / f"{image_file.stem}.txt"

        try:
            # Copy image
            shutil.copy2(image_file, image_dest)

            # Generate label file
            self._write_label_file(label_dest, annotations)

            # Track statistics
            self._update_statistics(image_path, annotations, split, image_dest, label_dest)

            logger.debug(f"Added {image_file.name} to {split} set ({len(annotations)} annotations)")

        except Exception as e:
            error_entry = {
                "image_path": str(image_path),
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            }
            self.errors.append(error_entry)
            logger.error(f"Failed to add image {image_file.name}: {e}")
            raise

    def _assign_split(self) -> str:
        """
        Randomly assign image to train or val split based on train_split ratio.

        Returns:
            'train' or 'val'
        """
        return 'train' if random.random() < self.train_split else 'val'

    def _write_label_file(self, label_path: Path, annotations: List[Dict]) -> None:
        """
        Write YOLO format label file.

        Format: class_id x_center y_center width height

        Args:
            label_path: Path to label file
            annotations: List of annotations
        """
        with open(label_path, 'w') as f:
            for ann in annotations:
                class_name = ann['class']
                bbox = ann['bbox']  # Already in YOLO format

                # Get class ID
                if class_name not in self.class_mapping:
                    logger.warning(f"Unknown class '{class_name}', skipping annotation")
                    continue

                class_id = self.class_mapping[class_name]

                # Validate bbox
                if not CoordinateConverter.validate_bbox(bbox, 'yolo'):
                    logger.warning(f"Invalid bbox {bbox}, skipping annotation")
                    continue

                # Write annotation line
                line = f"{class_id} {bbox[0]:.6f} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f}\n"
                f.write(line)

    def _update_statistics(
        self,
        original_path: str,
        annotations: List[Dict],
        split: str,
        image_dest: Path,
        label_dest: Path
    ) -> None:
        """Update internal statistics tracking."""
        # Record processed image
        image_entry = {
            "original_path": str(original_path),
            "labeled_path": str(image_dest),
            "label_path": str(label_dest),
            "split": split,
            "defects_count": len(annotations),
            "defects": [
                {
                    "class": ann['class'],
                    "class_id": self.class_mapping.get(ann['class'], -1),
                    "bbox_yolo": ann['bbox'],
                    "confidence": ann.get('confidence', 0.0)
                }
                for ann in annotations
            ],
            "timestamp": datetime.now().isoformat()
        }
        self.processed_images.append(image_entry)

        # Update class distribution
        for ann in annotations:
            class_name = ann['class']
            if class_name in self.class_mapping:
                self.class_distribution[class_name] += 1

        # Track split assignments
        if split == 'train':
            self.train_images.append(str(image_dest))
        else:
            self.val_images.append(str(image_dest))

    def generate_yaml(self) -> Path:
        """
        Generate dataset.yaml configuration file.

        Returns:
            Path to created yaml file
        """
        yaml_path = self.output_dir / "dataset.yaml"

        # Prepare YAML content
        yaml_content = {
            'path': str(self.output_dir.absolute()),
            'train': 'images/train',
            'val': 'images/val',
            'nc': NUM_CLASSES,
            'names': self.id_to_class
        }

        # Write YAML file
        with open(yaml_path, 'w') as f:
            yaml.dump(yaml_content, f, default_flow_style=False, sort_keys=False)

        logger.info(f"✓ Created dataset.yaml: {yaml_path}")
        return yaml_path

    def save_log(self) -> Path:
        """
        Save detailed processing log to JSON file.

        Returns:
            Path to created log file
        """
        log_path = self.output_dir / "annotations_log.json"

        # Calculate statistics
        stats = self.get_statistics()

        # Prepare log content
        log_content = {
            "metadata": {
                "creation_date": datetime.now().isoformat(),
                "qwen_model": QWEN_MODEL,
                "confidence_threshold": CONFIDENCE_THRESHOLD,
                "train_split": self.train_split
            },
            "statistics": stats,
            "images": self.processed_images,
            "errors": self.errors
        }

        # Write JSON file
        with open(log_path, 'w', encoding='utf-8') as f:
            json.dump(log_content, f, indent=2, ensure_ascii=False)

        logger.info(f"✓ Created annotations log: {log_path}")
        return log_path

    def get_statistics(self) -> Dict[str, Any]:
        """
        Calculate and return dataset statistics.

        Returns:
            Dictionary with comprehensive dataset statistics
        """
        total_images = len(self.processed_images)
        total_annotations = sum(img['defects_count'] for img in self.processed_images)

        # Calculate average metrics
        avg_defects = total_annotations / total_images if total_images > 0 else 0

        confidences = [
            defect['confidence']
            for img in self.processed_images
            for defect in img['defects']
            if 'confidence' in defect and defect['confidence'] > 0
        ]
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0

        stats = {
            "total_images_processed": total_images,
            "images_with_defects": total_images,
            "total_annotations": total_annotations,
            "train_images": len(self.train_images),
            "val_images": len(self.val_images),
            "train_val_ratio": len(self.train_images) / total_images if total_images > 0 else 0,
            "class_distribution": dict(self.class_distribution),
            "avg_defects_per_image": avg_defects,
            "avg_confidence": avg_confidence,
            "error_count": len(self.errors)
        }

        return stats

    def print_summary(self) -> None:
        """Print a summary of the dataset building process."""
        stats = self.get_statistics()

        print("=" * 60)
        print("Dataset Building Summary")
        print("=" * 60)
        print(f"Total images processed:    {stats['total_images_processed']}")
        print(f"Total annotations:         {stats['total_annotations']}")
        print(f"Train images:              {stats['train_images']}")
        print(f"Val images:                {stats['val_images']}")
        print(f"Train/Val ratio:           {stats['train_val_ratio']:.1%}")
        print()
        print("Class Distribution:")
        for class_name, count in sorted(stats['class_distribution'].items()):
            percentage = count / stats['total_annotations'] * 100 if stats['total_annotations'] > 0 else 0
            print(f"  {class_name:20s}: {count:4d} ({percentage:5.1f}%)")
        print()
        print(f"Avg defects per image:     {stats['avg_defects_per_image']:.2f}")
        print(f"Avg confidence:            {stats['avg_confidence']:.2f}")
        print(f"Errors encountered:        {stats['error_count']}")
        print("=" * 60)


def create_dataset_from_detections(
    images_and_detections: List[tuple],
    output_dir: Optional[Path] = None,
    train_split: float = TRAIN_VAL_SPLIT
) -> DatasetBuilder:
    """
    Convenience function to create a complete dataset from detection results.

    Args:
        images_and_detections: List of (image_path, detections) tuples
        output_dir: Output directory path
        train_split: Train/val split ratio

    Returns:
        DatasetBuilder instance with completed dataset
    """
    builder = DatasetBuilder(output_dir=output_dir, train_split=train_split)
    builder.setup_structure()

    for image_path, detections in images_and_detections:
        try:
            builder.add_image(image_path, detections)
        except Exception as e:
            logger.error(f"Failed to add {image_path}: {e}")

    builder.generate_yaml()
    builder.save_log()

    return builder


if __name__ == "__main__":
    # Test the dataset builder
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )

    print("Testing DatasetBuilder...")
    print("=" * 60)

    # Create builder
    builder = DatasetBuilder()
    builder.setup_structure()

    # Test with dummy data
    dummy_annotations = [
        {
            "class": "mancha",
            "bbox": [0.5, 0.5, 0.3, 0.3],
            "confidence": 0.95
        },
        {
            "class": "hilo_cortado",
            "bbox": [0.7, 0.3, 0.2, 0.2],
            "confidence": 0.87
        }
    ]

    print("Test annotations created")
    print(f"Classes: {builder.class_mapping}")
    print()

    # Generate YAML and log
    yaml_path = builder.generate_yaml()
    print(f"Created: {yaml_path}")

    print()
    builder.print_summary()

    print("=" * 60)
    print("✓ DatasetBuilder test completed!")
