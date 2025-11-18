"""
Interactive dataset reviewer for YOLO datasets.

This tool allows interactive visualization and quality control of the generated dataset.
Features:
- Navigate through images with keyboard
- Filter by class
- Export annotated images
- Generate HTML reports
- Display statistics
"""

import sys
import cv2
import json
import logging
import argparse
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from datetime import datetime

from config import OUTPUT_DIR, REVIEW_DIR, CLASS_ID_TO_NAME
from visualizer import AnnotationVisualizer


class DatasetReviewer:
    """
    Interactive reviewer for YOLO datasets.

    Provides OpenCV-based GUI for navigating and inspecting dataset annotations.
    """

    def __init__(self, dataset_path: Path):
        """
        Initialize dataset reviewer.

        Args:
            dataset_path: Path to YOLO dataset directory
        """
        self.dataset_path = Path(dataset_path)
        self.visualizer = AnnotationVisualizer()

        # Load dataset
        self.images = {}  # {split: [image_paths]}
        self.labels = {}  # {split: [label_paths]}
        self.class_names = CLASS_ID_TO_NAME

        self._load_dataset()

        # Navigation state
        self.current_split = 'train'
        self.current_index = 0
        self.brightness = 1.0
        self.class_filter = None  # None = show all

        logger = logging.getLogger(__name__)
        logger.info(f"Loaded dataset with {self.get_total_images()} images")

    def _load_dataset(self) -> None:
        """Load dataset structure."""
        for split in ['train', 'val']:
            img_dir = self.dataset_path / "images" / split
            lbl_dir = self.dataset_path / "labels" / split

            if not img_dir.exists():
                self.images[split] = []
                self.labels[split] = []
                continue

            # Get all images
            images = sorted(img_dir.glob("*.*"))
            images = [p for p in images if p.suffix.lower() in ['.jpg', '.jpeg', '.png']]

            # Match labels
            labels = []
            for img in images:
                lbl = lbl_dir / f"{img.stem}.txt"
                labels.append(lbl if lbl.exists() else None)

            self.images[split] = images
            self.labels[split] = labels

    def get_total_images(self) -> int:
        """Get total number of images in dataset."""
        return sum(len(imgs) for imgs in self.images.values())

    def load_annotations(self, label_path: Optional[Path]) -> List[Dict]:
        """
        Load annotations from YOLO label file.

        Args:
            label_path: Path to label file

        Returns:
            List of annotation dictionaries
        """
        if label_path is None or not label_path.exists():
            return []

        annotations = []
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue

                try:
                    class_id = int(parts[0])
                    x_center = float(parts[1])
                    y_center = float(parts[2])
                    width = float(parts[3])
                    height = float(parts[4])

                    annotations.append({
                        'class_id': class_id,
                        'bbox_yolo': [x_center, y_center, width, height],
                        'confidence': None  # Not stored in YOLO format
                    })
                except (ValueError, IndexError):
                    continue

        return annotations

    def get_current_image_and_annotations(self) -> Tuple[Path, List[Dict]]:
        """
        Get current image and its annotations.

        Returns:
            Tuple of (image_path, annotations)
        """
        images = self.images[self.current_split]
        labels = self.labels[self.current_split]

        if not images:
            return None, []

        # Ensure valid index
        self.current_index = max(0, min(self.current_index, len(images) - 1))

        image_path = images[self.current_index]
        label_path = labels[self.current_index]

        annotations = self.load_annotations(label_path)

        # Apply class filter
        if self.class_filter is not None:
            annotations = [a for a in annotations if a['class_id'] == self.class_filter]

        return image_path, annotations

    def run_interactive(self) -> None:
        """
        Start interactive OpenCV viewer.

        Keyboard controls:
        - RIGHT/D: Next image
        - LEFT/A: Previous image
        - UP/W: Increase brightness
        - DOWN: Decrease brightness
        - 0-9: Filter by class
        - ENTER: Show all classes (remove filter)
        - S: Save current image
        - T/V: Switch to train/val split
        - R: Reset brightness
        - ESC/Q: Quit
        """
        print("=" * 70)
        print("  DATASET REVIEWER - Interactive Mode")
        print("=" * 70)
        print()
        print("Keyboard Controls:")
        print("  →/D       : Next image")
        print("  ←/A       : Previous image")
        print("  ↑/W       : Increase brightness")
        print("  ↓         : Decrease brightness")
        print("  0-9       : Filter by class ID")
        print("  ENTER     : Show all classes (remove filter)")
        print("  S         : Save current annotated image")
        print("  T         : Switch to Train split")
        print("  V         : Switch to Val split")
        print("  R         : Reset brightness to 1.0")
        print("  ESC/Q     : Quit")
        print()
        print("=" * 70)

        window_name = "Dataset Reviewer"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

        while True:
            # Get current image and annotations
            image_path, annotations = self.get_current_image_and_annotations()

            if image_path is None:
                print(f"No images in {self.current_split} split!")
                break

            # Load and annotate image
            image = cv2.imread(str(image_path))
            if image is None:
                print(f"Failed to load image: {image_path}")
                self.current_index += 1
                continue

            # Apply brightness
            if self.brightness != 1.0:
                image = cv2.convertScaleAbs(image, alpha=self.brightness, beta=0)

            # Draw annotations
            annotated = self.visualizer.draw_boxes(image, annotations)

            # Add info overlay
            info_text = [
                f"Split: {self.current_split.upper()}",
                f"Image: {self.current_index + 1}/{len(self.images[self.current_split])}",
                f"File: {image_path.name}",
                f"Annotations: {len(annotations)}",
                f"Filter: {self.class_names.get(self.class_filter, 'All') if self.class_filter is not None else 'All'}",
                f"Brightness: {self.brightness:.1f}x"
            ]

            y_offset = 30
            for text in info_text:
                cv2.putText(
                    annotated,
                    text,
                    (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA
                )
                cv2.putText(
                    annotated,
                    text,
                    (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 0),
                    1,
                    cv2.LINE_AA
                )
                y_offset += 25

            # Display
            cv2.imshow(window_name, annotated)

            # Handle keyboard input
            # Get full key code for special keys (arrows), masked for normal keys
            key_full = cv2.waitKey(0)
            key = key_full & 0xFF

            # Debug: uncomment to see key codes
            # print(f"Key pressed: full={key_full}, masked={key}")

            # Handle ESC and Q (exit)
            if key == 27 or key == ord('q') or key == ord('Q'):  # ESC or Q
                break

            # Arrow keys (Windows compatible)
            # In Windows, arrow keys have specific codes when not masked
            elif key_full == 2555904 or key == ord('d') or key == ord('D'):  # RIGHT or D
                self.current_index += 1
            elif key_full == 2424832 or key == ord('a'):  # LEFT or A
                self.current_index -= 1
            elif key_full == 2490368 or key == ord('w') or key == ord('W'):  # UP or W
                self.brightness += 0.1
            elif key_full == 2621440:  # DOWN (only arrow, not S to avoid conflict with Save)
                self.brightness = max(0.1, self.brightness - 0.1)

            # Other controls
            elif key == ord('s') or key == ord('S'):  # Save
                self.save_current_image(annotated, image_path)
                print(f"Saved annotated image")
            elif key == ord('t') or key == ord('T'):  # Switch to train
                self.current_split = 'train'
                self.current_index = 0
                print(f"Switched to TRAIN split")
            elif key == ord('v') or key == ord('V'):  # Switch to val
                self.current_split = 'val'
                self.current_index = 0
                print(f"Switched to VAL split")
            elif key == ord('r') or key == ord('R'):  # Reset brightness
                self.brightness = 1.0
                print(f"Brightness reset to 1.0")
            elif key == 13:  # ENTER - show all classes
                self.class_filter = None
                print("Filter removed - showing all classes")

            # Class filtering (0-9)
            elif ord('0') <= key <= ord('9'):  # Filter by class
                class_id = key - ord('0')
                if class_id < len(self.class_names):
                    self.class_filter = class_id
                    class_name = self.class_names.get(class_id, f'class_{class_id}')
                    print(f"Filtering by class {class_id}: {class_name}")

            # Wrap around indices
            images_count = len(self.images[self.current_split])
            if images_count > 0:
                self.current_index = self.current_index % images_count

        cv2.destroyAllWindows()
        print("\nReviewer closed.")

    def save_current_image(self, annotated: object, image_path: Path) -> None:
        """Save currently displayed annotated image."""
        output_dir = REVIEW_DIR / "annotated_images"
        output_dir.mkdir(parents=True, exist_ok=True)

        output_path = output_dir / f"{image_path.stem}_annotated.jpg"
        cv2.imwrite(str(output_path), annotated)
        print(f"Saved: {output_path}")

    def export_all_annotated(self, output_dir: Optional[Path] = None) -> int:
        """
        Export all images with annotations.

        Args:
            output_dir: Output directory (defaults to review directory)

        Returns:
            Number of images exported
        """
        if output_dir is None:
            output_dir = REVIEW_DIR / "annotated_images"

        output_dir.mkdir(parents=True, exist_ok=True)

        count = 0
        for split in ['train', 'val']:
            for img_path, lbl_path in zip(self.images[split], self.labels[split]):
                try:
                    annotations = self.load_annotations(lbl_path)
                    if not annotations:
                        continue

                    # Load and annotate
                    image = cv2.imread(str(img_path))
                    if image is None:
                        continue

                    annotated = self.visualizer.draw_boxes(image, annotations)

                    # Save
                    output_path = output_dir / f"{img_path.stem}_annotated.jpg"
                    cv2.imwrite(str(output_path), annotated)
                    count += 1

                except Exception as e:
                    print(f"Error processing {img_path.name}: {e}")

        print(f"Exported {count} annotated images to {output_dir}")
        return count

    def get_statistics(self) -> Dict:
        """Calculate dataset statistics."""
        stats = {
            'total_images': self.get_total_images(),
            'train_images': len(self.images['train']),
            'val_images': len(self.images['val']),
            'class_distribution': {},
            'total_annotations': 0
        }

        # Count annotations per class
        for split in ['train', 'val']:
            for lbl_path in self.labels[split]:
                annotations = self.load_annotations(lbl_path)
                stats['total_annotations'] += len(annotations)

                for ann in annotations:
                    class_id = ann['class_id']
                    class_name = self.class_names.get(class_id, f'class_{class_id}')
                    stats['class_distribution'][class_name] = stats['class_distribution'].get(class_name, 0) + 1

        return stats

    def print_statistics(self) -> None:
        """Print dataset statistics."""
        stats = self.get_statistics()

        print("=" * 70)
        print("  DATASET STATISTICS")
        print("=" * 70)
        print(f"Total images:        {stats['total_images']}")
        print(f"  Train:             {stats['train_images']}")
        print(f"  Val:               {stats['val_images']}")
        print(f"Total annotations:   {stats['total_annotations']}")
        print()
        print("Class Distribution:")
        for class_name, count in sorted(stats['class_distribution'].items()):
            percentage = count / stats['total_annotations'] * 100 if stats['total_annotations'] > 0 else 0
            print(f"  {class_name:20s}: {count:4d} ({percentage:5.1f}%)")
        print("=" * 70)


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description="Interactive YOLO Dataset Reviewer"
    )
    parser.add_argument(
        '--dataset', '-d',
        type=str,
        default=str(OUTPUT_DIR),
        help=f"Path to dataset directory (default: {OUTPUT_DIR})"
    )
    parser.add_argument(
        '--export-only',
        action='store_true',
        help="Export annotated images without interactive viewer"
    )
    parser.add_argument(
        '--stats-only',
        action='store_true',
        help="Show statistics only"
    )
    parser.add_argument(
        '--output', '-o',
        type=str,
        default=str(REVIEW_DIR),
        help=f"Output directory for exports (default: {REVIEW_DIR})"
    )

    args = parser.parse_args()

    # Initialize reviewer
    try:
        reviewer = DatasetReviewer(Path(args.dataset))
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return 1

    # Execute requested mode
    if args.stats_only:
        reviewer.print_statistics()
    elif args.export_only:
        print("Exporting annotated images...")
        count = reviewer.export_all_annotated(Path(args.output) / "annotated_images")
        print(f"✓ Exported {count} images")
    else:
        # Interactive mode
        try:
            reviewer.run_interactive()
        except KeyboardInterrupt:
            print("\nInterrupted by user")

    return 0


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    sys.exit(main())
