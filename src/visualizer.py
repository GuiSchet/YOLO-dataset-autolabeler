"""
Visualization utilities for annotated datasets.

This module provides functions to draw bounding boxes, labels, and create
visual representations of the dataset annotations.
"""

import cv2
import numpy as np
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional

from config import load_visualization_config, CLASS_ID_TO_NAME
from coordinate_utils import CoordinateConverter

# Setup logging
logger = logging.getLogger(__name__)


class AnnotationVisualizer:
    """
    Visualizer for drawing annotations on images.

    Handles bounding boxes, labels, confidence scores, and info panels.
    """

    def __init__(
        self,
        class_names: Optional[Dict[int, str]] = None,
        colors: Optional[Dict[str, Tuple[int, int, int]]] = None,
        config: Optional[Dict] = None
    ):
        """
        Initialize visualizer.

        Args:
            class_names: Mapping from class_id to class_name
            colors: Mapping from class_name to BGR color tuple
            config: Visualization configuration (loads from file if None)
        """
        self.class_names = class_names or CLASS_ID_TO_NAME

        # Load visualization config
        if config is None:
            try:
                config = load_visualization_config()
            except Exception as e:
                logger.warning(f"Could not load visualization config: {e}. Using defaults.")
                config = self._get_default_config()

        self.config = config

        # Extract color mapping
        if colors:
            self.colors = colors
        else:
            # Convert color names to BGR tuples
            color_config = config.get('colors', {})
            self.colors = {}
            for class_name, bgr_list in color_config.items():
                self.colors[class_name] = tuple(bgr_list)

        # Display settings
        display_config = config.get('display', {})
        self.box_thickness = display_config.get('box_thickness', 2)
        self.font = getattr(cv2, display_config.get('font', 'FONT_HERSHEY_SIMPLEX'))
        self.font_scale = display_config.get('font_scale', 0.6)
        self.font_thickness = display_config.get('font_thickness', 2)
        self.show_confidence = display_config.get('show_confidence', True)
        self.confidence_decimals = display_config.get('confidence_decimals', 2)
        self.text_color = tuple(display_config.get('text_color', [255, 255, 255]))
        self.panel_bg_color = tuple(display_config.get('panel_bg_color', [50, 50, 50]))

        logger.debug(f"Visualizer initialized with {len(self.colors)} color mappings")

    def draw_boxes(
        self,
        image: np.ndarray,
        annotations: List[Dict],
        image_width: Optional[int] = None,
        image_height: Optional[int] = None
    ) -> np.ndarray:
        """
        Draw bounding boxes and labels on image.

        Args:
            image: Image as numpy array (H, W, 3) BGR
            annotations: List of annotation dictionaries with:
                - class_id: Integer class ID
                - bbox_yolo: [x_center, y_center, width, height] normalized
                - confidence: Detection confidence (optional)
            image_width: Image width (uses image.shape if None)
            image_height: Image height (uses image.shape if None)

        Returns:
            Annotated image
        """
        # Get image dimensions
        if image_width is None or image_height is None:
            h, w = image.shape[:2]
            image_width = w
            image_height = h

        # Create copy to avoid modifying original
        annotated = image.copy()

        # Draw each annotation
        for ann in annotations:
            class_id = ann.get('class_id', 0)
            bbox_yolo = ann['bbox_yolo']
            confidence = ann.get('confidence', None)

            # Get class name and color
            class_name = self.class_names.get(class_id, f"class_{class_id}")
            color = self.colors.get(class_name, (255, 255, 255))

            # Convert YOLO bbox to pixel coordinates
            try:
                x_min, y_min, x_max, y_max = CoordinateConverter.yolo_to_corners(
                    bbox_yolo, image_width, image_height
                )
            except Exception as e:
                logger.warning(f"Failed to convert bbox {bbox_yolo}: {e}")
                continue

            # Draw bounding box
            cv2.rectangle(
                annotated,
                (x_min, y_min),
                (x_max, y_max),
                color,
                self.box_thickness
            )

            # Prepare label text
            if self.show_confidence and confidence is not None:
                label = f"{class_name} {confidence:.{self.confidence_decimals}f}"
            else:
                label = class_name

            # Draw label background
            (text_w, text_h), baseline = cv2.getTextSize(
                label,
                self.font,
                self.font_scale,
                self.font_thickness
            )

            # Position label above the box (or below if at top edge)
            label_y = y_min - 10 if y_min > 30 else y_max + text_h + 10

            # Draw label background rectangle
            cv2.rectangle(
                annotated,
                (x_min, label_y - text_h - baseline),
                (x_min + text_w, label_y + baseline),
                color,
                -1  # Filled rectangle
            )

            # Draw label text
            cv2.putText(
                annotated,
                label,
                (x_min, label_y - baseline),
                self.font,
                self.font_scale,
                self.text_color,
                self.font_thickness,
                cv2.LINE_AA
            )

        return annotated

    def create_info_panel(
        self,
        image: np.ndarray,
        info: Dict
    ) -> np.ndarray:
        """
        Add information panel at the top of the image.

        Args:
            image: Input image
            info: Dictionary with information to display

        Returns:
            Image with info panel
        """
        panel_height = self.config.get('display', {}).get('panel_height', 80)
        h, w = image.shape[:2]

        # Create panel
        panel = np.full((panel_height, w, 3), self.panel_bg_color, dtype=np.uint8)

        # Add text lines
        y_offset = 25
        line_height = 25

        for key, value in info.items():
            text = f"{key}: {value}"
            cv2.putText(
                panel,
                text,
                (10, y_offset),
                self.font,
                self.font_scale,
                self.text_color,
                self.font_thickness - 1,
                cv2.LINE_AA
            )
            y_offset += line_height

        # Combine panel and image
        result = np.vstack([panel, image])
        return result

    def create_legend(
        self,
        height: int,
        classes_present: List[int]
    ) -> np.ndarray:
        """
        Create color legend for classes.

        Args:
            height: Height of the image to match
            classes_present: List of class IDs present in the dataset

        Returns:
            Legend image
        """
        legend_width = 200
        legend = np.full((height, legend_width, 3), self.panel_bg_color, dtype=np.uint8)

        # Title
        cv2.putText(
            legend,
            "Classes:",
            (10, 25),
            self.font,
            self.font_scale,
            self.text_color,
            self.font_thickness,
            cv2.LINE_AA
        )

        # Draw each class
        y_offset = 50
        box_size = 20
        spacing = 35

        for class_id in sorted(classes_present):
            class_name = self.class_names.get(class_id, f"class_{class_id}")
            color = self.colors.get(class_name, (255, 255, 255))

            # Draw color box
            cv2.rectangle(
                legend,
                (10, y_offset),
                (10 + box_size, y_offset + box_size),
                color,
                -1
            )

            # Draw class name
            cv2.putText(
                legend,
                class_name,
                (40, y_offset + 15),
                self.font,
                0.5,
                self.text_color,
                1,
                cv2.LINE_AA
            )

            y_offset += spacing

        return legend

    def annotate_image_file(
        self,
        image_path: str,
        annotations: List[Dict],
        output_path: Optional[str] = None,
        add_info: bool = True
    ) -> np.ndarray:
        """
        Load an image, annotate it, and optionally save.

        Args:
            image_path: Path to input image
            annotations: List of annotations
            output_path: Path to save annotated image (None = don't save)
            add_info: Whether to add info panel

        Returns:
            Annotated image
        """
        # Load image
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Failed to load image: {image_path}")

        h, w = image.shape[:2]

        # Draw annotations
        annotated = self.draw_boxes(image, annotations, w, h)

        # Add info panel if requested
        if add_info:
            info = {
                "Image": Path(image_path).name,
                "Annotations": len(annotations),
                "Size": f"{w}x{h}"
            }
            annotated = self.create_info_panel(annotated, info)

        # Save if output path provided
        if output_path:
            cv2.imwrite(str(output_path), annotated)
            logger.info(f"Saved annotated image: {output_path}")

        return annotated

    def _get_default_config(self) -> Dict:
        """Get default visualization configuration."""
        return {
            'colors': {
                'mancha': [0, 0, 255],
                'hilo_cortado': [255, 0, 0],
                'imperfeccion': [0, 255, 0]
            },
            'display': {
                'box_thickness': 2,
                'font': 'FONT_HERSHEY_SIMPLEX',
                'font_scale': 0.6,
                'font_thickness': 2,
                'show_confidence': True,
                'confidence_decimals': 2,
                'text_color': [255, 255, 255],
                'panel_bg_color': [50, 50, 50],
                'panel_height': 80
            }
        }


def quick_visualize(
    image_path: str,
    annotations: List[Dict],
    output_path: Optional[str] = None,
    display: bool = True
) -> np.ndarray:
    """
    Quick visualization of an annotated image.

    Args:
        image_path: Path to image
        annotations: List of annotations
        output_path: Optional output path
        display: Whether to display the image

    Returns:
        Annotated image
    """
    visualizer = AnnotationVisualizer()
    annotated = visualizer.annotate_image_file(image_path, annotations, output_path)

    if display:
        cv2.imshow("Annotated Image", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return annotated


if __name__ == "__main__":
    # Test the visualizer
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )

    if len(sys.argv) < 2:
        print("Usage: python visualizer.py <image_path>")
        sys.exit(1)

    image_path = sys.argv[1]

    # Create dummy annotations for testing
    dummy_annotations = [
        {
            "class_id": 0,  # mancha
            "bbox_yolo": [0.5, 0.5, 0.3, 0.3],
            "confidence": 0.95
        },
        {
            "class_id": 1,  # hilo_cortado
            "bbox_yolo": [0.7, 0.3, 0.2, 0.2],
            "confidence": 0.87
        }
    ]

    print("Testing Visualizer...")
    print("=" * 60)

    try:
        annotated = quick_visualize(
            image_path,
            dummy_annotations,
            output_path="test_annotated.jpg",
            display=False
        )

        print(f"✓ Created annotated image: test_annotated.jpg")
        print(f"  Shape: {annotated.shape}")
        print(f"  Annotations: {len(dummy_annotations)}")

    except Exception as e:
        print(f"✗ Visualization failed: {e}")
        sys.exit(1)
