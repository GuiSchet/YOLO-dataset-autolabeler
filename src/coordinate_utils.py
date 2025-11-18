"""
Coordinate conversion utilities for Qwen-VL to YOLO format.

This module handles the conversion between:
- Qwen-VL format: [x_min, y_min, x_max, y_max] in range [0, 1000]
- YOLO format: class x_center y_center width height (normalized [0, 1])
"""

from typing import List, Tuple, Optional
import numpy as np


class CoordinateConverter:
    """Handles coordinate conversions between Qwen-VL and YOLO formats."""

    # Qwen-VL uses range [0, 1000] for normalized coordinates
    QWEN_RANGE = 1000.0

    # YOLO uses range [0, 1] for normalized coordinates
    YOLO_RANGE = 1.0

    @staticmethod
    def qwen_to_yolo(
        bbox: List[float],
        image_width: Optional[int] = None,
        image_height: Optional[int] = None
    ) -> List[float]:
        """
        Convert Qwen-VL bbox to YOLO format.

        Args:
            bbox: [x_min, y_min, x_max, y_max] in range [0, 1000]
            image_width: Optional, for validation (not used in conversion since both are normalized)
            image_height: Optional, for validation (not used in conversion since both are normalized)

        Returns:
            [x_center, y_center, width, height] normalized [0, 1]

        Raises:
            ValueError: If bbox format is invalid or coordinates are out of range

        Example:
            >>> bbox_qwen = [420, 280, 700, 560]  # Qwen-VL format
            >>> bbox_yolo = CoordinateConverter.qwen_to_yolo(bbox_qwen)
            >>> # Result: [0.560, 0.420, 0.280, 0.280] (x_center, y_center, width, height)
        """
        # Validate input
        if len(bbox) != 4:
            raise ValueError(f"Bbox must have 4 values, got {len(bbox)}: {bbox}")

        x_min, y_min, x_max, y_max = bbox

        # Validate coordinate range
        if not all(0 <= coord <= CoordinateConverter.QWEN_RANGE for coord in bbox):
            raise ValueError(f"Bbox coordinates must be in range [0, {CoordinateConverter.QWEN_RANGE}], got: {bbox}")

        # Validate that min < max
        if x_min >= x_max:
            raise ValueError(f"x_min ({x_min}) must be less than x_max ({x_max})")
        if y_min >= y_max:
            raise ValueError(f"y_min ({y_min}) must be less than y_max ({y_max})")

        # Convert to YOLO format
        # 1. Calculate center coordinates
        x_center = (x_min + x_max) / 2.0
        y_center = (y_min + y_max) / 2.0

        # 2. Calculate width and height
        width = x_max - x_min
        height = y_max - y_min

        # 3. Normalize from [0, 1000] to [0, 1]
        x_center_norm = x_center / CoordinateConverter.QWEN_RANGE
        y_center_norm = y_center / CoordinateConverter.QWEN_RANGE
        width_norm = width / CoordinateConverter.QWEN_RANGE
        height_norm = height / CoordinateConverter.QWEN_RANGE

        return [x_center_norm, y_center_norm, width_norm, height_norm]

    @staticmethod
    def yolo_to_corners(
        bbox_yolo: List[float],
        image_width: int,
        image_height: int
    ) -> Tuple[int, int, int, int]:
        """
        Convert YOLO format to corner coordinates in pixels.

        Args:
            bbox_yolo: [x_center, y_center, width, height] normalized [0, 1]
            image_width: Image width in pixels
            image_height: Image height in pixels

        Returns:
            (x_min, y_min, x_max, y_max) in pixels

        Example:
            >>> bbox_yolo = [0.5, 0.5, 0.3, 0.4]
            >>> corners = CoordinateConverter.yolo_to_corners(bbox_yolo, 640, 480)
            >>> # Result: (232, 144, 408, 336)
        """
        if len(bbox_yolo) != 4:
            raise ValueError(f"YOLO bbox must have 4 values, got {len(bbox_yolo)}: {bbox_yolo}")

        x_center, y_center, width, height = bbox_yolo

        # Validate normalized range
        if not all(0 <= coord <= 1.0 for coord in bbox_yolo):
            raise ValueError(f"YOLO bbox coordinates must be in range [0, 1], got: {bbox_yolo}")

        # Convert to pixel coordinates
        x_center_px = x_center * image_width
        y_center_px = y_center * image_height
        width_px = width * image_width
        height_px = height * image_height

        # Calculate corners
        x_min = int(x_center_px - width_px / 2)
        y_min = int(y_center_px - height_px / 2)
        x_max = int(x_center_px + width_px / 2)
        y_max = int(y_center_px + height_px / 2)

        # Clip to image boundaries
        x_min = max(0, min(x_min, image_width - 1))
        y_min = max(0, min(y_min, image_height - 1))
        x_max = max(0, min(x_max, image_width - 1))
        y_max = max(0, min(y_max, image_height - 1))

        return x_min, y_min, x_max, y_max

    @staticmethod
    def validate_bbox(bbox: List[float], format_type: str = "yolo") -> bool:
        """
        Validate bounding box is within valid ranges.

        Args:
            bbox: Bounding box coordinates
            format_type: Either "yolo" or "qwen"

        Returns:
            True if valid, False otherwise
        """
        if len(bbox) != 4:
            return False

        if format_type.lower() == "yolo":
            # YOLO format: all values should be in [0, 1]
            return all(0 <= coord <= 1.0 for coord in bbox)
        elif format_type.lower() == "qwen":
            # Qwen-VL format: all values should be in [0, 1000]
            x_min, y_min, x_max, y_max = bbox
            if not all(0 <= coord <= CoordinateConverter.QWEN_RANGE for coord in bbox):
                return False
            # Check that min < max
            if x_min >= x_max or y_min >= y_max:
                return False
            return True
        else:
            raise ValueError(f"Unknown format_type: {format_type}. Use 'yolo' or 'qwen'")

    @staticmethod
    def calculate_box_area(bbox_yolo: List[float]) -> float:
        """
        Calculate the normalized area of a YOLO bounding box.

        Args:
            bbox_yolo: [x_center, y_center, width, height] normalized [0, 1]

        Returns:
            Area as a float in range [0, 1]

        Example:
            >>> bbox = [0.5, 0.5, 0.4, 0.3]
            >>> area = CoordinateConverter.calculate_box_area(bbox)
            >>> # Result: 0.12 (40% * 30% = 12% of image)
        """
        if len(bbox_yolo) != 4:
            raise ValueError(f"YOLO bbox must have 4 values, got {len(bbox_yolo)}")

        _, _, width, height = bbox_yolo
        return width * height

    @staticmethod
    def calculate_iou(bbox1: List[float], bbox2: List[float]) -> float:
        """
        Calculate Intersection over Union (IoU) between two YOLO bounding boxes.

        Args:
            bbox1: First bbox [x_center, y_center, width, height]
            bbox2: Second bbox [x_center, y_center, width, height]

        Returns:
            IoU value in range [0, 1]
        """
        if len(bbox1) != 4 or len(bbox2) != 4:
            raise ValueError("Both bboxes must have 4 values")

        # Convert YOLO to corners (using normalized coordinates)
        x1_c, y1_c, w1, h1 = bbox1
        x2_c, y2_c, w2, h2 = bbox2

        # Calculate corners
        x1_min = x1_c - w1 / 2
        y1_min = y1_c - h1 / 2
        x1_max = x1_c + w1 / 2
        y1_max = y1_c + h1 / 2

        x2_min = x2_c - w2 / 2
        y2_min = y2_c - h2 / 2
        x2_max = x2_c + w2 / 2
        y2_max = y2_c + h2 / 2

        # Calculate intersection
        inter_x_min = max(x1_min, x2_min)
        inter_y_min = max(y1_min, y2_min)
        inter_x_max = min(x1_max, x2_max)
        inter_y_max = min(y1_max, y2_max)

        # Check if there's an intersection
        if inter_x_max <= inter_x_min or inter_y_max <= inter_y_min:
            return 0.0

        # Calculate areas
        inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
        box1_area = w1 * h1
        box2_area = w2 * h2
        union_area = box1_area + box2_area - inter_area

        # Calculate IoU
        iou = inter_area / union_area if union_area > 0 else 0.0

        return iou

    @staticmethod
    def filter_boxes_by_size(
        bboxes: List[List[float]],
        min_area: float = 0.001,
        max_area: float = 0.9
    ) -> List[Tuple[int, List[float]]]:
        """
        Filter bounding boxes by area size.

        Args:
            bboxes: List of YOLO format bboxes
            min_area: Minimum normalized area (default 0.001 = 0.1%)
            max_area: Maximum normalized area (default 0.9 = 90%)

        Returns:
            List of tuples (original_index, bbox) for boxes that pass the filter
        """
        filtered = []
        for idx, bbox in enumerate(bboxes):
            area = CoordinateConverter.calculate_box_area(bbox)
            if min_area <= area <= max_area:
                filtered.append((idx, bbox))

        return filtered


# Convenience functions for direct use
def qwen_to_yolo(bbox: List[float]) -> List[float]:
    """Convenience wrapper for CoordinateConverter.qwen_to_yolo()"""
    return CoordinateConverter.qwen_to_yolo(bbox)


def yolo_to_corners(bbox_yolo: List[float], width: int, height: int) -> Tuple[int, int, int, int]:
    """Convenience wrapper for CoordinateConverter.yolo_to_corners()"""
    return CoordinateConverter.yolo_to_corners(bbox_yolo, width, height)


def validate_bbox(bbox: List[float], format_type: str = "yolo") -> bool:
    """Convenience wrapper for CoordinateConverter.validate_bbox()"""
    return CoordinateConverter.validate_bbox(bbox, format_type)


if __name__ == "__main__":
    # Test the coordinate conversion
    print("Testing Coordinate Conversion...")
    print("=" * 60)

    # Test case 1: Qwen to YOLO
    bbox_qwen = [420, 280, 700, 560]
    print(f"Qwen-VL bbox: {bbox_qwen}")
    bbox_yolo = qwen_to_yolo(bbox_qwen)
    print(f"YOLO bbox:    {[f'{v:.4f}' for v in bbox_yolo]}")
    print()

    # Test case 2: YOLO to corners
    print(f"Converting YOLO bbox to pixel coordinates (640x480):")
    corners = yolo_to_corners(bbox_yolo, 640, 480)
    print(f"Corners: x_min={corners[0]}, y_min={corners[1]}, x_max={corners[2]}, y_max={corners[3]}")
    print()

    # Test case 3: Box area
    area = CoordinateConverter.calculate_box_area(bbox_yolo)
    print(f"Box area: {area:.4f} ({area*100:.2f}% of image)")
    print()

    # Test case 4: Validation
    print(f"Valid YOLO bbox? {validate_bbox(bbox_yolo, 'yolo')}")
    print(f"Valid Qwen bbox? {validate_bbox(bbox_qwen, 'qwen')}")
    print()

    print("=" * 60)
    print("✓ Coordinate conversion tests completed!")
