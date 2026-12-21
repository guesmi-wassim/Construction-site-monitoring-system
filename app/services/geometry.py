from pathlib import Path

import cv2
import numpy as np


def polygon_to_pixels(polygon: list[list[float]], width: int, height: int) -> np.ndarray:
    """Convert a normalized [0..1] polygon into integer pixel coordinates."""
    points = []
    for x, y in polygon:
        px = min(max(int(round(x * (width - 1))), 0), width - 1)
        py = min(max(int(round(y * (height - 1))), 0), height - 1)
        points.append([px, py])
    return np.asarray(points, dtype=np.int32)


def crop_polygon(image: np.ndarray, polygon: list[list[float]]) -> np.ndarray:
    """Crop a polygon ROI and black out pixels outside the polygon."""
    if image is None or image.size == 0:
        raise ValueError("Cannot crop an empty image.")
    height, width = image.shape[:2]
    points = polygon_to_pixels(polygon, width, height)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [points], 255)
    masked = cv2.bitwise_and(image, image, mask=mask)
    x, y, crop_width, crop_height = cv2.boundingRect(points)
    if crop_width <= 0 or crop_height <= 0:
        raise ValueError("The ROI polygon has an empty bounding box.")
    return masked[y:y + crop_height, x:x + crop_width].copy()


def point_in_polygon(point: tuple[float, float], polygon: list[list[float]], width: int, height: int) -> bool:
    points = polygon_to_pixels(polygon, width, height)
    result = cv2.pointPolygonTest(points, point, False)
    return result >= 0


def save_image(image: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if image is None or image.size == 0:
        raise ValueError("Cannot save an empty image.")
    success = cv2.imwrite(str(path), image)
    if not success:
        raise OSError(f"Could not save image to {path}")


def crop_bbox(image: np.ndarray, bbox: list[float], padding_ratio: float = 0.10) -> np.ndarray:
    """Crop a bounding box with a small configurable proportional padding."""
    if image is None or image.size == 0:
        raise ValueError("Cannot crop an empty image.")
    height, width = image.shape[:2]
    x1, y1, x2, y2 = bbox
    box_width = max(1.0, x2 - x1)
    box_height = max(1.0, y2 - y1)
    pad_x = box_width * max(0.0, padding_ratio)
    pad_y = box_height * max(0.0, padding_ratio)
    left = max(0, int(round(x1 - pad_x)))
    top = max(0, int(round(y1 - pad_y)))
    right = min(width, int(round(x2 + pad_x)))
    bottom = min(height, int(round(y2 + pad_y)))
    if right <= left or bottom <= top:
        raise ValueError("Bounding box is outside the image or has invalid dimensions.")
    return image[top:bottom, left:right].copy()
