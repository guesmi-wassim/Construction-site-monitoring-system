import numpy as np

from app.services.geometry import crop_polygon, point_in_polygon, polygon_to_pixels


def test_polygon_to_pixels_uses_normalized_coordinates():
    polygon = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    points = polygon_to_pixels(polygon, 100, 50)
    assert points.tolist() == [[0, 0], [99, 0], [99, 49], [0, 49]]


def test_crop_polygon_returns_non_empty_crop():
    image = np.full((100, 100, 3), 255, dtype=np.uint8)
    polygon = [[0.1, 0.1], [0.8, 0.1], [0.8, 0.8], [0.1, 0.8]]
    crop = crop_polygon(image, polygon)
    assert crop.size > 0
    assert crop.shape[0] > 0
    assert crop.shape[1] > 0


def test_point_in_polygon():
    polygon = [[0.1, 0.1], [0.8, 0.1], [0.8, 0.8], [0.1, 0.8]]
    assert point_in_polygon((50, 50), polygon, 100, 100)
    assert not point_in_polygon((95, 95), polygon, 100, 100)
