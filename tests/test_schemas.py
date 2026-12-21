import pytest
from pydantic import ValidationError

from app.schemas import ZoneCreate


def test_zone_accepts_normalized_polygon():
    zone = ZoneCreate(
        name="Area A",
        polygon=[[0.1, 0.1], [0.8, 0.1], [0.8, 0.8]],
    )
    assert len(zone.polygon) == 3


def test_zone_rejects_out_of_range_coordinates():
    with pytest.raises(ValidationError):
        ZoneCreate(name="Bad area", polygon=[[0, 0], [1.2, 0], [1, 1]])
