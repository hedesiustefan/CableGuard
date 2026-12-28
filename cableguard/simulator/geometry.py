"""Local metre coordinates for the simulated cable near Zeebrugge."""

from math import cos, radians, sin

import numpy as np

CABLE_LENGTH_M = 2553.0
MID_LAT, MID_LON = 51.38, 3.18
BEARING = radians(315)
METRES_PER_DEGREE = radians(1) * 6_371_000
LONGITUDE_SCALE = METRES_PER_DEGREE * cos(radians(MID_LAT))


def to_lat_lon(x: float, y: float) -> tuple[float, float]:
    """x runs from the southeast endpoint to the northwest. Positive y is to the right."""
    along = x - CABLE_LENGTH_M / 2
    east = along * sin(BEARING) + y * cos(BEARING)
    north = along * cos(BEARING) - y * sin(BEARING)
    return MID_LAT + north / METRES_PER_DEGREE, MID_LON + east / LONGITUDE_SCALE


def from_lat_lon(lat: float, lon: float) -> tuple[float, float]:
    east = (lon - MID_LON) * LONGITUDE_SCALE
    north = (lat - MID_LAT) * METRES_PER_DEGREE
    x = east * sin(BEARING) + north * cos(BEARING) + CABLE_LENGTH_M / 2
    y = east * cos(BEARING) - north * sin(BEARING)
    return x, y


def cable_distance(x, y):
    """Shortest distance to the finite segment, including beyond either endpoint."""
    return np.hypot(x - np.clip(x, 0, CABLE_LENGTH_M), y)
