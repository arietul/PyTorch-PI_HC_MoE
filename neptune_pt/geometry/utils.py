"""
Dimension enum for indexing spatial-temporal axes.
"""
from enum import Enum


class Dimension(Enum):
    t = 0   # time axis
    x = 1   # first spatial axis
    y = 2   # second spatial axis
    z = 3   # third spatial axis
