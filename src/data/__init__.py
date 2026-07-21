"""Dados sintéticos para o problema de roteirização."""

from .sp_real_locations import SP_LOCATIONS, SpLocation, get_default_depot, get_sp_locations
from .synthetic import (
    make_depot,
    make_real_depot,
    make_real_sp_points,
    make_synthetic_fleet,
    make_synthetic_points,
)

__all__ = [
    "make_depot",
    "make_real_depot",
    "make_synthetic_fleet",
    "make_synthetic_points",
    "make_real_sp_points",
    "SP_LOCATIONS",
    "SpLocation",
    "get_default_depot",
    "get_sp_locations",
]
