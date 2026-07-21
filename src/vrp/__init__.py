"""Pacote VRP: motor do algoritmo genético, fitness e modelos."""

from .models import (
    AttentionType,
    DeliveryPoint,
    Route,
    TimeWindow,
    Vehicle,
    VRPSolution,
    build_distance_matrix,
    haversine_km,
)
from .genome import Genome, make_random_genome
from .fitness import FitnessConfig, evaluate_route, evaluate_solution
from .operators import (
    inversion_mutation,
    mutate,
    order_crossover,
    separator_relocation_mutation,
    swap_mutation,
    tournament_select,
)
from .ga import GAConfig, GAResult, GenerationLog, run_ga, save_result
from .baselines import nearest_neighbor_solution, priority_first_solution

__all__ = [
    "AttentionType",
    "DeliveryPoint",
    "Route",
    "TimeWindow",
    "Vehicle",
    "VRPSolution",
    "build_distance_matrix",
    "haversine_km",
    "Genome",
    "make_random_genome",
    "FitnessConfig",
    "evaluate_route",
    "evaluate_solution",
    "swap_mutation",
    "inversion_mutation",
    "separator_relocation_mutation",
    "mutate",
    "order_crossover",
    "tournament_select",
    "GAConfig",
    "GAResult",
    "GenerationLog",
    "run_ga",
    "save_result",
    "nearest_neighbor_solution",
    "priority_first_solution",
]
