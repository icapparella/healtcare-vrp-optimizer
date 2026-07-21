"""Testes dos operadores genéticos (crossover e mutação)."""

import random

import pytest

from src.vrp.genome import Genome, is_separator
from src.vrp.operators import (
    inversion_mutation,
    mutate,
    order_crossover,
    separator_relocation_mutation,
    swap_mutation,
    tournament_select,
)


def _assert_valid_genome(g: Genome, num_points: int, num_vehicles: int):
    point_ids = sorted(g.point_ids())
    assert point_ids == list(range(num_points)), "todos os pontos devem aparecer exatamente uma vez"
    separators = [x for x in g.genes if is_separator(x)]
    assert len(separators) == num_vehicles - 1


def test_order_crossover_preserves_invariants():
    rng = random.Random(0)
    parent1 = Genome(genes=[3, 1, 5, -1, 0, 7, -2, 2, 4, 6], num_vehicles=3)
    parent2 = Genome(genes=[0, 1, 2, -1, 3, 4, 5, -2, 6, 7], num_vehicles=3)
    c1, c2 = order_crossover(parent1, parent2, rng)
    _assert_valid_genome(c1, num_points=8, num_vehicles=3)
    _assert_valid_genome(c2, num_points=8, num_vehicles=3)


def test_swap_mutation_preserves_invariants():
    rng = random.Random(0)
    g = Genome(genes=[3, 1, 5, -1, 0, 7, -2, 2, 4, 6], num_vehicles=3)
    m = swap_mutation(g, rng)
    _assert_valid_genome(m, num_points=8, num_vehicles=3)


def test_inversion_mutation_preserves_invariants():
    rng = random.Random(0)
    g = Genome(genes=[3, 1, 5, -1, 0, 7, -2, 2, 4, 6], num_vehicles=3)
    m = inversion_mutation(g, rng)
    _assert_valid_genome(m, num_points=8, num_vehicles=3)


def test_separator_relocation_preserves_invariants():
    rng = random.Random(0)
    g = Genome(genes=[3, 1, 5, -1, 0, 7, -2, 2, 4, 6], num_vehicles=3)
    m = separator_relocation_mutation(g, rng)
    _assert_valid_genome(m, num_points=8, num_vehicles=3)


def test_mutate_with_zero_rate_is_identity():
    rng = random.Random(0)
    g = Genome(genes=[3, 1, 5, -1, 0, 7, -2, 2, 4, 6], num_vehicles=3)
    m = mutate(g, mutation_rate=0.0, rng=rng)
    assert m.genes == g.genes


def test_tournament_select_returns_min_fitness():
    """Em minimização, o torneio deve devolver o de menor fitness entre os contendores."""
    rng = random.Random(0)
    population = [Genome(genes=[i], num_vehicles=1) for i in range(10)]
    fitnesses = [10.0, 5.0, 3.0, 8.0, 1.0, 7.0, 2.0, 9.0, 4.0, 6.0]
    # Com k=10 (toda a população), o vencedor deve ser o de menor fitness (1.0 → idx 4)
    winner = tournament_select(population, fitnesses, k=10, rng=rng)
    assert winner.genes == [4]
