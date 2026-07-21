"""Testes da representação genética."""

import random

import pytest

from src.vrp.genome import (
    Genome,
    is_separator,
    make_random_genome,
    make_separators,
)


def test_make_separators_count():
    assert make_separators(3) == [-1, -2]
    assert make_separators(1) == []
    assert make_separators(5) == [-1, -2, -3, -4]


def test_is_separator():
    assert is_separator(-1) is True
    assert is_separator(-5) is True
    assert is_separator(0) is False
    assert is_separator(7) is False


def test_make_random_genome_valid():
    rng = random.Random(42)
    g = make_random_genome(num_points=10, num_vehicles=3, rng=rng)
    point_ids = sorted(g.point_ids())
    assert point_ids == list(range(10)), "todos os pontos devem aparecer exatamente uma vez"
    separators = [x for x in g.genes if is_separator(x)]
    assert len(separators) == 2, "deve haver num_vehicles - 1 separadores"


def test_genome_decode_distributes_points():
    """Decode separa corretamente os pontos por veículo."""
    g = Genome(genes=[3, 1, 5, -1, 0, 7, -2, 2, 4, 6], num_vehicles=3)
    solution = g.decode()
    assert len(solution.routes) == 3
    assert solution.routes[0].point_ids == [3, 1, 5]
    assert solution.routes[1].point_ids == [0, 7]
    assert solution.routes[2].point_ids == [2, 4, 6]


def test_genome_decode_empty_route():
    """Um veículo pode ficar sem nenhum ponto (rota vazia)."""
    g = Genome(genes=[-1, 0, 1, 2, -2], num_vehicles=3)
    solution = g.decode()
    assert solution.routes[0].point_ids == []
    assert solution.routes[1].point_ids == [0, 1, 2]
    assert solution.routes[2].point_ids == []


def test_genome_decode_single_vehicle_no_separators():
    """Com 1 veículo, não há separadores e tudo vai pra ele."""
    g = Genome(genes=[2, 0, 1], num_vehicles=1)
    solution = g.decode()
    assert len(solution.routes) == 1
    assert solution.routes[0].point_ids == [2, 0, 1]
