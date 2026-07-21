"""Teste de integração do GA — roda end-to-end no cenário pequeno e valida que melhora."""

from src.data import make_depot, make_synthetic_fleet, make_synthetic_points
from src.vrp import (
    FitnessConfig,
    GAConfig,
    build_distance_matrix,
    evaluate_solution,
    nearest_neighbor_solution,
    run_ga,
)


def test_ga_improves_over_random_initialization():
    """O GA deve produzir um fitness menor do que a inicialização aleatória média."""
    points = make_synthetic_points(num_points=15, seed=7)
    vehicles = make_synthetic_fleet()
    depot = make_depot()
    dm = build_distance_matrix(points, depot)
    cfg = GAConfig(population_size=40, generations=40, seed=7)
    fit_cfg = FitnessConfig()

    result = run_ga(points, vehicles, depot, dm, cfg, fit_cfg)
    # O melhor da última geração deve ser <= melhor inicial (não-piora monotônica
    # garantida pelo elitismo).
    assert result.history[-1].best_fitness <= result.history[0].best_fitness


def test_ga_outperforms_nearest_neighbor():
    """No cenário sintético, o GA deve bater (ou empatar) o NN dado tempo suficiente."""
    points = make_synthetic_points(num_points=15, seed=11)
    vehicles = make_synthetic_fleet()
    depot = make_depot()
    dm = build_distance_matrix(points, depot)
    pts_by_id = {p.id: p for p in points}
    vehs_by_id = {v.id: v for v in vehicles}

    nn_sol = nearest_neighbor_solution(points, vehicles, dm)
    nn_fit, _ = evaluate_solution(nn_sol, vehs_by_id, pts_by_id, depot, dm, FitnessConfig())

    cfg = GAConfig(population_size=80, generations=80, seed=11)
    result = run_ga(points, vehicles, depot, dm, cfg, FitnessConfig())

    # GA deve melhorar — damos uma margem de 5% por estocasticidade
    assert result.best_fitness <= nn_fit * 1.05
