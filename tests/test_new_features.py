"""Testes das features inspiradas no projeto FIAP de F. Valdevino:
- Viés de prioridade na população inicial
- Parada por estagnação
- Pesos separados para atraso vs. antecipação em janelas de tempo
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.synthetic import make_depot, make_synthetic_fleet, make_synthetic_points
from src.vrp.fitness import FitnessConfig, evaluate_solution
from src.vrp.ga import GAConfig, run_ga
from src.vrp.genome import make_priority_biased_genome
from src.vrp.models import TimeWindow, build_distance_matrix


# ---------------------- Viés de prioridade --------------------------------


def test_priority_biased_genome_keeps_invariants():
    """O genoma enviesado deve continuar válido (todos os IDs, K-1 separadores)."""
    points = make_synthetic_points(15, seed=42)
    rng = random.Random(0)
    g = make_priority_biased_genome(points, num_vehicles=3, rng=rng)

    point_ids = [gene for gene in g.genes if gene >= 0]
    separators = [gene for gene in g.genes if gene < 0]

    assert sorted(point_ids) == sorted([p.id for p in points])
    assert len(separators) == 2  # 3 veículos => 2 separadores
    assert len(set(separators)) == 2  # distintos


def test_priority_biased_genome_puts_high_priority_early():
    """Com jitter=0, o ponto de maior prioridade deve estar na primeira posição
    de pontos (ignorando separadores)."""
    points = make_synthetic_points(20, seed=42)
    rng = random.Random(0)
    g = make_priority_biased_genome(points, num_vehicles=4, rng=rng, jitter=0.0)

    point_ids_only = [gene for gene in g.genes if gene >= 0]
    points_by_id = {p.id: p for p in points}
    first_point = points_by_id[point_ids_only[0]]
    max_weight = max(p.attention_type.priority_weight for p in points)
    assert first_point.attention_type.priority_weight == max_weight


def test_priority_bias_in_ga_improves_initial_population():
    """Com viés alto, a fitness média da geração 0 deve ser melhor (menor)
    que sem viés."""
    depot = make_depot()
    points = make_synthetic_points(15, seed=42)
    fleet = make_synthetic_fleet()
    dmat = build_distance_matrix(points, depot)

    cfg_no_bias = GAConfig(population_size=80, generations=3, seed=42,
                           priority_bias_fraction=0.0)
    cfg_bias = GAConfig(population_size=80, generations=3, seed=42,
                        priority_bias_fraction=0.9)
    res_no = run_ga(points, fleet, depot, dmat, cfg_no_bias, FitnessConfig())
    res_yes = run_ga(points, fleet, depot, dmat, cfg_bias, FitnessConfig())

    # A média da geração 0 com viés deve ser melhor (menor)
    assert res_yes.history[0].mean_fitness <= res_no.history[0].mean_fitness


# ---------------------- Parada por estagnação ------------------------------


def test_stagnation_early_stop():
    """Com stagnation_limit pequeno e muitas gerações, o GA deve parar antes."""
    depot = make_depot()
    points = make_synthetic_points(15, seed=42)
    fleet = make_synthetic_fleet()
    dmat = build_distance_matrix(points, depot)

    cfg = GAConfig(population_size=40, generations=2000, seed=42,
                   stagnation_limit=20)
    res = run_ga(points, fleet, depot, dmat, cfg, FitnessConfig())

    # Deve parar bem antes das 2000
    assert len(res.history) < 2000


def test_stagnation_limit_zero_disables_early_stop():
    """stagnation_limit=0 deve manter comportamento clássico (roda tudo)."""
    depot = make_depot()
    points = make_synthetic_points(10, seed=42)
    fleet = make_synthetic_fleet()
    dmat = build_distance_matrix(points, depot)

    cfg = GAConfig(population_size=20, generations=30, seed=42,
                   stagnation_limit=0)
    res = run_ga(points, fleet, depot, dmat, cfg, FitnessConfig())
    assert len(res.history) == 30


# ----- Janela de tempo: pesos separados early vs. late --------------------


def test_time_window_early_and_late_separate():
    """early_minutes e late_minutes retornam valores distintos."""
    tw = TimeWindow(start_min=600.0, end_min=720.0)

    # Antes
    assert tw.early_minutes(500.0) == 100.0
    assert tw.late_minutes(500.0) == 0.0
    # Dentro
    assert tw.early_minutes(660.0) == 0.0
    assert tw.late_minutes(660.0) == 0.0
    # Depois
    assert tw.early_minutes(800.0) == 0.0
    assert tw.late_minutes(800.0) == 80.0


def test_fitness_reports_separate_tw_scores():
    """Métricas separadas para atraso e antecipação."""
    depot = make_depot()
    points = make_synthetic_points(15, seed=42)
    fleet = make_synthetic_fleet()
    dmat = build_distance_matrix(points, depot)
    vbid = {v.id: v for v in fleet}
    pbid = {p.id: p for p in points}

    from src.vrp.baselines import nearest_neighbor_solution
    nn = nearest_neighbor_solution(points, fleet, dmat)
    fit, m = evaluate_solution(nn, vbid, pbid, depot, dmat, FitnessConfig())

    # Existem ambas as chaves
    assert "time_window_late_score" in m
    assert "time_window_early_score" in m
    # A soma das duas é o valor antigo time_window_score (retrocompat.)
    assert abs((m["time_window_late_score"] + m["time_window_early_score"])
               - m["time_window_score"]) < 1e-6


# ----- Baseline Priority-First ---------------------------------------------


def test_priority_first_solution_orders_by_priority_and_splits_evenly():
    """priority_first_solution ordena por prioridade e distribui em fatias iguais."""
    from src.vrp.baselines import priority_first_solution

    points = make_synthetic_points(12, seed=7)
    fleet = make_synthetic_fleet()

    sol = priority_first_solution(points, fleet)

    # Todos os pontos foram distribuídos, sem repetição
    all_ids = [pid for route in sol.routes for pid in route.point_ids]
    assert sorted(all_ids) == sorted(p.id for p in points)

    # Uma rota por veículo, mesmo que fique vazia
    assert len(sol.routes) == len(fleet)

    # O primeiro ponto de cada rota nunca tem prioridade menor que o último
    pbid = {p.id: p for p in points}
    for route in sol.routes:
        if len(route.point_ids) >= 2:
            first_w = pbid[route.point_ids[0]].attention_type.priority_weight
            last_w = pbid[route.point_ids[-1]].attention_type.priority_weight
            assert first_w >= last_w
