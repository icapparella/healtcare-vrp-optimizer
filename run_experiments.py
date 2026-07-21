"""
Roda o GA com 4 configurações no cenário de São Paulo e compara com os
baselines — 4 execuções ao todo.

Configurações:
  A "explorador"    — pop=150, mut=0.35 (busca ampla)
  B "explotador"    — pop=60,  mut=0.08 (refinamento rápido)
  C "balanceado"    — pop=100, mut=0.20 (referência)
  D "fiap-inspired" — pop=120, mut=0.15, viés de prioridade 0.7,
                       estagnação 50 (ideias do projeto da F. Valdevino)

Cenário: Grande São Paulo, 5 veículos (motos + vans).

Saídas em outputs/: experiment_results.json com as métricas de tudo,
gráfico de convergência por config, mapa da melhor solução, e um
comparativo em barra contra os baselines.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.data import make_depot, make_synthetic_fleet, make_synthetic_points
from src.visualization import plot_comparison_bar, plot_convergence, plot_routes_on_map
from src.vrp import (
    FitnessConfig,
    GAConfig,
    build_distance_matrix,
    evaluate_solution,
    nearest_neighbor_solution,
    priority_first_solution,
    run_ga,
)


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configurações do GA
# ---------------------------------------------------------------------------

EXPERIMENTS = {
    "A_explorador": GAConfig(
        population_size=150, generations=200,
        crossover_rate=0.80, mutation_rate=0.35,
        tournament_k=3, elite_size=2, seed=42,
    ),
    "B_explotador": GAConfig(
        population_size=60, generations=200,
        crossover_rate=0.90, mutation_rate=0.08,
        tournament_k=5, elite_size=3, seed=42,
    ),
    "C_balanceado": GAConfig(
        population_size=100, generations=200,
        crossover_rate=0.85, mutation_rate=0.20,
        tournament_k=3, elite_size=2, seed=42,
    ),
    "D_fiap_inspired": GAConfig(
        population_size=120, generations=500,        # mais gerações...
        crossover_rate=0.85, mutation_rate=0.15,
        tournament_k=4, elite_size=3, seed=42,
        priority_bias_fraction=0.7,                  # 70% da pop inicial enviesada
        stagnation_limit=50,                         # ... mas para se estagnar
    ),
}


# ---------------------------------------------------------------------------
# Cenários
# ---------------------------------------------------------------------------

def _scenario_sp(num_points: int):
    return {
        "name": "SP",
        "label": "São Paulo (metropolitano)",
        "depot": make_depot(),
        "points": make_synthetic_points(num_points=num_points, seed=42),
        "fleet": make_synthetic_fleet(),
    }


def _run_scenario(scenario, out_dir):
    logger.info("==================================================")
    logger.info("CENÁRIO: %s", scenario["label"])
    logger.info("==================================================")

    points = scenario["points"]
    fleet = scenario["fleet"]
    depot = scenario["depot"]
    distance_matrix = build_distance_matrix(points, depot)
    fitness_config = FitnessConfig()
    points_by_id = {p.id: p for p in points}
    vehicles_by_id = {v.id: v for v in fleet}

    logger.info("%d pontos, %d veículos", len(points), len(fleet))

    # Baselines
    nn = nearest_neighbor_solution(points, fleet, distance_matrix)
    nn_fit, nn_metrics = evaluate_solution(
        nn, vehicles_by_id, points_by_id, depot, distance_matrix, fitness_config,
    )
    logger.info("Baseline NN: fitness=%.0f dist=%.0fkm",
                nn_fit, nn_metrics["total_distance_km"])

    pf = priority_first_solution(points, fleet)
    pf_fit, pf_metrics = evaluate_solution(
        pf, vehicles_by_id, points_by_id, depot, distance_matrix, fitness_config,
    )
    logger.info("Baseline PF: fitness=%.0f dist=%.0fkm",
                pf_fit, pf_metrics["total_distance_km"])

    # Experimentos
    results = {}
    for name, cfg in EXPERIMENTS.items():
        logger.info("--- %s ---", name)
        res = run_ga(points, fleet, depot, distance_matrix, cfg, fitness_config)
        logger.info(
            "%s: fitness=%.2f dist=%.0fkm tempo=%.1fs gerações=%d/%d",
            name, res.best_fitness, res.best_metrics["total_distance_km"],
            res.total_time_s, len(res.history), cfg.generations,
        )
        plot_convergence(res, out_dir / f"convergence_{scenario['name']}_{name}.png")
        results[name] = res

    # Melhor do cenário
    best_name = min(results, key=lambda k: results[k].best_fitness)
    best = results[best_name]
    logger.info("Melhor (%s): %s = %.2f", scenario["name"], best_name, best.best_fitness)

    plot_routes_on_map(
        best.best_solution, points_by_id, vehicles_by_id, depot,
        out_dir / f"map_best_{scenario['name']}.html",
    )

    plot_comparison_bar(
        [
            {"name": "Nearest\nNeighbor", **nn_metrics},
            {"name": "Priority\nFirst", **pf_metrics},
            {"name": f"GA\n({best_name})", **best.best_metrics},
        ],
        out_dir / f"comparison_{scenario['name']}.png",
    )

    return {
        "scenario": {
            "name": scenario["name"],
            "label": scenario["label"],
            "num_points": len(points),
            "num_vehicles": len(fleet),
        },
        "baselines": {
            "nearest_neighbor": nn_metrics,
            "priority_first": pf_metrics,
        },
        "experiments": {
            name: {
                "config": res.config.to_dict() if res.config else None,
                "best_fitness": res.best_fitness,
                "best_metrics": res.best_metrics,
                "total_time_s": res.total_time_s,
                "generations_run": len(res.history),
            }
            for name, res in results.items()
        },
        "best_experiment": best_name,
    }


def main(sp_points: int = 25):
    out_dir = ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)

    payload = _run_scenario(_scenario_sp(sp_points), out_dir)

    with open(out_dir / "experiment_results.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    logger.info("Resultados salvos em outputs/experiment_results.json")
    return payload


if __name__ == "__main__":
    main()
