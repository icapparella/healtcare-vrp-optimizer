"""
Motor do algoritmo genético para o VRP.

Loop clássico: gera população aleatória, avalia, e a cada geração mantém
os top-K (elitismo), preenche o resto via torneio + crossover + mutação, e
repete. Sem o elitismo uma mutação ruim consegue jogar fora o progresso da
geração anterior; com K pequeno (2-3) mantemos essa "memória" sem travar a
diversidade.

Cada geração fica registrada (melhor fitness, média, desvio) pra dar pra
plotar a curva de convergência depois. O RNG é sempre inicializado com
seed, pra rodar de novo e bater o mesmo resultado nos experimentos do
relatório.
"""

from __future__ import annotations

import json
import logging
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean, stdev
from typing import Callable, Dict, List, Optional

from .fitness import FitnessConfig, evaluate_solution
from .genome import Genome, make_priority_biased_genome, make_random_genome
from .models import DeliveryPoint, Vehicle, VRPSolution
from .operators import mutate, order_crossover, tournament_select


logger = logging.getLogger(__name__)


@dataclass
class GAConfig:
    """Hiperparâmetros do algoritmo genético."""

    population_size: int = 100
    generations: int = 200
    crossover_rate: float = 0.85
    mutation_rate: float = 0.20
    tournament_k: int = 3
    elite_size: int = 2
    seed: Optional[int] = 42

    # Parada por estagnação ("modo infinito"): se o melhor fitness não melhorar
    # por `stagnation_limit` gerações consecutivas, encerra antecipadamente.
    # 0 = desativado (sempre roda `generations` completas).
    stagnation_limit: int = 0
    # Fração da população inicial gerada com viés de prioridade (pontos com
    # maior prioridade aparecem antes no genoma). O resto é aleatório.
    # 0.0 = totalmente aleatório (comportamento clássico).
    priority_bias_fraction: float = 0.0

    def to_dict(self) -> Dict:
        return {
            "population_size": self.population_size,
            "generations": self.generations,
            "crossover_rate": self.crossover_rate,
            "mutation_rate": self.mutation_rate,
            "tournament_k": self.tournament_k,
            "elite_size": self.elite_size,
            "seed": self.seed,
            "stagnation_limit": self.stagnation_limit,
            "priority_bias_fraction": self.priority_bias_fraction,
        }


@dataclass
class GenerationLog:
    """Registro de uma geração: estatísticas e melhor indivíduo."""

    generation: int
    best_fitness: float
    mean_fitness: float
    std_fitness: float
    elapsed_s: float


@dataclass
class GAResult:
    """Resultado completo de uma execução do GA."""

    best_genome: Genome
    best_solution: VRPSolution
    best_fitness: float
    best_metrics: Dict[str, float]
    history: List[GenerationLog] = field(default_factory=list)
    config: Optional[GAConfig] = None
    total_time_s: float = 0.0

    def to_summary_dict(self) -> Dict:
        return {
            "best_fitness": self.best_fitness,
            "best_metrics": self.best_metrics,
            "config": self.config.to_dict() if self.config else None,
            "total_time_s": self.total_time_s,
            "history": [
                {
                    "generation": h.generation,
                    "best_fitness": h.best_fitness,
                    "mean_fitness": h.mean_fitness,
                    "std_fitness": h.std_fitness,
                    "elapsed_s": h.elapsed_s,
                }
                for h in self.history
            ],
        }


def run_ga(
    points: List[DeliveryPoint],
    vehicles: List[Vehicle],
    depot: DeliveryPoint,
    distance_matrix: List[List[float]],
    ga_config: GAConfig,
    fitness_config: FitnessConfig,
    on_generation: Optional[Callable[[GenerationLog], None]] = None,
) -> GAResult:
    """
    Executa o GA do início ao fim.

    Args:
        points: lista de pontos de atendimento (excluindo depósito).
        vehicles: frota disponível.
        depot: ponto de origem/retorno dos veículos.
        distance_matrix: matriz pré-computada (depot em índice 0).
        ga_config: hiperparâmetros do GA.
        fitness_config: pesos da função de fitness.
        on_generation: callback opcional chamado a cada geração
                       (útil para UI Streamlit).

    Returns:
        GAResult com melhor solução e histórico completo.
    """
    rng = random.Random(ga_config.seed)
    num_points = len(points)
    num_vehicles = len(vehicles)
    points_by_id = {p.id: p for p in points}
    vehicles_by_id = {v.id: v for v in vehicles}

    # --- Inicialização ---
    # Parte da população inicial é semeada com pontos prioritários no início
    # do cromossomo. O restante é aleatório (preserva diversidade).
    t_start = time.perf_counter()
    n_biased = int(round(ga_config.population_size * ga_config.priority_bias_fraction))
    n_biased = max(0, min(n_biased, ga_config.population_size))

    population: List[Genome] = []
    for _ in range(n_biased):
        population.append(make_priority_biased_genome(points, num_vehicles, rng))
    for _ in range(ga_config.population_size - n_biased):
        population.append(make_random_genome(num_points, num_vehicles, rng))

    def fit_of(g: Genome) -> tuple[float, Dict[str, float]]:
        sol = g.decode()
        return evaluate_solution(sol, vehicles_by_id, points_by_id, depot, distance_matrix, fitness_config)

    cached = [fit_of(g) for g in population]
    fitnesses = [c[0] for c in cached]

    best_idx = min(range(len(population)), key=lambda i: fitnesses[i])
    best_genome = population[best_idx]
    best_fitness = fitnesses[best_idx]
    best_metrics = cached[best_idx][1]

    history: List[GenerationLog] = []
    stagnation_counter = 0  # gerações consecutivas sem melhora

    # --- Loop evolutivo ---
    for gen in range(ga_config.generations):
        t_gen = time.perf_counter()
        # Elitismo: top-K vão direto para próxima geração
        elite_indices = sorted(range(len(population)), key=lambda i: fitnesses[i])[: ga_config.elite_size]
        new_pop: List[Genome] = [population[i] for i in elite_indices]

        # Preenche o restante via reprodução
        while len(new_pop) < ga_config.population_size:
            p1 = tournament_select(population, fitnesses, ga_config.tournament_k, rng)
            p2 = tournament_select(population, fitnesses, ga_config.tournament_k, rng)
            if rng.random() < ga_config.crossover_rate:
                c1, c2 = order_crossover(p1, p2, rng)
            else:
                c1, c2 = p1, p2
            c1 = mutate(c1, ga_config.mutation_rate, rng)
            c2 = mutate(c2, ga_config.mutation_rate, rng)
            new_pop.append(c1)
            if len(new_pop) < ga_config.population_size:
                new_pop.append(c2)

        population = new_pop
        cached = [fit_of(g) for g in population]
        fitnesses = [c[0] for c in cached]

        # Atualiza melhor global
        gen_best = min(range(len(population)), key=lambda i: fitnesses[i])
        if fitnesses[gen_best] < best_fitness:
            best_fitness = fitnesses[gen_best]
            best_genome = population[gen_best]
            best_metrics = cached[gen_best][1]
            stagnation_counter = 0  
        else:
            stagnation_counter += 1

        elapsed = time.perf_counter() - t_gen
        log = GenerationLog(
            generation=gen,
            best_fitness=fitnesses[gen_best],
            mean_fitness=mean(fitnesses),
            std_fitness=stdev(fitnesses) if len(fitnesses) > 1 else 0.0,
            elapsed_s=elapsed,
        )
        history.append(log)
        if on_generation is not None:
            on_generation(log)
        if gen % 20 == 0 or gen == ga_config.generations - 1:
            logger.info(
                "gen=%d best=%.2f mean=%.2f std=%.2f elapsed=%.3fs",
                gen, log.best_fitness, log.mean_fitness, log.std_fitness, elapsed,
            )

        # Parada antecipada por estagnação (modo "infinito")
        if ga_config.stagnation_limit > 0 and stagnation_counter >= ga_config.stagnation_limit:
            logger.info(
                "Parada antecipada na geração %d: %d gerações sem melhora.",
                gen, stagnation_counter,
            )
            break

    total = time.perf_counter() - t_start
    best_solution = best_genome.decode()
    best_solution.fitness = best_fitness
    best_solution.metrics = best_metrics
    return GAResult(
        best_genome=best_genome,
        best_solution=best_solution,
        best_fitness=best_fitness,
        best_metrics=best_metrics,
        history=history,
        config=ga_config,
        total_time_s=total,
    )


def save_result(result: GAResult, path: Path) -> None:
    """Persiste o resultado em JSON para análise posterior."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result.to_summary_dict(), f, indent=2, ensure_ascii=False)
