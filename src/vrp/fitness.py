"""
Função de fitness do VRP.

É uma soma ponderada: custo da distância percorrida, atraso em atendimentos
prioritários (peso bem maior pra emergência obstétrica), violação de janela
de tempo, violação de horário seguro em visita domiciliar, e penalidades
pesadas pras restrições que não podem ser quebradas — capacidade do
veículo, autonomia, e veículo atendendo um tipo que não devia.

Quebrar uma restrição dura não invalida a solução, só deixa o fitness bem
pior. É a abordagem de penalty function: o GA usa esse gradiente pra sair
sozinho de soluções inviáveis, sem precisar de um reparo dedicado pra cada
restrição.

Convenção: minimização. Fitness menor é melhor.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from .models import (
    AttentionType,
    DeliveryPoint,
    Route,
    Vehicle,
    VRPSolution,
)


@dataclass
class FitnessConfig:
    """Pesos configuráveis da função de fitness.

    Mantemos como dataclass para que cada experimento possa explorar
    trade-offs diferentes (e.g. priorizar custo vs. priorizar prazo).
    """

    # Pesos dos objetivos "soft"
    cost_weight: float = 1.0
    priority_delay_weight: float = 2.0
    # Incentivo à paralelização: mesmo dentro do prazo, atender uma emergência
    # em 10 min é melhor que atender em 25 min. Sem isso, o GA consolida
    # múltiplas emergências no mesmo veículo (matematicamente ótimo, mas
    # operacionalmente errado). Ver docs/RELATORIO_TECNICO.md seção 4.
    # O peso é ponderado pela prioridade do ponto (100 = emergência).
    elapsed_time_weight: float = 0.3
    # Janelas de tempo: separar chegar ATRASADO de chegar ADIANTADO.
    # Atraso é mais grave que antecipação (cliente pode não estar pronto,
    # mas dá pra esperar), por isso os pesos são diferentes.
    time_window_late_weight: float = 5.0       # chegou depois de end_min
    time_window_early_weight: float = 1.0      # chegou antes de start_min
    unsafe_hour_weight: float = 50.0

    # Penalizações "hard" (violação de restrição)
    capacity_violation_penalty: float = 10_000.0
    range_violation_penalty: float = 10_000.0
    forbidden_type_penalty: float = 100_000.0
    unvisited_point_penalty: float = 50_000.0  # ponto não atribuído

    # Início do expediente (minutos a partir da 00h). 08:00 = 480.
    shift_start_min: float = 480.0


@dataclass
class RouteEvaluation:
    """Métricas detalhadas de uma rota (úteis para o relatório/LLM)."""

    distance_km: float
    duration_min: float
    operational_cost: float
    load: int
    arrival_times: List[float]            # tempo de chegada em cada ponto (minutos do dia)
    capacity_violation: int               # quanto excedeu (0 se ok)
    range_violation_km: float             # quanto excedeu (0 se ok)
    forbidden_visits: int                 # pontos visitados que o veículo não podia atender
    priority_delay_score: float
    time_window_late_score: float         # minutos de atraso (depois de end_min)
    time_window_early_score: float        # minutos de antecipação (antes de start_min)
    unsafe_hour_score: float


def evaluate_route(
    route: Route,
    vehicle: Vehicle,
    points_by_id: Dict[int, DeliveryPoint],
    depot: DeliveryPoint,
    distance_matrix: List[List[float]],
    config: FitnessConfig,
) -> RouteEvaluation:
    """
    Percorre uma rota simulando o veículo no tempo, acumulando métricas.

    - Tempo de chegada num ponto = tempo atual + (distância / velocidade) * 60.
    - Após chegar, soma-se o `service_time_min` antes de partir para o próximo ponto.
    - O "atraso de prioridade" é o quanto o tempo de chegada ultrapassou o
      max_response_time_min do tipo de atendimento, multiplicado pelo peso de prioridade.
      Pontos não-urgentes podem ser atendidos depois sem grande penalidade.
    """
    if not route.point_ids:
        return RouteEvaluation(
            distance_km=0.0,
            duration_min=0.0,
            operational_cost=0.0,
            load=0,
            arrival_times=[],
            capacity_violation=0,
            range_violation_km=0.0,
            forbidden_visits=0,
            priority_delay_score=0.0,
            time_window_late_score=0.0,
            time_window_early_score=0.0,
            unsafe_hour_score=0.0,
        )

    # Idx 0 do distance_matrix é o depósito; ponto com id k tem índice k+1.
    def idx(point_id: int) -> int:
        return point_id + 1

    total_distance = 0.0
    total_load = 0
    current_time = config.shift_start_min
    arrival_times: List[float] = []
    forbidden_visits = 0
    priority_delay_score = 0.0
    time_window_late_score = 0.0
    time_window_early_score = 0.0
    unsafe_hour_score = 0.0

    prev_idx = 0  # começa no depósito
    for pid in route.point_ids:
        pt = points_by_id[pid]
        leg_km = distance_matrix[prev_idx][idx(pid)]
        total_distance += leg_km
        travel_min = (leg_km / vehicle.speed_kmh) * 60.0
        current_time += travel_min
        arrival_times.append(current_time)

        # Restrição: o veículo é autorizado a atender este tipo?
        if not vehicle.can_serve(pt):
            forbidden_visits += 1

        # Carga
        total_load += pt.demand

        # Penalização por atraso ponderado por prioridade
        deadline = config.shift_start_min + pt.attention_type.max_response_time_min
        delay = max(0.0, current_time - deadline)
        priority_delay_score += delay * pt.attention_type.priority_weight

        # Incentivo à paralelização: penaliza levemente o tempo TOTAL desde o
        # início do turno até o atendimento, mesmo quando dentro do prazo.
        # Isso faz o GA preferir distribuir emergências entre múltiplas motos
        # (atendendo 3 em paralelo em 15 min) em vez de sequenciar em uma só
        # (atendendo em 15/30/45 min). Ponderado pela prioridade — emergências
        # concentram o efeito, insumos regulares quase não influenciam.
        elapsed = max(0.0, current_time - config.shift_start_min)
        priority_delay_score += (
            elapsed
            * pt.attention_type.priority_weight
            * config.elapsed_time_weight
        )

        # Janela de tempo (se houver) — separa atraso de antecipação,
        # porque chegar atrasado é mais grave do que chegar adiantado.
        if pt.time_window is not None:
            time_window_late_score += pt.time_window.late_minutes(current_time)
            time_window_early_score += pt.time_window.early_minutes(current_time)

        # Horário seguro para atendimento domiciliar (e.g. violência doméstica
        # à noite é desencorajado por questão de segurança da paciente e equipe)
        if pt.safe_hours is not None:
            hour = (current_time / 60.0) % 24.0
            h_ini, h_fim = pt.safe_hours
            if not (h_ini <= hour < h_fim):
                # quanto mais longe da janela segura, pior
                unsafe_hour_score += min(
                    abs(hour - h_ini),
                    abs(hour - h_fim),
                )

        # Tempo de atendimento (serviço) no local
        current_time += pt.service_time_min
        prev_idx = idx(pid)

    # Retorno ao depósito
    leg_km = distance_matrix[prev_idx][0]
    total_distance += leg_km
    travel_min = (leg_km / vehicle.speed_kmh) * 60.0
    current_time += travel_min

    duration_min = current_time - config.shift_start_min
    operational_cost = total_distance * vehicle.cost_per_km
    capacity_violation = max(0, total_load - vehicle.capacity)
    range_violation_km = max(0.0, total_distance - vehicle.max_range_km)

    return RouteEvaluation(
        distance_km=total_distance,
        duration_min=duration_min,
        operational_cost=operational_cost,
        load=total_load,
        arrival_times=arrival_times,
        capacity_violation=capacity_violation,
        range_violation_km=range_violation_km,
        forbidden_visits=forbidden_visits,
        priority_delay_score=priority_delay_score,
        time_window_late_score=time_window_late_score,
        time_window_early_score=time_window_early_score,
        unsafe_hour_score=unsafe_hour_score,
    )


def evaluate_solution(
    solution: VRPSolution,
    vehicles_by_id: Dict[int, Vehicle],
    points_by_id: Dict[int, DeliveryPoint],
    depot: DeliveryPoint,
    distance_matrix: List[List[float]],
    config: FitnessConfig,
) -> Tuple[float, Dict[str, float]]:
    """
    Avalia uma solução completa, retornando (fitness, métricas agregadas).

    Métricas agregadas são úteis para o relatório e para a LLM gerar
    explicações ("a rota total tem X km, custo Y, atende Z emergências").
    """
    total_cost = 0.0
    total_distance = 0.0
    total_capacity_violation = 0
    total_range_violation = 0.0
    total_forbidden = 0
    total_priority_delay = 0.0
    total_tw_late = 0.0
    total_tw_early = 0.0
    total_unsafe = 0.0
    visited: set[int] = set()

    for route in solution.routes:
        vehicle = vehicles_by_id[route.vehicle_id]
        ev = evaluate_route(route, vehicle, points_by_id, depot, distance_matrix, config)
        total_cost += ev.operational_cost
        total_distance += ev.distance_km
        total_capacity_violation += ev.capacity_violation
        total_range_violation += ev.range_violation_km
        total_forbidden += ev.forbidden_visits
        total_priority_delay += ev.priority_delay_score
        total_tw_late += ev.time_window_late_score
        total_tw_early += ev.time_window_early_score
        total_unsafe += ev.unsafe_hour_score
        visited.update(route.point_ids)

    unvisited = len(points_by_id) - len(visited)

    fitness = (
        config.cost_weight * total_cost
        + config.priority_delay_weight * total_priority_delay
        + config.time_window_late_weight * total_tw_late
        + config.time_window_early_weight * total_tw_early
        + config.unsafe_hour_weight * total_unsafe
        + config.capacity_violation_penalty * total_capacity_violation
        + config.range_violation_penalty * total_range_violation
        + config.forbidden_type_penalty * total_forbidden
        + config.unvisited_point_penalty * unvisited
    )

    metrics = {
        "fitness": fitness,
        "total_cost": total_cost,
        "total_distance_km": total_distance,
        "capacity_violations": float(total_capacity_violation),
        "range_violation_km": total_range_violation,
        "forbidden_visits": float(total_forbidden),
        "priority_delay_score": total_priority_delay,
        "time_window_score": total_tw_late + total_tw_early,
        "time_window_late_score": total_tw_late,
        "time_window_early_score": total_tw_early,
        "unsafe_hour_score": total_unsafe,
        "unvisited_points": float(unvisited),
    }
    return fitness, metrics
