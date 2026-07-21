"""Testes da função de fitness — núcleo do GA."""

import pytest

from src.vrp.fitness import FitnessConfig, evaluate_solution
from src.vrp.models import (
    AttentionType,
    DeliveryPoint,
    Route,
    Vehicle,
    VRPSolution,
    build_distance_matrix,
)


def _make_simple_world():
    """Cenário minimal: depósito + 3 pontos próximos + 1 veículo simples."""
    depot = DeliveryPoint(
        id=-1, name="Depósito", lat=0.0, lon=0.0,
        attention_type=AttentionType.INSUMO_REGULAR, demand=0, service_time_min=0,
    )
    points = [
        DeliveryPoint(
            id=0, name="Ponto A", lat=0.01, lon=0.01,
            attention_type=AttentionType.INSUMO_REGULAR, demand=1, service_time_min=5,
        ),
        DeliveryPoint(
            id=1, name="Ponto B", lat=0.02, lon=0.0,
            attention_type=AttentionType.INSUMO_REGULAR, demand=1, service_time_min=5,
        ),
        DeliveryPoint(
            id=2, name="Ponto C", lat=0.0, lon=0.02,
            attention_type=AttentionType.INSUMO_REGULAR, demand=1, service_time_min=5,
        ),
    ]
    vehicle = Vehicle(
        id=0, kind="Van", capacity=10, max_range_km=100.0,
        speed_kmh=30.0, cost_per_km=1.0,
    )
    dm = build_distance_matrix(points, depot)
    return depot, points, vehicle, dm


def test_empty_route_has_zero_fitness_contribution():
    """Solução vazia (nada visitado) penaliza por pontos não cobertos."""
    depot, points, vehicle, dm = _make_simple_world()
    solution = VRPSolution(routes=[Route(vehicle_id=0)])
    fitness, metrics = evaluate_solution(
        solution, {0: vehicle}, {p.id: p for p in points}, depot, dm, FitnessConfig(),
    )
    assert metrics["unvisited_points"] == 3.0
    assert metrics["total_distance_km"] == 0.0


def test_complete_route_is_better_than_partial():
    """Cobrir todos os pontos deve dar fitness menor que cobrir apenas alguns."""
    depot, points, vehicle, dm = _make_simple_world()
    pts_by_id = {p.id: p for p in points}
    vehs_by_id = {0: vehicle}

    sol_complete = VRPSolution(routes=[Route(vehicle_id=0, point_ids=[0, 1, 2])])
    sol_partial = VRPSolution(routes=[Route(vehicle_id=0, point_ids=[0])])

    fit_complete, _ = evaluate_solution(sol_complete, vehs_by_id, pts_by_id, depot, dm, FitnessConfig())
    fit_partial, _ = evaluate_solution(sol_partial, vehs_by_id, pts_by_id, depot, dm, FitnessConfig())
    assert fit_complete < fit_partial


def test_capacity_violation_penalizes_heavily():
    """Ultrapassar capacidade do veículo gera penalidade enorme."""
    depot = DeliveryPoint(
        id=-1, name="D", lat=0.0, lon=0.0,
        attention_type=AttentionType.INSUMO_REGULAR, demand=0,
    )
    points = [
        DeliveryPoint(
            id=i, name=f"P{i}", lat=0.001, lon=0.001 * (i + 1),
            attention_type=AttentionType.INSUMO_REGULAR, demand=10,
        )
        for i in range(3)
    ]
    # Capacidade 1 << demanda total (30)
    vehicle = Vehicle(id=0, kind="V", capacity=1, max_range_km=100, speed_kmh=30, cost_per_km=1.0)
    dm = build_distance_matrix(points, depot)
    pts_by_id = {p.id: p for p in points}
    sol = VRPSolution(routes=[Route(vehicle_id=0, point_ids=[0, 1, 2])])
    fit, metrics = evaluate_solution(sol, {0: vehicle}, pts_by_id, depot, dm, FitnessConfig())
    assert metrics["capacity_violations"] > 0
    # A penalidade default é 10.000 — fitness deve refletir isso
    assert fit > 10_000


def test_forbidden_type_penalty_works():
    """Veículo que não pode atender o tipo gera penalidade gigante."""
    depot = DeliveryPoint(
        id=-1, name="D", lat=0.0, lon=0.0,
        attention_type=AttentionType.INSUMO_REGULAR, demand=0,
    )
    pt = DeliveryPoint(
        id=0, name="Hormonal", lat=0.01, lon=0.01,
        attention_type=AttentionType.MEDICAMENTO_HORMONAL, demand=1,
    )
    # Moto que NÃO pode levar hormonal
    moto = Vehicle(
        id=0, kind="Moto", capacity=5, max_range_km=50, speed_kmh=40, cost_per_km=1.0,
        allowed_types=(AttentionType.EMERGENCIA_OBSTETRICA,),
    )
    dm = build_distance_matrix([pt], depot)
    sol = VRPSolution(routes=[Route(vehicle_id=0, point_ids=[0])])
    fit, metrics = evaluate_solution(sol, {0: moto}, {0: pt}, depot, dm, FitnessConfig())
    assert metrics["forbidden_visits"] == 1.0
    assert fit > 100_000


def test_priority_penalty_higher_for_emergency():
    """Atrasar uma emergência deve custar muito mais que atrasar insumo regular."""
    depot = DeliveryPoint(
        id=-1, name="D", lat=0.0, lon=0.0,
        attention_type=AttentionType.INSUMO_REGULAR, demand=0,
    )
    # Ponto bem longe para garantir que vai ultrapassar o deadline
    emergency = DeliveryPoint(
        id=0, name="Emerg", lat=2.0, lon=2.0,
        attention_type=AttentionType.EMERGENCIA_OBSTETRICA, demand=1,
    )
    regular = DeliveryPoint(
        id=0, name="Reg", lat=2.0, lon=2.0,
        attention_type=AttentionType.INSUMO_REGULAR, demand=1,
    )
    vehicle = Vehicle(id=0, kind="V", capacity=5, max_range_km=10_000, speed_kmh=30, cost_per_km=1.0)

    dm_e = build_distance_matrix([emergency], depot)
    dm_r = build_distance_matrix([regular], depot)

    sol = VRPSolution(routes=[Route(vehicle_id=0, point_ids=[0])])

    fit_e, m_e = evaluate_solution(sol, {0: vehicle}, {0: emergency}, depot, dm_e, FitnessConfig())
    fit_r, m_r = evaluate_solution(sol, {0: vehicle}, {0: regular}, depot, dm_r, FitnessConfig())

    # A mesma rota física, mas a emergência atrasada custa mais
    assert m_e["priority_delay_score"] > m_r["priority_delay_score"]
