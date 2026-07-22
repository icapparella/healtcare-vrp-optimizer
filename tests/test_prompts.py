"""Testes dos prompts de LLM (manual, roteiro, relatório, Q&A)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.llm.prompts import (
    build_itinerary_prompt,
    build_manual_prompt,
    build_qa_prompt,
    build_summary_prompt,
)
from src.vrp.fitness import FitnessConfig
from src.vrp.models import (
    AttentionType,
    DeliveryPoint,
    Route,
    TimeWindow,
    Vehicle,
    VRPSolution,
    build_distance_matrix,
)


def _make_solution_with_two_types():
    depot = DeliveryPoint(
        id=-1, name="Depósito", lat=-23.55, lon=-46.63,
        attention_type=AttentionType.INSUMO_REGULAR, demand=0, service_time_min=0,
    )
    points = [
        # com time_window e safe_hours preenchidos
        DeliveryPoint(
            id=0, name="Emergência A", lat=-23.56, lon=-46.64,
            attention_type=AttentionType.EMERGENCIA_OBSTETRICA, demand=1,
            service_time_min=10, time_window=TimeWindow(480, 600), safe_hours=(0, 24),
        ),
        # sem time_window nem safe_hours, pra cobrir o branch "None"
        DeliveryPoint(
            id=1, name="Violência B", lat=-23.57, lon=-46.65,
            attention_type=AttentionType.VIOLENCIA_DOMESTICA, demand=1, service_time_min=15,
        ),
    ]
    veh = Vehicle(id=0, kind="Moto", capacity=10, max_range_km=100, speed_kmh=40, cost_per_km=0.5)
    dmat = build_distance_matrix(points, depot)
    sol = VRPSolution(routes=[Route(vehicle_id=0, point_ids=[0, 1])])
    return sol, {p.id: p for p in points}, {veh.id: veh}, depot, dmat


def test_build_manual_prompt_contains_ethical_preamble_and_visits():
    sol, pbid, vbid, depot, dmat = _make_solution_with_two_types()
    system, user = build_manual_prompt(sol, pbid, vbid, depot, dmat, FitnessConfig())
    assert "CONFIDENCIALIDADE" in system
    assert "Emergência A" in user
    assert "emergencia_obstetrica" in user


def test_build_itinerary_prompt_contains_full_route_json():
    sol, pbid, vbid, depot, dmat = _make_solution_with_two_types()
    system, user = build_itinerary_prompt(sol, pbid, vbid, depot, dmat, FitnessConfig())
    assert "ROTEIRO" in system.upper()
    assert '"vehicle"' in user
    assert '"stops"' in user
    assert "Violência B" in user


def test_build_summary_prompt_embeds_metrics():
    metrics = {"total_distance_km": 42.0, "total_cost": 99.9}
    system, user = build_summary_prompt(metrics)
    assert "RELATÓRIO" in system.upper()
    assert "42.0" in user


def test_build_qa_prompt_includes_question_and_route_data():
    sol, pbid, vbid, depot, dmat = _make_solution_with_two_types()
    system, user = build_qa_prompt(
        "qual o próximo atendimento?", sol, pbid, vbid, depot, dmat, FitnessConfig(),
    )
    assert "não informado" in system
    assert "qual o próximo atendimento?" in user
    assert "Dados da rota" in user
