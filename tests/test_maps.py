"""Testes de visualização de mapas — folium (interativo) e matplotlib (fallback estático)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")

import pytest

import src.visualization.maps as maps_mod
from src.visualization.maps import (
    build_folium_map,
    plot_comparison_bar,
    plot_convergence,
    plot_routes_on_map,
)
from src.vrp.ga import GAConfig, GAResult, GenerationLog
from src.vrp.models import (
    AttentionType,
    DeliveryPoint,
    Route,
    TimeWindow,
    Vehicle,
    VRPSolution,
)


def _make_small_solution():
    depot = DeliveryPoint(
        id=-1, name="Depósito Central", lat=-23.55, lon=-46.63,
        attention_type=AttentionType.INSUMO_REGULAR, demand=0, service_time_min=0,
    )
    points = [
        DeliveryPoint(
            id=0, name="Emergência A", lat=-23.56, lon=-46.64,
            attention_type=AttentionType.EMERGENCIA_OBSTETRICA, demand=1,
            service_time_min=10, time_window=TimeWindow(480, 600),
        ),
        DeliveryPoint(
            id=1, name="Violência B", lat=-23.57, lon=-46.65,
            attention_type=AttentionType.VIOLENCIA_DOMESTICA, demand=1,
            service_time_min=15, safe_hours=(8, 18), address="Rua X, 50",
        ),
    ]
    veh = Vehicle(id=0, kind="Moto", capacity=10, max_range_km=100, speed_kmh=40, cost_per_km=0.5)
    sol = VRPSolution(routes=[Route(vehicle_id=0, point_ids=[0, 1])])
    return sol, {p.id: p for p in points}, {veh.id: veh}, depot


def test_build_folium_map_returns_map_with_routes_and_legend():
    sol, pbid, vbid, depot = _make_small_solution()
    m = build_folium_map(sol, pbid, vbid, depot)
    assert m.__class__.__name__ == "Map"
    html = m.get_root().render()
    assert "Tipo de atendimento" in html


def test_build_folium_map_raises_without_folium(monkeypatch):
    monkeypatch.setattr(maps_mod, "_HAS_FOLIUM", False)
    sol, pbid, vbid, depot = _make_small_solution()
    with pytest.raises(RuntimeError):
        build_folium_map(sol, pbid, vbid, depot)


def test_build_folium_map_with_osrm_uses_route_geometry(monkeypatch):
    sol, pbid, vbid, depot = _make_small_solution()

    def fake_geometry(coords, use_osrm=False, **kw):
        out = []
        for c in coords:
            out.append(c)
            out.append(c)
        return out

    monkeypatch.setattr("src.visualization.routing.get_route_geometry", fake_geometry)
    m = build_folium_map(sol, pbid, vbid, depot, use_osrm=True)
    assert m.__class__.__name__ == "Map"


def test_plot_routes_on_map_saves_html_with_folium(tmp_path):
    sol, pbid, vbid, depot = _make_small_solution()
    out = plot_routes_on_map(sol, pbid, vbid, depot, tmp_path / "map.html")
    assert out.exists()


def test_plot_routes_on_map_static_fallback_without_folium(monkeypatch, tmp_path):
    monkeypatch.setattr(maps_mod, "_HAS_FOLIUM", False)
    sol, pbid, vbid, depot = _make_small_solution()
    out = plot_routes_on_map(sol, pbid, vbid, depot, tmp_path / "map.html")
    assert out.exists()
    assert out.with_suffix(".png").exists()
    assert "Rotas otimizadas" in out.read_text(encoding="utf-8")


def test_plot_convergence_saves_png_and_show_is_noop(tmp_path):
    history = [
        GenerationLog(generation=i, best_fitness=100 - i, mean_fitness=110 - i,
                      std_fitness=5.0, elapsed_s=0.01)
        for i in range(5)
    ]
    result = GAResult(best_genome=None, best_solution=VRPSolution(), best_fitness=95,
                       best_metrics={}, history=history, config=GAConfig(generations=5))
    out = plot_convergence(result, output_path=tmp_path / "conv.png", show=True)
    assert out.exists()


def test_plot_convergence_without_output_returns_none():
    history = [GenerationLog(generation=0, best_fitness=1, mean_fitness=1,
                              std_fitness=0, elapsed_s=0.0)]
    result = GAResult(best_genome=None, best_solution=VRPSolution(), best_fitness=1,
                       best_metrics={}, history=history)
    assert plot_convergence(result) is None


def test_plot_comparison_bar_creates_figure(tmp_path):
    comparisons = [
        {"name": "GA", "total_distance_km": 100, "total_cost": 200,
         "fitness": 5, "priority_delay_score": 0},
        {"name": "NN", "total_distance_km": 150, "total_cost": 300,
         "fitness": 500, "priority_delay_score": 10},
    ]
    out = plot_comparison_bar(comparisons, tmp_path / "cmp.png")
    assert out.exists()
