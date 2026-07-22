"""Testes para endereços reais, frota custom e roteamento OSRM."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from src.data import (
    SP_LOCATIONS,
    make_real_depot,
    make_real_sp_points,
    make_synthetic_fleet,
)
from src.visualization.routing import get_route_distance_km, get_route_geometry


# ---- Endereços reais SP ----

def test_sp_real_locations_exist():
    """A lista de locais reais deve estar populada com endereços completos."""
    assert len(SP_LOCATIONS) >= 30
    for loc in SP_LOCATIONS:
        assert loc.name
        assert loc.address
        assert loc.neighborhood
        # Coordenadas dentro da grande SP (lat ~ -23, -24; lon ~ -46, -47)
        assert -24.5 < loc.lat < -23.0, f"lat fora de SP: {loc.lat} ({loc.name})"
        assert -47.5 < loc.lon < -46.0, f"lon fora de SP: {loc.lon} ({loc.name})"


def test_real_depot_has_address():
    """Depósito real tem endereço."""
    depot = make_real_depot()
    assert depot.address is not None
    assert "Bela Vista" in depot.address or "Brig" in depot.address


def test_make_real_sp_points_returns_real_coordinates():
    """Pontos reais usam coordenadas dos estabelecimentos cadastrados."""
    points = make_real_sp_points(num_points=10, seed=42)
    assert len(points) == 10

    # Todos os pontos devem ter address preenchido
    for p in points:
        assert p.address is not None
        assert len(p.address) > 5
        # Coordenadas dentro de SP
        assert -24.5 < p.lat < -23.0
        assert -47.5 < p.lon < -46.0


def test_make_real_sp_points_excludes_depot():
    """O depósito não pode aparecer como ponto de atendimento."""
    points = make_real_sp_points(num_points=20, seed=42)
    depot = make_real_depot()
    for p in points:
        # Mesmas coords exatas indicariam que o depot caiu no pool
        assert not (abs(p.lat - depot.lat) < 1e-6 and abs(p.lon - depot.lon) < 1e-6)


# ---- Frota custom ----

def test_synthetic_fleet_custom_counts():
    """Frota SP respeita as contagens passadas."""
    fleet = make_synthetic_fleet(num_motos=3, num_vans_frigo=1, num_veiculo_padrao=2)
    assert len(fleet) == 6
    motos = [v for v in fleet if "Moto" in v.kind]
    vans = [v for v in fleet if "Van" in v.kind]
    pad = [v for v in fleet if "padrão" in v.kind.lower()]
    assert len(motos) == 3
    assert len(vans) == 1
    assert len(pad) == 2


def test_synthetic_fleet_zero_raises():
    """Frota vazia deve gerar erro claro."""
    import pytest
    with pytest.raises(ValueError):
        make_synthetic_fleet(num_motos=0, num_vans_frigo=0, num_veiculo_padrao=0)


def test_fleet_ids_are_sequential():
    """IDs dos veículos devem ser 0..N-1 sem buracos."""
    fleet = make_synthetic_fleet(num_motos=2, num_vans_frigo=2, num_veiculo_padrao=1)
    ids = [v.id for v in fleet]
    assert ids == list(range(len(fleet)))


# ---- OSRM ----

def test_osrm_disabled_returns_input():
    """Com use_osrm=False, retorna exatamente a entrada."""
    coords = [(-23.55, -46.63), (-23.56, -46.65), (-23.57, -46.66)]
    out = get_route_geometry(coords, use_osrm=False)
    assert out == coords


def test_osrm_graceful_fallback_without_network():
    """Sem rede, OSRM cai silenciosamente para linha reta."""
    coords = [(-23.55, -46.63), (-23.56, -46.65)]
    # Com timeout bem curto e URL inválida, força falha rápida
    out = get_route_geometry(coords, use_osrm=True,
                             base_url="https://invalid.osrm.local",
                             timeout=1.0)
    # Deve retornar a entrada como fallback
    assert out == coords


def test_osrm_handles_too_few_points():
    """Com 0 ou 1 ponto, devolve a entrada sem chamar a API."""
    assert get_route_geometry([], use_osrm=True) == []
    assert get_route_geometry([(-23.55, -46.63)], use_osrm=True) == [(-23.55, -46.63)]


class _FakeOsrmResponse:
    def __init__(self, payload: dict):
        self._payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass

    def read(self):
        return json.dumps(self._payload).encode("utf-8")


def test_osrm_geometry_success_returns_full_polyline():
    """Com resposta válida, converte [lon, lat] (GeoJSON) para (lat, lon)."""
    import urllib.request

    payload = {
        "code": "Ok",
        "routes": [{"geometry": {"coordinates": [
            [-46.63, -23.55], [-46.64, -23.56], [-46.65, -23.57],
        ]}}],
    }
    original = urllib.request.urlopen
    urllib.request.urlopen = lambda req, timeout=None: _FakeOsrmResponse(payload)
    try:
        out = get_route_geometry([(-23.55, -46.63), (-23.57, -46.65)], use_osrm=True)
        assert out == [(-23.55, -46.63), (-23.56, -46.64), (-23.57, -46.65)]
    finally:
        urllib.request.urlopen = original


def test_osrm_geometry_handles_no_route_in_response():
    """Resposta sem code='Ok' cai para a entrada original."""
    import urllib.request

    original = urllib.request.urlopen
    urllib.request.urlopen = lambda req, timeout=None: _FakeOsrmResponse({"code": "NoRoute"})
    try:
        coords = [(-23.55, -46.63), (-23.57, -46.65)]
        assert get_route_geometry(coords, use_osrm=True) == coords
    finally:
        urllib.request.urlopen = original


def test_osrm_distance_km_success():
    """get_route_distance_km converte metros (resposta OSRM) para km."""
    import urllib.request

    original = urllib.request.urlopen
    urllib.request.urlopen = lambda req, timeout=None: _FakeOsrmResponse(
        {"code": "Ok", "routes": [{"distance": 12345.0}]}
    )
    try:
        km = get_route_distance_km([(-23.55, -46.63), (-23.57, -46.65)], use_osrm=True)
        assert km == pytest.approx(12.345)
    finally:
        urllib.request.urlopen = original


def test_osrm_distance_km_disabled_or_too_few_points_returns_none():
    assert get_route_distance_km([(-23.55, -46.63)], use_osrm=True) is None
    assert get_route_distance_km(
        [(-23.55, -46.63), (-23.56, -46.64)], use_osrm=False,
    ) is None


def test_osrm_distance_km_network_failure_returns_none():
    km = get_route_distance_km(
        [(-23.55, -46.63), (-23.56, -46.64)], use_osrm=True,
        base_url="https://invalid.osrm.local", timeout=1.0,
    )
    assert km is None
