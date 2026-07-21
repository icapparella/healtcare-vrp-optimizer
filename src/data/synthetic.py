"""
Gerador de dados sintéticos pro cenário de São Paulo.

Depósito no Hospital da Mulher, na Vila Mariana. Pontos de atendimento
espalhados pela região metropolitana (raio ~20 km), com uma distribuição
de tipos pensada pra imitar um dia típico de operação:

  - 10% emergência obstétrica (urgência máxima)
  - 15% violência doméstica (protocolo especial, horário seguro)
  - 25% medicamento hormonal (cadeia fria)
  - 25% pós-parto (janela de visita)
  - 25% insumo regular

Frota mista: 2 motos rápidas pra emergência, 2 vans com câmara fria pra
hormonal, 1 veículo padrão pro resto.
"""

from __future__ import annotations

import random
from typing import List, Optional, Tuple

from ..vrp.models import AttentionType, DeliveryPoint, TimeWindow, Vehicle
from .sp_real_locations import SP_LOCATIONS, SpLocation, get_default_depot


# Depósito: Hospital Pérola Byington (aprox), centro de SP
DEPOT_LAT = -23.5605
DEPOT_LON = -46.6433


def make_depot() -> DeliveryPoint:
    return DeliveryPoint(
        id=-1,  # ID convencional do depósito; não entra na rota
        name="Hospital da Mulher (Depósito)",
        lat=DEPOT_LAT,
        lon=DEPOT_LON,
        attention_type=AttentionType.INSUMO_REGULAR,
        demand=0,
        service_time_min=0.0,
    )


def make_real_depot() -> DeliveryPoint:
    """Depósito em endereço real (Hospital Pérola Byington) com endereço completo."""
    loc = get_default_depot()
    return DeliveryPoint(
        id=-1,
        name=f"{loc.name} (Depósito)",
        lat=loc.lat,
        lon=loc.lon,
        attention_type=AttentionType.INSUMO_REGULAR,
        demand=0,
        service_time_min=0.0,
        address=loc.address,
    )


def make_real_sp_points(
    num_points: int = 25,
    seed: int = 42,
    depot_name: str | None = None,
) -> List[DeliveryPoint]:
    """
    Gera pontos de atendimento em ENDEREÇOS REAIS de SP (hospitais, UBSs,
    centros de referência, casas da mulher).

    Cada ponto tem:
      - Coordenadas reais (do `sp_real_locations.SP_LOCATIONS`)
      - Endereço completo
      - Nome do estabelecimento
      - Tipo de atendimento sorteado conforme a distribuição padrão

    Args:
        num_points: até `len(SP_LOCATIONS) - 1` (excluindo o depósito).
        seed: para reprodutibilidade do sorteio.
        depot_name: nome do estabelecimento a excluir do pool (default: Pérola Byington).
    """
    rng = random.Random(seed)

    # Exclui o depósito do pool (não pode ser ponto de atendimento dele mesmo)
    depot = get_default_depot() if depot_name is None else next(
        (loc for loc in SP_LOCATIONS if loc.name == depot_name), get_default_depot()
    )
    pool = [loc for loc in SP_LOCATIONS if loc.name != depot.name]

    if num_points > len(pool):
        # Permite repetir pontos se o usuário pediu mais que o pool oferece,
        # mas avisa via warning (não força erro — facilita demo)
        import warnings
        warnings.warn(
            f"Pediram {num_points} pontos mas o pool tem só {len(pool)}. "
            f"Alguns endereços serão repetidos (com jitter de coordenadas).",
            UserWarning,
        )

    distribution = [
        (AttentionType.EMERGENCIA_OBSTETRICA, 0.10),
        (AttentionType.VIOLENCIA_DOMESTICA, 0.15),
        (AttentionType.MEDICAMENTO_HORMONAL, 0.25),
        (AttentionType.POS_PARTO, 0.25),
        (AttentionType.INSUMO_REGULAR, 0.25),
    ]

    points: List[DeliveryPoint] = []
    # Embaralha o pool para variar quais locais aparecem em cada seed
    shuffled = list(pool)
    rng.shuffle(shuffled)

    for i in range(num_points):
        loc = shuffled[i % len(shuffled)]
        # Se o ponto está repetindo, adiciona jitter pequeno (~200 m)
        if i >= len(shuffled):
            lat = loc.lat + rng.gauss(0, 0.002)
            lon = loc.lon + rng.gauss(0, 0.002)
            suffix = f" (anexo {i // len(shuffled) + 1})"
        else:
            lat, lon, suffix = loc.lat, loc.lon, ""

        # Sorteia tipo de atendimento conforme distribuição
        r = rng.random()
        cum = 0.0
        chosen = AttentionType.INSUMO_REGULAR
        for t, p in distribution:
            cum += p
            if r <= cum:
                chosen = t
                break

        demand, service_time, tw, safe = _attributes_for_type(chosen, rng)

        # Nome operacional inclui tipo + estabelecimento real
        type_label = {
            AttentionType.EMERGENCIA_OBSTETRICA: "Emergência",
            AttentionType.VIOLENCIA_DOMESTICA: "Visita VD",
            AttentionType.MEDICAMENTO_HORMONAL: "Entrega hormonal",
            AttentionType.POS_PARTO: "Visita pós-parto",
            AttentionType.INSUMO_REGULAR: "Insumo",
        }[chosen]

        friendly = f"{type_label} — {loc.name}{suffix}"

        points.append(
            DeliveryPoint(
                id=i,
                name=friendly,
                lat=lat,
                lon=lon,
                attention_type=chosen,
                demand=demand,
                service_time_min=service_time,
                time_window=tw,
                safe_hours=safe,
                address=f"{loc.address} ({loc.neighborhood})",
            )
        )
    return points


def make_synthetic_points(num_points: int = 20, seed: int = 42) -> List[DeliveryPoint]:
    """
    Gera `num_points` pontos sintéticos ao redor do depósito.

    Distribuição de tipos calibrada para o cenário descrito acima.
    Coordenadas amostradas com ruído gaussiano em torno do depósito.
    """
    rng = random.Random(seed)
    distribution = [
        (AttentionType.EMERGENCIA_OBSTETRICA, 0.10),
        (AttentionType.VIOLENCIA_DOMESTICA, 0.15),
        (AttentionType.MEDICAMENTO_HORMONAL, 0.25),
        (AttentionType.POS_PARTO, 0.25),
        (AttentionType.INSUMO_REGULAR, 0.25),
    ]

    points: List[DeliveryPoint] = []
    for i in range(num_points):
        # Sorteia tipo conforme distribuição
        r = rng.random()
        cum = 0.0
        chosen = AttentionType.INSUMO_REGULAR
        for t, p in distribution:
            cum += p
            if r <= cum:
                chosen = t
                break

        # Coordenadas: gaussiana em torno do depósito (~10 km de desvio)
        lat = DEPOT_LAT + rng.gauss(0, 0.06)
        lon = DEPOT_LON + rng.gauss(0, 0.06)

        # Atributos por tipo
        demand, service_time, tw, safe = _attributes_for_type(chosen, rng)

        points.append(
            DeliveryPoint(
                id=i,
                name=_friendly_name(i, chosen),
                lat=lat,
                lon=lon,
                attention_type=chosen,
                demand=demand,
                service_time_min=service_time,
                time_window=tw,
                safe_hours=safe,
            )
        )
    return points


def _attributes_for_type(
    t: AttentionType, rng: random.Random
) -> Tuple[int, float, "TimeWindow | None", "Tuple[int, int] | None"]:
    """Retorna (demand, service_time, time_window, safe_hours) calibrados por tipo."""
    if t == AttentionType.EMERGENCIA_OBSTETRICA:
        return 1, 5.0, None, None  # urgência: sem janela, atende em qualquer hora
    if t == AttentionType.VIOLENCIA_DOMESTICA:
        # Atendimento domiciliar — restrito a horário diurno por segurança
        return 1, 30.0, None, (8, 18)
    if t == AttentionType.MEDICAMENTO_HORMONAL:
        # Carga maior + janela apertada (cadeia fria)
        return 3, 10.0, TimeWindow(start_min=480, end_min=720), None  # 08h–12h
    if t == AttentionType.POS_PARTO:
        # Janela de visita típica
        return 2, 25.0, TimeWindow(start_min=540, end_min=900), (8, 18)  # 09h–15h
    # Insumo regular
    return rng.randint(2, 5), 15.0, None, None


def _friendly_name(i: int, t: AttentionType) -> str:
    """Nome humano amigável para uso pela LLM nos relatórios."""
    names = {
        AttentionType.EMERGENCIA_OBSTETRICA: f"Emergência Obstétrica #{i:03d}",
        AttentionType.VIOLENCIA_DOMESTICA: f"Atendimento Domiciliar #{i:03d}",
        AttentionType.MEDICAMENTO_HORMONAL: f"Entrega Hormonal #{i:03d}",
        AttentionType.POS_PARTO: f"Visita Pós-parto #{i:03d}",
        AttentionType.INSUMO_REGULAR: f"Reposição de Insumos #{i:03d}",
    }
    return names[t]


def make_synthetic_fleet(
    num_motos: int = 2,
    num_vans_frigo: int = 2,
    num_veiculo_padrao: int = 1,
) -> List[Vehicle]:
    """
    Frota mista configurável para o cenário SP.

    Args:
        num_motos: motos-emergência (cap 4, autonomia 80 km, 45 km/h).
                   Autorizadas para emergência, violência doméstica, pós-parto.
        num_vans_frigo: vans frigoríficas (cap 20, autonomia 200 km, 30 km/h).
                        Autorizadas para hormonais, pós-parto, insumos.
        num_veiculo_padrao: veículos-padrão (cap 30, autonomia 250 km, 35 km/h).
                            Sem restrição de tipo.
    """
    fleet: List[Vehicle] = []
    next_id = 0

    for _ in range(num_motos):
        fleet.append(Vehicle(
            id=next_id, kind="Moto-emergência",
            capacity=4, max_range_km=80.0, speed_kmh=45.0, cost_per_km=1.20,
            allowed_types=(
                AttentionType.EMERGENCIA_OBSTETRICA,
                AttentionType.VIOLENCIA_DOMESTICA,
                AttentionType.POS_PARTO,
            ),
        ))
        next_id += 1

    for _ in range(num_vans_frigo):
        fleet.append(Vehicle(
            id=next_id, kind="Van-frigorífica",
            capacity=20, max_range_km=200.0, speed_kmh=30.0, cost_per_km=2.50,
            allowed_types=(
                AttentionType.MEDICAMENTO_HORMONAL,
                AttentionType.POS_PARTO,
                AttentionType.INSUMO_REGULAR,
            ),
        ))
        next_id += 1

    for _ in range(num_veiculo_padrao):
        fleet.append(Vehicle(
            id=next_id, kind="Veículo-padrão",
            capacity=30, max_range_km=250.0, speed_kmh=35.0, cost_per_km=1.80,
            allowed_types=None,
        ))
        next_id += 1

    if not fleet:
        raise ValueError("A frota não pode estar vazia. Configure ao menos 1 veículo.")

    return fleet
