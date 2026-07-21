"""
Modelos de domínio para o problema de roteirização de veículos
voltado ao atendimento especializado em saúde da mulher.

Este módulo define as estruturas de dados (dataclasses) usadas em
todo o projeto: tipos de atendimento, pontos de entrega/atendimento,
veículos e a representação de uma solução (conjunto de rotas).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Tuple
import math


class AttentionType(str, Enum):
    """
    Tipos de atendimento priorizados no contexto da saúde da mulher.

    A ordem dos valores reflete a prioridade clínica (do mais ao menos
    urgente). É usada pela função de fitness para penalizar atrasos em
    atendimentos críticos com peso muito maior.
    """

    EMERGENCIA_OBSTETRICA = "emergencia_obstetrica"   # Prioridade máxima
    VIOLENCIA_DOMESTICA = "violencia_domestica"       # Protocolo especial
    MEDICAMENTO_HORMONAL = "medicamento_hormonal"     # Temperatura controlada
    POS_PARTO = "pos_parto"                           # Janelas de tempo
    INSUMO_REGULAR = "insumo_regular"                 # Rotina

    @property
    def priority_weight(self) -> float:
        """Peso de prioridade usado na função de fitness (maior = mais urgente)."""
        weights = {
            AttentionType.EMERGENCIA_OBSTETRICA: 100.0,
            AttentionType.VIOLENCIA_DOMESTICA: 80.0,
            AttentionType.MEDICAMENTO_HORMONAL: 50.0,
            AttentionType.POS_PARTO: 30.0,
            AttentionType.INSUMO_REGULAR: 10.0,
        }
        return weights[self]

    @property
    def max_response_time_min(self) -> float:
        """Tempo máximo (minutos) considerado aceitável até o atendimento."""
        limits = {
            AttentionType.EMERGENCIA_OBSTETRICA: 30.0,
            AttentionType.VIOLENCIA_DOMESTICA: 60.0,
            AttentionType.MEDICAMENTO_HORMONAL: 120.0,
            AttentionType.POS_PARTO: 180.0,
            AttentionType.INSUMO_REGULAR: 480.0,
        }
        return limits[self]


@dataclass(frozen=True)
class TimeWindow:
    """Janela de tempo (minutos a partir da meia-noite) aceitável para visita."""

    start_min: float
    end_min: float

    def contains(self, t: float) -> bool:
        return self.start_min <= t <= self.end_min

    def early_minutes(self, t: float) -> float:
        """Minutos de antecipação (se chegou antes de start_min) — senão 0."""
        return max(0.0, self.start_min - t)

    def late_minutes(self, t: float) -> float:
        """Minutos de atraso (se chegou depois de end_min) — senão 0."""
        return max(0.0, t - self.end_min)

    def penalty(self, t: float) -> float:
        """Retorna o desvio absoluto (compat. retroativa).
        Para uma fitness com pesos distintos, prefira `early_minutes` e
        `late_minutes`."""
        return self.early_minutes(t) + self.late_minutes(t)


@dataclass(frozen=True)
class DeliveryPoint:
    """
    Um ponto de atendimento/entrega.

    - id: índice inteiro único.
    - name: rótulo legível (usado pela LLM).
    - lat / lon: coordenadas geográficas.
    - attention_type: tipo de atendimento (define prioridade).
    - demand: unidades de carga consumidas pelo veículo neste ponto.
    - service_time_min: tempo de permanência no local (em minutos).
    - time_window: janela horária preferencial (None = sem restrição).
    - safe_hours: faixa de horas considerada segura para entregas domiciliares.
    - address: endereço completo legível (opcional, usado em cenários reais).
    """

    id: int
    name: str
    lat: float
    lon: float
    attention_type: AttentionType
    demand: int = 1
    service_time_min: float = 15.0
    time_window: Optional[TimeWindow] = None
    safe_hours: Optional[Tuple[int, int]] = None  # (hora_inicio, hora_fim) — domiciliar
    address: Optional[str] = None                 # endereço operacional (cenário real)


@dataclass(frozen=True)
class Vehicle:
    """
    Um veículo da frota.

    - id: identificador.
    - kind: rótulo (moto, van, drone, ...) — usado pela LLM nas instruções.
    - capacity: carga máxima (em unidades).
    - max_range_km: autonomia máxima por rota.
    - speed_kmh: velocidade média.
    - cost_per_km: custo operacional por km.
    - allowed_types: tipos de atendimento permitidos (None = todos).
    """

    id: int
    kind: str
    capacity: int
    max_range_km: float
    speed_kmh: float
    cost_per_km: float
    allowed_types: Optional[Tuple[AttentionType, ...]] = None

    def can_serve(self, point: DeliveryPoint) -> bool:
        if self.allowed_types is None:
            return True
        return point.attention_type in self.allowed_types


@dataclass
class Route:
    """Sequência ordenada de pontos atendidos por um veículo, começando e terminando no depósito."""

    vehicle_id: int
    point_ids: List[int] = field(default_factory=list)  # sem incluir o depósito

    def total_stops(self) -> int:
        return len(self.point_ids)


@dataclass
class VRPSolution:
    """
    Solução do VRP: um conjunto de rotas, uma por veículo utilizado.

    Esta é a representação fenotípica. A representação genotípica
    (usada pelo GA) está em `genome.py`.
    """

    routes: List[Route] = field(default_factory=list)
    fitness: float = float("inf")
    metrics: dict = field(default_factory=dict)


# --- Funções utilitárias ----------------------------------------------------

EARTH_RADIUS_KM = 6371.0


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Distância de Haversine (km) entre dois pontos geográficos.

    Usamos Haversine em vez de Euclidiana porque os dados sintéticos
    usam coordenadas lat/lon reais (região de São Paulo).
    """
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


def build_distance_matrix(points: List[DeliveryPoint], depot: DeliveryPoint) -> List[List[float]]:
    """
    Constrói a matriz de distâncias (km) entre depósito e todos os pontos.

    Convenção: índice 0 é o depósito. Os pontos vêm a partir do índice 1
    na ordem da lista `points`.
    """
    all_points = [depot] + list(points)
    n = len(all_points)
    matrix = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            d = haversine_km(all_points[i].lat, all_points[i].lon, all_points[j].lat, all_points[j].lon)
            matrix[i][j] = d
            matrix[j][i] = d
    return matrix
