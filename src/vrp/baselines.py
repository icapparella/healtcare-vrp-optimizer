"""
Duas heurísticas simples, para servir de comparação com o GA.

Nearest Neighbor: cada veículo sempre pega o ponto não visitado mais perto
da sua posição atual, em rodízio entre os veículos. É a heurística mais
simples possível pra TSP.

Priority-First: ordena todos os pontos por prioridade e distribui em
fatias iguais entre os veículos. Atende emergência primeiro, mas ignora
geografia por completo.

"""

from __future__ import annotations

from typing import Dict, List

from .models import DeliveryPoint, Route, Vehicle, VRPSolution


def nearest_neighbor_solution(
    points: List[DeliveryPoint],
    vehicles: List[Vehicle],
    distance_matrix: List[List[float]],
) -> VRPSolution:
    """
    Constrói uma solução via nearest neighbor com round-robin entre veículos.

    Distribui os pontos entre veículos: o veículo 0 pega o ponto mais
    próximo do depósito, depois o ponto mais próximo daquele; o veículo 1
    pega o próximo mais próximo do depósito entre os restantes; e assim
    por diante.
    """
    n = len(points)
    unvisited = set(range(n))
    routes: List[Route] = [Route(vehicle_id=v.id) for v in vehicles]

    # Atribui pontos em rodadas. Em cada rodada, cada veículo pega o
    # ponto não visitado mais próximo da sua última posição.
    current_idx_per_vehicle = [0] * len(vehicles)  # idx 0 = depósito

    while unvisited:
        progressed = False
        for vi, vehicle in enumerate(vehicles):
            if not unvisited:
                break
            cur_idx = current_idx_per_vehicle[vi]
            nearest = min(unvisited, key=lambda pid: distance_matrix[cur_idx][pid + 1])
            routes[vi].point_ids.append(nearest)
            current_idx_per_vehicle[vi] = nearest + 1
            unvisited.discard(nearest)
            progressed = True
        if not progressed:
            break  

    return VRPSolution(routes=routes)


def priority_first_solution(
    points: List[DeliveryPoint],
    vehicles: List[Vehicle],
) -> VRPSolution:
    """
    Ordena pontos por prioridade decrescente e divide em fatias iguais.

    Ignora geografia, mas garante que emergências sejam visitadas primeiro
    em cada rota.
    """
    sorted_points = sorted(
        points,
        key=lambda p: p.attention_type.priority_weight,
        reverse=True,
    )
    routes: List[Route] = [Route(vehicle_id=v.id) for v in vehicles]
    n_vehicles = len(vehicles)
    for i, pt in enumerate(sorted_points):
        routes[i % n_vehicles].point_ids.append(pt.id)
    return VRPSolution(routes=routes)
