"""
Prompt engineering pro domínio de saúde da mulher.

Cada função aqui devolve (system_prompt, user_prompt) prontos pro
LLMClient. Os prompts carregam contexto do domínio (particularidades de
gravidez, pós-parto, violência doméstica), evitam linguagem clínica fria
em temas delicados, e instruem a LLM a nunca expor o motivo de um
atendimento em canal aberto.

O prompt do usuário sempre traz um bloco ```json``` com os dados da
rota/parada — isso segura a alucinação, porque a LLM trabalha em cima de
fatos verificáveis, não de nomes que ela mesma inventou.
"""

from __future__ import annotations

import json
from typing import Dict, List, Tuple

from ..vrp.fitness import FitnessConfig, evaluate_route
from ..vrp.models import DeliveryPoint, Vehicle, VRPSolution


# Diretrizes éticas que aparecem em TODOS os system prompts
ETHICAL_PREAMBLE = """\
Diretrizes obrigatórias para todas as respostas:

1. CONFIDENCIALIDADE: nunca exponha o motivo clínico de uma visita em
   comunicações abertas (rádio, planilhas compartilhadas). Use códigos
   neutros como "atendimento social" ou "visita programada" quando
   apropriado.

2. SENSIBILIDADE: ao tratar de violência doméstica, pós-parto e
   emergências obstétricas, use linguagem respeitosa, sem julgamento e
   centrada no cuidado da paciente.

3. SEGURANÇA: priorize sempre a segurança física e psicológica das
   pacientes e da equipe. Aponte explicitamente quando uma orientação
   envolver risco (entrega noturna, área de risco, paciente em
   situação vulnerável).

4. NÃO INVENTE: trabalhe apenas com os dados fornecidos no JSON.
   Se uma informação não estiver presente, diga "não informado" em vez
   de inferir.
"""


def _solution_to_dict(
    solution: VRPSolution,
    points_by_id: Dict[int, DeliveryPoint],
    vehicles_by_id: Dict[int, Vehicle],
    depot: DeliveryPoint,
    distance_matrix: List[List[float]],
    fitness_config: FitnessConfig,
) -> Dict:
    """Serializa a solução em um dicionário compacto, pronto para o JSON do prompt."""
    routes_data = []
    total_dist = 0.0
    total_cost = 0.0
    total_stops = 0
    vehicles_used = 0
    for route in solution.routes:
        if not route.point_ids:
            continue
        vehicles_used += 1
        vehicle = vehicles_by_id[route.vehicle_id]
        ev = evaluate_route(route, vehicle, points_by_id, depot, distance_matrix, fitness_config)
        stops = []
        for pid, arrival in zip(route.point_ids, ev.arrival_times):
            pt = points_by_id[pid]
            stops.append({
                "id": pt.id,
                "name": pt.name,
                "attention_type": pt.attention_type.value,
                "lat": round(pt.lat, 5),
                "lon": round(pt.lon, 5),
                "demand": pt.demand,
                "service_time_min": pt.service_time_min,
                "arrival_min": round(arrival, 1),
                "time_window": (
                    [pt.time_window.start_min, pt.time_window.end_min]
                    if pt.time_window else None
                ),
                "safe_hours": list(pt.safe_hours) if pt.safe_hours else None,
            })
        routes_data.append({
            "vehicle": {
                "id": vehicle.id,
                "kind": vehicle.kind,
                "capacity": vehicle.capacity,
                "max_range_km": vehicle.max_range_km,
            },
            "distance_km": round(ev.distance_km, 2),
            "duration_min": round(ev.duration_min, 1),
            "load": ev.load,
            "stops": stops,
        })
        total_dist += ev.distance_km
        total_cost += ev.operational_cost
        total_stops += len(stops)
    return {
        "summary": {
            "total_stops": total_stops,
            "vehicles_used": vehicles_used,
            "total_distance_km": round(total_dist, 2),
            "total_cost": round(total_cost, 2),
        },
        "routes": routes_data,
    }


def build_manual_prompt(
    solution: VRPSolution,
    points_by_id: Dict[int, DeliveryPoint],
    vehicles_by_id: Dict[int, Vehicle],
    depot: DeliveryPoint,
    distance_matrix: List[List[float]],
    fitness_config: FitnessConfig,
) -> Tuple[str, str]:
    """Prompt para gerar manual operacional para a equipe."""
    system = (
        "Você é um especialista em saúde da mulher e logística hospitalar. "
        "Gere um MANUAL DE INSTRUÇÕES prático e portátil para a equipe de "
        "transporte que executará a rota descrita. O manual deve cobrir os "
        "protocolos específicos de cada tipo de atendimento presente na "
        "rota, com ênfase em segurança, confidencialidade e cuidado.\n\n"
        + ETHICAL_PREAMBLE
    )
    data = _solution_to_dict(
        solution, points_by_id, vehicles_by_id, depot, distance_matrix, fitness_config
    )
    # Achatamos a lista de visitas para a LLM enxergar os tipos presentes
    visits = [s for r in data["routes"] for s in r["stops"]]
    payload = {"visits": visits}
    user = (
        "Gere o manual operacional com base nos atendimentos previstos a seguir. "
        "Inclua uma seção por tipo de atendimento presente.\n\n"
        f"```json\n{json.dumps(payload, ensure_ascii=False, indent=2)}\n```"
    )
    return system, user


def build_itinerary_prompt(
    solution: VRPSolution,
    points_by_id: Dict[int, DeliveryPoint],
    vehicles_by_id: Dict[int, Vehicle],
    depot: DeliveryPoint,
    distance_matrix: List[List[float]],
    fitness_config: FitnessConfig,
) -> Tuple[str, str]:
    """Prompt para gerar o roteiro detalhado de visitas."""
    system = (
        "Você é um(a) coordenador(a) de logística hospitalar. Gere um "
        "ROTEIRO DE VISITAS legível e prático para a equipe operacional, "
        "transformando a sequência numérica de paradas em uma sequência "
        "de instruções claras, com horários estimados, ordem de visita e "
        "informações relevantes para cada parada.\n\n"
        + ETHICAL_PREAMBLE
    )
    data = _solution_to_dict(
        solution, points_by_id, vehicles_by_id, depot, distance_matrix, fitness_config
    )
    user = (
        "Gere o roteiro com base nos dados a seguir. Para cada veículo, "
        "liste as paradas em ordem com horário estimado de chegada, tipo de "
        "atendimento e ações esperadas. Termine com um resumo de turno.\n\n"
        f"```json\n{json.dumps(data, ensure_ascii=False, indent=2)}\n```"
    )
    return system, user


def build_summary_prompt(metrics: Dict[str, float]) -> Tuple[str, str]:
    """Prompt para gerar relatório executivo de eficiência."""
    system = (
        "Você é um(a) analista de operações de saúde. Gere um RELATÓRIO "
        "EXECUTIVO sucinto (até 250 palavras) sobre a eficiência do turno, "
        "destacando indicadores principais e propondo ajustes operacionais "
        "se necessário.\n\n"
        + ETHICAL_PREAMBLE
    )
    payload = {"metrics": metrics}
    user = (
        "Gere o relatório executivo com base nas métricas a seguir.\n\n"
        f"```json\n{json.dumps(payload, ensure_ascii=False, indent=2)}\n```"
    )
    return system, user


def build_qa_prompt(
    question: str,
    solution: VRPSolution,
    points_by_id: Dict[int, DeliveryPoint],
    vehicles_by_id: Dict[int, Vehicle],
    depot: DeliveryPoint,
    distance_matrix: List[List[float]],
    fitness_config: FitnessConfig,
) -> Tuple[str, str]:
    """Prompt para Q&A sobre a rota."""
    system = (
        "Você é um(a) assistente que responde perguntas sobre a rota "
        "logística do turno. Responda apenas com base nos dados fornecidos. "
        "Se a informação não estiver disponível, diga 'não informado'.\n\n"
        + ETHICAL_PREAMBLE
    )
    data = _solution_to_dict(
        solution, points_by_id, vehicles_by_id, depot, distance_matrix, fitness_config
    )
    user = (
        f"Pergunta: {question}\n\n"
        f"Dados da rota:\n```json\n{json.dumps(data, ensure_ascii=False, indent=2)}\n```"
    )
    return system, user
