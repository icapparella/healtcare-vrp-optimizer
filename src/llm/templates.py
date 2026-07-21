"""
Fallback pra quando não há API de LLM disponível.

O prompt do usuário sempre vem com um bloco ```json ... ``` estruturado —
a gente extrai esse bloco e monta o texto em português usando templates
fixos.

Não é um LLM, não tem "criatividade" nenhuma. Mas dá pra rodar a demo
offline e manter os testes determinísticos, o que já resolve o problema.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict


def _extract_json(text: str) -> Dict[str, Any]:
    """Extrai o primeiro bloco ```json ... ``` do texto (ou retorna {})."""
    match = re.search(r"```json\s*(.*?)```", text, re.DOTALL)
    if not match:
        return {}
    try:
        return json.loads(match.group(1))
    except json.JSONDecodeError:
        return {}


def template_generate(system_prompt: str, user_prompt: str) -> str:
    """
    Decide o template com base em pistas no system prompt e dados do user.

    Pistas suportadas:
      - "manual de instruções": gera manual operacional por tipo.
      - "roteiro": gera roteiro de visitas.
      - "relatório": gera resumo executivo.
      - "pergunta": responde Q&A simples sobre a rota.
    """
    data = _extract_json(user_prompt)
    sp = system_prompt.lower()
    if "manual" in sp:
        return _manual_template(data)
    if "roteiro" in sp:
        return _itinerary_template(data)
    if "relat" in sp:
        return _summary_template(data)
    if "pergunta" in sp or "qa" in sp:
        return _qa_template(data, user_prompt)
    # default: roteiro
    return _itinerary_template(data)


# ---------------------------------------------------------------------------

def _manual_template(data: Dict[str, Any]) -> str:
    """Manual operacional por tipo de atendimento presente na rota."""
    visits = data.get("visits", [])
    types_present = sorted({v.get("attention_type", "") for v in visits})
    sections = []
    sections.append("# MANUAL OPERACIONAL DE ATENDIMENTO")
    sections.append("")
    sections.append("Este manual descreve as condutas esperadas para cada tipo de")
    sections.append("atendimento previsto na rota de hoje.")
    sections.append("")
    type_protocols = {
        "emergencia_obstetrica": (
            "## Emergência obstétrica",
            "- Comunique o hospital antes da chegada (rádio/telefone).",
            "- Não retarde por outras paradas; este é o atendimento de maior prioridade.",
            "- Verifique sinais vitais da paciente e mantenha registro contínuo.",
            "- Conduza diretamente ao pronto-socorro obstétrico ao final.",
        ),
        "violencia_domestica": (
            "## Caso de violência doméstica",
            "- Confidencialidade total: nunca identifique o motivo da visita em alto-falante ou comunicação por rádio aberta.",
            "- Aborde a paciente em local privado, longe do agressor.",
            "- Tenha em mãos os contatos de delegacia da mulher e abrigo de referência.",
            "- Evite atendimento fora do horário diurno seguro (08h–18h).",
            "- Não fotografe a residência sem autorização explícita.",
        ),
        "medicamento_hormonal": (
            "## Entrega de medicamento hormonal",
            "- Confira a temperatura da caixa térmica ANTES e DEPOIS da entrega.",
            "- Faixa aceitável: 2°C a 8°C. Acima, descarte o lote e registre incidente.",
            "- Solicite assinatura da paciente ou responsável.",
            "- Oriente sobre armazenamento e validade até a próxima reposição.",
        ),
        "pos_parto": (
            "## Visita pós-parto",
            "- Respeite a janela de visita previamente combinada (puerpério é período sensível).",
            "- Pergunte sobre amamentação, sinais de infecção e estado emocional.",
            "- Atenção a sinais de depressão pós-parto: encaminhe ao serviço se necessário.",
            "- Atualize o prontuário com a evolução observada.",
        ),
        "insumo_regular": (
            "## Reposição de insumos regulares",
            "- Confira o checklist da unidade antes de descarregar.",
            "- Registre número de série/lote de cada item entregue.",
        ),
    }
    for t in types_present:
        protocol = type_protocols.get(t)
        if protocol:
            sections.extend(protocol)
            sections.append("")
    sections.append("---")
    sections.append("Em caso de dúvida ou intercorrência, contate a central operacional.")
    return "\n".join(sections)


def _itinerary_template(data: Dict[str, Any]) -> str:
    """Roteiro detalhado de visitas a partir do JSON da rota."""
    routes = data.get("routes", [])
    summary = data.get("summary", {})
    out = ["# ROTEIRO DE VISITAS DO TURNO", ""]
    if summary:
        out.append(
            f"Resumo geral: {summary.get('total_stops', '?')} paradas em "
            f"{summary.get('vehicles_used', '?')} veículos, distância total "
            f"{summary.get('total_distance_km', 0):.1f} km, custo estimado "
            f"R$ {summary.get('total_cost', 0):.2f}."
        )
        out.append("")
    for route in routes:
        vehicle = route.get("vehicle", {})
        out.append(f"## Veículo {vehicle.get('id', '?')} — {vehicle.get('kind', '')}")
        stops = route.get("stops", [])
        if not stops:
            out.append("_Sem paradas no turno._")
            out.append("")
            continue
        out.append(
            f"Distância: {route.get('distance_km', 0):.1f} km | "
            f"Carga total: {route.get('load', 0)} un | "
            f"Duração estimada: {route.get('duration_min', 0):.0f} min"
        )
        out.append("")
        for i, stop in enumerate(stops, 1):
            arr_min = stop.get("arrival_min", 0)
            hh, mm = divmod(int(arr_min), 60)
            out.append(
                f"{i}. **{stop.get('name', '?')}** "
                f"({stop.get('attention_type', '?').replace('_', ' ')})"
            )
            out.append(
                f"   - Chegada estimada: {hh:02d}:{mm:02d} | "
                f"Tempo de atendimento: {stop.get('service_time_min', 0):.0f} min | "
                f"Demanda: {stop.get('demand', 0)} un"
            )
        out.append("")
    return "\n".join(out)


def _summary_template(data: Dict[str, Any]) -> str:
    """Relatório executivo de eficiência da rota."""
    metrics = data.get("metrics", {})
    out = ["# RELATÓRIO DE EFICIÊNCIA — TURNO", ""]
    out.append("## Indicadores principais")
    out.append(f"- Distância total percorrida: {metrics.get('total_distance_km', 0):.2f} km")
    out.append(f"- Custo operacional: R$ {metrics.get('total_cost', 0):.2f}")
    out.append(f"- Pontos não atendidos: {metrics.get('unvisited_points', 0):.0f}")
    out.append(f"- Atrasos em atendimentos prioritários (score): {metrics.get('priority_delay_score', 0):.2f}")
    out.append(f"- Violações de janela de tempo (score): {metrics.get('time_window_score', 0):.2f}")
    out.append(f"- Violações de horário seguro (score): {metrics.get('unsafe_hour_score', 0):.2f}")
    out.append(f"- Violações de capacidade: {metrics.get('capacity_violations', 0):.0f}")
    out.append(f"- Visitas por veículo não autorizado: {metrics.get('forbidden_visits', 0):.0f}")
    out.append("")
    out.append("## Observações")
    if metrics.get("unvisited_points", 0) > 0:
        out.append("- ATENÇÃO: há pontos não cobertos. Considere ampliar a frota ou redistribuir carga.")
    if metrics.get("priority_delay_score", 0) > 0:
        out.append("- ATENÇÃO: atendimentos críticos ultrapassaram o tempo máximo aceitável. Revise a alocação de veículos rápidos para emergências.")
    if metrics.get("priority_delay_score", 0) == 0 and metrics.get("unvisited_points", 0) == 0:
        out.append("- Operação dentro dos parâmetros esperados.")
    return "\n".join(out)


def _qa_template(data: Dict[str, Any], user_prompt: str) -> str:
    """Q&A simples baseado em palavras-chave da pergunta.

    Importante: o matching roda só sobre a pergunta, isolada do restante do
    prompt. `user_prompt` também carrega o JSON completo da rota (para dar
    contexto à LLM de verdade) — se a gente casar a keyword contra o prompt
    inteiro, qualquer pergunta acaba "vendo" palavras que só existem no JSON
    (ex.: "emergencia_obstetrica" aparece no payload de quase toda rota) e
    responde com base nisso em vez da pergunta real.
    """
    question = user_prompt.split("Dados da rota:")[0]
    q = question.lower()
    routes = data.get("routes", [])
    stops = [s for r in routes for s in r.get("stops", [])]
    if "próximo" in q or "proxima" in q or "proximo" in q:
        priority_first = sorted(
            stops, key=lambda s: -_priority_rank(s.get("attention_type", ""))
        )
        if priority_first:
            top = priority_first[0]
            return f"O próximo atendimento prioritário é: {top.get('name')} ({top.get('attention_type', '').replace('_', ' ')})."
        return "Não há atendimentos pendentes."
    if "carregado" in q or "carga" in q:
        with_capacity = [r for r in routes if r.get("vehicle", {}).get("capacity")]
        if with_capacity:
            top = max(with_capacity, key=lambda r: r.get("load", 0) / r["vehicle"]["capacity"])
            pct = 100 * top.get("load", 0) / top["vehicle"]["capacity"]
            return (
                f"O veículo mais carregado é o V{top['vehicle'].get('id')} "
                f"({top['vehicle'].get('kind')}), com {top.get('load', 0)} unidades "
                f"— {pct:.0f}% da capacidade."
            )
        return "Nenhum veículo com carga registrada."
    if "emerg" in q:
        n = sum(1 for s in stops if s.get("attention_type") == "emergencia_obstetrica")
        return f"Há {n} parada(s) classificada(s) como emergência obstétrica no turno."
    if "violência" in q or "violencia" in q:
        n = sum(1 for s in stops if s.get("attention_type") == "violencia_domestica")
        return f"Há {n} parada(s) de atendimento a casos de violência doméstica."
    if "quanto" in q or "distancia" in q or "distância" in q:
        d = sum(r.get("distance_km", 0) for r in routes)
        return f"A distância total estimada do turno é de {d:.2f} km."
    return "Não consegui interpretar a pergunta no modo offline. Use uma LLM real para respostas mais flexíveis."


def _priority_rank(attention_type: str) -> int:
    order = [
        "emergencia_obstetrica",
        "violencia_domestica",
        "medicamento_hormonal",
        "pos_parto",
        "insumo_regular",
    ]
    try:
        return len(order) - order.index(attention_type)
    except ValueError:
        return 0
