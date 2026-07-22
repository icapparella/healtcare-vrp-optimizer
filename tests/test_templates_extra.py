"""Testes adicionais do fallback offline (templates) — branches não cobertos em
test_llm_template.py: extração de JSON malformado, os 5 protocolos do manual,
o dispatch de Q&A e as observações do relatório executivo."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from src.llm.templates import _extract_json, template_generate


def test_extract_json_returns_empty_dict_without_code_block():
    assert _extract_json("texto sem nenhum bloco json") == {}


def test_extract_json_returns_empty_dict_on_invalid_json():
    assert _extract_json("```json\n{isso não é json válido\n```") == {}


def test_manual_template_covers_all_five_attention_types():
    payload = {"visits": [
        {"attention_type": "emergencia_obstetrica"},
        {"attention_type": "violencia_domestica"},
        {"attention_type": "medicamento_hormonal"},
        {"attention_type": "pos_parto"},
        {"attention_type": "insumo_regular"},
    ]}
    user = f"Gere o manual.\n```json\n{json.dumps(payload)}\n```"
    out = template_generate("Gere um manual de instruções", user)
    assert "Emergência obstétrica" in out
    assert "violência doméstica" in out.lower()
    assert "medicamento hormonal" in out.lower()
    assert "pós-parto" in out.lower()
    assert "insumos regulares" in out.lower()


ROUTE_PAYLOAD = {
    "routes": [
        {
            "vehicle": {"id": 0, "kind": "Moto", "capacity": 10},
            "distance_km": 12.5,
            "load": 8,
            "stops": [
                {"name": "Emergência A", "attention_type": "emergencia_obstetrica"},
                {"name": "Violência B", "attention_type": "violencia_domestica"},
            ],
        },
    ],
}


@pytest.mark.parametrize("question,expected_snippet", [
    ("Qual o próximo atendimento prioritário?", "próximo atendimento prioritário"),
    ("Qual veículo está mais carregado?", "mais carregado"),
    ("Quantas emergências temos?", "emergência obstétrica"),
    ("Há casos de violência doméstica?", "violência doméstica"),
    ("Quanto de distância a rota tem?", "distância total"),
    ("Isso não bate com nenhuma palavra-chave conhecida", "não consegui interpretar"),
])
def test_qa_template_handles_common_questions(question, expected_snippet):
    user = f"{question}\n\nDados da rota:\n```json\n{json.dumps(ROUTE_PAYLOAD)}\n```"
    out = template_generate("Responda a pergunta do usuário", user)
    assert expected_snippet.lower() in out.lower()


def test_qa_template_next_priority_without_pending_stops():
    empty_payload = {"routes": [{"vehicle": {"id": 0}, "stops": []}]}
    user = f"Qual o próximo atendimento?\n\nDados da rota:\n```json\n{json.dumps(empty_payload)}\n```"
    out = template_generate("Responda a pergunta do usuário", user)
    assert "não há atendimentos pendentes" in out.lower()


@pytest.mark.parametrize("metrics,expected_snippet", [
    ({"unvisited_points": 2, "priority_delay_score": 0}, "não cobertos"),
    ({"unvisited_points": 0, "priority_delay_score": 5}, "tempo máximo aceitável"),
    ({"unvisited_points": 0, "priority_delay_score": 0}, "dentro dos parâmetros"),
])
def test_summary_template_observations(metrics, expected_snippet):
    user = f"Gere o relatório.\n```json\n{json.dumps({'metrics': metrics})}\n```"
    out = template_generate("Gere um relatório de eficiência", user)
    assert expected_snippet.lower() in out.lower()
