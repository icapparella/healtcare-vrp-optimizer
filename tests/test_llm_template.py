"""Testes do cliente LLM em modo template (offline, determinístico)."""

import json

from src.llm import LLMClient, LLMConfig
from src.llm.templates import template_generate


def test_template_extracts_json_and_generates_itinerary():
    payload = {
        "summary": {"total_stops": 3, "vehicles_used": 1, "total_distance_km": 10.5, "total_cost": 25.0},
        "routes": [{
            "vehicle": {"id": 0, "kind": "Moto"},
            "distance_km": 10.5,
            "duration_min": 45,
            "load": 3,
            "stops": [
                {"name": "Emergência X", "attention_type": "emergencia_obstetrica",
                 "arrival_min": 510, "service_time_min": 5, "demand": 1},
            ],
        }],
    }
    user = f"Gere o roteiro.\n```json\n{json.dumps(payload)}\n```"
    out = template_generate("Gere um roteiro de visitas", user)
    assert "ROTEIRO" in out.upper()
    assert "Emergência X" in out


def test_template_manual_includes_protocol_for_each_type():
    payload = {"visits": [
        {"attention_type": "emergencia_obstetrica"},
        {"attention_type": "violencia_domestica"},
    ]}
    user = f"Gere o manual.\n```json\n{json.dumps(payload)}\n```"
    out = template_generate("Gere um manual de instruções", user)
    assert "Emergência obstétrica" in out
    assert "violência doméstica" in out.lower()
    assert "Confidencialidade" in out


def test_llm_client_template_mode():
    """LLMClient com provider=template não exige rede nem chave API."""
    client = LLMClient(LLMConfig(provider="template"))
    assert client.effective_provider == "template"
    out = client.generate(
        "Gere um relatório de eficiência",
        '```json\n{"metrics": {"total_distance_km": 12.0, "total_cost": 30.0, "points_served": 5, "unvisited_points": 0, "priority_delay_score": 0, "time_window_score": 0}}\n```',
    )
    assert "RELATÓRIO" in out.upper()
