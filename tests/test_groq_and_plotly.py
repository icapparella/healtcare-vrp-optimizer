"""Testes do provider Groq, do incentivo à paralelização no fitness, e do mapa Plotly."""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from src.data import make_real_depot, make_real_sp_points, make_synthetic_fleet
from src.llm.client import LLMClient, LLMConfig
from src.vrp.fitness import FitnessConfig
from src.vrp.ga import GAConfig, run_ga
from src.vrp.models import build_distance_matrix


# ---------- Incentivo à paralelização (elapsed_time_weight) ----------

def test_elapsed_time_weight_penalizes_late_service():
    """Com elapsed_time_weight > 0, atender uma emergência tarde piora o fitness."""
    from src.vrp.fitness import FitnessConfig, evaluate_solution
    from src.vrp.models import (
        AttentionType, DeliveryPoint, Route, Vehicle, VRPSolution, build_distance_matrix,
    )

    # Cenário: 1 emergência, 1 veículo. Testar 2 rotas com o mesmo ponto mas
    # com diferente tempo até chegar (adicionando pontos intermediários).
    depot = DeliveryPoint(
        id=-1, name='D', lat=-23.55, lon=-46.63,
        attention_type=AttentionType.INSUMO_REGULAR, demand=0, service_time_min=0,
    )
    emerg = DeliveryPoint(
        id=0, name='E', lat=-23.60, lon=-46.68,
        attention_type=AttentionType.EMERGENCIA_OBSTETRICA, demand=1, service_time_min=15,
    )
    distractor = DeliveryPoint(
        id=1, name='D', lat=-23.65, lon=-46.60,
        attention_type=AttentionType.INSUMO_REGULAR, demand=1, service_time_min=15,
    )
    veh = Vehicle(id=0, kind='Padrão', capacity=10, max_range_km=200,
                  speed_kmh=40, cost_per_km=1.0)
    points = [emerg, distractor]
    dmat = build_distance_matrix(points, depot)

    # Rota 1: emergência PRIMEIRO (chegada rápida)
    sol_fast = VRPSolution(routes=[Route(vehicle_id=0, point_ids=[0, 1])])
    # Rota 2: distractor primeiro, emergência DEPOIS (chegada tardia)
    sol_slow = VRPSolution(routes=[Route(vehicle_id=0, point_ids=[1, 0])])

    pbid = {p.id: p for p in points}
    vbid = {veh.id: veh}
    cfg = FitnessConfig()

    fit_fast, _ = evaluate_solution(sol_fast, vbid, pbid, depot, dmat, cfg)
    fit_slow, _ = evaluate_solution(sol_slow, vbid, pbid, depot, dmat, cfg)

    # Atender emergência primeiro deve ser MELHOR (fitness menor)
    assert fit_fast < fit_slow, (
        f'esperava fit_fast ({fit_fast}) < fit_slow ({fit_slow}) — '
        'o incentivo à paralelização não está funcionando'
    )


def test_elapsed_time_weight_zero_recovers_old_behavior():
    """Com elapsed_time_weight=0, o fitness volta a ignorar tempo dentro do prazo."""
    from src.vrp.fitness import FitnessConfig, evaluate_solution
    from src.vrp.models import (
        AttentionType, DeliveryPoint, Route, Vehicle, VRPSolution, build_distance_matrix,
    )

    depot = DeliveryPoint(
        id=-1, name='D', lat=-23.55, lon=-46.63,
        attention_type=AttentionType.INSUMO_REGULAR, demand=0, service_time_min=0,
    )
    # Ponto próximo, atendimento em muito menos que o max_response_time (30min)
    p1 = DeliveryPoint(
        id=0, name='A', lat=-23.555, lon=-46.635,
        attention_type=AttentionType.EMERGENCIA_OBSTETRICA, demand=1, service_time_min=5,
    )
    p2 = DeliveryPoint(
        id=1, name='B', lat=-23.556, lon=-46.636,
        attention_type=AttentionType.EMERGENCIA_OBSTETRICA, demand=1, service_time_min=5,
    )
    veh = Vehicle(id=0, kind='Rápido', capacity=10, max_range_km=200,
                  speed_kmh=60, cost_per_km=1.0)
    points = [p1, p2]
    dmat = build_distance_matrix(points, depot)

    sol_a = VRPSolution(routes=[Route(vehicle_id=0, point_ids=[0, 1])])
    sol_b = VRPSolution(routes=[Route(vehicle_id=0, point_ids=[1, 0])])

    pbid = {p.id: p for p in points}
    vbid = {veh.id: veh}
    cfg = FitnessConfig(elapsed_time_weight=0.0)

    fit_a, _ = evaluate_solution(sol_a, vbid, pbid, depot, dmat, cfg)
    fit_b, _ = evaluate_solution(sol_b, vbid, pbid, depot, dmat, cfg)

    # Com elapsed_time_weight=0, ordem dos pontos não afeta priority_delay_score
    # (o único diferencial fica sendo distância — pequena entre a e b)
    # Se tudo dentro do prazo → priority_delay_score = 0 pra ambos
    diff_ratio = abs(fit_a - fit_b) / max(fit_a, fit_b)
    # Deve ser diferença pequena (só distância pura)
    assert diff_ratio < 0.5, (
        f'elapsed_time_weight=0 mas fitness diferiu muito: a={fit_a}, b={fit_b}'
    )


# ---------- Groq provider ----------

def test_groq_provider_registered():
    """Groq deve ser reconhecido como provider válido."""
    c = LLMClient(LLMConfig(provider="groq", api_key="gsk_dummy"))
    assert c.effective_provider == "groq"


def test_groq_auto_detection():
    """Com GROQ_API_KEY definida, provider='auto' → groq; sem ela, → template."""
    old_env = {"GROQ_API_KEY": os.environ.pop("GROQ_API_KEY", None)}
    try:
        os.environ["GROQ_API_KEY"] = "gsk_test"
        c = LLMClient(LLMConfig(provider="auto"))
        assert c.effective_provider == "groq"

        os.environ.pop("GROQ_API_KEY")
        c2 = LLMClient(LLMConfig(provider="auto"))
        assert c2.effective_provider == "template"
    finally:
        if old_env["GROQ_API_KEY"] is not None:
            os.environ["GROQ_API_KEY"] = old_env["GROQ_API_KEY"]
        else:
            os.environ.pop("GROQ_API_KEY", None)


def test_groq_missing_key_raises_helpful_error():
    """Sem chave, erro dá o link do console.groq.com."""
    old_env = {"GROQ_API_KEY": os.environ.pop("GROQ_API_KEY", None)}
    try:
        c = LLMClient(LLMConfig(provider="groq"))
        try:
            c.generate("sys", "user")
            assert False, "esperava RuntimeError"
        except RuntimeError as e:
            assert "GROQ_API_KEY" in str(e)
            assert "console.groq.com" in str(e)
    finally:
        if old_env["GROQ_API_KEY"] is not None:
            os.environ["GROQ_API_KEY"] = old_env["GROQ_API_KEY"]


def test_groq_call_uses_openai_compatible_format():
    """Groq usa formato OpenAI-compatible com Bearer token."""
    import urllib.request

    captured = {}

    class FakeResp:
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def read(self):
            return json.dumps({
                "choices": [{"message": {"content": "OK Groq"}}]
            }).encode()

    def fake_urlopen(req, timeout=None):
        captured["url"] = req.full_url
        captured["data"] = json.loads(req.data.decode())
        captured["auth"] = req.get_header("Authorization")
        return FakeResp()

    original = urllib.request.urlopen
    urllib.request.urlopen = fake_urlopen
    try:
        c = LLMClient(LLMConfig(
            provider="groq", api_key="gsk_TESTKEY",
            model="llama-3.3-70b-versatile",
            temperature=0.4, max_tokens=800,
        ))
        result = c.generate("Você é um assistente.", "Diga oi.")
        assert result == "OK Groq"

        assert captured["url"] == "https://api.groq.com/openai/v1/chat/completions"
        assert captured["auth"] == "Bearer gsk_TESTKEY"

        payload = captured["data"]
        assert payload["model"] == "llama-3.3-70b-versatile"
        # Mensagens no formato OpenAI: role + content
        assert payload["messages"][0]["role"] == "system"
        assert payload["messages"][0]["content"] == "Você é um assistente."
        assert payload["messages"][1]["role"] == "user"
        assert payload["messages"][1]["content"] == "Diga oi."
        assert payload["temperature"] == 0.4
        assert payload["max_tokens"] == 800
    finally:
        urllib.request.urlopen = original


def test_groq_rate_limit_retries_then_succeeds():
    """429 com 'try again in Xs' deve tentar de novo e suceder na 2ª tentativa."""
    import io
    import urllib.error
    import urllib.request

    attempts = {"n": 0}

    class FakeResp:
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def read(self):
            return json.dumps({"choices": [{"message": {"content": "OK"}}]}).encode()

    def fake_urlopen(req, timeout=None):
        attempts["n"] += 1
        if attempts["n"] == 1:
            body = json.dumps({
                "error": {"message": "Rate limit reached. Please try again in 0.01s."}
            }).encode()
            raise urllib.error.HTTPError(
                url=req.full_url, code=429, msg="Too Many Requests",
                hdrs=None, fp=io.BytesIO(body),
            )
        return FakeResp()

    original = urllib.request.urlopen
    urllib.request.urlopen = fake_urlopen
    try:
        c = LLMClient(LLMConfig(provider="groq", api_key="gsk_test"))
        result = c.generate("s", "u")
        assert result == "OK"
        assert attempts["n"] == 2
    finally:
        urllib.request.urlopen = original


def test_unknown_provider_falls_back_to_template():
    """Provider desconhecido não deve quebrar — cai para 'template' com aviso."""
    c = LLMClient(LLMConfig(provider="bogus"))
    assert c.effective_provider == "template"


def test_groq_empty_choices_returns_empty_string():
    """Resposta sem 'choices' não deve quebrar — devolve string vazia."""
    import urllib.request

    def fake_urlopen(req, timeout=None):
        class FakeResp:
            def __enter__(self): return self
            def __exit__(self, *a): pass
            def read(self):
                return json.dumps({"choices": []}).encode()
        return FakeResp()

    original = urllib.request.urlopen
    urllib.request.urlopen = fake_urlopen
    try:
        c = LLMClient(LLMConfig(provider="groq", api_key="gsk_test"))
        assert c.generate("s", "u") == ""
    finally:
        urllib.request.urlopen = original


def test_groq_rate_limit_exhausts_retries_raises():
    """429 persistente em todas as tentativas deve virar RuntimeError claro."""
    import io
    import urllib.error
    import urllib.request

    def fake_urlopen(req, timeout=None):
        body = json.dumps({
            "error": {"message": "Rate limit reached. Please try again in 0.01s."}
        }).encode()
        raise urllib.error.HTTPError(
            url=req.full_url, code=429, msg="Too Many Requests",
            hdrs=None, fp=io.BytesIO(body),
        )

    original = urllib.request.urlopen
    urllib.request.urlopen = fake_urlopen
    try:
        c = LLMClient(LLMConfig(provider="groq", api_key="gsk_test"))
        with pytest.raises(RuntimeError, match="limite de tokens"):
            c.generate("s", "u")
    finally:
        urllib.request.urlopen = original


def test_groq_non_429_http_error_raises_with_body():
    """Erro HTTP que não é 429 (ex.: 500) propaga sem retry."""
    import io
    import urllib.error
    import urllib.request

    def fake_urlopen(req, timeout=None):
        raise urllib.error.HTTPError(
            url=req.full_url, code=500, msg="Internal Server Error",
            hdrs=None, fp=io.BytesIO(b"server exploded"),
        )

    original = urllib.request.urlopen
    urllib.request.urlopen = fake_urlopen
    try:
        c = LLMClient(LLMConfig(provider="groq", api_key="gsk_test"))
        with pytest.raises(RuntimeError, match="500"):
            c.generate("s", "u")
    finally:
        urllib.request.urlopen = original


def test_groq_generic_network_exception_wrapped():
    """Exceção de rede genérica (ex.: DNS/OSError) vira RuntimeError com contexto."""
    import urllib.request

    def fake_urlopen(req, timeout=None):
        raise OSError("network unreachable")

    original = urllib.request.urlopen
    urllib.request.urlopen = fake_urlopen
    try:
        c = LLMClient(LLMConfig(provider="groq", api_key="gsk_test"))
        with pytest.raises(RuntimeError, match="Falha ao chamar Groq"):
            c.generate("s", "u")
    finally:
        urllib.request.urlopen = original


def test_llm_client_logs_calls_to_jsonl(tmp_path):
    """Com log_path configurado, cada chamada vira uma linha JSONL persistida."""
    log_path = tmp_path / "llm_calls.jsonl"
    c = LLMClient(LLMConfig(provider="template", log_path=log_path))
    c.generate("Gere um relatório de eficiência", '```json\n{"metrics": {}}\n```')

    assert log_path.exists()
    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["provider"] == "template"
    assert "timestamp" in record and "response" in record


# ---------- Plotly map ----------

def _plotly_or_stub():
    """Instala stub mínimo se plotly não estiver disponível."""
    try:
        import plotly  # noqa: F401
        return
    except ImportError:
        pass
    import types
    class FakeFig:
        def __init__(self): self.data = []
        def add_trace(self, t): self.data.append(t)
        def update_layout(self, **kw): self.layout = kw

    class FakeScattermap:
        def __init__(self, **kw): self.__dict__.update(kw)

    mod = types.ModuleType("plotly")
    mod.graph_objects = types.ModuleType("plotly.graph_objects")
    mod.graph_objects.Figure = FakeFig
    mod.graph_objects.Scattermap = FakeScattermap
    sys.modules["plotly"] = mod
    sys.modules["plotly.graph_objects"] = mod.graph_objects


def _make_test_solution():
    _plotly_or_stub()
    depot = make_real_depot()
    points = make_real_sp_points(10, seed=42)
    fleet = make_synthetic_fleet()
    dmat = build_distance_matrix(points, depot)
    res = run_ga(points, fleet, depot, dmat,
                 GAConfig(population_size=20, generations=10, seed=42),
                 FitnessConfig())
    return res, depot, {p.id: p for p in points}, {v.id: v for v in fleet}


def test_plotly_map_creates_figure():
    """build_plotly_map cria uma Figure com traces corretos."""
    from src.visualization import build_plotly_map
    res, depot, pbid, vbid = _make_test_solution()
    fig = build_plotly_map(res.best_solution, pbid, vbid, depot)
    # Deve ter: 1 por veículo com rota + 1 por tipo de atendimento + 1 depósito
    assert len(fig.data) >= 3


def test_plotly_map_center_and_zoom_metropolitan():
    """Para o cenário SP, o zoom deve ser metropolitano (>= 9)."""
    from src.visualization import build_plotly_map
    res, depot, pbid, vbid = _make_test_solution()
    fig = build_plotly_map(res.best_solution, pbid, vbid, depot)
    zoom = fig.layout["map"]["zoom"]
    # SP metropolitano: zoom entre 9 e 13
    assert 9 <= zoom <= 13


def test_plotly_map_uses_open_street_map_style():
    """Por padrão, usa OpenStreetMap (sem token)."""
    from src.visualization import build_plotly_map
    res, depot, pbid, vbid = _make_test_solution()
    fig = build_plotly_map(res.best_solution, pbid, vbid, depot)
    assert fig.layout["map"]["style"] == "open-street-map"


def test_plotly_map_uses_osrm_geometries_when_provided():
    """Quando osrm_geometries é passado, usa essas coords nas polylines."""
    from src.visualization import build_plotly_map
    res, depot, pbid, vbid = _make_test_solution()
    # Geometria fake com coords muito distintas do range normal (fica evidente)
    fake_geo = {
        list(vbid.keys())[0]: [
            [-20.0, -40.0],
            [-20.5, -40.5],
            [-20.0, -40.0],
        ]
    }
    fig = build_plotly_map(res.best_solution, pbid, vbid, depot,
                            osrm_geometries=fake_geo)
    # Alguma trace deve conter as coords fake
    found = False
    for t in fig.data:
        lats = getattr(t, "lat", [])
        if lats and -20.5 in list(lats):
            found = True
            break
    assert found, "geometria OSRM não foi usada"
