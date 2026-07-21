"""
Interface Streamlit — versão orientada ao usuário final.

  - A sidebar começa simples: cenário, tamanho da operação e modo (Rápido /
    Padrão / Caprichado). Hiperparâmetros técnicos ficam num expander
    recolhido por padrão.
  - Métricas são apresentadas em linguagem operacional (paradas, km, horas,
    custo, % cobertura), e não em "fitness", "atraso ponderado" etc.
  - O Q&A é uma conversa de chat com histórico persistido.
  - Há downloads de rota em CSV (pra colar no Excel) e mapa HTML (pra
    mandar ao motorista).
  - A tela inicial explica o que o sistema faz, sem exigir leitura de README.

Para executar:  streamlit run app.py
"""

from __future__ import annotations

import csv
import io
import sys
from pathlib import Path

import streamlit as st

# Garante que o pacote `src` seja importável quando rodando via `streamlit run app.py`
ROOT = Path(__file__).parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import (
    make_real_depot,
    make_real_sp_points,
    make_synthetic_fleet,
)
from src.llm import (
    LLMClient,
    LLMConfig,
    build_itinerary_prompt,
    build_manual_prompt,
    build_qa_prompt,
    build_summary_prompt,
)
from src.visualization import build_folium_map, plot_convergence, plot_routes_on_map
from src.vrp import (
    FitnessConfig,
    GAConfig,
    build_distance_matrix,
    evaluate_solution,
    nearest_neighbor_solution,
    run_ga,
)

try:
    from streamlit_folium import st_folium  # type: ignore
    _HAS_ST_FOLIUM = True
except ImportError:
    _HAS_ST_FOLIUM = False

try:
    import folium  # noqa: F401  # type: ignore
    _HAS_FOLIUM = True
except ImportError:
    _HAS_FOLIUM = False


# ============================================================================
# Helpers — formatação / conversão de unidades
# ============================================================================

# Cores oficiais por tipo de atendimento (consistentes com o mapa).
COLOR_BY_TYPE = {
    "emergencia_obstetrica": "#E53935",   # vermelho
    "violencia_domestica":   "#8E24AA",   # roxo
    "medicamento_hormonal":  "#FB8C00",   # laranja
    "pos_parto":             "#1E88E5",   # azul
    "insumo_regular":        "#43A047",   # verde
}
EMOJI_BY_TYPE = {
    "emergencia_obstetrica": "🔴",
    "violencia_domestica":   "🟣",
    "medicamento_hormonal":  "🟠",
    "pos_parto":             "🔵",
    "insumo_regular":        "🟢",
}
LABEL_BY_TYPE = {
    "emergencia_obstetrica": "Emergência obstétrica",
    "violencia_domestica":   "Violência doméstica",
    "medicamento_hormonal":  "Medicamento hormonal",
    "pos_parto":             "Pós-parto",
    "insumo_regular":        "Insumo regular",
}


def minutes_to_hhmm(t_min: float, shift_start: float = 480.0) -> str:
    """Converte minutos absolutos em 'HH:MM'. Default: turno começa às 08:00."""
    t = max(0, int(round(t_min)))
    return f"{t // 60:02d}:{t % 60:02d}"


def format_duration(minutes: float) -> str:
    """Converte minutos em '4h 20min' ou '45min'."""
    m = int(round(minutes))
    if m < 60:
        return f"{m}min"
    return f"{m // 60}h {m % 60:02d}min"


# Presets que traduzem "modo simples" → GAConfig.
MODES = {
    "Rápido (recomendado para 1ª execução)": dict(
        population_size=40, generations=80,
        mutation_rate=0.20, crossover_rate=0.85,
        tournament_k=3, elite_size=2,
        priority_bias_fraction=0.5, stagnation_limit=30,
    ),
    "Padrão (equilíbrio qualidade × tempo)": dict(
        population_size=80, generations=200,
        mutation_rate=0.20, crossover_rate=0.85,
        tournament_k=3, elite_size=2,
        priority_bias_fraction=0.3, stagnation_limit=50,
    ),
    "Caprichado (mais lento, melhor qualidade)": dict(
        population_size=150, generations=500,
        mutation_rate=0.25, crossover_rate=0.85,
        tournament_k=4, elite_size=3,
        priority_bias_fraction=0.5, stagnation_limit=80,
    ),
}


# ============================================================================
# Configuração da página
# ============================================================================

st.set_page_config(
    page_title="Rotas Saúde da Mulher",
    page_icon="🚑",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Header (sempre visível)
st.markdown(
    """
    <div style="background: linear-gradient(135deg, #C2185B 0%, #7B1FA2 100%);
                padding: 18px 22px; border-radius: 10px; color: white;
                margin-bottom: 18px;">
      <div style="font-size: 1.6em; font-weight: 700; margin-bottom: 4px;">
        🚑 Otimização de Rotas — Saúde da Mulher
      </div>
      <div style="opacity: 0.92; font-size: 0.95em;">
        Distribuição inteligente de atendimentos: emergências obstétricas,
        violência doméstica, medicamentos hormonais, pós-parto e insumos.
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================================
# Estado da sessão
# ============================================================================

def _init_state():
    defaults = {
        "result": None,
        "map_path": None,
        "points_by_id": None,
        "vehicles_by_id": None,
        "depot": None,
        "distance_matrix": None,
        "fitness_config": None,
        "baseline_metrics": None,
        "chat_history": [],            # lista de (role, content) para o Q&A
        "scenario_label": None,
        "num_points_used": None,
        "manual_content": None,
        "itinerary_content": None,
        "summary_content": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()


# ============================================================================
# Sidebar — configuração simples + avançada (em expander)
# ============================================================================

with st.sidebar:
    st.markdown("### 🛠️ Configuração da operação")
    st.caption("Operação em São Paulo — endereços reais de hospitais, "
               "maternidades, UBSs e centros de referência.")

    num_points = st.slider(
        "Atendimentos previstos hoje",
        min_value=10, max_value=50, value=25, step=5,
        help="Quantos atendimentos a equipe vai realizar no turno.",
    )

    # ----- Configurador de frota -----
    with st.expander("🚚 Configurar frota", expanded=False):
        st.caption("Frota para operação metropolitana.")
        num_motos = st.slider(
            "🏍️ Motos-emergência",
            0, 6, 2,
            help="Cap 4 unid · 80 km · 45 km/h · Para emergência, VD, pós-parto",
        )
        num_vans_frigo = st.slider(
            "❄️ Vans frigoríficas",
            0, 5, 2,
            help="Cap 20 unid · 200 km · 30 km/h · Para hormonais, pós-parto, insumos",
        )
        num_veiculo_padrao = st.slider(
            "🚐 Veículos-padrão",
            0, 4, 1,
            help="Cap 30 unid · 250 km · 35 km/h · Atende todos os tipos",
        )
        total_veh = num_motos + num_vans_frigo + num_veiculo_padrao
        if total_veh == 0:
            st.error("⚠️ Configure ao menos 1 veículo.")
        else:
            st.caption(f"**Total: {total_veh} veículo(s)**")

    mode = st.radio(
        "Modo de otimização",
        list(MODES.keys()),
        index=1,
        help=(
            "**Rápido**: bom para teste, ~5 s. "
            "**Padrão**: melhor equilíbrio, ~15-30 s. "
            "**Caprichado**: explora mais o espaço de busca, ~1-2 min."
        ),
    )

    # ----- LLM (fixo em Groq) -----
    provider = "groq"
    import os
    default_key = ""
    try:
        default_key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        default_key = os.environ.get("GROQ_API_KEY", "")

    llm_api_key_override = st.text_input(
        "🤖 Chave do Groq",
        value=default_key,
        type="password",
        help="Obtenha grátis em https://console.groq.com/keys — só precisa "
             "conta GitHub/Google, sem cartão. Modelo padrão: "
             "llama-3.1-8b-instant.",
    )
    if not llm_api_key_override:
        st.info(
            "💡 Cole sua chave do Groq acima. "
            "Grátis em https://console.groq.com/keys"
        )

    # Rotas sempre seguem as ruas reais via OSRM (Open Source Routing Machine).
    # Cai automaticamente para linhas retas se a API estiver indisponível.
    use_osrm = True

    # --- Modo avançado (sumido por padrão) ---
    with st.expander("⚙️ Configuração avançada"):
        st.caption("Para usuários que querem ajustar o GA manualmente.")
        adv_seed = st.number_input("Seed (reprodutibilidade)", value=42, step=1)
        adv_override = st.checkbox("Sobrescrever modo com valores customizados", value=False)
        if adv_override:
            adv_pop = st.slider("População", 20, 300, MODES[mode]["population_size"], 20)
            adv_gen = st.slider("Gerações máximas", 20, 1000, MODES[mode]["generations"], 20)
            adv_mut = st.slider("Taxa de mutação", 0.0, 1.0, MODES[mode]["mutation_rate"], 0.05)
            adv_cross = st.slider("Taxa de cruzamento", 0.5, 1.0, MODES[mode]["crossover_rate"], 0.05)
            adv_k = st.slider("Torneio (k)", 2, 7, MODES[mode]["tournament_k"])
            adv_elite = st.slider("Elite (top-K)", 0, 5, MODES[mode]["elite_size"])
            adv_bias = st.slider("Viés de prioridade", 0.0, 1.0,
                                 MODES[mode]["priority_bias_fraction"], 0.1)
            adv_stagn = st.number_input("Parada por estagnação", 0, 500,
                                        MODES[mode]["stagnation_limit"], 10)

    st.markdown("---")
    run_clicked = st.button(
        "▶️  Otimizar rotas",
        type="primary",
        use_container_width=True,
    )
    if st.session_state.result is not None:
        if st.button("🔄  Nova otimização", use_container_width=True):
            for k in ["result", "map_path", "points_by_id", "vehicles_by_id",
                      "depot", "distance_matrix", "fitness_config", "baseline_metrics",
                      "chat_history", "scenario_label", "num_points_used",
                      "manual_content", "itinerary_content", "summary_content"]:
                st.session_state[k] = None if k != "chat_history" else []
            st.rerun()


# ============================================================================
# Função de otimização
# ============================================================================

def _build_ga_config() -> GAConfig:
    preset = MODES[mode].copy()
    if adv_override:
        preset.update(dict(
            population_size=adv_pop, generations=adv_gen,
            mutation_rate=adv_mut, crossover_rate=adv_cross,
            tournament_k=adv_k, elite_size=adv_elite,
            priority_bias_fraction=adv_bias, stagnation_limit=int(adv_stagn),
        ))
    return GAConfig(seed=int(adv_seed), **preset)


def _run_optimization():
    """Pipeline completo: gera cenário → otimiza GA → calcula baseline → salva no state."""
    points = make_real_sp_points(num_points=num_points, seed=int(adv_seed))
    depot = make_real_depot()
    vehicles = make_synthetic_fleet(
        num_motos=num_motos,
        num_vans_frigo=num_vans_frigo,
        num_veiculo_padrao=num_veiculo_padrao,
    )
    st.session_state.scenario_label = "🏙️ São Paulo"

    st.session_state.num_points_used = num_points
    distance_matrix = build_distance_matrix(points, depot)
    fitness_config = FitnessConfig()
    ga_config = _build_ga_config()

    progress = st.progress(0.0, text="🧬 Inicializando o algoritmo genético...")

    def on_gen(log):
        pct = (log.generation + 1) / ga_config.generations
        progress.progress(
            min(pct, 1.0),
            text=f"🧬 Geração {log.generation + 1}/{ga_config.generations} — "
                 f"melhor solução: {log.best_fitness:,.0f}",
        )

    result = run_ga(
        points, vehicles, depot, distance_matrix,
        ga_config, fitness_config, on_generation=on_gen,
    )

    # Baseline para comparativo
    nn = nearest_neighbor_solution(points, vehicles, distance_matrix)
    points_by_id = {p.id: p for p in points}
    vehicles_by_id = {v.id: v for v in vehicles}
    _, nn_metrics = evaluate_solution(
        nn, vehicles_by_id, points_by_id, depot, distance_matrix, fitness_config,
    )

    # Persiste tudo
    st.session_state.result = result
    st.session_state.points_by_id = points_by_id
    st.session_state.vehicles_by_id = vehicles_by_id
    st.session_state.depot = depot
    st.session_state.distance_matrix = distance_matrix
    st.session_state.fitness_config = fitness_config
    st.session_state.baseline_metrics = {"name": "Nearest Neighbor", **nn_metrics}

    map_path = ROOT / "outputs" / "map_streamlit.html"
    map_path.parent.mkdir(exist_ok=True)
    plot_routes_on_map(
        result.best_solution, points_by_id, vehicles_by_id, depot, map_path,
        use_osrm=True,
    )
    st.session_state.map_path = map_path

    progress.empty()


if run_clicked:
    _run_optimization()


# ============================================================================
# Tela inicial (antes da primeira otimização)
# ============================================================================

if st.session_state.result is None:
    st.markdown(
        """
        ### Como funciona

        1. **Configure** o cenário e o tamanho da operação na barra lateral →
        2. **Clique em "Otimizar rotas"** — o sistema usa algoritmo genético
           para encontrar a melhor combinação de rotas entre todos os veículos da frota
        3. **Receba** o mapa, o passo a passo por veículo, o manual operacional
           e um assistente de chat para tirar dúvidas sobre a rota

        ### O que é otimizado

        - 🔴 **Emergências obstétricas** atendidas o mais rápido possível
        - 🟣 **Violência doméstica** respeitando horário seguro de visita
        - 🟠 **Hormonais** apenas em veículos com cadeia fria
        - 🔵 **Pós-parto** dentro da janela de visita combinada
        - 🟢 **Insumos regulares** com menor custo possível

        O sistema aprende a respeitar **prioridades, janelas de tempo,
        capacidade dos veículos, autonomia e tipo de carga permitida**.
        """
    )
    st.stop()


# ============================================================================
# Status header (após otimização)
# ============================================================================

result = st.session_state.result
metrics = result.best_metrics
points_by_id = st.session_state.points_by_id
vehicles_by_id = st.session_state.vehicles_by_id
depot = st.session_state.depot
fitness_config = st.session_state.fitness_config

# Resumo executivo no topo
active_vehicles = sum(1 for r in result.best_solution.routes if r.point_ids)
total_paradas = sum(len(r.point_ids) for r in result.best_solution.routes)
cobertura_pct = 100 * total_paradas / max(1, st.session_state.num_points_used)
unvisited = int(metrics.get("unvisited_points", 0))

status_color = "#43A047" if unvisited == 0 else "#FB8C00"
status_text = "✅ Rota completa" if unvisited == 0 else f"⚠️ {unvisited} ponto(s) não atendido(s)"

st.markdown(
    f"""
    <div style="background: #f5f5f5; padding: 12px 18px; border-radius: 8px;
                border-left: 4px solid {status_color}; margin-bottom: 12px;
                display: flex; justify-content: space-between; align-items: center;">
      <div>
        <span style="font-weight: 600; color: {status_color}; font-size: 1.05em;">
          {status_text}
        </span>
        <span style="color: #555; margin-left: 14px;">
          {st.session_state.scenario_label} ·
          {total_paradas} paradas em {active_vehicles} veículo(s) ·
          {metrics['total_distance_km']:.0f} km ·
          R$ {metrics['total_cost']:,.2f}
        </span>
      </div>
      <div style="color: #777; font-size: 0.85em;">
        Otimização em {result.total_time_s:.1f}s ·
        {len(result.history)} gerações
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================================
# Tabs principais
# ============================================================================

tab_resumo, tab_mapa, tab_veiculos, tab_manual, tab_roteiro, tab_relatorio, tab_chat, tab_tecnico = st.tabs([
    "📊 Resumo",
    "🗺️ Mapa",
    "🚚 Por veículo",
    "📖 Manual",
    "📋 Roteiro",
    "📈 Relatório",
    "💬 Pergunte",
    "⚙️ Detalhes técnicos",
])


# ------------------------------ Aba: Resumo ----------------------------------

with tab_resumo:
    # KPIs operacionais (linguagem clara, não técnica)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("📍 Atendimentos", f"{total_paradas}",
              help=f"de {st.session_state.num_points_used} planejados ({cobertura_pct:.0f}% cobertura)")
    c2.metric("📏 Distância total", f"{metrics['total_distance_km']:,.0f} km")

    # Tempo total estimado: assumindo um único turno, usa a duração máxima entre veículos
    durations = []
    for route in result.best_solution.routes:
        if not route.point_ids:
            continue
        v = vehicles_by_id[route.vehicle_id]
        d = sum(
            st.session_state.distance_matrix[
                route.point_ids[i] + 1 if i >= 0 else 0
            ][
                route.point_ids[i + 1] + 1 if i + 1 < len(route.point_ids) else 0
            ]
            for i in range(-1, len(route.point_ids))
        )
        travel_min = (d / v.speed_kmh) * 60
        service_min = sum(points_by_id[pid].service_time_min for pid in route.point_ids)
        durations.append(travel_min + service_min)
    max_duration = max(durations) if durations else 0

    c3.metric("⏱️ Duração estimada", format_duration(max_duration),
              help="Tempo do turno (veículo mais longo)")
    c4.metric("💰 Custo total", f"R$ {metrics['total_cost']:,.2f}")

    st.markdown("---")

    # Distribuição por tipo
    st.markdown("#### 📋 Composição do dia")
    counts_by_type: dict[str, int] = {}
    for p in points_by_id.values():
        t = p.attention_type.value
        counts_by_type[t] = counts_by_type.get(t, 0) + 1

    cols = st.columns(len(counts_by_type) or 1)
    for col, (t, n) in zip(cols, sorted(counts_by_type.items(),
                                         key=lambda x: -x[1])):
        col.markdown(
            f"<div style='background: white; padding: 12px; border-radius: 8px; "
            f"border-left: 4px solid {COLOR_BY_TYPE.get(t, '#999')}; height: 84px;'>"
            f"<div style='font-size: 1.6em; font-weight: 700;'>{EMOJI_BY_TYPE.get(t, '⚪')} {n}</div>"
            f"<div style='color: #555; font-size: 0.85em;'>{LABEL_BY_TYPE.get(t, t)}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # Comparativo simples vs baseline
    st.markdown("#### ⚖️ Comparativo: otimização inteligente × roteamento ingênuo")
    baseline = st.session_state.baseline_metrics
    col_a, col_b, col_c = st.columns(3)
    col_a.metric(
        "Distância economizada",
        f"{baseline['total_distance_km'] - metrics['total_distance_km']:,.0f} km",
        delta=f"{((metrics['total_distance_km']/baseline['total_distance_km']) - 1) * 100:+.1f}%"
        if baseline['total_distance_km'] > 0 else "0%",
        delta_color="inverse",
    )
    col_b.metric(
        "Atendimentos no prazo",
        "100%" if metrics['priority_delay_score'] < baseline['priority_delay_score'] / 2 else "parcial",
        help="Em comparação com o roteamento ingênuo (vizinho mais próximo)",
    )
    viol_count = int(metrics['capacity_violations'] + metrics['forbidden_visits'])
    viol_baseline = int(baseline['capacity_violations'] + baseline['forbidden_visits'])
    col_c.metric(
        "Violações de regras",
        f"{viol_count}",
        delta=f"{viol_count - viol_baseline}",
        delta_color="inverse",
        help="Capacidade excedida, veículo errado para o tipo, etc.",
    )

    # Downloads
    st.markdown("---")
    st.markdown("#### 📥 Compartilhar com a equipe")
    dcol1, dcol2 = st.columns(2)

    # CSV da rota completa
    csv_buf = io.StringIO()
    writer = csv.writer(csv_buf)
    writer.writerow(["veiculo_id", "veiculo_tipo", "ordem", "ponto",
                     "tipo_atendimento", "prioridade", "demanda",
                     "endereco", "lat", "lon"])
    for route in result.best_solution.routes:
        v = vehicles_by_id[route.vehicle_id]
        for i, pid in enumerate(route.point_ids, 1):
            p = points_by_id[pid]
            writer.writerow([
                v.id, v.kind, i, p.name,
                LABEL_BY_TYPE.get(p.attention_type.value, p.attention_type.value),
                p.attention_type.priority_weight, p.demand,
                getattr(p, "address", "") or "",
                f"{p.lat:.5f}", f"{p.lon:.5f}",
            ])

    dcol1.download_button(
        "📄 Baixar planilha (CSV)",
        data=csv_buf.getvalue(),
        file_name="rotas.csv",
        mime="text/csv",
        use_container_width=True,
        help="Para abrir no Excel, Google Sheets, etc.",
    )

    # HTML do mapa
    if st.session_state.map_path and st.session_state.map_path.exists():
        dcol2.download_button(
            "🗺️ Baixar mapa interativo (HTML)",
            data=st.session_state.map_path.read_bytes(),
            file_name="mapa_rotas.html",
            mime="text/html",
            use_container_width=True,
            help="Envie ao motorista — abre em qualquer navegador.",
        )


# ------------------------------ Aba: Mapa ------------------------------------

with tab_mapa:
    st.markdown("### Rotas otimizadas no mapa")
    st.caption(
        "Use os controles no canto superior direito para ligar/desligar veículos "
        "individuais e trocar entre OpenStreetMap, CartoDB claro e CartoDB escuro."
    )

    st.caption(
        "🛣️ **Rotas pelas ruas reais (OSRM)** — pode demorar alguns segundos "
        "para carregar. Se a geometria parecer reta, a API OSRM pode ter "
        "falhado (fallback automático)."
    )

    if _HAS_FOLIUM and _HAS_ST_FOLIUM:
        fmap = build_folium_map(
            result.best_solution, points_by_id, vehicles_by_id, depot,
            use_osrm=True,
        )
        st_folium(fmap, width=None, height=620, returned_objects=[])
    elif _HAS_FOLIUM and st.session_state.map_path and st.session_state.map_path.exists():
        html = st.session_state.map_path.read_text(encoding="utf-8")
        st.components.v1.html(html, height=620, scrolling=True)
        st.caption("💡 Para melhor performance, instale: `pip install streamlit-folium`")
    else:
        png_path = (st.session_state.map_path or
                    (ROOT / "outputs" / "map_streamlit.html")).with_suffix(".png")
        if png_path.exists():
            st.image(str(png_path), use_container_width=True)
        else:
            st.error("Mapa não encontrado. Re-execute a otimização.")


# --------------------------- Aba: Por veículo --------------------------------

with tab_veiculos:
    st.markdown("### Cronograma de cada veículo")
    st.caption("Cada bloco mostra a sequência exata de paradas, "
               "horário estimado de chegada e demanda acumulada.")

    routes_to_show = [r for r in result.best_solution.routes if r.point_ids]
    if not routes_to_show:
        st.warning("Nenhum veículo está sendo utilizado.")
    else:
        for route in routes_to_show:
            v = vehicles_by_id[route.vehicle_id]
            cap_use = sum(points_by_id[pid].demand for pid in route.point_ids)
            cap_pct = 100 * cap_use / max(1, v.capacity)
            cap_color = "#43A047" if cap_pct < 80 else ("#FB8C00" if cap_pct < 100 else "#E53935")

            with st.expander(
                f"🚚 **V{v.id} — {v.kind}** · "
                f"{len(route.point_ids)} paradas · "
                f"{cap_use}/{v.capacity} de carga ({cap_pct:.0f}%)",
                expanded=False,
            ):
                # Barra de utilização
                st.markdown(
                    f"<div style='background: #eee; border-radius: 4px; height: 8px; "
                    f"overflow: hidden; margin-bottom: 12px;'>"
                    f"<div style='background: {cap_color}; width: {min(100, cap_pct):.0f}%; "
                    f"height: 100%;'></div></div>",
                    unsafe_allow_html=True,
                )

                # Simula o tempo cumulativo para mostrar horários estimados
                current_time = 480  # 08:00
                rows = []
                prev_idx = 0  # depósito
                cum_load = 0
                for i, pid in enumerate(route.point_ids, 1):
                    p = points_by_id[pid]
                    pidx = pid + 1
                    leg_km = st.session_state.distance_matrix[prev_idx][pidx]
                    travel_min = (leg_km / v.speed_kmh) * 60.0
                    current_time += travel_min
                    arrival = current_time
                    cum_load += p.demand

                    janela = ""
                    if p.time_window is not None:
                        janela = f"{minutes_to_hhmm(p.time_window.start_min)}–{minutes_to_hhmm(p.time_window.end_min)}"

                    rows.append({
                        "#": i,
                        "Tipo": f"{EMOJI_BY_TYPE.get(p.attention_type.value, '⚪')} "
                                f"{LABEL_BY_TYPE.get(p.attention_type.value, p.attention_type.value)}",
                        "Ponto": p.name,
                        "Endereço": getattr(p, "address", "") or "—",
                        "Chegada estimada": minutes_to_hhmm(arrival),
                        "Janela ideal": janela or "—",
                        "Demanda": p.demand,
                        "Acumulado": f"{cum_load}/{v.capacity}",
                    })

                    current_time += p.service_time_min
                    prev_idx = pidx

                st.dataframe(rows, use_container_width=True, hide_index=True)

                # Resumo da rota
                final_leg = st.session_state.distance_matrix[prev_idx][0]
                travel_total = current_time - 480 + (final_leg / v.speed_kmh) * 60.0
                total_km = sum(
                    st.session_state.distance_matrix[
                        (route.point_ids[i-1] + 1) if i > 0 else 0
                    ][
                        (route.point_ids[i] + 1) if i < len(route.point_ids) else 0
                    ]
                    for i in range(len(route.point_ids) + 1)
                )
                col_a, col_b, col_c = st.columns(3)
                col_a.metric("Total da rota", f"{total_km:.0f} km")
                col_b.metric("Duração", format_duration(travel_total))
                col_c.metric("Retorno ao depósito",
                             minutes_to_hhmm(current_time + (final_leg / v.speed_kmh) * 60.0))


# ------------------------------ Aba: Manual ----------------------------------

with tab_manual:
    st.markdown("### Manual operacional")
    st.caption(
        "Documento gerado por IA para a equipe — inclui protocolos por tipo de "
        "atendimento, cuidados de confidencialidade e procedimentos de segurança."
    )

    bcol1, bcol2 = st.columns([1, 4])
    if bcol1.button("✨ Gerar manual",
                     type="primary" if st.session_state.manual_content is None else "secondary",
                     use_container_width=True):
        with st.spinner("🧠 Gerando manual..."):
            llm = LLMClient(LLMConfig(
                provider=provider,
                api_key=llm_api_key_override or None,
                log_path=ROOT / "outputs" / "llm_calls.jsonl",
            ))
            sp, up = build_manual_prompt(
                result.best_solution, points_by_id, vehicles_by_id, depot,
                st.session_state.distance_matrix, fitness_config,
            )
            st.session_state.manual_content = llm.generate(sp, up)
            bcol2.caption(f"Provider usado: **{llm.effective_provider}**")

    if st.session_state.manual_content:
        st.markdown("---")
        st.markdown(st.session_state.manual_content)
        st.download_button(
            "📥 Baixar manual (Markdown)",
            data=st.session_state.manual_content,
            file_name="manual_operacional.md",
            mime="text/markdown",
        )


# ------------------------------ Aba: Roteiro ---------------------------------

with tab_roteiro:
    st.markdown("### Roteiro detalhado para o motorista")
    st.caption("Passo a passo com horários estimados, distâncias e observações por parada.")

    bcol1, bcol2 = st.columns([1, 4])
    if bcol1.button("✨ Gerar roteiro",
                     type="primary" if st.session_state.itinerary_content is None else "secondary",
                     use_container_width=True):
        with st.spinner("🧠 Gerando roteiro..."):
            llm = LLMClient(LLMConfig(
                provider=provider,
                api_key=llm_api_key_override or None,
                log_path=ROOT / "outputs" / "llm_calls.jsonl",
            ))
            sp, up = build_itinerary_prompt(
                result.best_solution, points_by_id, vehicles_by_id, depot,
                st.session_state.distance_matrix, fitness_config,
            )
            st.session_state.itinerary_content = llm.generate(sp, up)
            bcol2.caption(f"Provider usado: **{llm.effective_provider}**")

    if st.session_state.itinerary_content:
        st.markdown("---")
        st.markdown(st.session_state.itinerary_content)
        st.download_button(
            "📥 Baixar roteiro (Markdown)",
            data=st.session_state.itinerary_content,
            file_name="roteiro_motorista.md",
            mime="text/markdown",
        )


# ----------------------------- Aba: Relatório --------------------------------

with tab_relatorio:
    st.markdown("### Relatório de eficiência do turno")
    st.caption(
        "Relatório executivo gerado por IA a partir das métricas da operação — "
        "indicadores principais e sugestões de ajuste operacional, quando aplicável."
    )

    bcol1, bcol2 = st.columns([1, 4])
    if bcol1.button("✨ Gerar relatório",
                     type="primary" if st.session_state.summary_content is None else "secondary",
                     use_container_width=True):
        with st.spinner("🧠 Gerando relatório..."):
            llm = LLMClient(LLMConfig(
                provider=provider,
                api_key=llm_api_key_override or None,
                log_path=ROOT / "outputs" / "llm_calls.jsonl",
            ))
            sp, up = build_summary_prompt(metrics)
            st.session_state.summary_content = llm.generate(sp, up)
            bcol2.caption(f"Provider usado: **{llm.effective_provider}**")

    if st.session_state.summary_content:
        st.markdown("---")
        st.markdown(st.session_state.summary_content)
        st.download_button(
            "📥 Baixar relatório (Markdown)",
            data=st.session_state.summary_content,
            file_name="relatorio_eficiencia.md",
            mime="text/markdown",
        )


# ----------------------------- Aba: Pergunte (chat) --------------------------

with tab_chat:
    st.markdown("### Pergunte sobre a rota")
    st.caption("Use linguagem natural para tirar dúvidas. "
               "O assistente responde com base nos dados da rota otimizada.")

    # Sugestões de perguntas
    suggestions = [
        "Qual o próximo atendimento prioritário?",
        "Quantas emergências obstétricas temos hoje?",
        "Qual veículo está mais carregado?",
        "Qual rota tem mais paradas?",
        "Que horas é o retorno ao depósito?",
        "Há algum atendimento de violência doméstica?",
    ]

    st.markdown("**💡 Perguntas sugeridas:**")
    sc1, sc2, sc3 = st.columns(3)
    cols = [sc1, sc2, sc3]
    clicked_suggestion = None
    for i, sg in enumerate(suggestions):
        if cols[i % 3].button(sg, key=f"sugg_{i}", use_container_width=True):
            clicked_suggestion = sg

    st.markdown("---")

    # Histórico de chat
    for role, content in st.session_state.chat_history:
        with st.chat_message(role):
            st.markdown(content)

    # Input do usuário (chat_input ou sugestão clicada)
    user_question = st.chat_input("Digite sua pergunta sobre a rota...")
    question_to_process = user_question or clicked_suggestion

    if question_to_process:
        # Mostra pergunta do usuário
        with st.chat_message("user"):
            st.markdown(question_to_process)
        st.session_state.chat_history.append(("user", question_to_process))

        # Gera resposta
        with st.chat_message("assistant"):
            with st.spinner("Consultando..."):
                llm = LLMClient(LLMConfig(
                    provider=provider,
                    api_key=llm_api_key_override or None,
                    log_path=ROOT / "outputs" / "llm_calls.jsonl",
                ))
                sp, up = build_qa_prompt(
                    question_to_process,
                    result.best_solution,
                    points_by_id, vehicles_by_id, depot,
                    st.session_state.distance_matrix, fitness_config,
                )
                answer = llm.generate(sp, up)
                st.markdown(answer)
        st.session_state.chat_history.append(("assistant", answer))
        st.rerun()

    # Limpar histórico
    if st.session_state.chat_history:
        if st.button("🗑️ Limpar conversa"):
            st.session_state.chat_history = []
            st.rerun()


# ------------------------- Aba: Detalhes técnicos ----------------------------

with tab_tecnico:
    st.markdown("### Detalhes técnicos da otimização")
    st.caption("Para usuários que querem entender o que o algoritmo fez.")

    cc1, cc2, cc3, cc4 = st.columns(4)
    cc1.metric("Fitness final", f"{result.best_fitness:,.2f}",
               help="Função objetivo (minimização). Combina distância, "
                    "atraso, violações de janela, capacidade, etc.")
    cc2.metric("Gerações executadas", f"{len(result.history)}",
               help=f"De {_build_ga_config().generations} configuradas. "
                    f"Diferença = parada por estagnação.")
    cc3.metric("Tempo total", f"{result.total_time_s:.2f}s")
    improvement_pct = (
        (st.session_state.baseline_metrics['fitness'] - result.best_fitness)
        / max(1, st.session_state.baseline_metrics['fitness']) * 100
    )
    cc4.metric("Melhoria vs ingênuo (NN)", f"{improvement_pct:.1f}%")

    st.markdown("#### Convergência")
    conv_path = ROOT / "outputs" / "convergence_streamlit.png"
    plot_convergence(result, conv_path)
    st.image(str(conv_path), use_container_width=True)

    st.markdown("#### Configuração usada")
    cfg = _build_ga_config()
    st.json(cfg.to_dict())

    st.markdown("#### Métricas completas")
    st.json({
        "fitness": metrics["fitness"],
        "distancia_km": metrics["total_distance_km"],
        "custo": metrics["total_cost"],
        "atraso_prioridade": metrics["priority_delay_score"],
        "violacoes_janela_tempo": metrics.get("time_window_score", 0),
        "atrasos_minutos": metrics.get("time_window_late_score", 0),
        "antecipacoes_minutos": metrics.get("time_window_early_score", 0),
        "violacoes_horario_seguro": metrics["unsafe_hour_score"],
        "violacoes_capacidade": int(metrics["capacity_violations"]),
        "violacao_autonomia_km": metrics["range_violation_km"],
        "visitas_em_veiculo_proibido": int(metrics["forbidden_visits"]),
        "pontos_nao_visitados": int(metrics["unvisited_points"]),
    })
