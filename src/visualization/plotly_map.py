"""
Mapa via Plotly (`scattermap`).

Integra direto com o Streamlit (`st.plotly_chart`, sem iframe), usa tiles
do OpenStreetMap sem precisar de token, e não depende de mais nada além
do OSM — mais leve que o Folium (que embute um iframe) e sem o cadastro
que o Google Maps exige.
"""

from __future__ import annotations

from typing import Dict, List

from ..vrp.models import DeliveryPoint, Vehicle, VRPSolution


# Cores por tipo de atendimento (consistentes com Folium e Google Maps)
COLOR_BY_TYPE = {
    "emergencia_obstetrica": "#E53935",
    "violencia_domestica":   "#8E24AA",
    "medicamento_hormonal":  "#FB8C00",
    "pos_parto":             "#1E88E5",
    "insumo_regular":        "#43A047",
}

# Cores por veículo (para as polylines)
VEHICLE_COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
    "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
    "#bcbd22", "#17becf",
]

LABEL_BY_TYPE = {
    "emergencia_obstetrica": "Emergência obstétrica",
    "violencia_domestica":   "Violência doméstica",
    "medicamento_hormonal":  "Medicamento hormonal",
    "pos_parto":             "Pós-parto",
    "insumo_regular":        "Insumo regular",
}


def build_plotly_map(
    solution: VRPSolution,
    points_by_id: Dict[int, DeliveryPoint],
    vehicles_by_id: Dict[int, Vehicle],
    depot: DeliveryPoint,
    osrm_geometries: Dict[int, List[List[float]]] | None = None,
    map_style: str = "open-street-map",
    height: int = 620,
):
    """
    Retorna um objeto `plotly.graph_objects.Figure` pronto para
    `st.plotly_chart(fig)`.

    Args:
        solution: VRPSolution com rotas otimizadas.
        points_by_id, vehicles_by_id, depot: contexto.
        osrm_geometries: opcional — dict {vehicle_id: [[lat, lon], ...]}
                         com geometria buscada via OSRM (linhas seguindo ruas).
                         Se None, usa linhas retas entre pontos.
        map_style: estilo do tile. Opções sem token:
                   "open-street-map", "carto-positron", "carto-darkmatter",
                   "white-bg", "basic". Estilos que exigem token: "streets",
                   "outdoors", "light", "dark", "satellite", "satellite-streets".
        height: altura do gráfico em pixels.

    Returns:
        plotly.graph_objects.Figure
    """
    try:
        import plotly.graph_objects as go
    except ImportError as e:
        raise RuntimeError(
            "Plotly não está instalado. Adicione `plotly>=5.18` no requirements."
        ) from e

    fig = go.Figure()

    # Coletar bounds para centro/zoom
    all_lats: List[float] = [depot.lat]
    all_lons: List[float] = [depot.lon]

    # ---- Uma trace de linha por veículo ----
    for ri, route in enumerate(solution.routes):
        if not route.point_ids:
            continue
        v = vehicles_by_id[route.vehicle_id]
        color = VEHICLE_COLORS[ri % len(VEHICLE_COLORS)]

        # Path: usa OSRM se fornecida, senão liga depot → pontos → depot
        if osrm_geometries and v.id in osrm_geometries:
            path = osrm_geometries[v.id]
            lats = [p[0] for p in path]
            lons = [p[1] for p in path]
        else:
            lats = [depot.lat] + [points_by_id[pid].lat for pid in route.point_ids] + [depot.lat]
            lons = [depot.lon] + [points_by_id[pid].lon for pid in route.point_ids] + [depot.lon]

        all_lats.extend(lats)
        all_lons.extend(lons)

        fig.add_trace(go.Scattermap(
            lat=lats,
            lon=lons,
            mode="lines",
            line=dict(width=3, color=color),
            name=f"V{v.id} — {v.kind} ({len(route.point_ids)} paradas)",
            hoverinfo="name",
            opacity=0.85,
        ))

    # ---- Uma trace de markers por TIPO de atendimento (agrupa a legenda) ----
    by_type: Dict[str, List[dict]] = {}
    for route in solution.routes:
        if not route.point_ids:
            continue
        v = vehicles_by_id[route.vehicle_id]
        for i, pid in enumerate(route.point_ids, 1):
            p = points_by_id[pid]
            t = p.attention_type.value
            by_type.setdefault(t, []).append({
                "lat": p.lat, "lon": p.lon,
                "name": p.name,
                "vehicle": f"V{v.id} ({v.kind})",
                "order": i,
                "total": len(route.point_ids),
                "priority": p.attention_type.priority_weight,
                "demand": p.demand,
                "address": getattr(p, "address", "") or "",
            })

    for t, points_list in sorted(by_type.items(),
                                  key=lambda x: -max(p["priority"] for p in x[1])):
        color = COLOR_BY_TYPE.get(t, "#777")
        label = LABEL_BY_TYPE.get(t, t)

        hover_texts = []
        for p in points_list:
            txt = (
                f"<b>{p['name']}</b><br>"
                f"🏷️ {label}<br>"
                f"⚖️ Prioridade: {p['priority']}<br>"
                f"📦 Demanda: {p['demand']}<br>"
                f"🚚 {p['vehicle']}<br>"
                f"🔢 Ordem: {p['order']} de {p['total']}"
            )
            if p["address"]:
                txt += f"<br>📌 {p['address']}"
            hover_texts.append(txt)

        fig.add_trace(go.Scattermap(
            lat=[p["lat"] for p in points_list],
            lon=[p["lon"] for p in points_list],
            mode="markers+text",
            marker=dict(size=16, color=color),
            text=[str(p["order"]) for p in points_list],
            textfont=dict(size=10, color="white"),
            hovertext=hover_texts,
            hoverinfo="text",
            name=f"● {label}",
        ))

    # ---- Depósito (estrela preta, sempre por cima) ----
    fig.add_trace(go.Scattermap(
        lat=[depot.lat], lon=[depot.lon],
        mode="markers+text",
        marker=dict(size=22, color="black", symbol="star"),
        text=["🏥"],
        textfont=dict(size=14),
        hovertext=(
            f"<b>{depot.name}</b><br>"
            + (getattr(depot, "address", "") or "")
            + f"<br>Lat: {depot.lat:.4f}, Lon: {depot.lon:.4f}"
        ),
        hoverinfo="text",
        name="★ Depósito",
    ))

    # ---- Ajustar centro e zoom ----
    if all_lats:
        center_lat = (min(all_lats) + max(all_lats)) / 2
        center_lon = (min(all_lons) + max(all_lons)) / 2
        # Zoom heurístico baseado no span geográfico
        span = max(max(all_lats) - min(all_lats), max(all_lons) - min(all_lons))
        if span < 0.05:
            zoom = 13
        elif span < 0.2:
            zoom = 11
        elif span < 0.5:
            zoom = 10
        elif span < 2:
            zoom = 8
        elif span < 10:
            zoom = 5
        else:
            zoom = 3
    else:
        center_lat, center_lon = depot.lat, depot.lon
        zoom = 11

    fig.update_layout(
        map=dict(
            style=map_style,
            center=dict(lat=center_lat, lon=center_lon),
            zoom=zoom,
        ),
        margin=dict(l=0, r=0, t=0, b=0),
        height=height,
        legend=dict(
            yanchor="top", y=0.99,
            xanchor="left", x=0.01,
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor="#ddd", borderwidth=1,
        ),
        showlegend=True,
    )
    return fig
